"""Bridge to ami_jepa (~/amilabs/research/ami_jepa): its models, env, eval tasks and MPC
loop, with this repo's HWM planner as the MPC loop's sub-planner.

    AmiHWM           wraps an ami_jepa model (a flat JEPA, or an H-JEPA / HWM whose
                     first two levels are used) in the interface planner.py expects
    HWMSubPlanner    planning/mpc.py's sub_planner: plan(obs_0, obs_g, actions, step)

Needs ami_jepa's root on sys.path (eval_pusht.py puts it there).
"""

import time

import numpy as np
import torch
from omegaconf import OmegaConf

from cem import CEMSolver
from hwm_level2 import HWMLevel2
from planner import HierarchicalPlanner

from ami_jepa.planning.core.horizons import FixedHorizon
from models.h_jepa import HJEPA, as_input
from models.modules import _unwrap
from models.state import EMB, State
from utils import move_to_device


class AmiHWM:
    """planner.py's model interface over an ami_jepa model.

    Level 1 is the model's first level (or the flat model). Level 2, if used, is the
    second level of an HWM: an identity upper encoder, so it predicts level 1's latent
    (flattened per step), and a pooled action encoder whose `embed` turns a macro action
    into the predictor's conditioning and whose training-time queue gives the CEM prior.

    row_chunk: rollouts over B * S candidates run in chunks of this many rows (None: all
    at once), to bound memory for large latents. bf16: run rollouts under bf16 autocast.
    """

    def __init__(self, wm, use_level2, row_chunk=None, clip_quantiles=(0.02, 0.98), bf16=False,
                 high=None):
        levels = list(wm.levels) if isinstance(wm, HJEPA) else [wm]
        self.low = levels[0]
        if not use_level2:
            self.high = None
        elif high is not None:
            self.high = high  # a separately trained hwm_level2.HWMLevel2
        elif len(levels) >= 2:
            self.high = levels[1]
        else:
            raise ValueError("level-2 planning needs level2.checkpoint or a model with two levels")
        self.row_chunk = row_chunk
        self.bf16 = bf16  # rollouts under bf16 autocast (costs are compared in fp32)
        self.clip_quantiles = tuple(clip_quantiles)
        self.device = next(self.low.parameters()).device

    # -------------------------------------------------------------- latents

    def encode(self, obs: State) -> State:
        """Model inputs (B, t, ...) -> level-1 latent of the last step (B, 1, ...)."""
        return self.low.encode_obs(obs).get_interval(-1, None)

    def views(self, z: State):
        """{view: (B, T, ...)}: the latent per predicted modality (visual, proprio, ...)."""
        return dict(_unwrap(self.low.encoder).split(z))

    # ------------------------------------------------------------- rollouts

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16)

    def _rollout(self, level, z0: State, cond: State, act_encoded, max_context):
        rows = next(iter(cond.values())).shape[0]
        chunk = self.row_chunk or rows
        with self._autocast():
            outs = [
                level.rollout(
                    z0.select_batch(slice(s, s + chunk)),
                    cond.select_batch(slice(s, s + chunk)),
                    obs_encoded=True,
                    act_encoded=act_encoded,
                    max_context=max_context,
                )[EMB].float()
                for s in range(0, rows, chunk)
            ]
        return torch.cat(outs)

    def _expand(self, z: State, n_envs, n_samples) -> State:
        rows = torch.arange(n_envs, device=self.device).repeat_interleave(n_samples)
        return z.select_batch(rows)

    def _as_views(self, emb, b, s, z_like):
        """(B * S, T + 1, ...) -> {view: (B, S, T + 1, ...)} in level 1's latent shape."""
        emb = emb.reshape(b * s, emb.shape[1], *z_like[EMB].shape[2:])
        return {
            k: v.reshape(b, s, *v.shape[1:])
            for k, v in self.views(State({EMB: emb})).items()
        }

    def rollout_low(self, z: State, actions, max_context=None):
        """actions (B, S, T, A) normalized action chunks -> {view: (B, S, T + 1, ...)}."""
        b, s, t, a = actions.shape
        cond = State({self.low.action_key: actions.reshape(b * s, t, a)})
        emb = self._rollout(self.low, self._expand(z, b, s), cond, False, max_context)
        return self._as_views(emb, b, s, z)

    def rollout_high(self, z: State, macro_actions, max_context=None):
        """macro_actions (B, S, T, macro_dim) -> {view: (B, S, T + 1, ...)} in level 1's
        latent space (the identity upper encoder's)."""
        b, s, t, m = macro_actions.shape
        if isinstance(self.high, HWMLevel2):
            z0 = self._expand(z, b, s)[EMB]
            u = macro_actions.reshape(b * s, t, m)
            chunk = self.row_chunk or b * s
            with self._autocast():
                emb = torch.cat([
                    self.high.rollout(z0[i : i + chunk], u[i : i + chunk], max_context).float()
                    for i in range(0, b * s, chunk)
                ])
            return self._as_views(emb, b, s, z)
        z2 = self.high.encode_obs(as_input(z))
        embed = _unwrap(self.high.action_encoder).embed
        cond = State({EMB: embed(macro_actions.reshape(b * s, t, m)).squeeze(-2)})
        emb = self._rollout(self.high, self._expand(z2, b, s), cond, True, max_context)
        return self._as_views(emb, b, s, z)

    def encode_macro(self, actions):
        """Level-1 action chunks (B, S, T, A), normalized -> macro actions (B, S, macro_dim):
        the upper level's action encoder over the whole plan as one chunk."""
        if not isinstance(self.high, HWMLevel2):
            raise NotImplementedError("encode_macro needs a train_level2.py upper level")
        b, s, t, a = actions.shape
        mask = torch.zeros(b * s, 1, t, dtype=torch.bool, device=actions.device)
        with self._autocast():
            m = self.high.action_encoder.pool(actions.reshape(b * s, 1, t, a), mask)
        return m.float().reshape(b, s, -1)

    def macro_action_prior(self):
        """The level-2 action encoder's training-time queue: CEM mean / std and clip box."""
        return _unwrap(self.high.action_encoder).macro_stats(self.clip_quantiles)

    @property
    def macro_action_dim(self):
        return _unwrap(self.high.action_encoder).macro_dim


def load_level2(path, device):
    """A train_level2.py checkpoint -> HWMLevel2 in eval mode, with its macro queue."""
    ck = torch.load(path, map_location=device, weights_only=False)
    return HWMLevel2.from_checkpoint(ck["model"]).to(device).eval()


class HWMSubPlanner:
    """planning/mpc.py's sub-planner running planner.HierarchicalPlanner.

    `hwm` is this repo's planning config (config*.yaml); level2: null plans flat. The
    MPC loop passes its runtime objects (wm, action_dim, preprocessor, ...) and calls
    plan() once per planning call with that call's index as `step`; it executes the
    first `n_taken_actions` returned chunks, normalized (the evaluator denormalizes).

    It decides its own horizons (level 1 fixed, level 2 from the config's schedule), so
    the loop passes it no horizon; `horizon_policy` is there for the loop's reset().
    """

    decides_horizon = True

    def __init__(self, hwm, wm, action_dim, preprocessor, **_):
        cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.create(hwm), resolve=True))
        if cfg.action_dim * cfg.action_block != action_dim:
            raise ValueError(
                f"config action chunks are {cfg.action_dim} x {cfg.action_block}, "
                f"the model's are {action_dim}"
            )
        use_level2 = cfg.get("level2") is not None
        device = next(wm.parameters()).device
        high = None
        if use_level2 and cfg.level2.get("checkpoint"):
            high = load_level2(cfg.level2.checkpoint, device)
        self.model = AmiHWM(wm, use_level2, row_chunk=cfg.get("row_chunk"),
                            bf16=bool(cfg.get("bf16")), high=high)
        self.preprocessor = preprocessor
        self.device = self.model.device
        level1 = CEMSolver(action_dim=action_dim, device=self.device, seed=cfg.seed, **cfg.level1.solver)
        level2 = None
        if use_level2:
            level2 = CEMSolver(
                action_dim=self.model.macro_action_dim,
                device=self.device,
                seed=cfg.seed + 1,
                **cfg.level2.solver,
            )
        self.planner = HierarchicalPlanner(self.model, level1, level2, cfg)
        self.oracle = None
        if cfg.get("oracle"):
            self._load_oracle(cfg.oracle)
        self.horizon = cfg.level1.horizon
        self.horizon_policy = FixedHorizon(cfg.level1.horizon)
        self.logging_prefix = "plan_0"

    @torch.inference_mode()
    def _check_prediction(self, obs, best, call):
        """Diagnostic: the latent the model predicted after the executed chunks vs the
        one observed at the next call (same tasks only: a task that succeeded leaves)."""
        z = self.model.encode(obs)
        now = self.model.views(z)
        prev = getattr(self, "_expected", None)  # (views at the last call, predicted views)
        if call > 0 and prev is not None and next(iter(prev[0].values())).shape[0] == best.shape[0]:
            pred_err = sum((now[k] - prev[1][k]).abs().mean().item() for k in now)
            moved = sum((now[k] - prev[0][k]).abs().mean().item() for k in now)
            print(
                f"[hwm] call {call}: L1(predicted, observed) {pred_err:.4f} "
                f"vs L1(previous, observed) {moved:.4f}"
            )
        n = self.planner.cfg.receding_horizon
        preds = self.model.rollout_low(z, best[:, None, :n])
        self._expected = (now, {k: v[:, 0, -1:] for k, v in preds.items()})

    @torch.inference_mode()
    def _load_oracle(self, ocfg):
        """Diagnostic: subgoals from the tasks' expert segments instead of level 2. Call c
        aims at the segment's frame min(stride * (c + 1), last); the last call at the goal.
        ocfg: {trajs: H-JEPA dump (.pt) of the tasks, stride: env steps per call}."""
        data = torch.load(ocfg.trajs, map_location="cpu", weights_only=False)["data"]
        self.oracle_stride = int(ocfg.get("stride", 15))
        frames = torch.stack([ep["pixels"] for ep in data])  # (n, T, C, H, W) uint8
        proprio = torch.stack([ep["proprio"] for ep in data])  # (n, T, 4)
        self.oracle_goals = frames[:, -1].permute(0, 2, 3, 1).numpy()  # task lookup
        T = frames.shape[1]
        self.oracle_steps = sorted({min(self.oracle_stride * (c + 1), T - 1) for c in range(T)})
        self.oracle = {}
        for t in self.oracle_steps:
            obs = {"visual": frames[:, t].permute(0, 2, 3, 1).numpy()[:, None],
                   "proprio": proprio[:, t].numpy()[:, None]}
            self.oracle[t] = self.model.views(self.model.encode(self._inputs(obs)))
        self.oracle_T = T

    def _oracle_subgoal(self, obs_g, call):
        goals = np.asarray(obs_g["visual"])[:, 0]
        idx = [int(np.flatnonzero((self.oracle_goals == g).all(axis=(1, 2, 3)))[0]) for g in goals]
        t = min(self.oracle_stride * (call + 1), self.oracle_T - 1)
        print(f"[hwm] call {call}: oracle subgoal at env step {t} of the expert segment")
        return {k: v[idx] for k, v in self.oracle[t].items()}

    def _inputs(self, obs):
        return State(move_to_device(self.preprocessor.transform_obs(obs), self.device))

    def plan(self, obs_0, obs_g, actions=None, step=None):
        """-> (normalized level-1 action chunks (b, H1, action_dim), action_len)."""
        call = step or 0
        t0 = time.time()
        obs = self._inputs(obs_0)
        sub = self._oracle_subgoal(obs_g, call) if self.oracle is not None else None
        best = self.planner.plan(obs, self._inputs(obs_g), call=call, subgoal=sub)
        torch.cuda.synchronize()
        print(f"[hwm] call {call}: planned {best.shape[0]} tasks in {time.time() - t0:.1f} s")
        self._check_prediction(obs, best, call)
        for name, solver in (("level2", self.planner.level2_solver), ("level1", self.planner.level1_solver)):
            history = getattr(solver, "history", None)
            if solver is None or not history or (name == "level2" and not self.planner.ran_level2):
                continue
            first, last = history[0][0].mean().item(), history[-1][0].mean().item()
            print(f"[hwm] call {call} {name}: cost of the CEM mean {first:.4f} -> {last:.4f}")
        return best, np.full(best.shape[0], np.inf)
