"""Bridge to ami_jepa (~/amilabs/research/ami_jepa): its models, env, eval tasks and MPC
loop, with this repo's HWM planner as the MPC loop's sub-planner.

    AmiHWM           wraps an ami_jepa model (a flat JEPA, or an H-JEPA / HWM whose
                     first two levels are used) in the interface planner.py expects
    HWMSubPlanner    planning/mpc.py's sub_planner: plan(obs_0, obs_g, actions, step)

Needs ami_jepa's root on sys.path (eval_pusht.py puts it there).
"""

from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from cem import CEMSolver
from planner import HierarchicalPlanner

from models.h_jepa import as_input

try:  # ami_jepa before bd7271a5283 (2026-11-24) split the container into BaseHJEPA / HJEPA
    from models.h_jepa import BaseHJEPA as HJEPAContainer
except ImportError:
    from models.h_jepa import HJEPA as HJEPAContainer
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
    at once), to bound memory for large latents.
    """

    def __init__(self, wm, use_level2, row_chunk=None, clip_quantiles=(0.02, 0.98), level2_ckpt=None):
        levels = list(wm.levels) if isinstance(wm, HJEPAContainer) else [wm]
        self.low = levels[0]
        if use_level2 and level2_ckpt is not None:
            # a level 2 trained on its own over this level 1 (train_level2.py)
            from level2_model import load_level2

            levels = [self.low, load_level2(Path(level2_ckpt).expanduser(), self.low)]
            print(f"[hwm] level 2 from {level2_ckpt}")
        if use_level2 and len(levels) < 2:
            raise ValueError("level-2 planning needs a model with at least two levels, or level2.checkpoint")
        self.high = levels[1] if use_level2 else None
        self.row_chunk = row_chunk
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

    def _rollout(self, level, z: State, n_samples, cond: State, act_encoded, max_context, keep_last):
        """z: (B, 1, ...) one context per env; cond: (B * S, T, ...), sample-major per env.
        Rows run in chunks of `row_chunk`, each expanding its own contexts. keep_last:
        keep only the context and the last `keep_last` steps of each rollout (what a cost
        on the last steps reads), so the full T + 1 never exists for all rows at once."""
        n_rows = next(iter(cond.values())).shape[0]
        env_of_row = torch.arange(n_rows, device=self.device) // n_samples
        chunk = self.row_chunk or n_rows
        outs = []
        for s in range(0, n_rows, chunk):
            emb = level.rollout(
                z.select_batch(env_of_row[s : s + chunk]),
                cond.select_batch(slice(s, s + chunk)),
                obs_encoded=True,
                act_encoded=act_encoded,
                max_context=max_context,
            )[EMB]
            if keep_last is not None and emb.shape[1] > keep_last + 1:
                emb = torch.cat([emb[:, :1], emb[:, -keep_last:]], dim=1)
            outs.append(emb)
        return torch.cat(outs)

    def _as_views(self, emb, b, s, z_like):
        """(B * S, T + 1, ...) -> {view: (B, S, T + 1, ...)} in level 1's latent shape."""
        emb = emb.reshape(b * s, emb.shape[1], *z_like[EMB].shape[2:])
        return {
            k: v.reshape(b, s, *v.shape[1:])
            for k, v in self.views(State({EMB: emb})).items()
        }

    def rollout_low(self, z: State, actions, max_context=None, keep_last=None):
        """actions (B, S, T, A) normalized action chunks -> {view: (B, S, T + 1, ...)}
        (with keep_last: the context and the last keep_last steps)."""
        b, s, t, a = actions.shape
        cond = State({self.low.action_key: actions.reshape(b * s, t, a)})
        emb = self._rollout(self.low, z, s, cond, False, max_context, keep_last)
        return self._as_views(emb, b, s, z)

    def rollout_high(self, z: State, macro_actions, max_context=None, keep_last=None):
        """macro_actions (B, S, T, macro_dim) -> {view: (B, S, T + 1, ...)} in level 1's
        latent space: level 2 either shares level 1's latent (level2_model.Level2) or
        re-encodes it with an identity upper encoder (ami_jepa's HWM)."""
        b, s, t, m = macro_actions.shape
        z2 = z if getattr(self.high, "shares_level1_latent", False) else self.high.encode_obs(as_input(z))
        embed = _unwrap(self.high.action_encoder).embed
        cond = State({EMB: embed(macro_actions.reshape(b * s, t, m)).squeeze(-2)})
        emb = self._rollout(self.high, z2, s, cond, True, max_context, keep_last)
        return self._as_views(emb, b, s, z)

    def macro_action_prior(self):
        """The level-2 action encoder's training-time queue: CEM mean / std and clip box."""
        return _unwrap(self.high.action_encoder).macro_stats(self.clip_quantiles)

    @property
    def macro_action_dim(self):
        return _unwrap(self.high.action_encoder).macro_dim


class HWMSubPlanner:
    """planning/mpc.py's sub-planner running planner.HierarchicalPlanner.

    `hwm` is this repo's planning config (config*.yaml); level2: null plans flat. The
    MPC loop passes its runtime objects (wm, action_dim, preprocessor, ...) and calls
    plan() once per planning call with that call's index as `step`; it executes the
    first `n_taken_actions` returned chunks, normalized (the evaluator denormalizes).

    planner.HierarchicalPlanner decides every call's horizons itself (level 2's schedule,
    level 1's `horizon` / `cap_to_budget`), so the class sets `decides_horizon`: current
    ami_jepa's MPC loop then passes no `horizon=` and only resets `horizon_policy`.
    """

    decides_horizon = True

    class _OwnHorizons:
        """The MPC loop's per-episode hook; planner.py's schedules are stateless."""

        def reset(self):
            pass

    def __init__(self, hwm, wm, action_dim, preprocessor, **_):
        cfg = OmegaConf.create(OmegaConf.to_container(OmegaConf.create(hwm), resolve=True))
        if cfg.action_dim * cfg.action_block != action_dim:
            raise ValueError(
                f"config action chunks are {cfg.action_dim} x {cfg.action_block}, "
                f"the model's are {action_dim}"
            )
        use_level2 = cfg.get("level2") is not None
        self.model = AmiHWM(
            wm,
            use_level2,
            row_chunk=cfg.get("row_chunk"),
            level2_ckpt=cfg.level2.get("checkpoint") if use_level2 else None,
        )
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
        self.horizon = cfg.level1.horizon  # read and set back by older ami_jepa MPC loops
        self.horizon_policy = self._OwnHorizons()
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

    def _inputs(self, obs):
        return State(move_to_device(self.preprocessor.transform_obs(obs), self.device))

    def plan(self, obs_0, obs_g, actions=None, step=None):
        """-> (normalized level-1 action chunks (b, H1, action_dim), action_len)."""
        call = step or 0
        obs = self._inputs(obs_0)
        best = self.planner.plan(obs, self._inputs(obs_g), call=call)
        self._check_prediction(obs, best, call)
        for name, solver in (("level2", self.planner.level2_solver), ("level1", self.planner.level1_solver)):
            history = getattr(solver, "history", None)
            if solver is None or not history or (name == "level2" and not self.planner.ran_level2):
                continue
            first, last = history[0][0].mean().item(), history[-1][0].mean().item()
            print(
                f"[hwm] call {call} {name}: cost of the CEM mean {first:.4f} -> {last:.4f}"
                f"  ({getattr(solver, 'seconds', float('nan')):.0f} s)"
            )
        return best, np.full(best.shape[0], np.inf)
