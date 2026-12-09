"""HWM hierarchical planner.

One planning call, given the current observation and the goal image:

    z      = encode(obs)              current latent
    z_goal = encode(goal)             goal latent -- SAME space as z

    level 2:  CEM over H2 macro latent actions with the high-level predictor,
              cost = d(rollout_high(z, u)[-1], z_goal)
              -> subgoal = first predicted waypoint latent

    level 1:  CEM over H1 primitive action chunks with the low-level predictor,
              cost = d(rollout_low(z, a)[-n:], subgoal)
              -> executed in the env (receding horizon)

d is L1 (the paper's) or squared error, averaged over each view of the latent
(e.g. visual patches, proprio) and summed over views, proprio weighted by
`proprio_weight`.

Because there is no level-2 encoder, the level-2 subgoal is directly comparable
to the level-1 rollout.

The model interface (see ami_bridge.AmiHWM):
    encode(obs)                        -> opaque latent of the current step
    views(z)                           -> {view: (B, 1, ...)}
    rollout_low(z, a, max_context)     -> {view: (B, S, T + 1, ...)}, index 0 = context
    rollout_high(z, u, max_context)    -> same, over macro actions
    macro_action_prior()               -> {"mean", "std", "low", "high"} (macro_dim,)
"""

import torch


def goal_cost(preds, goal, cost_last_n, metric="l1", proprio_weight=1.0):
    """preds: {view: (B, S, T+1, ...)}, index 0 the context. goal: {view: (B, 1, ...)}.
    Returns (B, S)."""
    cost = 0.0
    for name, pred in preds.items():
        pred = pred[:, :, 1:]
        pred = pred[:, :, -min(cost_last_n, pred.shape[2]) :]
        diff = pred - goal[name][:, None]
        if metric == "l1":
            err = diff.abs()
        elif metric == "l2":
            err = diff.square()
        else:
            raise ValueError(f"metric must be l1 | l2, got {metric!r}")
        err = err.flatten(2).mean(-1)
        cost = cost + (proprio_weight if name == "proprio" else 1.0) * err
    return cost


class HierarchicalPlanner:
    """cfg keys: action_dim, action_block, receding_horizon, cost.{metric, proprio_weight},
    row_chunk (rollouts scored at once; null: all),
    level1.{horizon, shrink_to_budget, cost_last_n, max_context, action_cost_weight}, level2.{horizon (list, one entry per
    planning call), cost_last_n, max_context} or level2: null for flat planning."""

    def __init__(self, model, level1_solver, level2_solver, cfg):
        self.model = model
        self.level1_solver = level1_solver
        self.level2_solver = level2_solver
        self.cfg = cfg
        cost = cfg.get("cost") or {}
        self.metric = cost.get("metric", "l1")
        self.proprio_weight = cost.get("proprio_weight", 1.0)

    @property
    def replan_interval(self):
        """Raw env steps executed between planning calls."""
        return self.cfg.receding_horizon * self.cfg.action_block

    def level2_horizon(self, call):
        """Macro steps to plan on planning call `call` (0-based): a hard-coded schedule
        that shrinks so the plan ends at the episode deadline. None: flat planning."""
        if self.cfg.get("level2") is None:
            return None
        schedule = self.cfg.level2.horizon
        if call >= len(schedule):
            raise IndexError(
                f"planning call {call} but level2.horizon has {len(schedule)} entries: "
                "the schedule must cover the episode budget"
            )
        return schedule[call]

    def level1_horizon(self, call):
        """Level-1 steps to plan on call `call`: level1.horizon, or with
        level1.shrink_to_budget the paper's flat rule h_t = min(h, B - t) (Appendix B),
        B the budget and t the elapsed time, both in level-1 steps."""
        h = self.cfg.level1.horizon
        if not self.cfg.level1.get("shrink_to_budget"):
            return h
        budget = -(-self.cfg.eval_budget // self.cfg.action_block)  # ceil
        return max(1, min(h, budget - call * self.cfg.receding_horizon))

    def _cost(self, level_cfg):
        return lambda preds, goal: goal_cost(
            preds, goal, level_cfg.cost_last_n, self.metric, self.proprio_weight
        )

    def _chunked(self, rollout, cost, goal, extra=None):
        """Candidates (B, S, ...) -> costs (B, S), rolled out and scored in chunks of
        samples so that at most `row_chunk` (B * samples) rollouts are held at once
        (patch latents of every candidate's whole rollout do not fit in memory).
        extra: optional candidates (B, s, ...) -> (B, s) cost added per chunk."""
        row_chunk = self.cfg.get("row_chunk")

        def score(u):
            c = cost(rollout(u), goal)
            return c if extra is None else c + extra(u)

        def cost_fn(u):
            b, s = u.shape[:2]
            step = s if not row_chunk else max(1, row_chunk // b)
            return torch.cat([score(u[:, i : i + step]) for i in range(0, s, step)], dim=1)

        return cost_fn

    def _action_matching(self, target_macro):
        """H-JEPA's lower-level action cost (`action_cost_weight`): the upper level's
        action encoder turns each candidate level-1 plan (all its steps, one chunk) into a
        macro action; squared error to the upper plan's first macro action, summed over
        macro dims. target_macro (B, macro_dim) -> fn (B, S, T, A) -> (B, S)."""
        w = float(self.cfg.level1.get("action_cost_weight") or 0.0)
        if w == 0.0:
            return None
        return lambda a: w * (self.model.encode_macro(a) - target_macro[:, None]).square().sum(-1)

    @torch.inference_mode()
    def plan(self, obs, goal, call, subgoal=None):
        """obs/goal: model inputs of one step. Returns level-1 action chunks
        (B, H1, action_block * action_dim) in the model's (normalized) action space.
        subgoal: {view: (B, 1, ...)} given from outside (a diagnostic oracle): level 2
        is not run and level 1 aims at it."""
        z = self.model.encode(obs)
        goal_views = self.model.views(self.model.encode(goal))
        n_envs = next(iter(goal_views.values())).shape[0]

        h2 = self.level2_horizon(call)
        extra = None  # level-1 action-matching cost: only below a level-2 plan
        self.ran_level2 = subgoal is None and not (h2 is None or h2 <= 1)
        if subgoal is not None:
            pass
        elif not self.ran_level2:
            # Flat planning, or the goal is within one macro step: a subgoal would add
            # nothing, so level 1 chases the true goal directly.
            subgoal = goal_views
        else:
            l2, cost = self.cfg.level2, self._cost(self.cfg.level2)
            macro_actions = self.level2_solver.solve(
                cost_fn=self._chunked(
                    lambda u: self.model.rollout_high(z, u, l2.get("max_context")), cost, goal_views
                ),
                n_envs=n_envs,
                horizon=h2,
                prior=self.model.macro_action_prior(),
            )
            # One predicted waypoint is handed down: the first (the paper's), or with
            # level2.subgoal_index = k the k-th, capped at the plan's last. Everything
            # else is thrown away and re-planned at the next call.
            preds = self.model.rollout_high(z, macro_actions.unsqueeze(1), l2.get("max_context"))
            k = min(int(l2.get("subgoal_index") or 1), h2)
            subgoal = {name: v[:, 0, k : k + 1] for name, v in preds.items()}
            extra = self._action_matching(macro_actions[:, 0])

        l1, cost = self.cfg.level1, self._cost(self.cfg.level1)
        return self.level1_solver.solve(
            cost_fn=self._chunked(
                lambda a: self.model.rollout_low(z, a, l1.get("max_context")), cost, subgoal,
                extra=extra,
            ),
            n_envs=n_envs,
            horizon=self.level1_horizon(call),
        )
