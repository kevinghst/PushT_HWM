"""Barebone HWM hierarchical planner.

One planning call, given the current observation and the goal image:

    z      = encode(obs)              current latent
    z_goal = encode(goal)             goal latent -- SAME space as z

    level 2:  CEM over H2 macro latent actions with the high-level predictor,
              cost = ||rollout_high(z, u)[-1] - z_goal||^2
              -> subgoal = first predicted waypoint latent

    level 1:  CEM over H1 primitive action chunks with the low-level predictor,
              cost = ||rollout_low(z, a)[-1] - subgoal||^2
              -> executed in the env (receding horizon)

Because there is no level-2 encoder, the level-2 subgoal is directly comparable
to the level-1 rollout. In H-JEPA this is the one place extra machinery is
needed: the level-1 predictions have to be pushed through the level-2 encoder
before they can be compared against a level-2 subgoal.
"""

import torch
import torch.nn.functional as F


def goal_cost(preds, goal, cost_last_n):
    """preds: (B, S, T+1, D), index 0 is the context frame. goal: (B, 1, D)."""
    preds = preds[:, :, 1:]
    n = min(cost_last_n, preds.shape[2])
    preds = preds[:, :, -n:]
    goal = goal[:, None].expand_as(preds)
    return F.mse_loss(preds, goal, reduction="none").flatten(2).sum(-1)


class HierarchicalPlanner:
    def __init__(self, model, level1_solver, level2_solver, cfg):
        self.model = model
        self.level1_solver = level1_solver
        self.level2_solver = level2_solver
        self.cfg = cfg

    @property
    def replan_interval(self):
        """Raw env steps executed between planning calls."""
        return self.cfg.receding_horizon * self.cfg.action_block

    def level2_horizon(self, steps_taken):
        """Macro steps to plan, shrinking as the episode deadline approaches."""
        schedule = self.cfg.level2.horizon
        return schedule[steps_taken // self.replan_interval]

    @torch.inference_mode()
    def plan(self, obs, goal, steps_taken):
        """obs/goal: (B, 1, C, H, W). Returns raw env actions (B, replan_interval, 2)."""
        n_envs = obs.shape[0]
        z = self.model.encode(obs)[:, -1:]
        z_goal = self.model.encode(goal)[:, -1:]

        h2 = self.level2_horizon(steps_taken)
        if h2 <= 1:
            # The goal is within one macro step: a subgoal would add nothing, so
            # let level 1 chase the true goal directly.
            subgoal = z_goal
        else:
            macro_actions = self.level2_solver.solve(
                cost_fn=lambda u: goal_cost(
                    self.model.rollout_high(z, u), z_goal, self.cfg.level2.cost_last_n
                ),
                n_envs=n_envs,
                horizon=h2,
                prior=self.model.macro_action_prior(),
            )
            # num_subgoals = 1: only the first predicted waypoint is handed down.
            # Everything after it is thrown away and re-planned at the next call.
            preds = self.model.rollout_high(z, macro_actions.unsqueeze(1))
            subgoal = preds[:, 0, 1:2]

        block_actions = self.level1_solver.solve(
            cost_fn=lambda a: goal_cost(
                self.model.rollout_low(z, a), subgoal, self.cfg.level1.cost_last_n
            ),
            n_envs=n_envs,
            horizon=self.cfg.level1.horizon,
        )

        # (B, H1, action_block * 2) -> (B, H1 * action_block, 2), then keep only
        # the steps we execute before replanning.
        env_actions = block_actions.reshape(n_envs, -1, self.cfg.action_dim)
        return env_actions[:, : self.replan_interval]
