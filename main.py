"""How to wire the HWM hierarchical planner up. Runs on a mock model + mock env."""

import sys

import torch
from omegaconf import OmegaConf

from cem import CEMSolver
from hwm_model import MockHWM
from planner import HierarchicalPlanner


def build(cfg):
    model = MockHWM(
        latent_dim=cfg.model.latent_dim,
        block_action_dim=cfg.action_dim * cfg.action_block,
        macro_action_dim=cfg.model.macro_action_dim,
        action_queue_size=cfg.model.action_queue_size,
    ).to(cfg.device).eval()

    # Level 1 searches over primitive action chunks, level 2 over macro latent actions.
    level1_solver = CEMSolver(
        action_dim=cfg.action_dim * cfg.action_block,
        device=cfg.device,
        seed=cfg.seed,
        **cfg.level1.solver,
    )
    level2_solver = CEMSolver(
        action_dim=cfg.model.macro_action_dim,
        device=cfg.device,
        seed=cfg.seed,
        **cfg.level2.solver,
    )
    return HierarchicalPlanner(model, level1_solver, level2_solver, cfg)


def fill_action_queue(model, num_batches=16, batch_size=32, transitions=4, chunk_len=12):
    """Stand-in for level-2 training.

    Every batch that flows through the action encoder pushes its macro latent
    actions into the model's FIFO queue, so a trained checkpoint carries the
    last N macro actions it saw. Level-2 CEM turns those into the mean, std and
    2%/98% clip bounds of its search distribution -- without them it has no idea
    what a plausible macro action looks like.

    The shapes here are what level2_dataloader.py yields: zero-padded chunks of
    primitive actions between consecutive waypoints, plus a padding mask.
    """
    model.train()
    device = next(model.parameters()).device

    for _ in range(num_batches):
        chunks = torch.randn(
            batch_size, transitions, chunk_len, model.block_action_dim, device=device
        )
        lengths = torch.randint(1, chunk_len + 1, (batch_size, transitions), device=device)
        masks = torch.arange(chunk_len, device=device) >= lengths[..., None]
        model.encode_macro_actions(chunks, masks)

    model.eval()


def main():
    cfg = OmegaConf.load(sys.argv[1] if len(sys.argv) > 1 else "config_hwm_paper.yaml")
    planner = build(cfg)

    # A real run loads this from the checkpoint; here we fake the training pass.
    fill_action_queue(planner.model)
    prior = planner.model.macro_action_prior()
    print(f"latent action queue: {tuple(planner.model.latent_action_queue.shape)}")
    print(f"  mean {prior['mean'].tolist()}")
    print(f"  std  {prior['std'].tolist()}")
    print(f"  clip [{prior['low'].tolist()}, {prior['high'].tolist()}]\n")

    n_envs = 2
    obs = torch.rand(n_envs, 1, 3, 224, 224, device=cfg.device)
    goal = torch.rand(n_envs, 1, 3, 224, 224, device=cfg.device)

    for call, steps_taken in enumerate(range(0, cfg.eval_budget, planner.replan_interval)):
        # (B, H1, action_block * 2) -> raw actions, keeping the steps executed before replanning
        actions = planner.plan(obs, goal, call=call)
        actions = actions.reshape(n_envs, -1, cfg.action_dim)[:, : planner.replan_interval]
        print(
            f"step {steps_taken:3d} | level-2 horizon "
            f"{planner.level2_horizon(call)} | level-1 horizon "
            f"{cfg.level1.horizon} | actions {tuple(actions.shape)}"
        )

        # obs = env.step(actions)  -- executed open-loop, then we replan.
        obs = torch.rand_like(obs)


if __name__ == "__main__":
    main()
