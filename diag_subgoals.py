"""Where do the upper level's waypoints land along the expert trajectory?

For the first N distance-75 tasks, plan the upper level's first call exactly as the
hierarchical planner does (CEM over H macro actions from the start latent to the goal
latent), roll the plan out, and match every predicted waypoint to the nearest frame
(same L1 cost as planning) of the task's expert segment, sampled on the level-1 grid
(every 5 env steps; the segment's last frame is the goal). A well-placed first subgoal
sits about (segment length / H) level-1 steps along.

    python diag_subgoals.py --l1_run RUN --l1_epoch 10 --l2 level2_25.pt [--n 10] [k=v ...]

Trailing key=value pairs override the planning config (default config_hwm_paper_125.yaml).
Needs the trajectories file H-JEPA's dump writes (default
~/hjepa_data/eval_trajs_hwm/goal_offset_75_val.pt; README of PLAN.md, Phase 1 progress).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from train_level2 import load_level1  # puts ami_jepa on sys.path

from ami_bridge import AmiHWM, load_level2  # noqa: E402
from cem import CEMSolver  # noqa: E402
from models.state import State  # noqa: E402
from planner import HierarchicalPlanner, goal_cost  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--l1_run", required=True, type=Path)
    p.add_argument("--l1_epoch", default="latest")
    p.add_argument("--l2", required=True, type=Path)
    p.add_argument("--config", type=Path, default=HERE / "config_hwm_paper_125.yaml")
    p.add_argument("--trajs", type=Path,
                   default=Path("~/hjepa_data/eval_trajs_hwm/goal_offset_75_val.pt").expanduser())
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--call", type=int, default=0, help="planning call whose horizon to use")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()

    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    device = torch.device("cuda")
    level1, pre, _ = load_level1(args.l1_run.expanduser().resolve(), args.l1_epoch, device)
    model = AmiHWM(level1, True, row_chunk=cfg.get("row_chunk") or 500,
                   bf16=bool(cfg.get("bf16", True)), high=load_level2(args.l2, device))
    l2 = CEMSolver(action_dim=model.macro_action_dim, device=device, seed=cfg.seed + 1,
                   **cfg.level2.solver)
    planner = HierarchicalPlanner(model, None, l2, cfg)
    H = planner.level2_horizon(args.call)

    data = torch.load(args.trajs, map_location="cpu", weights_only=False)["data"][: args.n]
    T = len(data[0]["pixels"])
    grid = list(range(0, T, 5)) + ([T - 1] if (T - 1) % 5 else [])  # level-1 grid + goal

    def encode(frames, proprio):
        obs = {"visual": frames.permute(0, 2, 3, 1).numpy()[:, None],
               "proprio": proprio.numpy()[:, None]}
        x = pre.transform_obs(obs)
        return model.encode(State({k: v.to(device) for k, v in x.items()}))

    with torch.inference_mode():
        z0 = encode(torch.stack([ep["pixels"][0] for ep in data]),
                    torch.stack([ep["proprio"][0] for ep in data]))
        goal = model.views(encode(torch.stack([ep["pixels"][-1] for ep in data]),
                                  torch.stack([ep["proprio"][-1] for ep in data])))
        # trajectory latents on the grid: {view: (n, len(grid), ...)}
        traj = [model.views(encode(torch.stack([ep["pixels"][i] for ep in data]),
                                   torch.stack([ep["proprio"][i] for ep in data]))) for i in grid]
        traj = {k: torch.cat([t[k] for t in traj], dim=1) for k in traj[0]}

        cost = planner._chunked(lambda u: model.rollout_high(z0, u, cfg.level2.get("max_context")),
                                planner._cost(cfg.level2), goal)
        macro = l2.solve(cost_fn=cost, n_envs=len(data), horizon=H, prior=model.macro_action_prior())
        preds = model.rollout_high(z0, macro.unsqueeze(1), cfg.level2.get("max_context"))
        prior = model.macro_action_prior()
        print(f"{len(data)} tasks, {T} frames each (goal at env step {T - 1}); upper horizon {H}; "
              f"grid (env steps) {grid}")
        print("final CEM cost per task:", np.round(cost(macro.unsqueeze(1))[:, 0].cpu().numpy(), 3))
        print("macro plan in prior std units (mean |u - mean| / std):",
              np.round(((macro - prior["mean"].to(device)).abs() / prior["std"].to(device)).mean().item(), 2))

        def dist(a, b):  # a {view: (n, 1, ...)} vs b {view: (n, K, ...)} -> (n, K)
            out = 0.0
            for k in a:
                w = cfg.cost.proprio_weight if k == "proprio" else 1.0
                out = out + w * (b[k] - a[k]).abs().flatten(2).mean(-1)
            return out

        step = dist({k: v[:, :1] for k, v in traj.items()}, {k: v[:, 1:2] for k, v in traj.items()})
        print(f"scale: distance start->frame 5 env steps on {step.mean().item():.3f}; "
              f"start->goal {dist({k: v[:, :1] for k, v in traj.items()}, goal).mean().item():.3f}")
        rows = []
        for w in range(1, H + 1):
            pw = {k: v[:, 0, w : w + 1] for k, v in preds.items()}
            d = dist(pw, traj)  # (n, len(grid))
            idx = d.argmin(1).cpu().numpy()
            rows.append((w, np.array(grid)[idx], d.min(1).values.cpu().numpy(),
                         dist(pw, goal)[:, 0].cpu().numpy()))
        print("\nwaypoint | nearest trajectory frame (env step) per task | mean | min dist | dist to goal")
        for w, steps, md, dg in rows:
            print(f"   {w}     | {' '.join(f'{s:3d}' for s in steps)} | {steps.mean():5.1f} | "
                  f"{md.mean():.3f} | {dg.mean():.3f}")
        print(f"\nideal: waypoint k near env step {(T - 1) / H:.0f} * k")


if __name__ == "__main__":
    main()
