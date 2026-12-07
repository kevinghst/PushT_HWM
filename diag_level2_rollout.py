"""Upper-level accuracy over multi-step rollouts, per checkpoint.

On validation segments (fixed seeds), encode the 5 waypoints, encode the true action
chunks into macro actions, and roll the upper level out from the first waypoint alone
(as planning does) for 4 macro steps. Reports, per step k, L1(predicted waypoint k, true
waypoint k) next to copying the start latent, plus the teacher-forced one-step L1
(training's validation number).

    python diag_level2_rollout.py --l1_run RUN --l1_epoch 10 CKPT [CKPT ...]
"""

import argparse
import os
from pathlib import Path

import torch

from train_level2 import Encoder, load_level1

from ami_bridge import load_level2  # noqa: E402
from level2_dataloader import HWMPushTDataset  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--l1_run", required=True, type=Path)
    p.add_argument("--l1_epoch", default="latest")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--max_context", type=int, default=None)
    p.add_argument("ckpts", nargs="+", type=Path)
    args = p.parse_args()
    device = torch.device("cuda")
    level1, pre, _ = load_level1(args.l1_run.expanduser().resolve(), args.l1_epoch, device)
    enc = Encoder(level1, pre, device)
    ds = HWMPushTDataset(Path(os.environ["DATASET_DIR"]) / "hjepa" / "pusht_noise_val.h5",
                         seed=1, action_mean=pre.action_mean, action_std=pre.action_std)
    batches = []
    for r in range(args.repeats):
        ds.set_epoch(20_000 + r)
        for b in torch.utils.data.DataLoader(ds, batch_size=64):
            batches.append((enc(b), b["action"].to(device), b["action_mask"].to(device)))
    n = sum(z.shape[0] for z, _, _ in batches)
    print(f"{n} validation segments; L1 per rollout step k (true macro actions), start-copy in brackets")
    for ck in args.ckpts:
        model = load_level2(ck, device)
        roll = torch.zeros(4, dtype=torch.float64)
        copy = torch.zeros(4, dtype=torch.float64)
        tf = 0.0
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for z, a, m in batches:
                macro = model.action_encoder(a, m)
                pred = model.rollout(z[:, :1], macro, args.max_context).float()
                roll += (pred[:, 1:] - z[:, 1:]).abs().mean(dim=(2, 3)).sum(0).double().cpu()
                copy += (z[:, :1] - z[:, 1:]).abs().mean(dim=(2, 3)).sum(0).double().cpu()
                tf += model.loss(z, a, m)[0].item() * z.shape[0]
        roll, copy = roll / n, copy / n
        steps = "  ".join(f"k={k + 1}: {roll[k]:.3f} [{copy[k]:.3f}]" for k in range(4))
        print(f"{ck.name:>16}  teacher-forced {tf / n:.3f} | rollout {steps}")


if __name__ == "__main__":
    main()
