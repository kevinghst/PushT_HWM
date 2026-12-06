"""Train HWM's high-level world model (hwm_level2.HWMLevel2) over a frozen level-1 DINO-WM.

    python train_level2.py --l1_run RUN_DIR --out OUT_DIR [--epochs 500 ...]
    torchrun --standalone --nproc_per_node=8 train_level2.py ...   # one node, N GPUs

Paper settings (Table 7, DINO-WM high level): 500 epochs, batch 128, teacher-forced L1,
context 5 waypoints; "all other hyperparameters follow those used by DINO-WM": the
predictor's AdamW and the action encoder's Adam at 5e-4, constant. An epoch here is one
random segment per training episode (level2_dataloader). --batch_size is global.

Level 1 (RUN_DIR as eval_pusht.py takes it: RUN_DIR/outputs/run/{hydra.yaml, checkpoints})
is loaded with ami_jepa's plan.load_model and its saved normalization statistics; its
encoder (frozen DINOv2 + proprio embedding) makes the waypoint latents, so the upper
level predicts in level 1's latent space.

OUT_DIR/checkpoints/level2_{latest,<epoch>}.pt hold the model (with its macro-action
queue), optimizers and progress; rerunning the same command resumes from latest.
OUT_DIR/train.log: per-epoch train loss; every --val_every epochs the validation L1 per
waypoint gap next to the copy-the-current-latent baseline.
"""

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
AMI_ROOT = Path(os.environ.get("AMI_JEPA_ROOT", "~/amilabs/research/ami_jepa")).expanduser()
sys.path[:0] = [str(HERE), str(AMI_ROOT)]

import hydra  # noqa: E402

from checkpoint import read_norm_stats  # noqa: E402
from datasets.transforms import build_transform  # noqa: E402
from hwm_level2 import HWMLevel2  # noqa: E402
from level2_dataloader import HWMPushTDataset  # noqa: E402
from models.h_jepa import HJEPA  # noqa: E402
from models.state import EMB, State  # noqa: E402
from plan import load_model, stats_only_dset  # noqa: E402
from preprocessor import Preprocessor  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--l1_run", required=True, type=Path)
    p.add_argument("--l1_epoch", default="latest")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--data_dir", type=Path, default=None,
                   help="holds pusht_noise_{train,val}.h5 (default $DATASET_DIR/hjepa)")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch_size", type=int, default=128, help="global")
    p.add_argument("--micro_batch", type=int, default=None,
                   help="per-process forward size; gradients accumulate to the full batch")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--macro_dim", type=int, default=4)
    p.add_argument("--num_waypoints", type=int, default=5)
    p.add_argument("--span_low", type=int, default=25, help="raw env steps")
    p.add_argument("--span_high", type=int, default=70, help="raw env steps")
    p.add_argument("--queue_size", type=int, default=4096)
    p.add_argument("--workers", type=int, default=12, help="per process")
    p.add_argument("--save_every", type=int, default=25)
    p.add_argument("--val_every", type=int, default=5)
    p.add_argument("--val_repeats", type=int, default=20,
                   help="random segments per validation episode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=None, help="stop early (smoke tests)")
    return p.parse_args()


def setup_dist():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    return rank, world, torch.device("cuda", local)


def load_level1(run, epoch, device):
    """-> (level-1 JEPA, Preprocessor) from an ami_jepa run dir."""
    run_dir = run / "outputs" / "run"
    cfg = OmegaConf.load(run_dir / "hydra.yaml")
    ckpt = run_dir / "checkpoints" / f"model_{epoch}.pth"
    enc = hydra.utils.instantiate(cfg.encoder)
    transform = build_transform(enc.transform_spec, cfg.img_size)
    del enc
    dset = stats_only_dset(read_norm_stats(ckpt), transform, cfg.state_based)
    wm, _ = load_model(ckpt, cfg, dset, device)
    level1 = wm.levels[0] if isinstance(wm, HJEPA) else wm
    level1.eval().requires_grad_(False)
    return level1, Preprocessor.from_dataset(dset, transform=transform), ckpt


class Encoder:
    """Raw waypoint batch -> level-1 latents (b, N, patches, state_dim), frozen."""

    def __init__(self, level1, pre, device):
        self.level1, self.pre, self.device = level1, pre, device
        self.p_mean = torch.as_tensor(pre.proprio_mean, dtype=torch.float32, device=device)
        self.p_std = torch.as_tensor(pre.proprio_std, dtype=torch.float32, device=device)

    @torch.no_grad()
    def __call__(self, batch):
        pix = batch["pixels"].to(self.device, non_blocking=True)  # (b, N, H, W, C) uint8
        visual = self.pre.transform_obs_visual(pix)  # (b, N, C, H, W) float, normalized
        proprio = (batch["proprio"].to(self.device) - self.p_mean) / self.p_std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.level1.encode_obs(State({"visual": visual, "proprio": proprio}))[EMB]
        return z.float()


def save(path, model, opts, epoch, step, args, l1_ckpt):
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": model.checkpoint(),
        "optimizers": [o.state_dict() for o in opts],
        "epoch": epoch, "step": step,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "level1_checkpoint": str(l1_ckpt),
    }, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def validate(model, encoder, ds, args, device, max_gap):
    """-> {"l1": mean, "copy": mean, "by_gap": {gap: [l1, copy, n]}} over val segments."""
    model.eval()
    sums = torch.zeros(max_gap + 1, 3, dtype=torch.float64)
    for r in range(args.val_repeats):
        ds.set_epoch(10_000 + r)  # fixed segments, the same at every validation
        for batch in torch.utils.data.DataLoader(ds, batch_size=64, num_workers=2):
            z = encoder(batch)
            a = batch["action"].to(device)
            m = batch["action_mask"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, err, _ = model.loss(z, a, m)
            copy = (z[:, :-1] - z[:, 1:]).abs().mean(dim=(2, 3))
            for g, e, c in zip(batch["gap"].flatten(), err.flatten().cpu(), copy.flatten().cpu()):
                sums[g] += torch.tensor([e.item(), c.item(), 1.0], dtype=torch.float64)
    model.train()
    n = sums[:, 2].clamp_min(1)
    tot = sums.sum(0)
    return {
        "l1": (tot[0] / tot[2]).item(),
        "copy": (tot[1] / tot[2]).item(),
        "by_gap": {int(g): [round((sums[g, 0] / n[g]).item(), 4), round((sums[g, 1] / n[g]).item(), 4),
                            int(sums[g, 2])] for g in range(max_gap + 1) if sums[g, 2] > 0},
    }


def main():
    args = parse_args()
    rank, world, device = setup_dist()
    torch.manual_seed(args.seed + rank)
    out = args.out.expanduser().resolve()
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "a") if rank == 0 else None

    def say(msg):
        if rank == 0:
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()

    level1, pre, l1_ckpt = load_level1(args.l1_run.expanduser().resolve(), args.l1_epoch, device)
    encoder = Encoder(level1, pre, device)
    data_dir = args.data_dir or Path(os.environ["DATASET_DIR"]) / "hjepa"
    ds_kw = dict(num_waypoints=args.num_waypoints, span_low=args.span_low, span_high=args.span_high,
                 action_mean=pre.action_mean, action_std=pre.action_std)
    train_ds = HWMPushTDataset(data_dir / "pusht_noise_train.h5", seed=args.seed, **ds_kw)
    val_ds = HWMPushTDataset(data_dir / "pusht_noise_val.h5", seed=args.seed + 1, **ds_kw)

    # latent geometry from one encoded batch
    probe = encoder(next(iter(torch.utils.data.DataLoader(val_ds, batch_size=2))))
    _, _, num_patches, state_dim = probe.shape
    model = HWMLevel2(num_patches, state_dim, action_dim=train_ds.action.shape[1] * train_ds.frameskip,
                      macro_dim=args.macro_dim, max_chunk=train_ds.pad_len,
                      queue_size=args.queue_size).to(device)
    opts = [
        torch.optim.AdamW(model.predictor.parameters(), lr=args.lr),
        torch.optim.Adam(model.action_encoder.parameters(), lr=args.lr),
    ]
    start_epoch, step = 0, 0
    latest = out / "checkpoints" / "level2_latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]["state_dict"])
        for o, s in zip(opts, ck["optimizers"]):
            o.load_state_dict(s)
        start_epoch, step = ck["epoch"], ck["step"]
        say(f"resumed from {latest} at epoch {start_epoch}, step {step}")
    else:
        n_params = sum(p.numel() for p in model.parameters())
        say(f"level 1: {l1_ckpt}; latents {num_patches} x {state_dim}; level 2: {n_params / 1e6:.1f}M params")
        say("args " + json.dumps({k: str(v) for k, v in vars(args).items()}))
        say(f"train {len(train_ds)} episodes, val {len(val_ds)}; spans {train_ds.span_low}-"
            f"{train_ds.span_high} level-1 steps; chunks padded to {train_ds.pad_len}")

    ddp = model
    if world > 1:
        # the macro queue changes shape: buffers stay per rank (rank 0's is saved)
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index],
                                                        broadcast_buffers=False)
    per_rank = args.batch_size // world
    sampler = torch.utils.data.DistributedSampler(train_ds, world, rank, shuffle=True,
                                                  seed=args.seed, drop_last=True)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=per_rank, sampler=sampler,
                                         num_workers=args.workers, drop_last=True,
                                         pin_memory=True, persistent_workers=True)

    model.train()
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        train_ds.set_epoch(epoch)
        t0, tot, n = time.time(), 0.0, 0
        for batch in loader:
            z = encoder(batch)
            a = batch["action"].to(device, non_blocking=True)
            m = batch["action_mask"].to(device, non_blocking=True)
            for o in opts:
                o.zero_grad(set_to_none=True)
            mb = args.micro_batch or per_rank
            parts = list(range(0, per_rank, mb))
            loss_val = 0.0
            for j, i in enumerate(parts):
                sync = j == len(parts) - 1
                ctx = ddp.no_sync() if (world > 1 and not sync) else contextlib.nullcontext()
                with ctx:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, _, _ = ddp(z[i : i + mb], a[i : i + mb], m[i : i + mb])
                    (loss * z[i : i + mb].shape[0] / per_rank).backward()
                loss_val += loss.item() * z[i : i + mb].shape[0] / per_rank
            for o in opts:
                o.step()
            tot, n, step = tot + loss_val, n + 1, step + 1
            if args.max_steps and step >= args.max_steps:
                break
        loss_avg = torch.tensor(tot / max(n, 1), device=device)
        if world > 1:
            dist.all_reduce(loss_avg)
            loss_avg /= world
        say(f"epoch {epoch + 1} step {step} train L1 {loss_avg.item():.4f} "
            f"({time.time() - t0:.0f} s, {(time.time() - t0) / max(n, 1):.2f} s/step)")
        done = epoch + 1
        if rank == 0:
            if done % args.val_every == 0 or done == args.epochs or args.max_steps:
                v = validate(model, encoder, val_ds, args, device, train_ds.pad_len)
                say(f"epoch {done} val L1 {v['l1']:.4f} copy {v['copy']:.4f} "
                    f"by gap [l1, copy, n] {json.dumps(v['by_gap'])}")
            save(latest, model, opts, done, step, args, l1_ckpt)
            if done % args.save_every == 0 or done == args.epochs:
                save(out / "checkpoints" / f"level2_{done}.pt", model, opts, done, step, args, l1_ckpt)
        if world > 1:
            dist.barrier()
        if args.max_steps and step >= args.max_steps:
            break
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
