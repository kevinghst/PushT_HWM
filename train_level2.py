"""Train the HWM upper-level (level-2) world model on Push-T over a frozen trained level 1.

    torchrun --standalone --nproc_per_node=N train_level2.py --out RUN_DIR [--config
        config_level2.yaml] [key=value ...]

Teacher-forced L1 (paper Table 7: gamma_tf 1, gamma_roll 0): the level-1 latents of 5
waypoints, each of the first 4 (with the macro action of the chunk after it) predicting
the next, at most 4 frames of context (frame-causal). The level-1 encoder is frozen and
shared (paper: "we reuse the encoder trained at the low level and keep it frozen"); images
and proprio go through the level-1 checkpoint's plan-time Preprocessor, so training sees
the latents planning will.

RUN_DIR gets config.yaml, train.log (stdout), metrics.jsonl and checkpoints/{latest,
epoch_<E>}.pt (level2_model.save_level2); rerunning with the same RUN_DIR resumes from
latest.pt. Each eval prints the phase-2 check on the validation file: per gap length, the
L1 of the first predicted waypoint (from one real latent, as planning's first subgoal)
against copying the current latent.

Needs the ami_jepa env, ami_jepa on PYTHONPATH (scripts/train_level2.sh sets it), and
DATASET_DIR.
"""

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator, DistributedDataParallelKwargs
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
AMI_ROOT = Path(os.environ.get("AMI_JEPA_ROOT", "~/amilabs/research/ami_jepa")).expanduser()
for p in (str(AMI_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import custom_resolvers  # noqa: E402,F401  (ami_jepa's OmegaConf resolvers)
import hydra  # noqa: E402
from builders import level_cfg, levels_layout  # noqa: E402
from checkpoint import read_norm_stats  # noqa: E402
from datasets.transforms import build_transform  # noqa: E402
from models.state import EMB, State  # noqa: E402
from plan import load_model, stats_only_dset  # noqa: E402
from preprocessor import Preprocessor  # noqa: E402

from level2_dataloader import HWMPushTDataset  # noqa: E402
from level2_model import TeacherForced, build_level2, save_level2  # noqa: E402


def load_level1(run, epoch, device):
    """The level-1 model and its plan-time Preprocessor (stats on `device`), as plan.py
    builds them for a goal file."""
    model_path = Path(run) / "outputs" / "run"
    model_cfg = levels_layout(OmegaConf.load(model_path / "hydra.yaml"), upgrade=True)
    spec_encoder = hydra.utils.instantiate(level_cfg(model_cfg, 1).encoder)
    transform = build_transform(spec_encoder.transform_spec, model_cfg.img_size)
    del spec_encoder
    ckpt = model_path / "checkpoints" / f"model_{epoch}.pth"
    norm_stats = read_norm_stats(ckpt)
    dset = stats_only_dset(norm_stats, transform, model_cfg.state_based)
    model, _ = load_model(ckpt, model_cfg, dset, device=device)
    model.requires_grad_(False)
    stats = {k: v.to(device) for k, v in norm_stats.items()}
    pre = Preprocessor(**stats, transform=transform)
    return model, pre, norm_stats


def encode(level1, pre, batch, device):
    """Waypoint frames -> level-1 latents (b, N, p, d), as planning encodes observations."""
    obs = pre.transform_obs({"visual": batch["pixels"].to(device, non_blocking=True),
                             "proprio": batch["proprio"].to(device, non_blocking=True)})
    with torch.no_grad():
        return level1.encode_obs(State(obs))[EMB]


def make_dataset(cfg, path, norm_stats, **kw):
    d = cfg.data
    return HWMPushTDataset(
        path,
        action_mean=norm_stats["action_mean"],
        action_std=norm_stats["action_std"],
        frameskip=d.frameskip,
        num_waypoints=d.num_waypoints,
        span_low=d.span_low,
        span_high=d.span_high,
        **kw,
    )


@torch.no_grad()
def refill_queue(step_module, cfg, norm_stats, device, epoch):
    """The macro-action queue: the pooled macro actions of `queue_samples` training
    segments (all N-1 per segment), dropout off. Seeded by the epoch, so every rank builds
    the same queue."""
    enc = step_module.action_encoder
    dset = make_dataset(cfg, cfg.data.train, norm_stats, samples="per_episode",
                        seed=10_000 + epoch, load_pixels=False)
    idx = torch.randperm(len(dset), generator=torch.Generator().manual_seed(epoch))[: cfg.train.queue_samples]
    items = [dset[int(i)] for i in idx]
    chunks = torch.stack([it["action"] for it in items]).to(device)
    mask = torch.stack([it["action_mask"] for it in items]).to(device)
    was = enc.training
    enc.eval()
    macros = enc.pool(chunks, mask)
    enc.train(was)
    enc.set_queue(macros.reshape(-1, macros.shape[-1]))


@torch.no_grad()
def evaluate(step_module, level1, pre, loader, device, acc):
    """Validation: teacher-forced L1 over all predictions, and the phase-2 check (first
    prediction vs copying the current latent, per gap length)."""
    step_module.eval()
    tot, n = 0.0, 0
    by_gap = defaultdict(lambda: [0.0, 0.0, 0])  # gap -> [L1 pred, L1 copy, count]
    for batch in loader:
        z = encode(level1, pre, batch, device)
        with acc.autocast():
            pred, _ = step_module(z, batch["action"].to(device), batch["action_mask"].to(device))
        pred, z = pred.float(), z.float()
        err = (pred - z[:, 1:]).abs().mean(dim=(2, 3))  # (b, N-1)
        tot += err.sum().item()
        n += err.numel()
        copy = (z[:, 0] - z[:, 1]).abs().mean(dim=(1, 2))
        for g, e, c in zip(batch["gap"][:, 0].tolist(), err[:, 0].tolist(), copy.tolist()):
            by_gap[g][0] += e
            by_gap[g][1] += c
            by_gap[g][2] += 1
    step_module.train()
    rows = {g: (s_p / k, s_c / k, k) for g, (s_p, s_c, k) in sorted(by_gap.items())}
    return tot / max(n, 1), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "config_level2.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    out = args.out.expanduser().resolve()
    resume = out / "checkpoints" / "latest.pt"
    if resume.exists():  # a resumed run keeps the config it started with
        cfg = OmegaConf.load(out / "config.yaml")
    else:
        cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(args.overrides))
    tc = cfg.train

    acc = Accelerator(
        mixed_precision=tc.mixed_precision,
        # the macro queue is a buffer whose size changes: no per-forward broadcast
        kwargs_handlers=[DistributedDataParallelKwargs(broadcast_buffers=False)],
    )
    device, main_proc = acc.device, acc.is_main_process
    torch.manual_seed(tc.seed + acc.process_index)
    if tc.batch_size % acc.num_processes:
        raise ValueError(f"batch_size {tc.batch_size} is not divisible by {acc.num_processes} ranks")
    if main_proc:
        out.mkdir(parents=True, exist_ok=True)
        if not resume.exists():
            OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    log_f = open(out / "train.log", "a") if main_proc else None

    def log(msg):
        if main_proc:
            line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
            print(line, flush=True)
            log_f.write(line + "\n")
            log_f.flush()

    level1, pre, norm_stats = load_level1(cfg.level1_run, cfg.level1_epoch, device)
    level2 = build_level2(level1, cfg.model).to(device)
    step_module = TeacherForced(level2)
    n_params = {k: sum(p.numel() for p in m.parameters()) for k, m in level2.trainable().items()}
    log(f"level 1: {cfg.level1_run} epoch {cfg.level1_epoch}; level-2 params {n_params}")

    optimizer = torch.optim.AdamW(
        [
            {"params": level2.predictor.parameters(), "lr": tc.predictor_lr},
            {"params": level2.action_encoder.parameters(), "lr": tc.action_encoder_lr},
        ],
        weight_decay=tc.weight_decay,
    )
    epoch0, step = 0, 0
    if resume.exists():
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        for k, m in level2.trainable().items():
            m.load_state_dict(ckpt["model"][k])
        optimizer.load_state_dict(ckpt["optimizer"])
        epoch0, step = ckpt["epoch"], ckpt["step"]
        log(f"resumed from {resume}: epoch {epoch0}, step {step}")
        torch.manual_seed(tc.seed + 1000 * epoch0 + acc.process_index)

    train_set = make_dataset(cfg, cfg.data.train, norm_stats, samples=cfg.data.samples)
    val_set = make_dataset(cfg, cfg.data.val, norm_stats, samples="per_episode",
                           samples_per_episode=cfg.data.val_samples_per_episode, seed=tc.seed)
    per_rank = tc.batch_size // acc.num_processes
    loader_kw = dict(num_workers=cfg.data.num_workers, pin_memory=True,
                     persistent_workers=cfg.data.num_workers > 0)
    if cfg.data.num_workers > 0:
        loader_kw["prefetch_factor"] = 4
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=per_rank, shuffle=True,
                                               drop_last=True, **loader_kw)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=64, shuffle=False,
                                             num_workers=4, pin_memory=True)
    step_module, optimizer, train_loader = acc.prepare(step_module, optimizer, train_loader)
    inner = acc.unwrap_model(step_module)
    steps_per_epoch = len(train_loader)
    log(f"{len(train_set)} train items ({cfg.data.samples}), {steps_per_epoch} steps per epoch at "
        f"global batch {tc.batch_size} on {acc.num_processes} ranks; {len(val_set)} val items")

    def save(epoch, numbered):
        refill_queue(inner, cfg, norm_stats, device, epoch)  # every rank: same queue
        if main_proc:
            ck = out / "checkpoints"
            save_level2(ck / "latest.pt", level2, cfg, epoch, step, optimizer)
            if numbered:
                save_level2(ck / f"epoch_{epoch}.pt", level2, cfg, epoch, step)
            log(f"saved epoch {epoch} (step {step}){' + numbered copy' if numbered else ''}; "
                f"queue {tuple(inner.action_encoder.macro_queue.shape)}")
        acc.wait_for_everyone()

    def run_eval(epoch):
        if main_proc:
            val_l1, rows = evaluate(inner, level1, pre, val_loader, device, acc)
            log(f"epoch {epoch} val L1 (teacher-forced, all predictions) {val_l1:.4f}")
            log("  phase-2 check, first prediction from one real latent: gap  n  L1(pred)  L1(copy)")
            for g, (e, c, k) in rows.items():
                log(f"    gap {g:2d}  {k:4d}  {e:.4f}  {c:.4f}  {'ok' if e < c else 'WORSE'}")
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps({"epoch": epoch, "step": step, "val_l1": val_l1,
                                    "by_gap": {g: list(r) for g, r in rows.items()}}) + "\n")
        acc.wait_for_everyone()

    max_steps = tc.max_steps if tc.max_steps is not None else math.inf
    step_module.train()
    level1.eval()
    t_last, s_last = time.time(), step
    epoch = epoch0
    for epoch in range(epoch0 + 1, tc.epochs + 1):
        if hasattr(train_loader, "set_epoch"):
            train_loader.set_epoch(epoch)
        run_loss, run_n = 0.0, 0
        for batch in train_loader:
            z = encode(level1, pre, batch, device)
            with acc.autocast():
                pred, _ = step_module(z, batch["action"], batch["action_mask"])
            loss = F.l1_loss(pred.float(), z[:, 1:].float())
            optimizer.zero_grad(set_to_none=True)
            acc.backward(loss)
            optimizer.step()
            step += 1
            run_loss += loss.item()
            run_n += 1
            if step % tc.log_every == 0:
                dt = time.time() - t_last
                log(f"epoch {epoch} step {step}  loss {run_loss / run_n:.4f}  "
                    f"{dt / (step - s_last):.3f} s/step  {tc.batch_size * (step - s_last) / dt:.0f} samples/s")
                t_last, s_last = time.time(), step
            if step >= max_steps:
                break
        log(f"epoch {epoch} done: train L1 {run_loss / max(run_n, 1):.4f} (step {step})")
        last = epoch == tc.epochs or step >= max_steps
        if epoch % tc.eval_every == 0 or last:
            run_eval(epoch)
        if epoch % tc.latest_every == 0 or epoch % tc.save_every == 0 or last:
            save(epoch, numbered=epoch % tc.save_every == 0 or last)
        if step >= max_steps:
            break
    log(f"done at epoch {epoch}, step {step}")


if __name__ == "__main__":
    main()
