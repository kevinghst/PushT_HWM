"""
Dataset for the HWM high-level (level-2) world model on Push-T.

The training data scheme of the HWM paper (Section 2.1, Appendix A.3): "we subsample
trajectory segments with lengths uniformly drawn between 25 and 70 timesteps. From each
segment, we sample N=5 waypoint states, which define the high-level transitions."

Here a timestep is a raw env step and waypoints sit on the level-1 grid (every
`frameskip` = 5 raw steps), so a segment spans 5-14 level-1 steps. The first and last
waypoints are the segment's ends; the N-2 interior ones are distinct level-1 steps drawn
uniformly inside it. Each sample:

  pixels      : (N, H, W, C) uint8          waypoint frames (raw; the trainer transforms)
  proprio     : (N, proprio_dim) float32    raw (the trainer normalizes)
  state       : (N, state_dim)
  action      : (N-1, pad_len, frameskip * action_dim)
                the level-1 action chunks between consecutive waypoints, normalized with
                the level-1 model's statistics, zero-padded
  action_mask : (N-1, pad_len) bool, True = padding (SequenceEncoder's convention)
  gap         : (N-1,) long, level-1 steps between consecutive waypoints

One item per episode: an epoch visits every usable episode once, at a random segment
(the paper does not define its epoch; one sample per trajectory is our reading).
Episodes too short for the shortest segment (< 26 raw steps) are skipped.
"""

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  -- registers HDF5 compression codecs
import numpy as np
import torch


class HWMPushTDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        h5_path,
        frameskip=5,
        num_waypoints=5,
        span_low=25,
        span_high=70,
        action_mean=None,
        action_std=None,
        seed=0,
    ):
        """span_low / span_high: segment length in RAW env steps (paper: 25-70), rounded to
        the level-1 grid: spans of span_low // frameskip ... span_high // frameskip steps."""
        self.h5_path = Path(h5_path)
        self.frameskip = frameskip
        self.N = num_waypoints
        self.span_low = max(span_low // frameskip, num_waypoints - 1)  # level-1 steps
        self.span_high = span_high // frameskip
        # the longest chunk: every other gap 1 step
        self.pad_len = self.span_high - (num_waypoints - 2)
        self.action_mean = None if action_mean is None else torch.as_tensor(action_mean).float()
        self.action_std = None if action_std is None else torch.as_tensor(action_std).float()
        self.seed = seed
        self.epoch = 0

        with h5py.File(self.h5_path, "r") as f:
            lengths = f["ep_len"][:]
            offsets = f["ep_offset"][:]
            self.action = f["action"][:].astype(np.float32)  # small: cached
            self.proprio = f["proprio"][:].astype(np.float32)
            self.state = f["state"][:].astype(np.float32)
        # level-1 steps available in an episode starting at raw step 0
        self.n_l1 = (lengths - 1) // frameskip
        keep = self.n_l1 >= self.span_low
        self.episodes = np.flatnonzero(keep)
        self.lengths, self.offsets = lengths, offsets
        self.h5_file = None

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.episodes)

    def _open(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.h5_path, "r", rdcc_nbytes=64 * 1024 * 1024)

    def _rng(self, idx):
        # a fresh draw per (epoch, item), reproducible and independent of worker layout
        return np.random.default_rng((self.seed, self.epoch, int(idx)))

    def sample_segment(self, idx, rng):
        """-> (episode, raw start step, waypoint level-1 offsets (N,))."""
        ep = self.episodes[idx]
        L = self.lengths[ep]
        span = int(rng.integers(self.span_low, min(self.span_high, self.n_l1[ep]) + 1))
        start = int(rng.integers(0, L - span * self.frameskip))  # raw, any phase
        interior = np.sort(rng.choice(np.arange(1, span), self.N - 2, replace=False))
        wp = np.concatenate([[0], interior, [span]]).astype(np.int64)
        return ep, start, wp

    def __getitem__(self, idx):
        self._open()
        ep, start, wp = self.sample_segment(idx, self._rng(idx))
        g0 = self.offsets[ep] + start
        raw = g0 + wp * self.frameskip  # global raw indices of the waypoints
        pixels = np.stack([self.h5_file["pixels"][i] for i in raw])  # (N, H, W, C)

        act = torch.from_numpy(self.action[g0 : g0 + wp[-1] * self.frameskip])
        if self.action_mean is not None:
            act = (act - self.action_mean) / self.action_std
        act = act.reshape(int(wp[-1]), -1)  # (span, frameskip * action_dim)
        gaps = torch.from_numpy(np.diff(wp))
        chunks = torch.zeros(self.N - 1, self.pad_len, act.shape[-1])
        for i in range(self.N - 1):
            chunks[i, : gaps[i]] = act[wp[i] : wp[i + 1]]
        return {
            "pixels": torch.from_numpy(pixels),
            "proprio": torch.from_numpy(self.proprio[raw]),
            "state": torch.from_numpy(self.state[raw]),
            "action": chunks,
            "action_mask": torch.arange(self.pad_len)[None] >= gaps[:, None],
            "gap": gaps,
        }


if __name__ == "__main__":
    import sys
    import time

    ds = HWMPushTDataset(sys.argv[1] if len(sys.argv) > 1 else "~/hjepa_data/pusht_expert_val.h5")
    print(f"{len(ds)} episodes usable of {len(ds.lengths)}; spans {ds.span_low}-{ds.span_high} "
          f"level-1 steps; pad_len {ds.pad_len}")
    item = ds[0]
    for k, v in item.items():
        print(f"  {k}: {tuple(v.shape)} {v.dtype}")
    print("  gaps", item["gap"].tolist(), "mask rows", item["action_mask"].sum(1).tolist())
    t = time.time()
    for i in range(min(50, len(ds))):
        ds[i % len(ds)]
    print(f"{(time.time() - t) / min(50, len(ds)) * 1000:.0f} ms per item")
