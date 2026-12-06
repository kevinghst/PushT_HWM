"""
Training data for the HWM upper-level (level-2) world model on Push-T.

The paper's scheme ("Hierarchical Planning with Latent World Models", appendix A.3): a
trajectory segment of 25-70 raw steps (5-14 level-1 steps at frameskip 5, span uniform),
N = 5 waypoints on it (first and last frame, N - 2 distinct interior ones placed uniformly
and sorted), and the N - 1 primitive-action chunks between consecutive waypoints.

Each item:
  pixels      : (N, H, W, C) uint8        the waypoint frames, raw: the trainer runs them
                                           through the level-1 model's plan-time
                                           Preprocessor.transform_obs, so level 2 sees
                                           exactly what planning feeds the encoder
  proprio     : (N, proprio_dim) float32   raw (the same Preprocessor normalizes it)
  action      : (N-1, pad_len, frameskip * action_dim) float32
                normalized with level 1's action statistics (so a macro action pools the
                action space level-1 planning searches), zero-padded, each level-1 step's
                `frameskip` raw actions flattened in level 1's (f d) order
  action_mask : (N-1, pad_len) bool        True = padding (SequenceEncoder's convention)
  gap         : (N-1,) int64               level-1 steps between consecutive waypoints

What an epoch is (`samples`):
  "per_episode" -- one item per long-enough episode (>= span_high * frameskip + 1 frames),
                   its segment drawn afresh on every visit: an epoch visits each episode
                   once (the reading of the paper's "500 epochs" chosen 2026-12-06)
  "per_window"  -- one item per (episode, start) where a full-span window fits, the
                   convention of level 1's epochs (DINO-WM's slicer); the segment is drawn
                   inside that window
`samples_per_episode` repeats each episode (validation draws several segments per
episode); `seed` makes item i's draw a fixed function of (seed, i) (validation), None
draws from the worker's torch RNG (training).
"""

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  -- registers the HDF5 compression codecs of the pixels
import numpy as np
import torch


class HWMPushTDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        h5_path: str | Path,
        action_mean,
        action_std,
        frameskip: int = 5,
        num_waypoints: int = 5,
        span_low: int = 5,
        span_high: int = 14,
        samples: str = "per_episode",
        samples_per_episode: int = 1,
        seed: int | None = None,
        load_pixels: bool = True,
    ) -> None:
        if samples not in ("per_episode", "per_window"):
            raise ValueError(f"samples must be per_episode | per_window, got {samples!r}")
        if span_low < num_waypoints - 1:
            raise ValueError(f"span_low {span_low} < {num_waypoints - 1}: waypoints must be distinct")
        self.h5_path = str(h5_path)
        self.fs = frameskip
        self.N = num_waypoints
        self.span_low, self.span_high = span_low, span_high
        self.seed = seed
        self.load_pixels = load_pixels
        self.action_mean = torch.as_tensor(action_mean, dtype=torch.float32)
        self.action_std = torch.as_tensor(action_std, dtype=torch.float32)
        # the longest chunk: span_high with every other gap 1
        self.pad_len = span_high - (num_waypoints - 2)
        # raw frames a full-span segment covers, both ends included
        self.window = span_high * frameskip + 1

        with h5py.File(self.h5_path, "r") as f:
            self.lengths = f["ep_len"][:].astype(np.int64)
            self.offsets = f["ep_offset"][:].astype(np.int64)
            # small columns live in RAM; pixels are read per item from the file
            self.actions = f["action"][:]
            self.proprio = f["proprio"][:]
        self.episodes = np.flatnonzero(self.lengths >= self.window)
        if samples == "per_episode":
            self.items = [(int(ep), -1) for ep in self.episodes for _ in range(samples_per_episode)]
        else:
            self.items = [
                (int(ep), s) for ep in self.episodes for s in range(self.lengths[ep] - self.window + 1)
            ]
        self._h5 = None

    def __len__(self) -> int:
        return len(self.items)

    def _pixels(self):
        if self._h5 is None:  # opened lazily, once per worker
            self._h5 = h5py.File(self.h5_path, "r", rdcc_nbytes=256 * 1024 * 1024)
        return self._h5["pixels"]

    def _randint(self, low, high, gen):
        """Uniform integer in [low, high]."""
        return int(torch.randint(low, high + 1, (1,), generator=gen).item())

    def sample_waypoints(self, gen=None) -> torch.Tensor:
        """(N,) sorted level-1 offsets from the segment start: 0, N - 2 distinct interior
        ones, span; span uniform in [span_low, span_high]."""
        span = self._randint(self.span_low, self.span_high, gen)
        interior = (torch.randperm(span - 1, generator=gen)[: self.N - 2] + 1).sort().values
        return torch.cat([torch.tensor([0]), interior, torch.tensor([span])])

    def __getitem__(self, idx: int) -> dict:
        ep, start = self.items[idx]
        gen = None if self.seed is None else torch.Generator().manual_seed(self.seed * 1_000_003 + idx)
        wp = self.sample_waypoints(gen)
        span = int(wp[-1])
        length = int(self.lengths[ep])
        if start < 0:  # per_episode: the segment anywhere in the episode
            start = self._randint(0, length - 1 - span * self.fs, gen)
        else:  # per_window: anywhere in the window
            start += self._randint(0, (self.span_high - span) * self.fs, gen)
        g0 = int(self.offsets[ep]) + start
        frames = g0 + wp.numpy() * self.fs  # absolute rows of the waypoint frames

        out = {"proprio": torch.from_numpy(self.proprio[frames]).float()}
        if self.load_pixels:
            out["pixels"] = torch.from_numpy(self._pixels()[frames])  # (N, H, W, C) uint8

        act = torch.from_numpy(self.actions[g0 : g0 + span * self.fs]).float()
        act = ((act - self.action_mean) / self.action_std).reshape(span, self.fs * act.shape[-1])
        chunks = torch.zeros(self.N - 1, self.pad_len, act.shape[-1])
        gap = wp[1:] - wp[:-1]
        for i in range(self.N - 1):
            chunks[i, : gap[i]] = act[wp[i] : wp[i + 1]]
        out["action"] = chunks
        out["action_mask"] = torch.arange(self.pad_len)[None] >= gap[:, None]
        out["gap"] = gap
        return out
