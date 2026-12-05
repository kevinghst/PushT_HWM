"""
Self-contained dataset for the HWM high-level (level-2) world model on Push-T.

Implements the training data scheme from the HWM paper (Section 2.5 + Appendix B.3):
  "Hierarchical Planning with Latent World Models", Zhang et al., 2026.

Each sample contains:
  - N randomly-placed waypoint observations within a trajectory segment
  - N-1 primitive-action chunks (zero-padded to fixed length) between consecutive waypoints,
    normalized with the level-1 model's action statistics, and their padding mask

Paper setup: segment lengths drawn from 25–70 raw timesteps (= 5–14 level-1 steps
with frameskip=5), N=5 waypoints, giving 4 high-level transitions per sample.
"""

from pathlib import Path
from typing import Callable

import h5py
import hdf5plugin  # noqa: F401  -- registers HDF5 compression codecs
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Config -- matches HWM Push-T setup (paper B.3 + pusht_l2.yaml)
# ---------------------------------------------------------------------------
CONFIG = {
    # Path to the Push-T HDF5 dataset file
    "h5_path": "/scratch/wz1232/stable-worldmodel/dataset/pusht_expert_train.h5",

    # Raw frames per level-1 step (DINO-WM stride = 5)
    "frameskip": 5,

    # N = number of waypoints per training sample (paper B.3: N=5)
    "num_waypoints": 5,

    # Min/max span between the first and last waypoint, in level-1 steps.
    # 5 steps × frameskip=5 = 25 raw frames (min).
    # 15 steps × frameskip=5 = 75 raw frames (max).
    # Paper says "25 to 70 timesteps"; yaml comments: 25/5=5, 75/5=15.
    "sample_range_low": 5,
    "sample_range_high": 15,

    "keys_to_load": ["pixels", "action", "proprio", "state"],
    "keys_to_cache": ["action", "proprio", "state"],

    # Raw actions are normalized as (a - mean) / std with the statistics the level-1
    # model was trained with (ami_jepa's dataset `action_mean` / `action_std`), so a
    # macro action pools the same action space level-1 planning searches.
    "action_mean": None,
    "action_std": None,
}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class HWMPushTDataset:
    """
    High-level world model dataset for Push-T.

    Returns one dict per sample:
      pixels  : (N,   C, H, W)             waypoint observations
      action  : (N-1, pad_len, fs*act_dim) action chunks between waypoints,
                                            normalized, zero-padded and flattened
                                            over (frameskip, action_dim)
      action_mask : (N-1, pad_len) bool     True = padding (SequenceEncoder's
                                            action_masks convention)
      proprio : (N,   proprio_dim)
      state   : (N,   state_dim)

    With default config (N=5, span_high=15, frameskip=5, action_dim=2):
      pad_len = span_high - N + 2 = 12
      action shape: (4, 12, 10)
    """

    def __init__(
        self,
        h5_path: str | Path,
        frameskip: int = 5,
        num_waypoints: int = 5,
        sample_range_low: int = 5,
        sample_range_high: int = 15,
        keys_to_load: list[str] | None = None,
        keys_to_cache: list[str] | None = None,
        transform: Callable[[dict], dict] | None = None,
        action_mean=None,
        action_std=None,
    ) -> None:
        self.h5_path = Path(h5_path)
        self.frameskip = frameskip
        self.N = num_waypoints
        self.span_low = sample_range_low
        self.span_high = sample_range_high
        self.transform = transform
        if (action_mean is None) != (action_std is None):
            raise ValueError("give both action_mean and action_std, or neither")
        self.action_mean = None if action_mean is None else torch.as_tensor(action_mean, dtype=torch.float32)
        self.action_std = None if action_std is None else torch.as_tensor(action_std, dtype=torch.float32)

        # Maximum single-chunk length:
        # worst case is span_high with N-2 interior gaps each of size 1,
        # leaving the largest gap = span_high - (N-2).
        self.pad_len = sample_range_high - num_waypoints + 2

        self._cache: dict[str, np.ndarray] = {}
        self.h5_file: h5py.File | None = None

        with h5py.File(self.h5_path, "r") as f:
            self.lengths: np.ndarray = f["ep_len"][:]
            self.offsets: np.ndarray = f["ep_offset"][:]
            self._keys: list[str] = keys_to_load or [
                k for k in f.keys() if k not in ("ep_len", "ep_offset")
            ]
            for key in keys_to_cache or []:
                if key in f:
                    self._cache[key] = f[key][:]

        # Raw-frame window loaded per clip: enough room to place any span in
        # [span_low, span_high] starting at any position within the window.
        self._window = (sample_range_high + 1) * frameskip

        self.clip_indices = [
            (ep, start)
            for ep, length in enumerate(self.lengths)
            if length >= self._window
            for start in range(length - self._window + 1)
        ]

    def __len__(self) -> int:
        return len(self.clip_indices)

    def _open(self) -> None:
        if self.h5_file is None:
            self.h5_file = h5py.File(
                self.h5_path, "r", swmr=True, rdcc_nbytes=256 * 1024 * 1024
            )

    def _sample_waypoints(self, n_l1: int) -> torch.Tensor:
        """
        Sample N sorted waypoint indices from [0, n_l1).

        Span (first-to-last distance) is drawn uniformly from
        [span_low, span_high]; N-2 interior points are placed
        uniformly within the span.

        Returns: LongTensor of shape (N,).
        """
        min_span = max(self.span_low, self.N - 1)
        max_span = min(self.span_high, n_l1 - 1)
        span = torch.randint(min_span, max_span + 1, (1,)).item()
        first = torch.randint(0, n_l1 - span, (1,)).item()
        last = first + span

        if self.N == 2:
            return torch.tensor([first, last], dtype=torch.long)

        interior = (torch.randperm(span - 1)[: self.N - 2] + first + 1).sort().values
        return torch.cat([
            torch.tensor([first], dtype=torch.long),
            interior,
            torch.tensor([last], dtype=torch.long),
        ])

    def _pad_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        """Zero-pad (chunk_len, frameskip, action_dim) → (pad_len, frameskip, action_dim)."""
        gap = self.pad_len - chunk.shape[0]
        if gap == 0:
            return chunk
        pad = torch.zeros((gap, *chunk.shape[1:]), dtype=chunk.dtype)
        return torch.cat([chunk, pad], dim=0)

    def __getitem__(self, idx: int) -> dict:
        ep_idx, start = self.clip_indices[idx]
        self._open()

        g_start = self.offsets[ep_idx] + start
        g_end = g_start + self._window
        n_l1 = self._window // self.frameskip

        # Load raw actions: (window, action_dim) → (n_l1, frameskip, action_dim)
        src_a = self._cache["action"] if "action" in self._cache else self.h5_file["action"]
        action = torch.from_numpy(src_a[g_start:g_end]).float()
        if self.action_mean is not None:
            action = (action - self.action_mean) / self.action_std
        action_l1 = action.reshape(n_l1, self.frameskip, -1)

        # Load observations subsampled to level-1 resolution
        obs_l1: dict[str, torch.Tensor] = {}
        for key in self._keys:
            if key == "action":
                continue
            src = self._cache if key in self._cache else self.h5_file
            data = torch.from_numpy(src[key][g_start:g_end:self.frameskip])
            if data.ndim == 4 and data.shape[-1] in (1, 3):  # HWC → CHW
                data = data.permute(0, 3, 1, 2)
            obs_l1[key] = data

        if self.transform:
            obs_l1 = self.transform(obs_l1)

        # Sample N random waypoints and build output
        waypoints = self._sample_waypoints(n_l1)

        out: dict[str, torch.Tensor] = {}
        for key, obs in obs_l1.items():
            out[key] = obs[waypoints]  # (N, ...)

        # Action chunks between consecutive waypoints.
        # Shape per chunk before pad: (gap, frameskip, action_dim).
        # After padding and stacking: (N-1, pad_len, frameskip, action_dim).
        # Flatten last two dims to (N-1, pad_len, frameskip * action_dim).
        chunks = torch.stack([
            self._pad_chunk(action_l1[waypoints[i] : waypoints[i + 1]])
            for i in range(self.N - 1)
        ])
        out["action"] = chunks.flatten(start_dim=2)  # (N-1, pad_len, fs*act_dim)
        gaps = waypoints[1:] - waypoints[:-1]  # (N-1,) chunk lengths in level-1 steps
        out["action_mask"] = torch.arange(self.pad_len)[None] >= gaps[:, None]

        return out


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    dataset = HWMPushTDataset(
        h5_path=CONFIG["h5_path"],
        frameskip=CONFIG["frameskip"],
        num_waypoints=CONFIG["num_waypoints"],
        sample_range_low=CONFIG["sample_range_low"],
        sample_range_high=CONFIG["sample_range_high"],
        keys_to_load=CONFIG["keys_to_load"],
        keys_to_cache=CONFIG["keys_to_cache"],
        action_mean=CONFIG["action_mean"],
        action_std=CONFIG["action_std"],
    )

    print(f"Dataset length: {len(dataset)}")
    print(f"  pad_len = {dataset.pad_len}  (max action-chunk length in level-1 steps)")
    print(f"  window  = {dataset._window} raw frames per clip")

    item = dataset[0]
    print("\nSample [0] shapes:")
    for key, val in item.items():
        print(f"  {key}: {tuple(val.shape)}")

    print("\nIterating first 5 items...")
    for i in range(min(5, len(dataset))):
        sample = dataset[i]
        for key, val in sample.items():
            assert isinstance(val, torch.Tensor), f"{key} is not a tensor"
    print("OK")