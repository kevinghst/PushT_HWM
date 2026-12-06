"""HWM's high-level (level-2) world model over a frozen level-1 DINO-WM's latent space.

Paper (Appendix A.3, Push-T): "a scaled-up variant of the low-level world model (25M ->
75M parameters), obtained by increasing the number of layers from 6 to 10, the embedding
dimension from 384 to 768, and the MLP dimension from 2048 to 3072, while reducing the
number of attention heads from 16 to 12"; context T = 5 waypoints (Table 7), so up to 4
past waypoints predict the next. Macro actions: "a transformer-based action encoder,
where the CLS token is passed through an MLP head" (level2_action_encoder.SequenceEncoder).

    MacroActionEncoder   variable-length level-1 action chunk -> macro action (macro_dim)
                         -> per-step conditioning (emb_dim); keeps the training-time FIFO
                         queue of macro actions (planner prior and clip box)
    Level2Predictor      frame-causal ViT over waypoint latents (b, t, patches, state_dim),
                         macro conditioning concatenated per token (DINO-WM's
                         concat_feature), projected to `dim` and back
    HWMLevel2            both, plus teacher-forced L1 loss and rollout for planning

Latents are level 1's encoder output, (b, t, patches, state_dim): DINOv2 patch features
with level 1's proprio embedding concatenated per patch.
"""

import torch
import torch.nn.functional as F
from torch import nn

from level2_action_encoder import SequenceEncoder


def frame_causal_mask(num_frames, tokens_per_frame, device=None):
    """Bool (T*P, T*P), True = may attend: full within a frame, causal across frames."""
    f = torch.arange(num_frames, device=device).repeat_interleave(tokens_per_frame)
    return f[:, None] >= f[None, :]


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, 3 * heads * dim_head, bias=False)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim), nn.Dropout(dropout))

    def forward(self, x, mask):
        b, n, _ = x.shape
        q, k, v = self.to_qkv(self.norm(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class Block(nn.Module):
    """Pre-norm block, as DINO-WM's ViT predictor."""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        self.attn = Attention(dim, heads, dim_head, dropout)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, mlp_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x, mask):
        x = x + self.attn(x, mask)
        return x + self.ff(x)


class Level2Predictor(nn.Module):
    def __init__(self, num_patches, state_dim, cond_dim, window_size=4, dim=768, depth=10,
                 heads=12, dim_head=64, mlp_dim=3072, dropout=0.1):
        super().__init__()
        self.num_patches, self.state_dim, self.window_size = num_patches, state_dim, window_size
        self.inp = nn.Linear(state_dim + cond_dim, dim)
        self.pos = nn.Parameter(torch.randn(1, window_size * num_patches, dim) * 0.02)
        self.blocks = nn.ModuleList(
            [Block(dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, state_dim)
        self._masks = {}

    def forward(self, z, cond):
        """z (b, t, p, state_dim), cond (b, t, cond_dim), t <= window_size ->
        (b, t, p, state_dim): output j predicts the latent after input j."""
        b, t, p, _ = z.shape
        if t > self.window_size:
            raise ValueError(f"{t} frames > window_size {self.window_size}")
        x = torch.cat([z, cond[:, :, None].expand(-1, -1, p, -1)], dim=-1)
        x = self.inp(x).reshape(b, t * p, -1) + self.pos[:, : t * p]
        key = (t, x.device)
        if key not in self._masks:
            self._masks[key] = frame_causal_mask(t, p, x.device)
        for blk in self.blocks:
            x = blk(x, self._masks[key])
        return self.out(self.norm(x)).reshape(b, t, p, self.state_dim)


class MacroActionEncoder(nn.Module):
    def __init__(self, in_dim=10, macro_dim=4, emb_dim=10, max_chunk=11, queue_size=4096,
                 d_model=64, nhead=2, num_layers=1, ff_mult=2, dropout=0.1):
        super().__init__()
        self.macro_dim, self.queue_size = macro_dim, queue_size
        self.pool = SequenceEncoder(
            output_dim=macro_dim, input_dim=in_dim, d_model=d_model, nhead=nhead,
            num_layers=num_layers, ff_mult=ff_mult, dropout=dropout, max_chunk=max_chunk,
        )
        self.embed = nn.Sequential(
            nn.Linear(macro_dim, 4 * emb_dim), nn.GELU(), nn.Linear(4 * emb_dim, emb_dim)
        )
        self.register_buffer("macro_queue", torch.empty(0, macro_dim))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        saved = state_dict.get(prefix + "macro_queue")
        if saved is not None:  # the queue's length is whatever training reached
            self.macro_queue = saved.new_empty(saved.shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, actions, mask):
        """actions (b, t, L, in_dim), mask (b, t, L) True = padding -> macro (b, t, macro_dim).
        In training mode every macro action produced joins the FIFO queue."""
        m = self.pool(actions, mask)
        if self.training and self.queue_size > 0:
            q = torch.cat([self.macro_queue, m.detach().reshape(-1, self.macro_dim).float()])
            self.macro_queue = q[-self.queue_size :]
        return m

    def macro_stats(self, quantiles=(0.02, 0.98)):
        """Queue mean, population std (floored at 1e-4) and quantile clip box, (macro_dim,)."""
        if self.macro_queue.numel() == 0:
            raise RuntimeError("empty macro-action queue")
        q = self.macro_queue
        return {
            "mean": q.mean(0),
            "std": q.std(0, unbiased=False).clamp_min(1e-4),
            "low": torch.quantile(q, quantiles[0], dim=0),
            "high": torch.quantile(q, quantiles[1], dim=0),
        }


class HWMLevel2(nn.Module):
    def __init__(self, num_patches, state_dim, action_dim=10, macro_dim=4, cond_dim=10,
                 max_chunk=11, queue_size=4096, predictor=None, action_encoder=None):
        super().__init__()
        self.config = dict(num_patches=num_patches, state_dim=state_dim, action_dim=action_dim,
                           macro_dim=macro_dim, cond_dim=cond_dim, max_chunk=max_chunk,
                           queue_size=queue_size, predictor=predictor or {},
                           action_encoder=action_encoder or {})
        self.action_encoder = MacroActionEncoder(
            in_dim=action_dim, macro_dim=macro_dim, emb_dim=cond_dim, max_chunk=max_chunk,
            queue_size=queue_size, **(action_encoder or {}),
        )
        self.predictor = Level2Predictor(num_patches, state_dim, cond_dim, **(predictor or {}))

    @property
    def macro_dim(self):
        return self.action_encoder.macro_dim

    @property
    def window_size(self):
        return self.predictor.window_size

    def loss(self, z, actions, mask):
        """Teacher-forced L1 (the paper's): z (b, N, p, d) waypoint latents, actions /
        mask (b, N-1, L, ...) -> (scalar loss, per-transition L1 (b, N-1), macro actions)."""
        macro = self.action_encoder(actions, mask)
        cond = self.action_encoder.embed(macro)
        pred = self.predictor(z[:, :-1], cond)
        err = (pred.float() - z[:, 1:].float()).abs().mean(dim=(2, 3))
        return err.mean(), err, macro

    def forward(self, z, actions, mask):
        return self.loss(z, actions, mask)

    @torch.no_grad()
    def rollout(self, z0, macro, max_context=None):
        """z0 (B, n, p, d) context latents, macro (B, T, macro_dim) ->
        (B, n + T, p, d): the context, then one predicted waypoint per macro action.
        Each step looks back on at most `max_context` latents (None: the window)."""
        w = self.window_size if max_context is None else min(max_context, self.window_size)
        cond = self.action_encoder.embed(macro)
        n, T = z0.shape[1], macro.shape[1]
        out = torch.empty(z0.shape[0], n + T, *z0.shape[2:], dtype=z0.dtype, device=z0.device)
        out[:, :n] = z0
        # the context's own conditioning is unknown at plan time; with n = 1 (the usual
        # case) the first step's only frame is the context, paired with macro[0]
        if n != 1:
            raise ValueError("rollout plans from one context latent")
        for t in range(1, T + 1):
            s = max(0, t - w)
            pred = self.predictor(out[:, s:t], cond[:, s:t])
            out[:, t] = pred[:, -1].to(out.dtype)
        return out

    def checkpoint(self):
        return {"config": self.config, "state_dict": self.state_dict()}

    @classmethod
    def from_checkpoint(cls, ckpt):
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        return model
