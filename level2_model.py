"""The HWM upper-level (level-2) world model on Push-T, over a frozen trained level 1.

Paper (appendix A.3): level 2 reuses level 1's frozen encoder (here DINOv2 ViT-S/14 patches
plus level 1's trained proprio embedding: the same latent, (256 patches, 394)) and predicts
in that latent space with a scaled-up DINO-WM predictor (25M -> 75M: 10 layers, width 768,
MLP 3072, 12 heads), conditioned on macro actions from a transformer action encoder over
the variable-length primitive-action chunk between two waypoints.

Built from ami_jepa's parts, so planning rolls it out exactly like level 1
(`BaseJEPA_CTP.rollout`):
  ProjectedViTPredictor -- ami_jepa's ViTPredictor (frame-causal, concat_feature action
                           conditioning) inside a Linear in / out, so the transformer is
                           768 wide over the 394-wide latent
  MacroActionEncoder    -- level2_action_encoder.SequenceEncoder (masked, CLS, MLP head)
                           pools a chunk into a macro action; `embed` (a LinearEncoder, as
                           level 1 embeds its actions) turns that into the predictor's
                           conditioning. Its `forward` is the embed, so the action
                           encoder's raw input is the macro action: what level-2 planning
                           searches. `macro_queue` (saved with the weights) holds macro
                           actions of training data for the planner's prior and clip box.

A level-2 checkpoint holds only level 2's own weights (predictor, action encoder with its
queue), its config, and where the level-1 run is: `load_level2` rebuilds it around the
level-1 model's encoder.
"""

from pathlib import Path

import torch
from einops import rearrange
from torch import nn

from level2_action_encoder import SequenceEncoder
from models.encoder.base import LowDimEncoder
from models.jepa import BaseJEPA_CTP
from models.modules import LinearEncoder, _unwrap
from models.predictor.base import BasePredictor
from models.predictor.vit import ViTPredictor
from models.state import EMB, State


class ProjectedViTPredictor(BasePredictor):
    """ViTPredictor at width `hidden_dim + action_emb_dim` over a `state_dim` latent."""

    batch_windows = True  # LayerNorm only: windows may share a forward

    def __init__(
        self,
        *,
        num_patches,
        window_size,
        state_dim,
        hidden_dim,
        action_emb_dim,
        depth,
        heads,
        mlp_dim,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        key=EMB,
    ):
        super().__init__(window_size=window_size, state_dims={key: state_dim})
        self.state_dim, self.hidden_dim, self.action_emb_dim = state_dim, hidden_dim, action_emb_dim
        self.num_patches = num_patches
        self.proj_in = nn.Linear(state_dim, hidden_dim)
        self.vit = ViTPredictor(
            num_patches=num_patches,
            window_size=window_size,
            state_dim=hidden_dim,
            key=key,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
            action_conditioning="concat_feature",
            action_emb_dim=action_emb_dim,
        )
        self.proj_out = nn.Linear(hidden_dim, state_dim)

    def _step(self, z: State, cond=None) -> State:
        y = self.vit._step(State({self.key: self.proj_in(z[self.key])}), cond)[self.key]
        return State({self.key: self.proj_out(y)})


class MacroActionEncoder(LowDimEncoder):
    """Macro action (b, T, macro_dim) -> conditioning (b, T, 1, emb_dim); `pool` makes the
    macro actions from action chunks."""

    name = "macro"

    def __init__(
        self,
        *,
        chunk_dim,
        emb_dim,
        macro_dim=4,
        max_chunk=15,
        d_model=64,
        nhead=2,
        num_layers=1,
        ff_mult=2,
        dropout=0.1,
        queue_size=4096,
        modality="macro_action",
    ):
        super().__init__(in_dim=macro_dim, emb_dim=emb_dim, modality=modality)
        self.macro_dim, self.chunk_dim, self.queue_size = macro_dim, chunk_dim, queue_size
        self.pool_net = SequenceEncoder(
            output_dim=macro_dim,
            input_dim=chunk_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            ff_mult=ff_mult,
            dropout=dropout,
            max_chunk=max_chunk,
        )
        self.embed = LinearEncoder(in_dim=macro_dim, emb_dim=emb_dim, modality=modality)
        self.register_buffer("macro_queue", torch.empty(0, macro_dim))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        saved = state_dict.get(prefix + "macro_queue")  # its length is whatever was saved
        if saved is not None:
            self.macro_queue = saved.new_empty(saved.shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def pool(self, chunks, mask):
        """chunks (b, T, L, chunk_dim), mask (b, T, L) True = padding -> (b, T, macro_dim)."""
        return self.pool_net(chunks, mask)

    def forward(self, macro):
        return self.embed(macro)

    def set_queue(self, macros):
        """Keep the last `queue_size` of macros (n, macro_dim)."""
        self.macro_queue = macros.detach().float().reshape(-1, self.macro_dim)[-self.queue_size :].clone()

    def macro_stats(self, quantiles=(0.02, 0.98)):
        """The queue's mean, population std (floored at 1e-4) and quantiles: the
        planner's prior and clip box (same contract as ami_jepa's PooledActionEncoder)."""
        if self.macro_queue.numel() == 0:
            raise RuntimeError("empty macro-action queue")
        q = self.macro_queue
        return {
            "mean": q.mean(0),
            "std": q.std(0, unbiased=False).clamp_min(1e-4),
            "low": torch.quantile(q, quantiles[0], dim=0),
            "high": torch.quantile(q, quantiles[1], dim=0),
        }


class Level2(BaseJEPA_CTP):
    """Level 1's encoder (frozen, shared), the level-2 predictor and macro action encoder.
    `shares_level1_latent` tells the planner adapter that z needs no re-encoding."""

    shares_level1_latent = True

    def trainable(self):
        return {"predictor": self.predictor, "action_encoder": self.action_encoder}


class TeacherForced(nn.Module):
    """Level 2's trainable parts as one module (the DDP unit): the waypoints' level-1
    latents (b, N, p, d) and the N-1 action chunks / masks -> (predictions of waypoints
    2..N (b, N-1, p, d), each from the waypoints before it, and the macro actions
    (b, N-1, macro_dim))."""

    def __init__(self, level2: Level2):
        super().__init__()
        self.predictor = level2.predictor
        self.action_encoder = level2.action_encoder

    def forward(self, z, chunks, mask):
        macro = self.action_encoder.pool(chunks, mask)
        cond = rearrange(self.action_encoder(macro), "b t 1 e -> b t e")
        pred = self.predictor(State({EMB: z[:, :-1]}), State({EMB: cond}))[EMB]
        return pred, macro


def build_level2(level1, mcfg) -> Level2:
    """Level 2 around `level1`'s encoder; mcfg: config_level2.yaml's `model`."""
    enc = _unwrap(level1.encoder)
    state_dim = enc.emb_dims[EMB]
    num_patches = _unwrap(level1.predictor).num_patches
    chunk_dim = _unwrap(level1.action_encoder).in_dim
    predictor = ProjectedViTPredictor(
        num_patches=num_patches,
        window_size=mcfg.window_size,
        state_dim=state_dim,
        hidden_dim=mcfg.hidden_dim,
        action_emb_dim=mcfg.action_emb_dim,
        depth=mcfg.depth,
        heads=mcfg.heads,
        mlp_dim=mcfg.mlp_dim,
        dim_head=mcfg.dim_head,
        dropout=mcfg.dropout,
        emb_dropout=mcfg.emb_dropout,
    )
    action_encoder = MacroActionEncoder(chunk_dim=chunk_dim, emb_dim=mcfg.action_emb_dim, **mcfg.macro)
    return Level2(level1.encoder, predictor, action_encoder)


def save_level2(path, level2, cfg, epoch, step, optimizer=None):
    from omegaconf import OmegaConf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "epoch": epoch,
        "step": step,
        "model": {k: _unwrap(m).state_dict() for k, m in level2.trainable().items()},
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(path)


def load_level2(path, level1, device=None) -> Level2:
    """A level-2 checkpoint rebuilt around `level1` (the planner's level-1 model), in eval mode."""
    from omegaconf import OmegaConf

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    level2 = build_level2(level1, OmegaConf.create(ckpt["config"]).model)
    for k, m in level2.trainable().items():
        m.load_state_dict(ckpt["model"][k])
    device = device or next(level1.parameters()).device
    return level2.to(device).eval()
