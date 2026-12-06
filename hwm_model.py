"""Mock HWM world model -- a placeholder with the interface the planner needs.

The real model is a JEPA-style world model trained on Push-T:

  encoder          : image (+ proprio) -> latent s          (DINO ViT in the paper)
  low_predictor    : (s_t, a_t) -> s_{t+1}                  a_t = chunk of 5 raw actions (frameskip)
  high_predictor   : (s_t, u_t) -> s_{t+k}                  u_t = macro latent action (dim 4)

The single thing that makes this HWM rather than H-JEPA: there is only ONE
encoder, so both predictors live in the SAME latent space. The high-level
predictor is just a second predictor with a longer effective time step, trained
on waypoint pairs (see level2_dataloader.py) with macro actions produced by
level2_action_encoder.SequenceEncoder.

The encoder and the two predictors are stubs. The action pooler and the latent
action queue it feeds are not -- level-2 planning searches over macro latent
actions, so it needs to know where in that learned space to look.
"""

import torch
import torch.nn as nn

from level2_action_encoder import SequenceEncoder


class MockHWM(nn.Module):
    def __init__(
        self,
        latent_dim=384,
        block_action_dim=10,
        macro_action_dim=4,
        chunk_len=12,
        action_queue_size=4096,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.block_action_dim = block_action_dim
        self.macro_action_dim = macro_action_dim

        # Stand-in for the DINO ViT (+ proprio) encoder.
        self.encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d(8),
            nn.Flatten(),
            nn.Linear(3 * 8 * 8, latent_dim),
        )
        self.low_predictor = nn.Sequential(
            nn.Linear(latent_dim + block_action_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.high_predictor = nn.Sequential(
            nn.Linear(latent_dim + macro_action_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Turns a variable-length chunk of primitive actions into one macro
        # latent action. This is the real thing, not a mock.
        self.action_pooler = SequenceEncoder(
            output_dim=macro_action_dim,
            input_dim=block_action_dim,
            max_chunk=chunk_len,
        )

        # FIFO of the macro latent actions most recently produced during training.
        # Persistent, so it travels with the checkpoint and is available at eval.
        self.action_queue_size = action_queue_size
        self.register_buffer(
            "latent_action_queue", torch.empty(0, macro_action_dim), persistent=True
        )

    def encode(self, pixels):
        """(B, T, C, H, W) -> latent of the last step (B, 1, D)."""
        b, t = pixels.shape[:2]
        z = self.encoder(pixels.flatten(0, 1).float())
        return z.view(b, t, -1)[:, -1:]

    def views(self, z):
        """The latent per modality; the mock has one."""
        return {"visual": z}

    def encode_macro_actions(self, action_chunks, action_masks):
        """(B, T, L, block_action_dim) primitive chunks -> (B, T, macro_action_dim).

        Called on every level-2 training batch, which is what keeps the queue
        populated -- see fill_action_queue() in main.py.
        """
        macro_actions = self.action_pooler(action_chunks, action_masks)
        self._update_latent_action_queue(macro_actions)
        return macro_actions

    def _update_latent_action_queue(self, macro_actions):
        if not self.training or self.action_queue_size <= 0:
            return

        # One sample per trajectory: transitions within a sample are correlated.
        samples = macro_actions[:, 0].detach()
        queue = torch.cat([self.latent_action_queue.to(samples), samples])
        self.latent_action_queue = queue[-self.action_queue_size :]

    def macro_action_prior(self):
        """Search distribution + clip bounds for level-2 CEM, from training actions."""
        queue = self.latent_action_queue
        assert queue.numel() > 0, (
            "level-2 CEM searches a learned latent action space and needs the "
            "training action statistics -- load a checkpoint whose queue is filled."
        )
        return {
            "mean": queue.mean(0),
            "std": queue.std(0, unbiased=False).clamp_min(1e-4),
            "low": torch.quantile(queue, 0.02, dim=0),
            "high": torch.quantile(queue, 0.98, dim=0),
        }

    def rollout(self, predictor, z0, actions):
        """Open-loop rollout of one predictor. The mock predictors are Markov: each step
        sees only the previous latent, whatever max_context is.

        z0:      (B, 1, D)              current latent
        actions: (B, S, T, A)           S candidate action sequences of length T
        returns: {"visual": (B, S, T + 1, D)}, index 0 is z0 (the context frame)
        """
        b, s, t, _ = actions.shape
        z = z0.expand(b, s, -1).reshape(b * s, -1)
        actions = actions.reshape(b * s, t, -1)

        preds = [z]
        for step in range(t):
            z = predictor(torch.cat([z, actions[:, step]], dim=-1))
            preds.append(z)

        return {"visual": torch.stack(preds, dim=1).view(b, s, t + 1, -1)}

    def rollout_low(self, z0, actions, max_context=None, keep_last=None):
        return self.rollout(self.low_predictor, z0, actions)

    def rollout_high(self, z0, macro_actions, max_context=None, keep_last=None):
        return self.rollout(self.high_predictor, z0, macro_actions)
