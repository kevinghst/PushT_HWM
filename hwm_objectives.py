"""Training objectives used through ami_jepa's train.py (this repo on PYTHONPATH).

LatentL1: ami_jepa's LatentMSE (DINO-WM's teacher-forced latent loss: one pass over
the ground-truth window, every context frame predicts its successor) with an L1
distance instead of squared error -- the HWM paper's teacher-forcing loss.

    python train.py ... objective._target_=hwm_objectives.LatentL1
"""

from torch import nn

from objectives.latent_mse import LatentMSE


class LatentL1(LatentMSE):
    """LatentMSE with every distance L1. The logged names (`z_loss`, ...) are unchanged."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mse = nn.L1Loss()
