"""Cross-entropy method over action sequences. Level-agnostic."""

import time

import torch


class CEMSolver:
    def __init__(
        self,
        action_dim,
        num_samples=300,
        topk=30,
        n_steps=30,
        var_scale=1.0,
        momentum_mean=0.0,
        momentum_std=0.0,
        action_clip=None,
        device="cuda",
        seed=42,
    ):
        self.action_dim = action_dim
        self.num_samples = num_samples
        self.topk = topk
        self.n_steps = n_steps
        self.var_scale = var_scale
        # EMA over CEM iterations: 0 = replace with the elite statistic,
        # 1 = never move. Damps the collapse of the search distribution.
        self.momentum_mean = momentum_mean
        self.momentum_std = momentum_std
        # symmetric box |a| <= action_clip on every sample when there is no prior's
        # box (level 1, in normalized action units); None: unbounded
        self.action_clip = action_clip
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(seed)

    @torch.inference_mode()
    def solve(self, cost_fn, n_envs, horizon, prior=None):
        """Optimize one action sequence per env.

        cost_fn: (B, S, T, A) candidates -> (B, S) costs
        returns: (B, T, A) the final CEM mean
        """
        if prior is None:
            base_mean = torch.zeros(self.action_dim, device=self.device)
            base_std = torch.ones(self.action_dim, device=self.device)
            bounds = None
            if self.action_clip is not None:
                c = torch.full((self.action_dim,), float(self.action_clip), device=self.device)
                bounds = (-c, c)
        else:
            base_mean = prior["mean"].to(self.device)
            base_std = prior["std"].to(self.device)
            bounds = (prior["low"].to(self.device), prior["high"].to(self.device))

        # per iteration: the incumbent's (mean's) cost and the best sample's, each (B,)
        self.history = []
        start = time.perf_counter()

        mean = base_mean.view(1, 1, -1).repeat(n_envs, horizon, 1)
        std = (self.var_scale * base_std).view(1, 1, -1).repeat(n_envs, horizon, 1)

        for _ in range(self.n_steps):
            noise = torch.randn(
                n_envs,
                self.num_samples,
                horizon,
                self.action_dim,
                generator=self.gen,
                device=self.device,
            )
            candidates = noise * std.unsqueeze(1) + mean.unsqueeze(1)
            candidates[:, 0] = mean  # always keep the incumbent
            if bounds is not None:
                candidates = candidates.clamp(bounds[0], bounds[1])

            costs = cost_fn(candidates)
            self.history.append((costs[:, 0], costs.min(dim=1).values))
            _, elite_idx = costs.topk(self.topk, dim=1, largest=False)
            elites = torch.gather(
                candidates,
                1,
                elite_idx[:, :, None, None].expand(-1, -1, horizon, self.action_dim),
            )

            mean = elites.mean(dim=1) * (1 - self.momentum_mean) + mean * self.momentum_mean
            std = elites.std(dim=1) * (1 - self.momentum_std) + std * self.momentum_std

        if mean.is_cuda:
            torch.cuda.synchronize(mean.device)
        self.seconds = time.perf_counter() - start  # wall time of this solve
        return mean
