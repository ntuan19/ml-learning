"""Debug drill: a DDPM ancestral sampler (Ho et al. 2020, Algorithm 2). Fixed version.

Setting: before spending GPU hours on a U-Net, a teammate checks the sampler with a
perfect noise predictor. For Gaussian data N(mu, s^2) the optimal epsilon-prediction
E[eps | x_t] is known in closed form (`gaussian_eps_oracle`), so a correct sampler
must return samples with mean mu and standard deviation s.

Symptom: with mu = 1.5 and s = 0.5 the samples have the right mean (about 1.50), but
their standard deviation is about 0.03 instead of 0.5. On images the same sampler gives
smooth, washed-out pictures that all look alike. The oracle is correct.

Find and fix the one bug in `ddpm_sample`. Run:  python weeks/w18/debug_ddpm_sampler.py
"""
from __future__ import annotations

import torch


def make_schedule(T: int = 1000, beta_1: float = 1e-4, beta_T: float = 0.02):
    """Linear betas and their cumulative products, float64, index t - 1 holds step t."""
    betas = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)
    return betas, alpha_bars


def gaussian_eps_oracle(mu: float, s: float, alpha_bars: torch.Tensor):
    """The exact E[eps | x_t] when x_0 ~ N(mu, s^2) per coordinate. Correct: don't edit."""
    def eps_model(x: torch.Tensor, t: int) -> torch.Tensor:
        a = alpha_bars[t - 1]
        return (1.0 - a).sqrt() * (x - a.sqrt() * mu) / (a * s**2 + 1.0 - a)
    return eps_model


@torch.no_grad()
def ddpm_sample(eps_model, shape, betas: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Algorithm 2: start from x_T ~ N(0, I) and apply T reverse steps, with sigma_t^2 = beta_t."""
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    x = torch.randn(shape, generator=generator, dtype=betas.dtype)
    for t in range(len(betas), 0, -1):
        beta, alpha, abar = betas[t - 1], alphas[t - 1], alpha_bars[t - 1]
        mean = (x - beta / (1.0 - abar).sqrt() * eps_model(x, t)) / alpha.sqrt()
        sigma = beta.sqrt()                       # FIX: sigma_t^2 = beta_t, so the std is sqrt(beta_t), not beta_t
        if t > 1:
            x = mean + sigma * torch.randn(shape, generator=generator, dtype=betas.dtype)
        else:
            x = mean                              # no noise on the last step
    return x


if __name__ == "__main__":
    betas, alpha_bars = make_schedule()
    samples = ddpm_sample(gaussian_eps_oracle(1.5, 0.5, alpha_bars), (4000, 4), betas, torch.Generator().manual_seed(0))
    print(f"mean {samples.mean():.3f} (want 1.5)   std {samples.std():.3f} (want 0.5)")
