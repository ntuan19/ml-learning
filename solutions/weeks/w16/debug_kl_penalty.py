"""Debug drill D2: GRPO loss with a k3 KL penalty to a frozen reference model.

Symptom: at step 0 the logged KL is exactly 0 and the run looks healthy. As the policy sharpens, the
logged KL climbs far faster than the exact KL(pi || pi_ref) you measure offline on the same prompts
(several times larger), and the penalty pushes hardest on tokens the POLICY likes and the reference
doesn't, much harder than the beta you chose should allow.

SOLUTION. The bug: the k3 ratio was inverted (pi_theta / pi_ref instead of pi_ref / pi_theta).
Both versions are >= 0 and equal 0 at step 0, which is why the bug is silent early on.
"""
import torch


def grpo_kl_loss(logp, old_logp, ref_logp, advantages, mask, clip_eps=0.2, beta=0.04):
    """GRPO objective with a per-token KL penalty (DeepSeekMath eqs. 3 and 4), as a loss to minimize.

    Args:
        logp: (B, T) log-probs of the sampled tokens under the current policy (requires grad).
        old_logp: (B, T) log-probs under the policy that generated the rollouts.
        ref_logp: (B, T) log-probs under the frozen reference policy.
        advantages: (B,) one advantage per response.
        mask: (B, T) 1 on response tokens, 0 on padding.
        clip_eps: PPO clip range.
        beta: KL coefficient.
    Returns:
        (loss, mean_kl): the loss, averaged over each response's tokens and then over responses,
        and the mean per-token KL estimate for logging (no gradient).
    """
    mask = mask.to(logp.dtype)
    ratio = torch.exp(logp - old_logp)
    adv = advantages.to(logp.dtype).unsqueeze(-1)
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)

    # FIX: k3 uses r = pi_ref / pi_theta on tokens sampled from pi_theta. The inverted ratio
    # pi_theta / pi_ref has expectation chi^2 - KL, not KL, and its gradient is pi/pi_ref - 1.
    log_ratio = ref_logp - logp
    kl = torch.exp(log_ratio) - log_ratio - 1                 # k3: unbiased and always >= 0

    per_token = -(surrogate - beta * kl)
    lengths = mask.sum(dim=-1).clamp(min=1)
    loss = ((per_token * mask).sum(dim=-1) / lengths).mean()
    mean_kl = ((kl * mask).sum(dim=-1) / lengths).mean().detach()
    return loss, mean_kl
