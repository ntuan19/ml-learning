"""Debug drill D2: the PPO update loop (several epochs over shuffled minibatches).

Setting: a policy over K = 4 actions, a one-step bandit standing in for a token
policy. A rollout gives sampled actions and their advantages; `ppo_update` then
makes `epochs` passes over shuffled minibatches with the clipped surrogate, as
the N+ recipe does (4 PPO epochs per rollout batch).

Symptom: the logged clipfrac and approx_kl are exactly 0.0 on every minibatch
of every epoch, at any learning rate. After one update at lr = 0.5 the best
action's probability ratio pi_new / pi_old is about 3.5 and KL(new || old) is
about 0.9, although clip_eps = 0.2 should keep the policy near the rollout
policy. Nothing crashes. Find the one silent bug and fix it. Run
`python weeks/w15/debug_ppo_update.py` to see it.
"""
import torch


def logprobs(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits, dim=-1)[actions]


def rollout(n: int = 256, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Actions sampled uniformly (the initial policy) and their whitened advantages."""
    g = torch.Generator().manual_seed(seed)
    reward = torch.tensor([1.0, 0.2, 0.0, -1.0])
    actions = torch.randint(0, 4, (n,), generator=g)
    r = reward[actions] + 0.1 * torch.randn(n, generator=g)
    return actions, (r - r.mean()) / r.std()


def ppo_update(logits, actions, advantages, lr=0.5, epochs=4, minibatch=64, clip_eps=0.2, seed=0):
    """Update the (K,) leaf tensor `logits` in place; return per-minibatch stats."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD([logits], lr=lr)
    stats = {"clipfrac": [], "approx_kl": []}
    # The fix: the "old" log-probs belong to the policy that SAMPLED the rollout.
    # Compute them once, before any update. Recomputing them inside the loop makes
    # the ratio exactly 1 at every step, so the clip never fires and four epochs
    # of plain policy gradient walk far outside the trust region.
    with torch.no_grad():
        old_logp_all = logprobs(logits, actions)
    for _ in range(epochs):
        perm = torch.randperm(len(actions), generator=g)
        for start in range(0, len(actions), minibatch):
            idx = perm[start : start + minibatch]
            old_logp = old_logp_all[idx]
            logp = logprobs(logits, actions[idx])
            ratio = torch.exp(logp - old_logp)
            adv = advantages[idx]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
            loss = -torch.min(surr1, surr2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                log_r = logp - old_logp
                stats["clipfrac"].append(float((surr2 < surr1).float().mean()))
                stats["approx_kl"].append(float((torch.expm1(log_r) - log_r).mean()))
    return stats


if __name__ == "__main__":
    logits = torch.zeros(4, requires_grad=True)
    p_old = torch.softmax(logits.detach(), dim=0)
    actions, adv = rollout()
    stats = ppo_update(logits, actions, adv)
    p_new = torch.softmax(logits.detach(), dim=0)
    kl = float((p_new * (p_new / p_old).log()).sum())
    print(f"max clipfrac {max(stats['clipfrac']):.3f}   max approx_kl {max(stats['approx_kl']):.4f}")
    print(f"ratio pi_new/pi_old per action {[round(x, 3) for x in (p_new / p_old).tolist()]}   KL {kl:.3f}")
