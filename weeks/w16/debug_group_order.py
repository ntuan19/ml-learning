"""Debug drill D1: build one GRPO rollout batch.

Symptom: GRPO trains, but far more slowly than it should. The advantages look healthy (every block of
G values has mean 0 and std 1), yet when you log them per prompt, prompts the model ALWAYS solves still
get large positive and negative advantages, and so do prompts it never solves.

Find the silent bug and fix it. Run: pytest weeks/w16 -k debug_group_order
"""
import torch


def make_rollout_batch(prompts, group_size, sample_fn, reward_fn, eps=1e-6):
    """Sample `group_size` responses per prompt, score them, and compute GRPO advantages.

    Args:
        prompts: list of P prompt strings.
        group_size: G, responses per prompt.
        sample_fn: sample_fn(prompt) -> response string (one sample from the policy).
        reward_fn: reward_fn(prompt, response) -> float in [0, 1].
        eps: added to the group std.
    Returns:
        batch_prompts: list of P * G prompts, one per rollout.
        responses: list of P * G responses, aligned with batch_prompts.
        rewards: (P * G,) float32 tensor, aligned with batch_prompts.
        advantages: (P * G,) float32 tensor, (r - mean) / (std + eps) within each prompt's group.
    """
    batch_prompts = prompts * group_size                        # one copy of the prompt list per sample
    responses = [sample_fn(p) for p in batch_prompts]
    rewards = torch.tensor([reward_fn(p, r) for p, r in zip(batch_prompts, responses)],
                           dtype=torch.float32)

    grouped = rewards.view(-1, group_size)                      # (P, G): one row per prompt
    mean = grouped.mean(dim=1, keepdim=True)
    std = grouped.std(dim=1, keepdim=True)
    advantages = ((grouped - mean) / (std + eps)).view(-1)
    return batch_prompts, responses, rewards, advantages
