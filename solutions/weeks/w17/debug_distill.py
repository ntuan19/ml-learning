"""Token-level knowledge distillation of a small language model from a larger one.

Symptom: in a sanity check where the student starts as an exact copy of the teacher, the
distillation loss is not zero and training moves the student away from the teacher. After
a real run the student is much less confident than the teacher: its average top-token
probability is far lower, and its greedy outputs ramble.

Find the one silent bug and fix it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                 attention_mask: torch.Tensor, T: float = 2.0) -> torch.Tensor:
    """T^2 * KL(p_T || q_T) per token, averaged over real (unpadded) tokens.

    p_T = softmax(teacher / T) and q_T = softmax(student / T) (Hinton et al. 2015, eq. 1).

    Args:
        student_logits, teacher_logits: (B, L, V).
        attention_mask: (B, L), 1 on real tokens and 0 on padding.
    Returns:
        A scalar tensor. Gradients flow into the student only.
    """
    with torch.no_grad():
        log_p = F.log_softmax(teacher_logits / T, dim=-1)
    log_q = F.log_softmax(student_logits / T, dim=-1)     # the student is softened by the SAME T
    kl = (log_p.exp() * (log_p - log_q)).sum(-1)          # (B, L)
    m = attention_mask.to(kl.dtype)
    return T * T * (kl * m).sum() / m.sum().clamp_min(1.0)


def distill_step(student, teacher, input_ids, attention_mask, opt, T: float = 2.0) -> float:
    """One optimizer step; both models map (B, L) ids to (B, L, V) logits."""
    teacher.eval()
    with torch.no_grad():
        t_logits = teacher(input_ids)
    loss = distill_loss(student(input_ids), t_logits, attention_mask, T)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return loss.item()
