"""Pack rendered chat conversations into supervised fine-tuning (SFT) rows.

Symptom: after SFT, the chat model often opens its reply with an odd first word that
ignores the question. And if you sample past <|assistant_end|> (a plain generate loop that
doesn't stop there), it goes straight to <|user_start|> and opens the user's next turn
itself. The SFT loss still falls smoothly and looks healthy.

Inputs come from render_chat (Exercise 1): `mask[i] = 1` means "train the model to
produce ids[i]". Find the one silent bug and fix it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def make_sft_rows(rendered, row_len: int, pad_id: int):
    """Turn (ids, mask) conversations into next-token (inputs, targets) rows.

    Args:
        rendered: list of (ids, mask) pairs of equal-length int lists.
        row_len: T, the training sequence length. Longer conversations are cut to T + 1 ids.
        pad_id: id that fills the unused tail of a short row (nanochat pads with bos).
    Returns:
        inputs (N, T) int64 and targets (N, T) int64. targets[i, t] is the id the model
        must predict after reading inputs[i, : t + 1], or -1 where the loss must ignore it.
    """
    N = len(rendered)
    inputs = torch.full((N, row_len), pad_id, dtype=torch.long)
    targets = torch.full((N, row_len), -1, dtype=torch.long)
    for i, (ids, mask) in enumerate(rendered):
        ids = torch.tensor(ids[: row_len + 1], dtype=torch.long)
        mask = torch.tensor(mask[: row_len + 1], dtype=torch.long)
        n = len(ids) - 1                       # number of (input, target) pairs in this row
        inputs[i, :n] = ids[:-1]
        tgt = ids[1:].clone()
        tgt[mask[1:] == 0] = -1                # target t is ids[t + 1], so its mask is mask[t + 1]
        targets[i, :n] = tgt
    return inputs, targets


def sft_loss(model, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over supervised positions; model maps (N, T) ids to (N, T, V) logits."""
    logits = model(inputs)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-1)
