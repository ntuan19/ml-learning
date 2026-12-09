"""Debug drill D1: gradient accumulation in an SFT training step.

Setting: one optimizer step sees 16 conversations, split into micro-batches that
fit in memory. Conversations have very different numbers of assistant tokens
(a one-word answer next to a 300-token essay). The step should optimize the
mean loss over ALL trained tokens in the 16 conversations, exactly as if they
had fit in one batch.

Symptom: with the same data, seed and effective batch, the training curve
changes when you switch from 1 to 4 accumulation steps, and the loss logged for
a step doesn't match the token-mean loss of the same 16 conversations computed
in one batch. Short answers seem to pull the model harder than long ones.
Nothing crashes. Find the one silent bug and fix it.
Run `python weeks/w13/debug_grad_accum.py`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE = -100


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 50, dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.out = nn.Linear(dim, vocab)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.out(torch.tanh(self.emb(ids)))  # (batch, seq, vocab)


def accumulate_gradients(model: nn.Module, microbatches: list[dict]) -> float:
    """Backward over all micro-batches; leaves the step's gradient in .grad.

    Each micro-batch is {"input_ids": (b, t) long, "labels": (b, t) long, -100 = ignore}.
    Returns the loss of the whole step (token mean over every trained token).
    """
    model.zero_grad(set_to_none=True)
    # FIX: weight every token equally across the whole step (Tulu 3 eq. 1). Count the
    # trained tokens of ALL micro-batches first, sum each micro-batch's loss and divide
    # by that global count. The bug averaged per-micro-batch means, which gives a token
    # in a micro-batch with few trained tokens more weight than one in a big micro-batch.
    n_tokens = sum(int((mb["labels"][:, 1:] != IGNORE).sum()) for mb in microbatches)
    logged = 0.0
    for mb in microbatches:
        logits = model(mb["input_ids"])[:, :-1]
        labels = mb["labels"][:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), labels.reshape(-1),
                               ignore_index=IGNORE, reduction="sum") / max(n_tokens, 1)
        loss.backward()
        logged += loss.item()
    return logged


def make_batch(n: int = 16, seq: int = 24, vocab: int = 50, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (n, seq), generator=g)
    labels = ids.clone()
    for i in range(n):  # the prompt is masked; answers have 1 to 20 tokens
        answer = 1 + (i * 7) % 20
        labels[i, : seq - answer] = IGNORE
    return ids, labels


if __name__ == "__main__":
    torch.manual_seed(0)
    model = TinyLM()
    ids, labels = make_batch()
    for k in (1, 4):
        mbs = [{"input_ids": a, "labels": b} for a, b in zip(ids.chunk(k), labels.chunk(k))]
        loss = accumulate_gradients(model, mbs)
        print(f"accumulation={k}: loss {loss:.5f}  grad norm {model.out.weight.grad.norm():.5f}")
