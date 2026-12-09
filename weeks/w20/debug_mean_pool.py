"""Debug drill D1: a sentence encoder whose embeddings depend on the batch.

Setting: a small Transformer-style encoder (token + position embeddings, one masked
self-attention layer, LayerNorm) turns token-id sequences into sentence embeddings
by mean pooling, the recipe most sentence-transformers models use. Queries are
embedded in batches, padded to the longest sequence in the batch.

Symptom: recall@1 on a paired retrieval set is about 0.97 when you embed the queries
one at a time, and about 0.48 when you embed the same queries in one padded batch.
The embedding of a sentence changes with what else is in its batch: the longest
sentence matches itself exactly (cosine 1.0), short ones can drop below 0.1. Nothing
crashes, the attention mask is passed correctly, and the shapes are right. Find the
one silent bug and fix it.
Run `python weeks/w20/debug_mean_pool.py` to see it.
"""
import torch
import torch.nn.functional as F

PAD = 0


class TinyEncoder(torch.nn.Module):
    def __init__(self, vocab: int = 200, dim: int = 32, max_len: int = 64, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.tok = torch.nn.Parameter(torch.randn(vocab, dim, generator=g))
        self.pos = torch.nn.Parameter(0.3 * torch.randn(max_len, dim, generator=g))
        self.qkv = torch.nn.Parameter(torch.randn(dim, 3 * dim, generator=g) / dim**0.5)
        self.norm = torch.nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """ids, mask: (B, L). Returns token states (B, L, dim)."""
        h = self.tok[ids] + self.pos[: ids.shape[1]]
        q, k, v = (h @ self.qkv).chunk(3, dim=-1)
        att = (q @ k.transpose(1, 2)) / q.shape[-1] ** 0.5
        att = att.masked_fill(~mask[:, None, :], float("-inf"))  # padding keys get no attention
        return self.norm(h + att.softmax(-1) @ v)


def pad_batch(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad token-id lists with PAD; returns ids (B, L) and a bool mask (B, L)."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
    return ids, ids != PAD


@torch.no_grad()
def embed(model: TinyEncoder, seqs: list[list[int]]) -> torch.Tensor:
    """Unit-norm sentence embeddings (B, dim) by mean pooling over the tokens."""
    ids, mask = pad_batch(seqs)
    h = model(ids, mask)
    pooled = h.mean(dim=1)
    return F.normalize(pooled, dim=-1)


def make_pairs(n: int = 64, seed: int = 1):
    """Documents are token sequences of length 4..40; a query is its document with ~10% of tokens replaced."""
    g = torch.Generator().manual_seed(seed)
    docs, queries = [], []
    for _ in range(n):
        length = int(torch.randint(4, 41, (1,), generator=g))
        d = torch.randint(1, 200, (length,), generator=g)
        q = d.clone()
        flip = torch.rand(length, generator=g) < 0.10
        q[flip] = torch.randint(1, 200, (int(flip.sum()),), generator=g)
        docs.append(d.tolist())
        queries.append(q.tolist())
    return queries, docs


def recall_at_1(model: TinyEncoder, queries, docs, batched: bool) -> float:
    D = torch.cat([embed(model, [d]) for d in docs])  # documents one at a time
    Q = embed(model, queries) if batched else torch.cat([embed(model, [q]) for q in queries])
    return float(((Q @ D.T).argmax(1) == torch.arange(len(queries))).float().mean())


if __name__ == "__main__":
    model = TinyEncoder().eval()
    queries, docs = make_pairs()
    print(f"recall@1, queries one at a time: {recall_at_1(model, queries, docs, batched=False):.3f}")
    print(f"recall@1, queries in one batch:  {recall_at_1(model, queries, docs, batched=True):.3f}")
