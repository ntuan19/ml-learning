"""Debug drill D1: skip-gram with negative sampling on a two-topic toy corpus.

Setting: every "sentence" is drawn from one of two topics, words 0-9 or words
10-19, so a working skip-gram model puts the words of each topic close together
and the two topics apart.

Symptom: the loss falls from 4.16 to below 0.001 within 25 steps and prints
as 0.0000 at the end, far below anything real skip-gram training reaches. Every
word ends up with cosine similarity above 0.99 to every other word, so the
nearest neighbours ignore the topics.
Nothing crashes and there are no warnings. Find the one silent bug and fix it.
Run `python weeks/w06/debug_sgns.py` to see it.

(Solution file: the fixed version. The bug was a missing minus sign on the
negative-sample scores; see the comment in SkipGramNS.loss.)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, TOPIC = 20, 10


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.inp = nn.Embedding(vocab_size, dim)   # v_w: the vectors we keep
        self.out = nn.Embedding(vocab_size, dim)   # v'_w: output (context) vectors
        nn.init.uniform_(self.inp.weight, -0.5 / dim, 0.5 / dim)
        nn.init.uniform_(self.out.weight, -0.5 / dim, 0.5 / dim)

    def loss(self, center, context, negatives):
        """-(log sigma(u_o . v_c) + sum_k log sigma(-u_k . v_c)), averaged over the batch."""
        v = self.inp(center)                        # (B, d)
        u = self.out(context)                       # (B, d)
        u_neg = self.out(negatives)                 # (B, k, d)
        pos = F.logsigmoid((u * v).sum(-1))
        # FIX: negatives must be scored with -u_k . v_c (eq. 4). Without the minus the
        # model is rewarded for agreeing with random words, so everything collapses.
        neg = F.logsigmoid(-torch.bmm(u_neg, v.unsqueeze(2)).squeeze(2)).sum(-1)
        return -(pos + neg).mean()


def make_pairs(n_sentences: int = 400, length: int = 8, window: int = 2, seed: int = 0):
    """(center, context) id pairs from sentences that each stay inside one topic."""
    g = torch.Generator().manual_seed(seed)
    topic = torch.randint(0, 2, (n_sentences, 1), generator=g)
    sents = topic * TOPIC + torch.randint(0, TOPIC, (n_sentences, length), generator=g)
    centers, contexts = [], []
    for off in range(-window, window + 1):
        if off == 0:
            continue
        lo, hi = max(0, -off), min(length, length - off)
        centers.append(sents[:, lo:hi].reshape(-1))
        contexts.append(sents[:, lo + off:hi + off].reshape(-1))
    return torch.cat(centers), torch.cat(contexts)


def train(steps: int = 300, dim: int = 16, k: int = 5, batch: int = 256, lr: float = 0.05, seed: int = 0):
    torch.manual_seed(seed)
    centers, contexts = make_pairs(seed=seed)
    model = SkipGramNS(VOCAB, dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        idx = torch.randint(0, len(centers), (batch,))
        negatives = torch.randint(0, VOCAB, (batch, k))   # uniform noise is enough here
        loss = model.loss(centers[idx], contexts[idx], negatives)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses


def topic_similarity(model: SkipGramNS):
    """Mean cosine similarity of input vectors within a topic and across topics."""
    E = F.normalize(model.inp.weight.detach(), dim=1)
    S = E @ E.T
    topic = torch.arange(VOCAB) // TOPIC
    same = topic[:, None] == topic[None, :]
    off_diag = ~torch.eye(VOCAB, dtype=torch.bool)
    return S[same & off_diag].mean().item(), S[~same].mean().item()


if __name__ == "__main__":
    model, losses = train()
    within, across = topic_similarity(model)
    print(f"final loss {losses[-1]:.4f}")
    print(f"mean cosine within a topic {within:.3f}, across topics {across:.3f}")
