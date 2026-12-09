"""Debug drill D2: one training step of a character-level RNN language model.

Setting: a small tanh RNN reads a batch of character ids and predicts the next
character. The training step clips the global gradient norm to max_norm, as
every RNN recipe says, and returns the loss and the pre-clipping gradient norm
for the training log. The demo below trains on a repeated sentence with plain
SGD at a high learning rate, the regime where clipping is what keeps an RNN
alive.

Symptom: the loss starts at 2.63, passes 10 within 4 steps and then bounces
between about 4 and 28 for the rest of the 200 steps, on a 13-character
vocabulary where predicting uniformly would cost only log(13) = 2.56. The
logged gradient norm reads 0.0000 on every step. Lowering the learning rate to
2 hides the problem without fixing it. Nothing crashes and there are no
warnings. Find the one silent bug and fix it. Run
`python weeks/w06/debug_charrnn.py` to see it.

(Solution file: the fixed version. The bug was clipping before backward(); see
the comment in train_step.)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CharRNN(nn.Module):
    def __init__(self, vocab_size: int, hidden: int = 64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden)
        self.rnn = nn.RNN(hidden, hidden, batch_first=True)   # h_t = tanh(W x_t + U h_{t-1} + b)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, x, h=None):
        out, h = self.rnn(self.emb(x), h)
        return self.head(out), h


def train_step(model, opt, x, y, h=None, max_norm: float = 1.0):
    """One TBPTT step. Returns (loss, grad_norm_before_clipping, detached hidden state)."""
    model.train()
    opt.zero_grad()
    logits, h = model(x, h)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    loss.backward()
    # FIX: clip AFTER backward(). Before it, zero_grad() has set every .grad to None,
    # so clip_grad_norm_ sees no gradients, returns 0.0 and clips nothing.
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    opt.step()
    return loss.item(), float(grad_norm), h.detach()


def demo(steps: int = 200, lr: float = 5.0, seed: int = 0):
    torch.manual_seed(seed)
    text = "to be or not to be that is the question " * 40
    chars = sorted(set(text))
    data = torch.tensor([chars.index(ch) for ch in text])
    model = CharRNN(len(chars))
    with torch.no_grad():
        model.rnn.weight_hh_l0.mul_(3.0)                       # a recurrent matrix with gain > 1
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    B, T = 8, 32
    n = (len(data) - 1) // B
    xs, ys = data[: B * n].view(B, n), data[1 : B * n + 1].view(B, n)
    h, log = None, []
    for step in range(steps):
        i = (step * T) % (n - T)
        if i < T:
            h = None                                             # start of an epoch: reset the state
        loss, gnorm, h = train_step(model, opt, xs[:, i : i + T], ys[:, i : i + T], h)
        log.append((loss, gnorm))
    return log


if __name__ == "__main__":
    log = demo()
    for step in (0, 10, 20, 40, 80, 199):
        loss, gnorm = log[step]
        print(f"step {step:3d}  loss {loss:8.4f}  grad_norm {gnorm:10.4f}")
