"""Debug drill D1: scoring prompt+response sequences with a reward model.

Setting: the reward model reads a whole tokenized conversation and returns one
scalar per sequence. Batches are right-padded with PAD = 0 by `collate`, which
also returns the attention mask (1 on real tokens). The model has a value head
that outputs a number at every position, as the reward models in InstructGPT
and in "The N+ Implementation Details of RLHF with PPO" do.

Symptom: a response's score depends on the batch it is scored in. Scored on its
own it gets one number; put it in a batch with a longer response and it gets
another, so the same pair can flip order between two evaluation runs. Nothing
crashes and there are no warnings. Find the one silent bug and fix it. Run
`python weeks/w15/debug_reward_model.py` to see it.
"""
import torch
import torch.nn as nn

PAD = 0


def collate(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad token lists to a (B, T) batch; returns (input_ids, attention_mask)."""
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), PAD, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, : len(s)] = torch.tensor(s)
        mask[b, : len(s)] = 1
    return ids, mask


class TinyRewardModel(nn.Module):
    """Embedding -> causal running mean (a stand-in for a decoder) -> scalar value head."""

    def __init__(self, vocab: int = 32, dim: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.mix = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, 1)

    def hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)                                        # (B, T, D)
        steps = torch.arange(1, x.shape[1] + 1, device=x.device).view(1, -1, 1)
        return torch.tanh(self.mix(x.cumsum(dim=1) / steps))             # position t sees tokens <= t

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """One reward per sequence, read from the value head at the final token: (B,)."""
        values = self.head(self.hidden(input_ids)).squeeze(-1)           # (B, T)
        # The fix: with right padding, column -1 is a PAD position for every row
        # shorter than the batch. Read the value at each row's last real token
        # (the EOS in a real tokenizer; N+ Detail 12) instead.
        last = attention_mask.long().sum(dim=1) - 1                      # (B,)
        return values[torch.arange(values.shape[0], device=values.device), last]


def score(model: TinyRewardModel, seqs: list[list[int]]) -> torch.Tensor:
    ids, mask = collate(seqs)
    with torch.no_grad():
        return model(ids, mask)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = TinyRewardModel()
    short, long = [3, 7, 9, 2], [3, 7, 9, 5, 5, 6, 8, 1]
    alone = score(model, [short])[0].item()
    batched = score(model, [short, long])[0].item()
    print(f"score(short) alone = {alone:+.4f}   in a batch with a longer one = {batched:+.4f}")
