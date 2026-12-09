"""Debug drill D2: training batches for a LLaVA-style image captioner.

Setting: every example is a prompt ("Caption:"), then the caption, then an
end-of-sequence (EOS) token. The image tokens are spliced in later (Exercise 10),
so they don't appear here. The tokenizer has no padding token, so, as countless
tutorials do, we reuse EOS as the pad token. make_batch right-pads the batch and
builds the labels: the loss covers the caption and its EOS, never the prompt and
never the padding. Hugging Face causal LMs shift the labels themselves.

Symptom: training goes well and the captions read fine, but at inference the model
never stops. Every caption runs on until max_new_tokens, repeating itself.
Nothing crashes, and the masked prompt and padding look right when you print one
row. Find the one silent bug and fix it. Run `python weeks/w19/debug_caption_labels.py`.
"""
import torch

IGNORE_INDEX = -100


class CharTokenizer:
    """A tiny character-level tokenizer with an EOS token and no pad token."""

    def __init__(self):
        self.eos_id = 0
        self.vocab = {ch: i + 1 for i, ch in enumerate(" abcdefghijklmnopqrstuvwxyz:.,'")}
        self.pad_id = self.eos_id  # no dedicated pad token: reuse EOS, the common fix

    def encode(self, text: str) -> list[int]:
        return [self.vocab[ch] for ch in text.lower()]


def make_batch(prompts: list[str], captions: list[str], tok: CharTokenizer):
    """Right-padded (input_ids, attention_mask, labels), each of shape (B, L)."""
    rows, n_prompt = [], []
    for p, c in zip(prompts, captions):
        p_ids, c_ids = tok.encode(p), tok.encode(c)
        rows.append(p_ids + c_ids + [tok.eos_id])
        n_prompt.append(len(p_ids))
    L = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), L), tok.pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), L), dtype=torch.long)
    for i, r in enumerate(rows):
        input_ids[i, : len(r)] = torch.tensor(r)
        attention_mask[i, : len(r)] = 1
    labels = input_ids.clone()
    for i, n in enumerate(n_prompt):
        labels[i, :n] = IGNORE_INDEX  # no loss on the prompt
    # Mask padding by POSITION (attention_mask), never by token id: pad_id == eos_id here,
    # so masking by id also removed every real EOS and the model never learned to stop.
    labels[attention_mask == 0] = IGNORE_INDEX  # no loss on the padding
    return input_ids, attention_mask, labels


if __name__ == "__main__":
    tok = CharTokenizer()
    ids, mask, labels = make_batch(["caption:"] * 2, [" a cat.", " two dogs on grass."], tok)
    trained = labels != IGNORE_INDEX
    print("supervised tokens per row:", trained.sum(1).tolist())
