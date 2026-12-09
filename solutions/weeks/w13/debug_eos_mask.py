"""Debug drill D2: the SFT data collator.

Setting: conversations are already tokenized in ChatML with assistant-only labels
(Exercise 3: -100 on system and user turns and on headers, the ids themselves on
assistant content and on the <|im_end|> that closes each assistant turn). The
collator right-pads them into a batch. The tokenizer ships without a pad token,
so, like many tutorials, the script reuses the end-of-turn token as padding.

Symptom: after SFT the answers look good, but the model never stops. It writes
"<|im_end|>" almost never, starts a fake "<|im_start|>user" turn and chats with
itself until max_new_tokens. The training loss looked normal and every assistant
content token has a label. Nothing crashes. Find the one silent bug and fix it.
Run `python weeks/w13/debug_eos_mask.py`.
"""
import torch

IGNORE = -100
IM_START, IM_END = 1, 2  # special-token ids in a toy vocabulary (bytes start at 3)
PAD_ID = IM_END  # no pad token, so reuse the end-of-turn token


def encode(text: str) -> list[int]:
    return [b + 3 for b in text.encode("utf-8")]


def tokenize(messages: list[dict]) -> dict:
    ids, labels = [], []
    for m in messages:
        head = [IM_START] + encode(m["role"] + "\n")
        body = encode(m["content"]) + [IM_END]
        tail = encode("\n")
        trained = m["role"] == "assistant"
        ids += head + body + tail
        labels += [IGNORE] * len(head) + (body if trained else [IGNORE] * len(body)) + [IGNORE] * len(tail)
    return {"input_ids": ids, "labels": labels}


def pad(seqs: list[list[int]], value: int) -> torch.Tensor:
    out = torch.full((len(seqs), max(len(s) for s in seqs)), value, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate(examples: list[dict], pad_id: int = PAD_ID) -> dict:
    """Right-pad {"input_ids", "labels"} lists into (batch, max_len) long tensors.

    Returns {"input_ids", "attention_mask", "labels"}; padding must never be trained.
    """
    input_ids = pad([e["input_ids"] for e in examples], pad_id)
    attention_mask = pad([[1] * len(e["input_ids"]) for e in examples], 0)
    # FIX: pad the labels with IGNORE directly. The bug padded them with pad_id and then
    # masked every label equal to pad_id; with pad_id == <|im_end|> that also erased the
    # trained end-of-turn tokens, so the model never learned to stop. Never find padding
    # by its token id: use the lengths (attention_mask == 0), or a pad token that is not
    # a real token (Qwen2.5 base: pad <|endoftext|>, end of turn <|im_end|>).
    labels = pad([e["labels"] for e in examples], IGNORE)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


if __name__ == "__main__":
    chats = [
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"},
         {"role": "user", "content": "And 3+3?"}, {"role": "assistant", "content": "6"}],
    ]
    batch = collate([tokenize(c) for c in chats])
    stops = (torch.tensor([t for c in chats for t in tokenize(c)["labels"]]) == IM_END).sum()
    trained = (batch["labels"] == IM_END).sum()
    print(f"assistant turns that should end in a trained <|im_end|>: {int(stops)}")
    print(f"<|im_end|> labels that reach the loss: {int(trained)}")
