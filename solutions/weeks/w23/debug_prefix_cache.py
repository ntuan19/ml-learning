"""Debug drill D2 (fixed): automatic prefix caching over a paged KV cache.

The bug: the key of a block was the hash of its own tokens only. But a block's
KV depends on every token before it: its positions, and above layer 0 its keys
and values mix in all the earlier tokens through attention. Two prompts that
share a block of text after different openings got the same key, so the second
one read KV computed for the first one's context. Fix: chain the hashes, so the
key of block i is hash(key of block i - 1, tokens of block i) and identifies the
whole prefix. vLLM's hash_block_tokens does the same, and also mixes in extra
keys (LoRA adapter, multimodal inputs, a per-tenant cache salt) that change the KV.
"""
BLOCK_SIZE = 4


def block_hashes(tokens: list[int], block_size: int = BLOCK_SIZE) -> list[int]:
    """The cache key of each full block of `tokens`, in order."""
    hashes, parent = [], None
    for i in range(len(tokens) // block_size):
        # FIX: the key covers the parent's key too, so it names the whole prefix.
        parent = hash((parent, tuple(tokens[i * block_size:(i + 1) * block_size])))
        hashes.append(parent)
    return hashes


class PrefixCache:
    def __init__(self):
        self.table: dict[int, int] = {}  # block hash -> physical block id
        self.next_block = 0

    def match(self, tokens: list[int]) -> list[int]:
        """Physical blocks of the longest cached prefix of `tokens` (full blocks only)."""
        hits = []
        for h in block_hashes(tokens):
            if h not in self.table:
                break
            hits.append(self.table[h])
        return hits

    def insert(self, tokens: list[int]) -> list[int]:
        """Reuse cached blocks, allocate new ones for the rest; return the block table."""
        table = []
        for h in block_hashes(tokens):
            if h not in self.table:
                self.table[h] = self.next_block
                self.next_block += 1
            table.append(self.table[h])
        return table


if __name__ == "__main__":
    system, faq, user1, user2 = [1, 2, 3, 4], [5, 6, 7, 8], [9, 9, 9, 9], [7, 7, 7, 7]
    cache, written = PrefixCache(), {}  # physical block -> the tokens whose KV it holds
    for prompt in (system + faq, user1 + user2):
        for i, b in enumerate(cache.insert(prompt)):
            written.setdefault(b, prompt[: (i + 1) * BLOCK_SIZE])
    for prompt in (system + faq + user1, user1 + faq):
        hits = cache.match(prompt)
        ok = all(written[b] == prompt[: (i + 1) * BLOCK_SIZE] for i, b in enumerate(hits))
        print(f"prompt {prompt}: reuses {len(hits)} block(s), KV correct: {ok}")
