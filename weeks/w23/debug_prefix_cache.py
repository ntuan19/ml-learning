"""Debug drill D2: automatic prefix caching over a paged KV cache.

Setting: the server splits every prompt into full blocks of BLOCK_SIZE tokens
and keeps a table from each block's hash to the physical block holding its KV.
A new request reuses the longest run of cached blocks at the start of its
prompt and computes only the rest. Partial blocks are never cached.

Symptom: the hit rate looks great, and a batch of requests that share a system
prompt gets the right answers. But on templated traffic some replies are
subtly wrong, as if the model had read a different prompt. It happens when the
same chunk of text (a boilerplate paragraph, a repeated tool description)
follows different openings. Nothing crashes. Find the one silent bug and fix
it. Run `python weeks/w23/debug_prefix_cache.py`.
"""
BLOCK_SIZE = 4


def block_hashes(tokens: list[int], block_size: int = BLOCK_SIZE) -> list[int]:
    """The cache key of each full block of `tokens`, in order."""
    n_full = len(tokens) // block_size
    return [hash(tuple(tokens[i * block_size:(i + 1) * block_size])) for i in range(n_full)]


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
