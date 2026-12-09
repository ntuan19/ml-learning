"""Debug drill D2: build each step's prompt for a prompt-cached agent. (SOLUTION)

The bug: the prompt began with "Current time: ...%S", which changes every
step. A prefix cache matches blocks from the first token on and stops at the
first block that differs, so a timestamp at the top changes block 0 and turns
every request into a full cache write (1.25x price) with zero reads. The fix
moves the volatile line to the END of the prompt, after the transcript, so the
system prompt, the tools and all earlier turns are a byte-identical prefix of
the next step's prompt. Deleting the time would also restore the cache, but
the model needs it, and the tests check that it is still there.

Symptom, for reference: cache_read_input_tokens about 0 on every step and a
bill higher than with no caching, although each step only appends.
"""
import datetime as dt
import hashlib
import json

BLOCK = 16  # tokens per cache block; providers cache whole blocks of a prefix


def tokenize(text: str) -> list[str]:
    """Whitespace tokens: crude, but enough for cache accounting."""
    return text.split()


class PrefixCache:
    """A provider-side prompt cache. Block b of a prompt is a hit only if blocks
    0..b all match a previously seen prompt: each block's key hashes the previous
    key, so a change anywhere invalidates everything after it."""

    def __init__(self) -> None:
        self.keys: set[str] = set()

    def request(self, tokens: list[str]) -> int:
        """Send one prompt; return how many of its tokens were read from the cache."""
        key, cached, hit = "", 0, True
        for b in range(len(tokens) // BLOCK):
            key = hashlib.sha256((key + "\x00" + " ".join(tokens[b * BLOCK:(b + 1) * BLOCK])).encode()).hexdigest()
            hit = hit and key in self.keys
            cached += BLOCK if hit else 0
            self.keys.add(key)
        return cached


def render(system: str, tools: list[dict], messages: list[dict], now: dt.datetime) -> str:
    """The full prompt for one model call. The model must know the current time
    (users ask "what's due today?"), so it is included on every call."""
    # FIX: the stable parts (system prompt, tools, transcript so far) come first and the
    # one part that changes on every call comes LAST. A timestamp at the top changed the
    # very first cache block, and a prefix cache cannot hit after a changed block.
    parts = [system, "Tools: " + json.dumps(tools, sort_keys=True)]
    parts += [f"[{m['role']}] {m['content']}" for m in messages]
    parts.append(f"Current time: {now:%Y-%m-%d %H:%M:%S}")
    return "\n".join(parts)


def run(system: str, tools: list[dict], turns: list[dict], start: dt.datetime,
        seconds_per_step: float = 7.0) -> list[tuple[int, int]]:
    """Simulate an agent run: step t sends the prompt with turns[:t] (each step
    appends one message) at time start + t * seconds_per_step.

    Returns: [(input_tokens, cached_tokens)] per step.
    """
    cache, usage = PrefixCache(), []
    for t in range(1, len(turns) + 1):
        now = start + dt.timedelta(seconds=t * seconds_per_step)
        tokens = tokenize(render(system, tools, turns[:t], now))
        usage.append((len(tokens), cache.request(tokens)))
    return usage


if __name__ == "__main__":
    system = " ".join(["You are a careful research agent. Cite the page you used."] * 20)
    tools = [{"name": "search", "description": " ".join(["Search the wiki."] * 30)}]
    turns = [{"role": "assistant" if i % 2 else "tool", "content": f"step {i} " + "lorem ipsum " * 30}
             for i in range(12)]
    usage = run(system, tools, turns, dt.datetime(2026, 12, 8, 9, 0, 0))
    total, cached = sum(u for u, _ in usage[1:]), sum(c for _, c in usage[1:])
    print(f"cached fraction over steps 2..{len(usage)}: {cached / total:.2f}")
