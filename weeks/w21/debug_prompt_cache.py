"""Debug drill D2: build each step's prompt for a prompt-cached agent.

Symptom: the cost model in notes §5 says that with prompt caching this agent
should pay full price for well under a third of its input tokens, because every
step only appends to the transcript. The provider's usage report says
otherwise: cache_read_input_tokens is about 0 on every step, cache writes are
huge, and the bill is higher than with no caching at all. Every step's prompt
looks right when you print it.

Find the silent bug and fix it, without losing anything the model needs.
The tests: pytest weeks/w21 -k prompt_cache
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
    head = f"Current time: {now:%Y-%m-%d %H:%M:%S}\n{system}"
    parts = [head, "Tools: " + json.dumps(tools, sort_keys=True)]
    parts += [f"[{m['role']}] {m['content']}" for m in messages]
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
