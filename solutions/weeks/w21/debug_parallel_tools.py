"""Debug drill D1: run one assistant turn's tool calls in parallel. (SOLUTION)

The bug: `as_completed` yields futures in the order they FINISH, but the
results were zipped with `calls` in the order they were SUBMITTED. Whenever a
later call finished first, its result was attached to an earlier call's
tool_call_id, and the model read Nice's population as the answer to "Paris".
Since every tool returns {"population": N} without the city, nothing in the
text reveals the swap. The fix keeps results tied to their own call: read the
futures in submission order (or use pool.map, which does the same).

Symptom, for reference: with one tool call per turn the agent answers
correctly; with several calls in one turn it sometimes swaps numbers between
cities, differently from run to run, never with max_workers=1.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from typing import Callable


def _run_one(call: dict, tools: dict[str, Callable]) -> str:
    """Execute one tool call; failures become text the model can read."""
    name = call["function"]["name"]
    if name not in tools:
        return f"Error: unknown tool {name!r}"
    try:
        args = json.loads(call["function"]["arguments"] or "{}")
        result = tools[name](**args)
    except Exception as e:  # the model can recover from text, not from a crash
        return f"Error: {type(e).__name__}: {e}"
    return result if isinstance(result, str) else json.dumps(result)


def run_tool_calls(calls: list[dict], tools: dict[str, Callable], max_workers: int = 8) -> list[dict]:
    """Run every tool call of one assistant message concurrently.

    Args:
        calls: the assistant message's "tool_calls", each
            {"id": "call_1", "type": "function", "function": {"name": ..., "arguments": "<json>"}}.
        tools: tool name -> Python callable taking the arguments as keywords.
    Returns:
        One {"role": "tool", "tool_call_id": <id>, "content": <text>} message per
        call, in the order of `calls`, ready to append to the transcript.
    """
    if not calls:
        return []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, call, tools) for call in calls]
        # FIX: wait for the futures in SUBMISSION order, so result i belongs to call i.
        # (as_completed yields in completion order, which zip then misattributes.)
        results = [f.result() for f in futures]
    return [{"role": "tool", "tool_call_id": call["id"], "content": text}
            for call, text in zip(calls, results)]


if __name__ == "__main__":
    import random
    import time

    POP = {"Paris": 2_100_000, "Lyon": 520_000, "Nice": 340_000}

    def population(city: str) -> dict:
        time.sleep(random.random() / 10)  # a real API: latency varies
        return {"population": POP[city]}

    calls = [{"id": f"call_{c}", "type": "function",
              "function": {"name": "population", "arguments": json.dumps({"city": c})}} for c in POP]
    for msg in run_tool_calls(calls, {"population": population}):
        print(msg["tool_call_id"], msg["content"])
