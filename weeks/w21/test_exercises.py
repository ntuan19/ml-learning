"""Tests for Week 21: agents, tool use, MCP, context engineering.

Run: pytest weeks/w21 -q           (your code)
     python check.py weeks/w21     (the gate)

Every test runs offline on the CPU in well under a second. The MCP tests drive
your server through `handle(line)` exactly as a client would over stdio.
"""
from __future__ import annotations  # string annotations: function_to_tool must resolve them

import copy
import io
import json
import math
import threading
import time
import datetime as dt
from fractions import Fraction
from typing import Any, Literal, Optional, Union

import numpy as np
import pytest
import torch

from mlgrade import load

ex = load(__file__)
dbg_par = load(__file__, "debug_parallel_tools")
dbg_cache = load(__file__, "debug_prompt_cache")


# ===========================================================================
# Exercise 1: pass_hat_k
# ===========================================================================
def test_pass_hat_k_matches_binomial_ratio_and_broadcasts():
    rng = np.random.default_rng(0)
    n = rng.integers(8, 30, size=(4, 5))
    c = rng.integers(0, 8, size=(4, 5)) + (n - 8)  # c in [n-8, n-1]
    k = 4
    out = ex.pass_hat_k(n, c, k)
    ref = np.array([[math.comb(int(ci), k) / math.comb(int(ni), k) for ni, ci in zip(rn, rc)] for rn, rc in zip(n, c)])
    assert out.shape == (4, 5) and out.dtype == np.float64
    np.testing.assert_allclose(out, ref, rtol=1e-12, atol=0)
    # scalar n broadcast against a vector of c
    v = ex.pass_hat_k(10, np.array([10, 9, 2]), 3)
    np.testing.assert_allclose(v, [1.0, math.comb(9, 3) / math.comb(10, 3), 0.0], rtol=1e-12)
    assert np.asarray(ex.pass_hat_k(8, 6, 2)).shape == ()


def test_pass_hat_k_is_unbiased_where_the_plugin_is_not():
    # E_c[ C(c,k)/C(n,k) ] = p^k exactly when c ~ Binomial(n, p): the estimator is unbiased.
    n, k, p = 8, 3, 0.7
    cs = np.arange(n + 1)
    pmf = np.array([math.comb(n, c) * p**c * (1 - p) ** (n - c) for c in cs])
    est = ex.pass_hat_k(np.full(n + 1, n), cs, k)
    assert abs(float(pmf @ est) - p**k) < 1e-12, "C(c,k)/C(n,k) must be an unbiased estimate of p^k"
    plugin = float(pmf @ (cs / n) ** k)
    assert abs(plugin - p**k) > 1e-3  # (c/n)^k is biased upward: the test separates the two


def test_pass_hat_k_exact_zero_and_large_n():
    assert float(ex.pass_hat_k(10, 2, 3)) == 0.0, "fewer successes than k must give exactly 0"
    assert float(ex.pass_hat_k(10, 10, 10)) == 1.0
    # n = 2000, k = 1000: C(2000, 1000) ~ 1e600 overflows float64 (C(2000, 50) ~ 1e100 would not),
    # so inf / inf = nan exposes a float binomial; the product of ratios stays finite and accurate
    got = float(ex.pass_hat_k(2000, 1995, 1000))
    ref = float(Fraction(math.comb(1995, 1000), math.comb(2000, 1000)))
    assert math.isfinite(got) and abs(got - ref) < 1e-9 * ref, "never build C(n, k) as a float: it overflows"


def test_pass_hat_k_validates_inputs():
    for args in [(5, 3, 0), (5, 3, 6), (5, 6, 2), (5, -1, 2), (np.array([5, 1]), np.array([2, 1]), 2)]:
        with pytest.raises(ValueError):
            ex.pass_hat_k(*args)


# ===========================================================================
# Exercise 2: parse_react_step
# ===========================================================================
def test_parse_react_step_continuation_with_hallucinated_observation():
    text = (" I need to search Colorado orogeny, find the area that the eastern sector extends into.\n"
            "Action 1: Search[Colorado orogeny]\n"
            "Observation 1: The Colorado orogeny was an episode of mountain building...\n"
            "Thought 2: It does not mention the eastern sector.\nAction 2: Lookup[eastern sector]")
    step = ex.parse_react_step(text)
    assert step == ex.ReActStep(
        "I need to search Colorado orogeny, find the area that the eastern sector extends into.",
        "search", "Colorado orogeny"), "the first Action wins; everything after Observation is the model's invention"


def test_parse_react_step_labels_case_and_whitespace():
    step = ex.parse_react_step("Thought 3: High Plains rise\nfrom 1,800 to 7,000 ft.\n  ACTION 3:  finish[ 1,800 to 7,000 ft ]\n")
    assert step.action == "finish" and step.argument == "1,800 to 7,000 ft"
    assert step.thought == "High Plains rise\nfrom 1,800 to 7,000 ft.", "strip the Thought label, keep inner newlines"
    act_only = ex.parse_react_step("Action 1: Search[Milhouse]")
    assert act_only.thought == "" and act_only.argument == "Milhouse"


def test_parse_react_step_argument_runs_to_last_bracket():
    step = ex.parse_react_step("Thought: check the musical.\nAction 2: Search[Ain't Misbehavin' [musical]] \n")
    assert step.argument == "Ain't Misbehavin' [musical]"
    two = ex.parse_react_step("Thought 4: two at once.\nAction 4: Lookup[born]\nAction 5: Finish[1940]")
    assert (two.action, two.argument) == ("lookup", "born"), "one step = the FIRST action"


def test_parse_react_step_labels_only_at_line_start():
    text = "Thought 1: the page says Action: and Observation: inline, which are not labels.\nAction 1: Finish[yes]"
    step = ex.parse_react_step(text)
    assert step.action == "finish" and step.argument == "yes"
    assert "Observation: inline" in step.thought


def test_parse_react_step_rejects_bad_completions():
    bad = [
        "Thought 1: I will just think forever.",                       # no Action
        "Thought 1: hmm\nObservation 1: made up\nAction 1: Finish[x]",  # the Action came after a fake Observation
        "Action 1: Search Colorado orogeny",                           # not Name[arg]
        "Action 1: Google[Colorado orogeny]",                          # unknown action
        "Action 1: Search[   ]",                                       # empty argument
    ]
    for text in bad:
        with pytest.raises(ValueError):
            ex.parse_react_step(text)


# ===========================================================================
# Exercise 3: loop_cost
# ===========================================================================
def test_loop_cost_hand_example():
    r = ex.loop_cost(1000, [(100, 400), (50, 0)], price_in=3.0, price_out=15.0)
    assert r["input_per_step"] == [1000, 1500] and r["input_tokens"] == 2500 and r["output_tokens"] == 150
    assert abs(r["cost_usd"] - (2500 * 3 + 150 * 15) / 1e6) < 1e-15
    c = ex.loop_cost(1000, [(100, 400), (50, 0)], 3.0, 15.0, cache=(1.25, 0.1))
    # step 1 writes 1000; step 2 reads those 1000 and writes the 500 new tokens
    assert abs(c["cost_usd"] - ((1.25 * 1000 + 0.1 * 1000 + 1.25 * 500) * 3 + 150 * 15) / 1e6) < 1e-15
    assert c["input_tokens"] == 2500, "caching changes the price, not the token count"


def test_loop_cost_quadratic_and_cached_closed_forms():
    P, a, o, N = 5000, 120, 480, 25
    r = ex.loop_cost(P, [(a, o)] * N, 3.0, 15.0)
    assert r["input_tokens"] == N * P + (a + o) * N * (N - 1) // 2
    I = np.array(r["input_per_step"], dtype=float)
    w, rd = 1.25, 0.1
    c = ex.loop_cost(P, [(a, o)] * N, 3.0, 15.0, cache=(w, rd))
    billed = w * I[-1] + rd * I[:-1].sum()  # telescoping: w * I_N + r * sum_{t<N} I_t
    assert abs(c["cost_usd"] - (billed * 3 + a * N * 15) / 1e6) < 1e-12
    assert c["cost_usd"] < 0.25 * r["cost_usd"]


def test_loop_cost_varied_steps_and_validation():
    steps = [(10, 90), (20, 0), (5, 300), (7, 1)]
    r = ex.loop_cost(50, steps, 1.0, 2.0, cache=(2.0, 0.5))
    assert r["input_per_step"] == [50, 150, 170, 475]
    billed = 2.0 * 50 + (0.5 * 50 + 2.0 * 100) + (0.5 * 150 + 2.0 * 20) + (0.5 * 170 + 2.0 * 305)
    assert abs(r["cost_usd"] - (billed * 1.0 + 42 * 2.0) / 1e6) < 1e-15
    for bad in [(10, []), (10, [(1, -1)]), (-1, [(1, 1)])]:
        with pytest.raises(ValueError):
            ex.loop_cost(*bad, 1.0, 1.0)


# ===========================================================================
# Exercise 4: safe_calculator
# ===========================================================================
def test_safe_calculator_python_semantics():
    cases = {"2+3*4": 14, "-2**2": -4, "(-2)**2": 4, "7//2": 3, "-7//2": -4, "7%3": 1, "-7%3": 2,
             "2**-1": 0.5, "1/4": 0.25, "+3 - -2": 5, "2**3**2": 512, "(1+2)*(3+4)": 21, "1e3/8": 125.0,
             "2**4000 // 2**3999": 2}
    for expr, want in cases.items():
        got = ex.safe_calculator(expr)
        assert got == want and type(got) is type(want), f"{expr} -> {got!r}, expected {want!r}"


def test_safe_calculator_functions_and_constants():
    assert ex.safe_calculator("sqrt(16)") == 4.0
    assert abs(ex.safe_calculator("log(e)") - 1.0) < 1e-15
    assert abs(ex.safe_calculator("2*pi") - 2 * math.pi) < 1e-15
    assert ex.safe_calculator("abs(-3)") == 3 and type(ex.safe_calculator("abs(-3)")) is int
    assert abs(ex.safe_calculator("exp(log(10))") - 10.0) < 1e-12
    assert ex.safe_calculator("  1 + 1  ") == 2


def test_safe_calculator_rejects_code():
    attacks = ["__import__('os').system('echo pwned')", "().__class__.__bases__", "open('/etc/passwd')",
               "[1, 2][0]", "'a' * 3", "True + 1", "x + 1", "lambda: 1", "(1).real", "1 if 1 else 2",
               "(y := 3)", "sqrt(x=4)", "sqrt(*[4])", "log(8, 2)", "log(8, base=2)", "sqrt(16, x=1)",
               "abs", "eval('1')", "2 < 3", "1j * 2",
               "[i for i in range(3)]", "{1: 2}", "None", "b'1'", "1 +", "", "math.sqrt(4)"]
    for expr in attacks:
        with pytest.raises(ValueError):
            ex.safe_calculator(expr)


def test_safe_calculator_resource_limits():
    t0 = time.perf_counter()
    for expr in ["10**10**6", "99**10**6", "12345**(10**6)"]:  # each takes 0.4-3 s to compute in full
        with pytest.raises(ValueError):
            ex.safe_calculator(expr)
    assert time.perf_counter() - t0 < 0.25, "refuse a huge power BEFORE computing it, not after"
    for expr in ["(2**4000)*(2**4000)", "1e308*10", "2.0**5000", "exp(1000)", "(-8)**0.5", "2**4000/3",
                 "1/0", "5%0", "0**-1", "sqrt(-1)", "log(0)", "1" * 201]:
        with pytest.raises(ValueError):
            ex.safe_calculator(expr)
    big = ex.safe_calculator("2**4000")
    assert isinstance(big, int) and big.bit_length() == 4001, "results up to MAX_INT_BITS are fine"
    assert ex.safe_calculator("1" * 200) == int("1" * 200)


# ===========================================================================
# Exercise 5: function_to_tool
# ===========================================================================
def _search(query: str, k: int = 5, mode: Literal["bm25", "dense"] = "bm25",
            tags: Optional[list[str]] = None, strict: bool = False) -> str:
    """Search the wiki for passages
    that mention the query.

    Use it before open_page.

    Args:
        query: what to look for,
            in plain words.
        k (int): how many hits to return.
    Returns:
        The hits, one per line.
    """
    return query


def test_function_to_tool_exact_schema():
    t = ex.function_to_tool(_search)
    assert isinstance(t, ex.Tool) and t.fn is _search and t.name == "_search"
    assert t.description == "Search the wiki for passages that mention the query."
    assert t.input_schema == {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "what to look for, in plain words."},
            "k": {"type": "integer", "description": "how many hits to return.", "default": 5},
            "mode": {"enum": ["bm25", "dense"], "default": "bm25"},
            "tags": {"type": ["array", "null"], "items": {"type": "string"}, "default": None},
            "strict": {"type": "boolean", "default": False},
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    assert list(t.input_schema["properties"]) == ["query", "k", "mode", "tags", "strict"], "signature order"
    assert json.dumps(t.input_schema) == json.dumps(ex.function_to_tool(_search).input_schema), "deterministic"


def _typed(a: float, b: bool, c: dict, d: dict[str, int], e: list, f: int | None,
           g: Optional[Literal["x", "y"]], *, h: list[dict[str, float]]) -> None:
    pass


def test_function_to_tool_type_mapping():
    p = ex.function_to_tool(_typed).input_schema["properties"]
    assert p["a"] == {"type": "number"}
    assert p["b"] == {"type": "boolean"}, "bool subclasses int, but JSON booleans are not integers"
    assert p["c"] == {"type": "object"}
    assert p["d"] == {"type": "object", "additionalProperties": {"type": "integer"}}
    assert p["e"] == {"type": "array"}
    assert p["f"] == {"type": ["integer", "null"]}
    assert p["g"] == {"enum": ["x", "y", None]}
    assert p["h"] == {"type": "array", "items": {"type": "object", "additionalProperties": {"type": "number"}}}
    assert ex.function_to_tool(_typed).input_schema["required"] == list("abcdefgh"), "keyword-only args count too"


def _no_args() -> str:
    """Return the current UTC time."""
    return "now"


def test_function_to_tool_no_params_and_overrides():
    t = ex.function_to_tool(_no_args)
    assert t.input_schema == {"type": "object", "additionalProperties": False}
    assert t.description == "Return the current UTC time."
    t2 = ex.function_to_tool(_search, name="wiki.search", description="Search.")
    assert (t2.name, t2.description) == ("wiki.search", "Search.")

    def undocumented(x: int):
        return x
    assert ex.function_to_tool(undocumented).description == ""


class _Thing:
    pass


def _f_missing(x, y: int): ...
def _f_args(*xs: int): ...
def _f_kwargs(**kw: int): ...
def _f_posonly(x: int, /): ...
def _f_set(x: set[int]): ...
def _f_any(x: Any): ...
def _f_class(x: _Thing): ...
def _f_union(x: Union[int, str]): ...
def _f_intkeys(x: dict[int, str]): ...
def _f_tuple(x: tuple[int, int]): ...
def _f_baddefault(x: int, y: list = _Thing()): ...  # noqa: B008


def test_function_to_tool_rejects_what_json_schema_cannot_say():
    for fn in [_f_missing, _f_args, _f_kwargs, _f_posonly, _f_set, _f_any, _f_class, _f_union, _f_intkeys,
               _f_tuple, _f_baddefault]:
        with pytest.raises(TypeError):
            ex.function_to_tool(fn)
    for bad in ["my tool", "", "x" * 129, "naïve", "a/b"]:
        with pytest.raises(ValueError):
            ex.function_to_tool(_no_args, name=bad)
    assert ex.function_to_tool(_no_args, name="x" * 128).name == "x" * 128


def test_function_to_tool_schema_validates_with_validate_args():
    s = ex.function_to_tool(_search).input_schema
    assert ex.validate_args(s, {"query": "bm25", "k": 3, "tags": ["a"], "mode": "dense"}) == []
    errs = ex.validate_args(s, {"k": True, "mode": "sparse", "tags": [1], "limit": 3})
    joined = " | ".join(errs)
    for path in ["$.query", "$.k", "$.mode", "$.tags[0]", "$.limit"]:
        assert path + ":" in joined, f"expected an error at {path}, got {errs}"


# ===========================================================================
# Exercise 6: validate_args
# ===========================================================================
WEATHER = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "minLength": 1, "description": "City name"},
        "days": {"type": "integer", "minimum": 1, "maximum": 14, "default": 3},
        "units": {"enum": ["metric", "imperial"]},
        "tags": {"type": "array", "items": {"type": "string", "pattern": "^[a-z]+$"}, "maxItems": 3},
    },
    "required": ["city"],
    "additionalProperties": False,
}


def test_validate_args_accepts_valid_and_reports_every_error_at_its_path():
    assert ex.validate_args(WEATHER, {"city": "Lyon"}) == []
    assert ex.validate_args(WEATHER, {"city": "Lyon", "days": 14, "units": "metric", "tags": ["rain", "wind"]}) == []
    errs = ex.validate_args(WEATHER, {"days": 0, "units": "kelvin", "tags": ["ok", "NO"], "country": "FR"})
    assert len(errs) == 5, errs
    for prefix in ["$.city:", "$.days:", "$.units:", "$.tags[1]:", "$.country:"]:
        assert sum(e.startswith(prefix) for e in errs) == 1, f"one error starting with {prefix!r}: {errs}"
    assert ex.validate_args(WEATHER, "Lyon")[0].startswith("$:"), "the root path is $"


def test_validate_args_json_types_not_python_types():
    assert ex.validate_args({"type": "integer"}, True) != [], "True is a boolean, not an integer"
    assert ex.validate_args({"type": "number"}, False) != []
    assert ex.validate_args({"type": "integer"}, 3.0) == [], "3.0 is an integer in JSON Schema"
    assert ex.validate_args({"type": "integer"}, 3.5) != []
    assert ex.validate_args({"enum": [1, 2]}, True) != [], "enum [1] must not accept True"
    assert ex.validate_args({"const": 0}, False) != []
    assert ex.validate_args({"const": {"a": [1, 2]}}, {"a": [1, 2]}) == []
    assert ex.validate_args({"enum": [1]}, 1.0) == [] and ex.validate_args({"const": 2.0}, 2) == [], \
        "1 and 1.0 are the same JSON number"
    assert ex.validate_args({"const": [1, {"a": 0}]}, [True, {"a": 0}]) != [], "no True == 1 inside arrays either"
    assert ex.validate_args({"enum": [{"a": [0]}]}, {"a": [False]}) != [], "...or inside nested objects"
    assert ex.validate_args({"type": ["string", "null"]}, None) == []
    assert ex.validate_args({"type": "array"}, (1, 2)) != [], "tuples are not JSON"


def test_validate_args_keywords_apply_to_their_own_type_only():
    s = {"minimum": 5, "maxLength": 2, "minItems": 2, "required": ["a"]}
    assert ex.validate_args(s, "a") == []       # minimum ignores strings; maxLength 2 is fine
    assert ex.validate_args(s, 9) == []         # maxLength and required ignore numbers
    assert len(ex.validate_args(s, "abc")) == 1
    assert len(ex.validate_args({"type": "integer", "minimum": 0}, "x")) == 1, "one type error, no cascade"


def test_validate_args_bounds_and_patterns():
    assert ex.validate_args({"exclusiveMinimum": 0}, 0) != []
    assert ex.validate_args({"exclusiveMinimum": 0}, 1e-9) == []
    assert ex.validate_args({"exclusiveMaximum": 1}, 1) != []
    assert ex.validate_args({"maximum": 1}, 1) == []
    assert ex.validate_args({"pattern": "b+"}, "abba") == [], "pattern is a search, not a full match"
    assert ex.validate_args({"pattern": "^b+$"}, "abba") != []
    assert ex.validate_args({"minLength": 2}, "é") != [] and ex.validate_args({"maxLength": 1}, "é") == []


def test_validate_args_boolean_and_nested_schemas():
    s = {"type": "object", "properties": {"x": False, "y": True}, "additionalProperties": {"type": "integer"}}
    assert ex.validate_args(s, {"y": {"anything": [1]}, "z": 3}) == []
    errs = ex.validate_args(s, {"x": 1, "z": "3"})
    assert sorted(e.split(":")[0] for e in errs) == ["$.x", "$.z"]
    assert ex.validate_args(False, 1) != [] and ex.validate_args(True, None) == []
    nested = {"type": "array", "items": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}
    assert [e.split(":")[0] for e in ex.validate_args(nested, [{"q": "a"}, {}, {"q": 2}])] == ["$[1].q", "$[2].q"]


def test_validate_args_refuses_unsupported_keywords():
    for s in [{"anyOf": [{"type": "string"}]}, {"$ref": "#/$defs/x"}, {"oneOf": []}, {"not": {}},
              {"type": "object", "properties": {"a": {"allOf": [{"type": "string"}]}}},
              {"type": "array", "prefixItems": [{"type": "string"}]}, {"patternProperties": {}}]:
        with pytest.raises(ValueError):
            ex.validate_args(s, {"a": "x"} if "properties" in s else ["x"])
    assert ex.validate_args({"title": "T", "description": "d", "format": "email", "examples": ["x"]}, 3) == []


# ===========================================================================
# Exercise 7: Toolformer filtering loss
# ===========================================================================
def _toy_lm(V: int = 11, d: int = 6, seed: int = 0):
    """A tiny causal LM whose next-token distribution depends on the WHOLE prefix
    (a running mean of token features), so where the API call goes matters."""
    g = torch.Generator().manual_seed(seed)
    E, F = torch.randn(V, d, generator=g, dtype=torch.float64), torch.randn(V, d, generator=g, dtype=torch.float64)
    W = torch.randn(d, V, generator=g, dtype=torch.float64)

    def lm(ids: torch.Tensor) -> torch.Tensor:
        T = ids.shape[1]
        h = E[ids] + torch.cumsum(F[ids], dim=1) / torch.arange(1, T + 1, dtype=torch.float64).view(1, T, 1)
        return 2.0 * torch.tanh(h) @ W
    return lm


def _ref_weights(n):
    return [max(0.0, 1 - 0.2 * t) / 3.0 for t in range(n)]


def _ref_loss(lm, z, x, i):
    w, L = _ref_weights(len(x) - i), 0.0
    for j in range(i, len(x)):
        ctx = torch.tensor(list(z) + list(x[:j]))[None]
        L -= w[j - i] * torch.log_softmax(lm(ctx)[0, -1], dim=-1)[x[j]].item()
    return L


def test_toolformer_weights_values():
    w = ex.toolformer_weights(7)
    assert w.dtype == torch.float64 and w.shape == (7,)
    assert torch.allclose(w, torch.tensor([1 / 3, 4 / 15, 1 / 5, 2 / 15, 1 / 15, 0, 0], dtype=torch.float64), atol=1e-15)
    assert torch.allclose(ex.toolformer_weights(2), torch.tensor([1 / 3, 4 / 15], dtype=torch.float64), atol=1e-15), \
        "the normalizer is the sum over all of N (= 3), not over the n weights you return"
    with pytest.raises(ValueError):
        ex.toolformer_weights(0)


def test_toolformer_loss_matches_reference():
    lm = _toy_lm()
    x = [3, 1, 4, 1, 5, 9, 2, 6, 5]
    for z, i in [([7, 8], 2), ([], 1), ([10], 0), ([7, 8, 0], 6), ([], 8)]:
        got = ex.toolformer_loss(lm, z, x, i)
        assert got.ndim == 0
        assert abs(got.item() - _ref_loss(lm, z, x, i)) < 1e-10, f"z={z}, i={i}: prefix z, score x[j] from position len(z)+j-1"


def test_toolformer_loss_prefix_is_prepended_not_inserted():
    lm = _toy_lm(seed=3)
    x, z, i = [2, 5, 7, 1, 1, 3, 8], [9, 10, 4], 3
    inserted = x[:i] + z + x[i:]
    shift = len(z)
    w = _ref_weights(len(x) - i)
    wrong = -sum(w[j - i] * torch.log_softmax(lm(torch.tensor(inserted[: j + shift])[None])[0, -1], dim=-1)[x[j]].item()
                 for j in range(i, len(x)))
    got = ex.toolformer_loss(lm, z, x, i).item()
    assert abs(got - _ref_loss(lm, z, x, i)) < 1e-10 and abs(got - wrong) > 1e-3, "footnote 3: z is a prefix of the whole text"


def test_toolformer_loss_rejects_bad_positions():
    lm = _toy_lm()
    for z, i in [([], 0), ([1], 5), ([1], -1)]:
        with pytest.raises(ValueError):
            ex.toolformer_loss(lm, z, [1, 2, 3, 4, 5], i)


def test_toolformer_keep_uses_min_of_both_baselines():
    lm = _toy_lm(seed=1)
    x, i = [3, 1, 4, 1, 5, 9, 2, 6], 3
    found = False
    for a in range(11):
        for b in range(11):
            call, call_r = [a, 0], [a, 0, b]
            l_eps, l_call, l_plus = _ref_loss(lm, [], x, i), _ref_loss(lm, call, x, i), _ref_loss(lm, call_r, x, i)
            if l_call < l_eps - 0.05 and l_eps - l_plus > 0.1 > l_call - l_plus:
                found = True
                break
        if found:
            break
    assert found, "test setup: need a call whose empty-result version already helps"
    keep, lp, lm_ = ex.toolformer_keep(lm, x, i, call, call_r, tau_f=0.1)
    assert abs(lp - l_plus) < 1e-10 and abs(lm_ - l_call) < 1e-10, "L- = min(L(eps), L(e(c, eps)))"
    assert keep is False, "the result r must beat the call WITHOUT its result, not just the empty prefix"
    margin = l_call - l_plus
    assert ex.toolformer_keep(lm, x, i, call, call_r, tau_f=margin - 1e-9)[0] is True
    assert ex.toolformer_keep(lm, x, i, call, call_r, tau_f=margin + 1e-9)[0] is False


# ===========================================================================
# Exercise 8: clear_tool_results
# ===========================================================================
def _tokens(m: dict) -> int:
    return 4 + len(str(m.get("content") or "").split()) + sum(len(c["function"]["arguments"].split())
                                                               for c in m.get("tool_calls") or [])


def _transcript(names: list[str], words: int = 50) -> list[dict]:
    msgs = [{"role": "system", "content": "You are a research agent."}, {"role": "user", "content": "Who won?"}]
    for k, name in enumerate(names):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{k}", "type": "function", "function": {"name": name, "arguments": json.dumps({"q": k})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{k}", "content": f"result {k} " + "word " * words})
    msgs.append({"role": "assistant", "content": "Thinking."})
    return msgs


def test_clear_tool_results_noop_at_or_below_trigger():
    msgs = _transcript(["search"] * 4)
    total = sum(_tokens(m) for m in msgs)
    out, info = ex.clear_tool_results(msgs, _tokens, trigger=total, keep=1)
    assert out == msgs and out is not msgs and info == {"cleared_tool_uses": 0, "cleared_input_tokens": 0}
    assert all(a is not b for a, b in zip(out, msgs)), "return deep copies even when nothing changes"


def test_clear_tool_results_clears_all_but_last_keep():
    msgs = _transcript(["search"] * 5)
    original = copy.deepcopy(msgs)
    out, info = ex.clear_tool_results(msgs, _tokens, trigger=10, keep=2)
    assert msgs == original, "never modify the input"
    tools = [m for m in out if m["role"] == "tool"]
    assert [m["content"] == ex.CLEARED for m in tools] == [True, True, True, False, False]
    assert [m["tool_call_id"] for m in tools] == [f"call_{k}" for k in range(5)], "keep every call/result pair"
    assert len(out) == len(msgs) and [m["role"] for m in out] == [m["role"] for m in msgs]
    saved = sum(_tokens(a) - _tokens(b) for a, b in zip(msgs, out))
    assert info == {"cleared_tool_uses": 3, "cleared_input_tokens": saved} and saved > 0
    out[2]["tool_calls"][0]["id"] = "mutated"
    assert msgs[2]["tool_calls"][0]["id"] == "call_0", "the output must not share nested objects with the input"


def test_clear_tool_results_exclude_tools_and_keep_counts_every_tool():
    msgs = _transcript(["search", "search", "search", "memory"])
    out, info = ex.clear_tool_results(msgs, _tokens, trigger=10, keep=2, exclude_tools=("memory",))
    cleared = [m["content"] == ex.CLEARED for m in out if m["role"] == "tool"]
    assert cleared == [True, True, False, False], "keep=2 protects the last two results, whatever their tool"
    msgs2 = _transcript(["memory", "search", "search", "search"])
    out2, info2 = ex.clear_tool_results(msgs2, _tokens, trigger=10, keep=1, exclude_tools=("memory",))
    assert [m["content"] == ex.CLEARED for m in out2 if m["role"] == "tool"] == [False, True, True, False]
    assert info2["cleared_tool_uses"] == 2


def test_clear_tool_results_clear_at_least_and_short_results():
    msgs = _transcript(["search"] * 3, words=20)
    msgs[3]["content"] = "ok"  # shorter than the placeholder: clearing it would ADD tokens
    one = _tokens(msgs[5]) - _tokens({**msgs[5], "content": ex.CLEARED})
    out, info = ex.clear_tool_results(msgs, _tokens, trigger=10, keep=1)
    assert out[3]["content"] == "ok" and out[5]["content"] == ex.CLEARED
    assert info == {"cleared_tool_uses": 1, "cleared_input_tokens": one}
    same, none = ex.clear_tool_results(msgs, _tokens, trigger=10, keep=1, clear_at_least=one + 1)
    assert same == msgs and none == {"cleared_tool_uses": 0, "cleared_input_tokens": 0}, \
        "below clear_at_least, keep the prompt cache: change nothing"
    assert same is not msgs and all(a is not b for a, b in zip(same, msgs)), "a new list of deep copies, always"
    exact, info_exact = ex.clear_tool_results(msgs, _tokens, trigger=10, keep=1, clear_at_least=one)
    assert info_exact == info and exact == out, "clearing exactly clear_at_least tokens is enough"
    again, info3 = ex.clear_tool_results(out, _tokens, trigger=10, keep=1)
    assert again == out and info3["cleared_tool_uses"] == 0, "already-cleared results are not cleared twice"
    with pytest.raises(ValueError):
        ex.clear_tool_results(msgs, _tokens, trigger=10, keep=-1)


# ===========================================================================
# Exercise 9: MCPServer and serve_stdio
# ===========================================================================
VERSION = "2026-07-28"
META = {"io.modelcontextprotocol/protocolVersion": VERSION,
        "io.modelcontextprotocol/clientCapabilities": {}}
SERVER_INFO = "io.modelcontextprotocol/serverInfo"


def _div(a, b):
    return a / b


def _server(n_tools: int = 0, page_size: int = 50, instructions=None):
    tools = [
        ex.Tool("divide", "Divide a by b.", {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                                             "required": ["a", "b"], "additionalProperties": False}, _div),
        ex.Tool("stats", "Word stats.", {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                lambda text: {"words": len(text.split()), "chars": len(text)}),
        ex.Tool("echo", "Echo text.", {"type": "object", "properties": {"text": {"type": "string"}}}, lambda text="": text),
    ]
    tools += [ex.Tool(f"t{k}", f"Tool {k}.", {"type": "object", "additionalProperties": False}, lambda: "ok")
              for k in range(n_tools)]
    return ex.MCPServer("w21-test", "0.1.0", tools, instructions=instructions, page_size=page_size)


def _send(server, msg) -> Any:
    out = server.handle(msg if isinstance(msg, str) else json.dumps(msg))
    if out is None:
        return None
    assert isinstance(out, str) and "\n" not in out and "\r" not in out, "one response = one line"
    return json.loads(out)


def _rpc(server, method, params=None, id=1, meta=True):
    p = dict(params or {})
    if meta:
        p["_meta"] = dict(META)
    return _send(server, {"jsonrpc": "2.0", "id": id, "method": method, "params": p})


def test_mcp_server_discover():
    r = _rpc(_server(instructions="Search before you open."), "server/discover", id=7)
    assert r["jsonrpc"] == "2.0" and r["id"] == 7 and "error" not in r
    res = r["result"]
    assert res["resultType"] == "complete" and res["supportedVersions"] == [VERSION]
    assert res["capabilities"] == {"tools": {}} and res["instructions"] == "Search before you open."
    assert res["ttlMs"] == 300_000 and res["cacheScope"] == "public"
    assert res["_meta"][SERVER_INFO] == {"name": "w21-test", "version": "0.1.0"}
    assert "instructions" not in _rpc(_server(), "server/discover")["result"]


def test_mcp_server_tools_list_pages_in_a_stable_order():
    s = _server(n_tools=4, page_size=3)  # 7 tools -> pages of 3, 3, 1
    names, cursor, pages = [], None, 0
    while True:
        r = _rpc(s, "tools/list", {} if cursor is None else {"cursor": cursor})["result"]
        assert r["resultType"] == "complete" and r["ttlMs"] == 300_000 and r["cacheScope"] == "public"
        assert all(set(t) == {"name", "description", "inputSchema"} for t in r["tools"])
        names += [t["name"] for t in r["tools"]]
        pages += 1
        cursor = r.get("nextCursor")
        if cursor is None:
            break
        assert isinstance(cursor, str)
    assert pages == 3 and names == ["divide", "stats", "echo", "t0", "t1", "t2", "t3"]
    first = s.handle(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": META}}))
    assert first == s.handle(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": META}})), \
        "tools/list must be byte-identical across calls (client caches, LLM prompt caches)"
    assert "nextCursor" not in _rpc(_server(), "tools/list")["result"]
    for bad in ["not-a-cursor", 3, "eyJvZmZzZXQiOiA5OX0="]:  # the last one decodes to {"offset": 99}
        assert _rpc(s, "tools/list", {"cursor": bad})["error"]["code"] == -32602


def test_mcp_server_tools_call_success():
    s = _server()
    r = _rpc(s, "tools/call", {"name": "divide", "arguments": {"a": 1, "b": 4}}, id="req-a")
    assert r["id"] == "req-a"
    res = r["result"]
    assert res["isError"] is False and res["resultType"] == "complete"
    assert res["content"] == [{"type": "text", "text": "0.25"}] and "structuredContent" in res
    assert res["_meta"][SERVER_INFO]["name"] == "w21-test"
    st = _rpc(s, "tools/call", {"name": "stats", "arguments": {"text": "a b c"}})["result"]
    assert st["structuredContent"] == {"words": 3, "chars": 5} and json.loads(st["content"][0]["text"]) == st["structuredContent"]
    echo = _rpc(s, "tools/call", {"name": "echo"})["result"]
    assert echo["content"][0]["text"] == "" and "structuredContent" not in echo, "arguments default to {}"


def test_mcp_server_tool_failures_are_results_not_protocol_errors():
    s = _server()
    bad = _rpc(s, "tools/call", {"name": "divide", "arguments": {"a": "1"}})
    assert "error" not in bad and bad["result"]["isError"] is True
    text = bad["result"]["content"][0]["text"]
    assert "$.a" in text and "$.b" in text, "the model needs every validation error to fix its call"
    boom = _rpc(s, "tools/call", {"name": "divide", "arguments": {"a": 1, "b": 0}})["result"]
    assert boom["isError"] is True and boom["content"][0]["text"].startswith("ZeroDivisionError:")
    unknown = _rpc(s, "tools/call", {"name": "delete_everything", "arguments": {}})
    assert unknown["error"]["code"] == -32602 and "delete_everything" in unknown["error"]["message"]
    for params in [{"name": 3}, {"name": "divide", "arguments": [1, 2]}, {}]:
        assert _rpc(s, "tools/call", params)["error"]["code"] == -32602


def test_mcp_server_requires_meta_on_every_request():
    s = _server()
    assert _rpc(s, "tools/list", meta=False)["error"]["code"] == -32602
    no_caps = {"_meta": {"io.modelcontextprotocol/protocolVersion": VERSION}}
    assert _send(s, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": no_caps})["error"]["code"] == -32602
    old = {"_meta": {**META, "io.modelcontextprotocol/protocolVersion": "2025-11-25"}}
    e = _send(s, {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": old})["error"]
    assert e["code"] == -32022 and e["data"] == {"supported": [VERSION], "requested": "2025-11-25"}
    init = _send(s, {"jsonrpc": "2.0", "id": 4, "method": "initialize",
                     "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "old"}}})
    assert init["id"] == 4 and init["error"]["code"] == -32022 and init["error"]["data"]["requested"] == "2025-06-18"
    bad_type = {"_meta": {**META, "io.modelcontextprotocol/protocolVersion": 20260728}}
    assert _send(s, {"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": bad_type})["error"]["code"] == -32602


def test_mcp_server_json_rpc_edge_cases():
    s = _server()
    r = _send(s, '{"jsonrpc": "2.0", "id": 1, "method": ')
    assert r["error"]["code"] == -32700 and r["id"] is None
    r = _send(s, json.dumps([{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": META}}]))
    assert r["error"]["code"] == -32600 and r["id"] is None, "batches were removed from MCP"
    assert _send(s, {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}) is None
    assert _send(s, {"jsonrpc": "2.0", "method": "no/such/thing"}) is None, "never answer a notification"
    for bad_id in [None, 1.5, True, [1]]:
        r = _send(s, {"jsonrpc": "2.0", "id": bad_id, "method": "tools/list", "params": {"_meta": META}})
        assert r["error"]["code"] == -32600 and r["id"] is None
    r = _send(s, {"jsonrpc": "1.0", "id": 9, "method": "tools/list", "params": {"_meta": META}})
    assert r["error"]["code"] == -32600 and r["id"] == 9
    assert _send(s, {"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": [1]})["error"]["code"] == -32602
    r = _rpc(s, "resources/list", id=11)
    assert r["error"]["code"] == -32601 and r["id"] == 11


def test_mcp_server_output_is_one_ascii_line_and_bugs_become_internal_errors():
    weird = ex.Tool("weird", "Returns awkward text.", {"type": "object"}, lambda: "line1\nline2 line3 é")
    broken = ex.Tool("broken", "Its schema uses a keyword the validator refuses.", {"anyOf": [{"type": "object"}]}, lambda: "x")
    s = ex.MCPServer("w21-test", "0.1.0", [weird, broken])
    raw = s.handle(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "weird", "_meta": META}}))
    assert raw.isascii() and len(raw.splitlines()) == 1, "escape newlines and U+2028 so the stdio framing survives"
    assert json.loads(raw)["result"]["content"][0]["text"] == "line1\nline2 line3 é"
    r = _rpc(s, "tools/call", {"name": "broken", "arguments": {}}, id=42)
    assert r["id"] == 42 and r["error"]["code"] == -32603, "a server bug is -32603 with the id echoed, not a crash"
    with pytest.raises(ValueError):
        ex.MCPServer("x", "1", [weird, weird])


class _CountingIO(io.StringIO):
    flushes = 0

    def flush(self):
        self.flushes += 1
        super().flush()


def test_serve_stdio_one_line_per_response():
    s = _server()
    lines = [json.dumps({"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": META}}),
             "   ",
             json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}}),
             json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                         "params": {"name": "divide", "arguments": {"a": 3, "b": 2}, "_meta": META}})]
    out = _CountingIO()
    ex.serve_stdio(s, io.StringIO("\n".join(lines) + "\n"), out)
    got = out.getvalue()
    assert got.endswith("\n") and len(got.splitlines()) == 2, "blank lines and notifications produce no output"
    first, second = (json.loads(x) for x in got.splitlines())
    assert first["id"] == 1 and second["id"] == 2 and second["result"]["content"][0]["text"] == "1.5"
    assert out.flushes >= 2, "flush after every response: the client is blocked waiting for it"


# ===========================================================================
# Debug drill D1: parallel tool calls
# ===========================================================================
POP = {"Paris": 2_100_000, "Lyon": 520_000, "Nice": 340_000}


def _calls(cities):
    return [{"id": f"call_{c}", "type": "function",
             "function": {"name": "population", "arguments": json.dumps({"city": c})}} for c in cities]


def test_parallel_tools_results_stay_with_their_call_ids():
    done = {c: threading.Event() for c in POP}
    after = {"Paris": "Lyon", "Lyon": "Nice", "Nice": None}  # force completion order Nice, Lyon, Paris

    def population(city):
        if after[city]:
            done[after[city]].wait(timeout=2.0)
        done[city].set()
        return {"population": POP[city]}

    msgs = dbg_par.run_tool_calls(_calls(POP), {"population": population})
    assert [m["tool_call_id"] for m in msgs] == ["call_Paris", "call_Lyon", "call_Nice"]
    for m in msgs:
        city = m["tool_call_id"][5:]
        assert json.loads(m["content"]) == {"population": POP[city]}, f"{city} got another call's result"


def test_parallel_tools_runs_concurrently_and_keeps_errors_in_place():
    release = threading.Event()

    def population(city):
        if city == "Paris":
            release.wait(timeout=2.0)  # slow first call
            return {"population": POP[city]}
        release.set()
        raise KeyError(city)  # the fast second call fails

    t0 = time.perf_counter()
    msgs = dbg_par.run_tool_calls(_calls(["Paris", "Atlantis"]), {"population": population})
    assert time.perf_counter() - t0 < 1.5, "the calls must run concurrently"
    assert json.loads(msgs[0]["content"]) == {"population": POP["Paris"]}
    assert msgs[1]["tool_call_id"] == "call_Atlantis" and msgs[1]["content"].startswith("Error: KeyError")


# ===========================================================================
# Debug drill D2: prompt caching
# ===========================================================================
SYSTEM = " ".join(["You are a careful research agent. Cite the page you used."] * 20)
TOOLS = [{"name": "search", "description": " ".join(["Search the wiki."] * 30)},
         {"name": "open_page", "description": " ".join(["Open one page by its exact title."] * 10)}]
TURNS = [{"role": "assistant" if i % 2 else "tool", "content": f"step {i} " + "lorem ipsum dolor " * (10 + i)}
         for i in range(14)]
START = dt.datetime(2026, 12, 8, 9, 0, 0)


def test_prompt_cache_hits_after_the_first_step():
    usage = dbg_cache.run(SYSTEM, TOOLS, TURNS, START)
    total = sum(u for u, _ in usage[1:])
    cached = sum(c for _, c in usage[1:])
    assert cached / total >= 0.75, f"only {cached / total:.0%} of input tokens were cache reads on steps 2+"


def test_prompt_cache_keeps_the_time_and_an_append_only_prefix():
    for t in range(1, len(TURNS)):
        now, later = START + dt.timedelta(seconds=7 * t), START + dt.timedelta(seconds=7 * (t + 1))
        a = dbg_cache.render(SYSTEM, TOOLS, TURNS[:t], now)
        b = dbg_cache.render(SYSTEM, TOOLS, TURNS[: t + 1], later)
        assert f"{now:%Y-%m-%d %H:%M:%S}" in a, "the model still needs the current time, to the second"
        assert SYSTEM in a and json.dumps(TOOLS, sort_keys=True) in a and all(m["content"] in a for m in TURNS[:t])
        ta, tb = dbg_cache.tokenize(a), dbg_cache.tokenize(b)
        common = next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
        assert common >= len(ta) - 4, f"step {t + 1} shares only {common} of {len(ta)} prefix tokens with step {t}"
