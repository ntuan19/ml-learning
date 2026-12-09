"""Week 21 exercises: agents, tool use, MCP, context engineering. (SOLUTIONS)

Implement each function, then grade yourself:

    pytest weeks/w21 -q                  # all tests (exercises + debug drills)
    pytest weeks/w21 -k validate_args    # one exercise
    python check.py weeks/w21            # the gate

Rules: the standard library, NumPy and PyTorch only. No agent framework, no MCP
SDK, no jsonschema package: you are building the pieces those libraries hide.
Read the docstring first: it states types, the source equation and the
constraints. The exercises get harder as the numbers go up.
Lecture notes: weeks/w21/notes.md. Paper guides: papers/react.md, papers/toolformer.md.
"""

import ast
import base64
import binascii
import copy
import inspect
import json
import math
import operator
import re
import types
import typing
from dataclasses import dataclass
from typing import Any, Callable, Sequence, TextIO

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Given: a tool is a name, a description, a JSON Schema for its input, and code
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]  # called as fn(**arguments); returns str (anything else is json.dumps-ed)


# ---------------------------------------------------------------------------
# Exercise 1: pass^k, the reliability metric of tau-bench (Yao et al. 2024, §3)
# ---------------------------------------------------------------------------
def pass_hat_k(n, c, k: int) -> np.ndarray:
    """Unbiased estimate of pass^k from n trials of which c succeeded.

    pass^k = C(c, k) / C(n, k): the probability that k trials drawn WITHOUT
    replacement from the n you ran are ALL successes. pass@k (Week 22) asks
    "did at least one of k work?"; pass^k asks "did all k work?", which is what
    a user who meets the agent k times experiences.

    Args:
        n: int or int array, trials run per task.
        c: int or int array (broadcastable with n), successful trials per task.
        k: int, 1 <= k <= n for every task. Raise ValueError if k < 1, any
            n < k, or any c outside [0, n].
    Returns:
        float64 array of the broadcast shape of (n, c) (0-d for scalar inputs),
        one estimate per task. Average it yourself for the benchmark score.
    Constraints:
        No Python loop over tasks. Must not overflow for n = 2000: never build
        C(n, k) as a float. Exactly 0.0 whenever c < k. (c / n) ** k is a
        different (biased) quantity: don't use it.
    Notes: notes.md §7.
    """
    n = np.asarray(n, dtype=np.int64)
    c = np.asarray(c, dtype=np.int64)
    if k < 1 or np.any(n < k) or np.any(c < 0) or np.any(c > n):
        raise ValueError("need 1 <= k <= n and 0 <= c <= n")
    n, c = np.broadcast_arrays(n, c)
    i = np.arange(k).reshape((k,) + (1,) * n.ndim)
    # C(c,k)/C(n,k) = prod_{i<k} (c-i)/(n-i): a product of numbers in [0, 1],
    # so it never overflows; a zero factor appears whenever c < k.
    factors = np.clip(c - i, 0, None) / (n - i)
    return np.prod(factors, axis=0).astype(np.float64)


# ---------------------------------------------------------------------------
# Exercise 2: parse one ReAct step (Yao et al. 2022, §3.1 and Appendix C)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReActStep:
    thought: str
    action: str  # "search", "lookup" or "finish"
    argument: str


REACT_ACTIONS = ("search", "lookup", "finish")
_LABEL = re.compile(r"^[ \t]*(thought|action|observation)(?:[ \t]+\d+)?[ \t]*:", re.I | re.M)
_CALL = re.compile(r"^\s*([A-Za-z_]+)\s*\[(.*)\]")


def parse_react_step(text: str) -> ReActStep:
    """Parse one model completion in the ReAct HotpotQA format into a ReActStep.

    The prompt ends with "Thought 3:" and the model continues, so `text` looks like
    " I need to search X.\\nAction 3: Search[X]\\nObservation 3: <hallucinated>..."
    or, with the label repeated, "Thought 3: ...\\nAction 3: Search[X]".

    Rules:
        - Labels are "Thought", "Action", "Observation" at the start of a line
          (leading spaces allowed), optionally followed by a step number, then ":".
          Labels are case-insensitive.
        - Everything from the first Observation label on is discarded: the model
          invented it, the environment did not return it.
        - The thought is the text before the first Action label, minus a leading
          Thought label if there is one, with surrounding whitespace stripped
          (internal newlines are kept). It may be "" (Act-only prompting).
        - The action is the FIRST Action label's line: Name[argument]. The name is
          case-insensitive and returned lower-case; it must be one of
          REACT_ACTIONS. The argument runs to the LAST "]" on that line (titles can
          contain brackets) and is stripped.
    Raises:
        ValueError if there is no Action line, the line is not Name[...], the name
        is unknown, or the argument is empty.
    Paper: papers/react.md. Notes: notes.md §2.
    """
    obs = next((m for m in _LABEL.finditer(text) if m.group(1).lower() == "observation"), None)
    if obs is not None:
        text = text[: obs.start()]  # drop the hallucinated observation and all after it
    act = next((m for m in _LABEL.finditer(text) if m.group(1).lower() == "action"), None)
    if act is None:
        raise ValueError("no Action line")
    before = text[: act.start()]
    first = _LABEL.match(before)
    if first is not None and first.group(1).lower() == "thought":
        before = before[first.end():]
    line = text[act.end():].split("\n", 1)[0]
    call = _CALL.match(line)  # greedy (.*) then "]": the argument ends at the last "]"
    if call is None:
        raise ValueError(f"action is not Name[argument]: {line!r}")
    name, arg = call.group(1).lower(), call.group(2).strip()
    if name not in REACT_ACTIONS:
        raise ValueError(f"unknown action {name!r}")
    if not arg:
        raise ValueError("empty argument")
    return ReActStep(thought=before.strip(), action=name, argument=arg)


# ---------------------------------------------------------------------------
# Exercise 3: what an agent loop costs, with and without prompt caching
# ---------------------------------------------------------------------------
def loop_cost(
    prefix_tokens: int,
    steps: Sequence[tuple[int, int]],
    price_in: float,
    price_out: float,
    cache: tuple[float, float] | None = None,
) -> dict:
    """Tokens and dollars for one agent run that re-sends the whole transcript each step.

    Step t (1-based) sends I_t input tokens and generates out_t tokens, then the
    tool returns obs_t tokens that join the transcript:

        I_1 = P,   I_t = P + sum_{s < t} (out_s + obs_s)

    (the last step's obs is never sent). With constant out = a and obs = o over
    N steps, sum_t I_t = N P + (a + o) N (N - 1) / 2: quadratic in N.

    Args:
        prefix_tokens: P, the system prompt + tool definitions + question.
        steps: N >= 1 pairs (out_t, obs_t) of non-negative ints.
        price_in, price_out: dollars per million input / output tokens.
        cache: None, or (write_mult, read_mult) for prompt caching, for example
            (1.25, 0.1). Model: each request puts a cache breakpoint at the end of
            its input. Step 1 writes I_1 tokens at write_mult x price_in. Step t > 1
            reads the I_{t-1} tokens cached by the previous step at read_mult and
            writes the new I_t - I_{t-1} tokens at write_mult. Output is never cached.
    Returns:
        {"input_per_step": [I_1, ..., I_N] (ints), "input_tokens": sum I_t,
         "output_tokens": sum out_t, "cost_usd": float}
    Raises:
        ValueError on empty steps or any negative count.
    Notes: notes.md §5.
    """
    if not steps or prefix_tokens < 0 or any(o < 0 or b < 0 for o, b in steps):
        raise ValueError("need at least one step and non-negative token counts")
    inputs, I = [], int(prefix_tokens)
    for out, obs in steps:
        inputs.append(I)
        I += out + obs  # the reply and the observation both join the transcript
    output = sum(out for out, _ in steps)
    if cache is None:
        billed_in = float(sum(inputs))
    else:
        w, r = cache
        billed_in = w * inputs[0]
        for prev, cur in zip(inputs, inputs[1:]):
            billed_in += r * prev + w * (cur - prev)  # read the old prefix, write the new tail
    cost = (billed_in * price_in + output * price_out) / 1e6
    return {"input_per_step": inputs, "input_tokens": sum(inputs), "output_tokens": output, "cost_usd": cost}


# ---------------------------------------------------------------------------
# Exercise 4: a calculator tool that is safe to hand to a model
# ---------------------------------------------------------------------------
MAX_EXPR_CHARS = 200
MAX_INT_BITS = 4096
CALC_FUNCTIONS = {"sqrt": math.sqrt, "log": math.log, "exp": math.exp, "abs": abs}
CALC_CONSTANTS = {"pi": math.pi, "e": math.e}
_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _checked(v: Any) -> int | float:
    # every intermediate result passes through here, so no step can blow up memory or go inf/complex
    if isinstance(v, int) and not isinstance(v, bool):
        if v.bit_length() > MAX_INT_BITS:
            raise ValueError(f"integer result has more than {MAX_INT_BITS} bits")
        return v
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("result is not finite")
        return v
    raise ValueError(f"result of type {type(v).__name__} is not a real number")


def _calc(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):  # True, "abc", 1j, None, b"", ...
            raise ValueError(f"literal {v!r} is not allowed")
        return _checked(v)
    if isinstance(node, ast.Name):
        if node.id in CALC_CONSTANTS:
            return CALC_CONSTANTS[node.id]
        raise ValueError(f"name {node.id!r} is not allowed")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _checked(_UNARY[type(node.op)](_calc(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        a, b = _calc(node.left), _calc(node.right)
        if isinstance(node.op, ast.Pow) and isinstance(a, int) and isinstance(b, int) and b > 0 and abs(a) > 1:
            # refuse BEFORE computing: 10**10**6 is cheap to write and expensive to evaluate
            if b * math.log2(abs(a)) > MAX_INT_BITS:
                raise ValueError(f"power would exceed {MAX_INT_BITS} bits")
        return _checked(_BINOPS[type(node.op)](a, b))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CALC_FUNCTIONS
            and len(node.args) == 1 and not node.keywords and not isinstance(node.args[0], ast.Starred)):
        return _checked(CALC_FUNCTIONS[node.func.id](_calc(node.args[0])))
    raise ValueError(f"{type(node).__name__} is not allowed")  # Attribute, Subscript, Lambda, Compare, ...


def safe_calculator(expr: str) -> int | float:
    """Evaluate an arithmetic expression from a model, without ever running its code.

    This is the Calculator tool of Toolformer (§3) and of most agent demos. The
    input is untrusted: a prompt-injected document can make the model send
    "__import__('os').system('...')", so eval() is never acceptable. Parse with
    ast.parse(expr, mode="eval") and walk the tree, allowing ONLY:
        - int and float literals (not bool, str, bytes, complex, None),
        - the names in CALC_CONSTANTS (pi, e),
        - unary + and -, binary + - * / // % **, parentheses,
        - calls f(x) of a function in CALC_FUNCTIONS with exactly one positional
          argument (no keywords, no *args).
    Everything else (attributes, subscripts, other names and calls, lambdas,
    comparisons, conditionals, comprehensions, walrus...) raises ValueError.

    Resource limits, because the model (or an attacker) controls the input:
        - len(expr) > MAX_EXPR_CHARS -> ValueError.
        - int ** int with exponent b > 0 and |base| > 1 whose result would need
          more than MAX_INT_BITS bits (b * log2|base| > MAX_INT_BITS) -> ValueError
          BEFORE computing it.
        - any intermediate int with more than MAX_INT_BITS bits, any non-finite
          float, any complex result (for example (-8) ** 0.5) -> ValueError.
        - ZeroDivisionError, OverflowError and math domain errors -> ValueError.

    Returns: the value with Python semantics (int stays int: "7 // 2" is 3,
        "2 ** -1" is 0.5, "-2 ** 2" is -4).
    Raises: ValueError for every rejected or failing input, never anything else,
        so the agent can return the message to the model as an observation.
    Notes: notes.md §3 and §8.
    """
    if not isinstance(expr, str) or len(expr) > MAX_EXPR_CHARS:
        raise ValueError(f"expression must be a string of at most {MAX_EXPR_CHARS} characters")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"not an arithmetic expression: {e.msg}") from None
    try:
        return _calc(tree.body)
    except (ZeroDivisionError, OverflowError) as e:
        raise ValueError(f"{type(e).__name__}: {e}") from None
    except RecursionError:
        raise ValueError("expression is nested too deeply") from None


# ---------------------------------------------------------------------------
# Exercise 5: a tool definition from a type-hinted Python function
# ---------------------------------------------------------------------------
TOOL_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")  # MCP 2026-07-28 tool names: a SHOULD, enforced here
_PRIMITIVE = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _type_schema(t: Any) -> dict:
    if t in _PRIMITIVE:  # a dict lookup, not issubclass: bool must not become "integer"
        return {"type": _PRIMITIVE[t]}
    origin, args = typing.get_origin(t), typing.get_args(t)
    if t is list or origin is list:
        return {"type": "array", "items": _type_schema(args[0])} if args else {"type": "array"}
    if t is dict or origin is dict:
        if not args:
            return {"type": "object"}
        if args[0] is not str:
            raise TypeError("dict keys must be str: JSON object keys are strings")
        return {"type": "object", "additionalProperties": _type_schema(args[1])}
    if origin is typing.Literal:
        return {"enum": list(args)}
    if origin in (typing.Union, types.UnionType):
        rest = [a for a in args if a is not type(None)]
        if len(args) == 2 and len(rest) == 1:  # Optional[T] / T | None
            inner = _type_schema(rest[0])
            if isinstance(inner.get("type"), str):
                return {**inner, "type": [inner["type"], "null"]}
            if "enum" in inner:
                return {**inner, "enum": inner["enum"] + [None]}
        raise TypeError(f"unsupported union {t!r}")
    raise TypeError(f"unsupported parameter type {t!r}")


def _parse_docstring(fn: Callable) -> tuple[str, dict[str, str]]:
    lines = (inspect.getdoc(fn) or "").splitlines()
    summary: list[str] = []
    for ln in lines:
        if not ln.strip() or ln.strip() == "Args:":
            break
        summary.append(ln.strip())
    params: dict[str, str] = {}
    entry = re.compile(r"^(\s*)([A-Za-z_]\w*)\s*(?:\([^)]*\))?\s*:\s*(.*)$")
    args_indent = None
    current, current_indent = None, None
    for ln in lines:
        indent = len(ln) - len(ln.lstrip())
        if args_indent is None:
            if ln.strip() == "Args:":
                args_indent = indent
            continue
        if not ln.strip() or indent <= args_indent:
            break  # the section ends at a blank line or a dedent
        if current is not None and indent > current_indent:
            params[current] += " " + ln.strip()  # continuation line
            continue
        m = entry.match(ln)
        if m:
            current, current_indent = m.group(2), len(m.group(1))
            params[current] = m.group(3).strip()
    return " ".join(summary), params


def function_to_tool(fn: Callable, name: str | None = None, description: str | None = None) -> "Tool":
    """Build an MCP Tool (name, description, inputSchema, fn) from a Python function.

    This is what the @tool decorators of MCP SDKs and agent frameworks do. The
    schema is what the model reads, so it must be exact and deterministic.

    Rules:
        - name: `name` or fn.__name__; must match TOOL_NAME (1-128 characters of
          A-Z a-z 0-9 _ . -), else ValueError.
        - description: `description` if given, else the docstring's summary: the
          lines of inspect.getdoc(fn) before the first blank line or "Args:" line,
          each stripped, joined with one space ("" without a docstring).
        - Parameter descriptions come from a Google-style "Args:" section: entries
          "name: text" or "name (type): text" indented more than "Args:"; a line
          indented more than its entry continues it (join with one space); the
          section ends at a blank line or a line indented no more than "Args:".
        - Types come from typing.get_type_hints(fn) (string annotations, as under
          `from __future__ import annotations`, must work):
              str -> {"type": "string"}, int -> "integer", float -> "number",
              bool -> "boolean" (NOT integer, although bool subclasses int),
              list -> {"type": "array"}, list[T] -> {"type": "array", "items": S(T)},
              dict -> {"type": "object"}, dict[str, T] -> {"type": "object",
                  "additionalProperties": S(T)} (non-str keys -> TypeError),
              Literal[a, b] -> {"enum": [a, b]},
              Optional[T] or T | None -> S(T) with "type" t replaced by [t, "null"]
                  (or None appended to "enum"); other unions -> TypeError.
              Anything else (Any, tuple, set, a class...) -> TypeError.
        - Each property is S(T) plus "description" (when the Args section has one)
          and "default" (when the parameter has a default; it must be
          JSON-serializable, else TypeError).
        - Missing annotations, *args, **kwargs and positional-only parameters ->
          TypeError (MCP calls fn(**arguments)). The return annotation is ignored.
        - inputSchema = {"type": "object", "properties": {...in signature order},
          "required": [params without a default, in signature order] (omit the key
          when empty), "additionalProperties": False}. A function without
          parameters gets exactly {"type": "object", "additionalProperties": False},
          the form the MCP spec recommends.
    Returns: Tool(name, description, input_schema, fn) with fn the original function.
    Notes: notes.md §3.
    """
    tool_name = fn.__name__ if name is None else name
    if not isinstance(tool_name, str) or not TOOL_NAME.match(tool_name):
        raise ValueError(f"invalid tool name {tool_name!r}")
    summary, param_docs = _parse_docstring(fn)
    try:
        hints = typing.get_type_hints(fn)
    except NameError as e:
        raise TypeError(f"cannot resolve annotations: {e}") from None
    props: dict[str, dict] = {}
    required: list[str] = []
    for p in inspect.signature(fn).parameters.values():
        if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
            raise TypeError(f"parameter {p.name!r}: only named parameters can be tool arguments")
        if p.name not in hints:
            raise TypeError(f"parameter {p.name!r} has no type annotation")
        prop = _type_schema(hints[p.name])
        if p.name in param_docs:
            prop["description"] = param_docs[p.name]
        if p.default is p.empty:
            required.append(p.name)
        else:
            try:
                json.dumps(p.default)
            except (TypeError, ValueError):
                raise TypeError(f"default of {p.name!r} is not JSON-serializable") from None
            prop["default"] = p.default
        props[p.name] = prop
    if not props:
        schema = {"type": "object", "additionalProperties": False}
    else:
        schema = {"type": "object", "properties": props}
        if required:
            schema["required"] = required
        schema["additionalProperties"] = False  # the model must not invent arguments
    return Tool(tool_name, summary if description is None else description, schema, fn)


# ---------------------------------------------------------------------------
# Exercise 6: validate tool arguments against a JSON Schema subset (2020-12)
# ---------------------------------------------------------------------------
_TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")
_SUPPORTED = {
    "type", "properties", "required", "additionalProperties", "enum", "const",
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "minLength", "maxLength", "pattern", "items", "minItems", "maxItems",
}
_ANNOTATIONS = {
    "title", "description", "default", "examples", "$schema", "$comment",
    "format", "deprecated", "readOnly", "writeOnly",
}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _has_type(v: Any, t: str) -> bool:
    if t == "null":
        return v is None
    if t == "boolean":
        return isinstance(v, bool)
    if t == "integer":  # JSON has one number type: 1.0 is an integer, True is not
        return (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and v.is_integer())
    if t == "number":
        return _is_number(v)
    if t == "string":
        return isinstance(v, str)
    if t == "array":
        return isinstance(v, list)
    return isinstance(v, dict)


def _json_type(v: Any) -> str:
    for t in ("null", "boolean", "integer", "number", "string", "array", "object"):
        if _has_type(v, t):
            return t
    return type(v).__name__


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):  # Python says True == 1; JSON doesn't
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_number(a) and _is_number(b):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _validate(schema: Any, v: Any, path: str, errs: list[str]) -> None:
    if schema is True:
        return
    if schema is False:
        errs.append(f"{path}: no value is allowed here")
        return
    if not isinstance(schema, dict):
        raise ValueError(f"schema at {path} is not an object")
    unknown = set(schema) - _SUPPORTED - _ANNOTATIONS
    if unknown:
        raise ValueError(f"unsupported schema keyword(s): {sorted(unknown)}")
    if "type" in schema:
        types = [schema["type"]] if isinstance(schema["type"], str) else list(schema["type"])
        if any(t not in _TYPES for t in types):
            raise ValueError(f"unknown type in {types}")
        if not any(_has_type(v, t) for t in types):
            errs.append(f"{path}: expected {' or '.join(types)}, got {_json_type(v)}")
    if "enum" in schema and not any(_json_equal(v, e) for e in schema["enum"]):
        errs.append(f"{path}: {v!r} is not one of {schema['enum']!r}")
    if "const" in schema and not _json_equal(v, schema["const"]):
        errs.append(f"{path}: must equal {schema['const']!r}")
    if _is_number(v):
        if "minimum" in schema and v < schema["minimum"]:
            errs.append(f"{path}: {v} < minimum {schema['minimum']}")
        if "maximum" in schema and v > schema["maximum"]:
            errs.append(f"{path}: {v} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and v <= schema["exclusiveMinimum"]:
            errs.append(f"{path}: {v} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and v >= schema["exclusiveMaximum"]:
            errs.append(f"{path}: {v} >= exclusiveMaximum {schema['exclusiveMaximum']}")
    if isinstance(v, str):
        if "minLength" in schema and len(v) < schema["minLength"]:
            errs.append(f"{path}: shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(v) > schema["maxLength"]:
            errs.append(f"{path}: longer than maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], v) is None:  # not anchored
            errs.append(f"{path}: does not match pattern {schema['pattern']!r}")
    if isinstance(v, list):
        if "minItems" in schema and len(v) < schema["minItems"]:
            errs.append(f"{path}: fewer than minItems {schema['minItems']}")
        if "maxItems" in schema and len(v) > schema["maxItems"]:
            errs.append(f"{path}: more than maxItems {schema['maxItems']}")
        if "items" in schema:
            for idx, item in enumerate(v):
                _validate(schema["items"], item, f"{path}[{idx}]", errs)
    if isinstance(v, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in v:
                errs.append(f"{path}.{key}: required property is missing")
        for key, item in v.items():
            if key in props:
                _validate(props[key], item, f"{path}.{key}", errs)
            elif "additionalProperties" in schema:
                extra = schema["additionalProperties"]
                if extra is False:
                    errs.append(f"{path}.{key}: additional property is not allowed")
                else:
                    _validate(extra, item, f"{path}.{key}", errs)


def validate_args(schema: dict, instance: Any) -> list[str]:
    """Validate a tool call's arguments against its inputSchema; return ALL errors.

    Supported keywords (JSON Schema 2020-12 semantics): type (a name or a list of
    names among object, array, string, integer, number, boolean, null),
    properties, required, additionalProperties (true, false or a schema), enum,
    const, minimum, maximum, exclusiveMinimum, exclusiveMaximum (numbers, the
    2020-12 form), minLength, maxLength, pattern (re.search: NOT anchored),
    items (one schema for every element), minItems, maxItems. Annotations are
    ignored: title, description, default, examples, $schema, $comment, format,
    deprecated, readOnly, writeOnly. A schema may also be the boolean true/false.

    JSON, not Python, decides types and equality: True is a boolean and never an
    integer or number; 3.0 IS an integer; enum [1] does not accept True.
    Each keyword applies only to its own instance type (minimum ignores strings),
    so one wrong value yields one type error, not a cascade.

    Args:
        schema: the schema dict. instance: the decoded JSON arguments.
    Returns:
        A list of human-readable errors, [] if valid. Each starts with a path and
        ": ". The root is "$", a property is "$.city", an array element
        "$.tags[1]". A missing required property is reported at its own path
        ("$.city: ..."), and so is a forbidden additional property.
    Raises:
        ValueError (never NotImplementedError) for any other keyword, for example
        anyOf, oneOf, allOf, not, $ref, if, prefixItems, patternProperties: a
        validator must refuse a schema it cannot check instead of passing it.
    Notes: notes.md §3.
    """
    errs: list[str] = []
    _validate(schema, instance, "$", errs)
    return errs


# ---------------------------------------------------------------------------
# Exercise 7: Toolformer's filtering loss (Schick et al. 2023, §2 and §4.1)
# ---------------------------------------------------------------------------
def toolformer_weights(n: int) -> torch.Tensor:
    """The weights w_0, ..., w_{n-1} of the Toolformer filtering loss.

    w_t = w~_t / sum_{s in N} w~_s with w~_t = max(0, 1 - 0.2 t)   (§4.1)

    Read N as {0, 1, 2, ...}: the normalizer is 1 + 0.8 + 0.6 + 0.4 + 0.2 = 3,
    so w = [1/3, 4/15, 1/5, 2/15, 1/15, 0, 0, ...]. The normalizer does NOT
    change when fewer than five tokens remain (n < 5 gives a prefix of that list).

    Returns: (n,) float64 tensor. Raise ValueError if n < 1.
    Paper: papers/toolformer.md. Notes: notes.md §6.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    raw = torch.clamp(1.0 - 0.2 * torch.arange(n, dtype=torch.float64), min=0.0)
    norm = sum(max(0.0, 1.0 - 0.2 * s) for s in range(5))  # = 3.0, over all of N
    return raw / norm


def toolformer_loss(lm: Callable[[torch.Tensor], torch.Tensor], z, x, i: int) -> torch.Tensor:
    """L_i(z) = - sum_{j=i}^{n-1} w_{j-i} log p_M(x_j | z, x_{0:j})   (§2, 0-based).

    The prefix z (an API call, possibly with its result) is PREPENDED to the
    whole text x, not inserted at position i (§2, footnote 3: M has never seen
    API calls inside text yet). Tokens before position i are context only.

    Args:
        lm: maps a (1, T) int64 tensor of token ids to (1, T, V) logits, causally
            (logits[0, t] depend only on ids[0, :t+1]).
        z: sequence of int token ids, possibly empty (that is L_i(epsilon)).
        x: sequence of n int token ids.
        i: 0 <= i < n, the position the call would be inserted at.
    Returns:
        0-d float tensor. One forward pass over cat(z, x); token x[j] is scored
        by the logits at position len(z) + j - 1, through log_softmax.
    Raises:
        ValueError if i is outside [0, n) or len(z) + i < 1 (nothing to condition on).
    Paper: papers/toolformer.md. Notes: notes.md §6.
    """
    z = torch.as_tensor(list(z), dtype=torch.long)
    x = torch.as_tensor(list(x), dtype=torch.long)
    n = x.numel()
    if not 0 <= i < n or z.numel() + i < 1:
        raise ValueError("need 0 <= i < len(x) and at least one token of context")
    seq = torch.cat([z, x])[None]
    logp = torch.log_softmax(lm(seq)[0].double(), dim=-1)  # (T, V)
    j = torch.arange(i, n)
    pos = z.numel() + j - 1  # the logits that predict x[j] sit one position earlier
    token_lp = logp[pos, x[j]]
    w = toolformer_weights(n - i)
    return -(w * token_lp).sum()


def toolformer_keep(lm, x, i: int, call_ids, call_result_ids, tau_f: float) -> tuple[bool, float, float]:
    """Keep an API call at position i if it lowers the weighted loss by >= tau_f.

    L+ = L_i(e(c, r))                          (call AND its result as prefix)
    L- = min(L_i(epsilon), L_i(e(c, epsilon)))  (no call, or the call without result)
    keep iff L- - L+ >= tau_f                   (§2, "Filtering API Calls")

    Args:
        lm, x, i: as in toolformer_loss (i >= 1, so L_i(epsilon) is defined).
        call_ids: token ids of e(c, epsilon), the call with an empty result.
        call_result_ids: token ids of e(c, r), the call with its result r.
        tau_f: the filtering threshold.
    Returns:
        (keep, L_plus, L_minus) with the losses as Python floats.
    Paper: papers/toolformer.md. Notes: notes.md §6.
    """
    l_plus = toolformer_loss(lm, call_result_ids, x, i)
    l_minus = torch.minimum(toolformer_loss(lm, [], x, i), toolformer_loss(lm, call_ids, x, i))
    return bool((l_minus - l_plus).item() >= tau_f), float(l_plus), float(l_minus)


# ---------------------------------------------------------------------------
# Exercise 8: context editing, clear old tool results (a model of clear_tool_uses)
# ---------------------------------------------------------------------------
CLEARED = "[tool result cleared to save context]"


def clear_tool_results(
    messages: list[dict],
    count_tokens: Callable[[dict], int],
    trigger: int,
    keep: int = 3,
    clear_at_least: int = 0,
    exclude_tools: Sequence[str] = (),
    placeholder: str = CLEARED,
) -> tuple[list[dict], dict]:
    """Replace old tool results with a placeholder once the transcript is too long.

    A simplified model of the Anthropic API's context-editing strategy
    clear_tool_uses_20250919. Old tool results are the cheapest context to drop:
    the model already acted on them, and the call itself stays in the transcript,
    so the model can re-run it if it needs the data again.

    Messages use the OpenAI-compatible chat format:
        {"role": "assistant", "content": ..., "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{...}"}}]}
        {"role": "tool", "tool_call_id": "call_1", "content": "<result text>"}

    Rules:
        1. total = sum(count_tokens(m) for m in messages). If total <= trigger,
           change nothing.
        2. The last `keep` tool messages (of any tool) are protected.
        3. Every older tool message is cleared (content := placeholder) unless its
           tool's name (found through tool_call_id in the earlier assistant
           tool_calls) is in exclude_tools, it already holds the placeholder, or
           clearing would not lower its count_tokens.
        4. cleared_input_tokens = sum over cleared messages of
           count_tokens(before) - count_tokens(after). If it is < clear_at_least,
           change nothing: clearing invalidates the prompt cache from the first
           cleared message on, so a small saving is not worth it (notes §5).
        5. Never delete or reorder messages and never touch tool_call_id: an API
           rejects a tool result whose call is missing, and the reverse.

    Returns: (new_messages, {"cleared_tool_uses": int, "cleared_input_tokens": int}).
        new_messages is a NEW list of deep copies even when nothing changes;
        `messages` is never modified. The counts are 0 when nothing changes.
    Raises: ValueError if keep < 0 or clear_at_least < 0.
    Notes: notes.md §5.
    """
    if keep < 0 or clear_at_least < 0:
        raise ValueError("keep and clear_at_least must be >= 0")
    nothing = {"cleared_tool_uses": 0, "cleared_input_tokens": 0}
    out = copy.deepcopy(messages)
    if sum(count_tokens(m) for m in out) <= trigger:
        return out, nothing
    tool_name = {c["id"]: c["function"]["name"]  # tool_call_id -> tool name
                 for m in out if m.get("role") == "assistant" for c in (m.get("tool_calls") or [])}
    tool_idx = [i for i, m in enumerate(out) if m.get("role") == "tool"]
    old = tool_idx[: max(0, len(tool_idx) - keep)]  # keep counts every tool, excluded ones too
    n_cleared, saved = 0, 0
    for i in old:
        m = out[i]
        if tool_name.get(m.get("tool_call_id")) in exclude_tools or m.get("content") == placeholder:
            continue
        before = count_tokens(m)
        new = {**m, "content": placeholder}
        after = count_tokens(new)
        if after >= before:
            continue  # a result shorter than the placeholder: clearing would cost tokens
        out[i] = new
        n_cleared, saved = n_cleared + 1, saved + before - after
    if saved < clear_at_least:  # not worth breaking the cache: leave the transcript alone
        return copy.deepcopy(messages), nothing
    return out, {"cleared_tool_uses": n_cleared, "cleared_input_tokens": saved}


# ---------------------------------------------------------------------------
# Exercise 9: an MCP server, protocol revision 2026-07-28 (stateless, stdio)
# ---------------------------------------------------------------------------
PROTOCOL_VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPS = "io.modelcontextprotocol/clientCapabilities"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
UNSUPPORTED_PROTOCOL_VERSION = -32022


class _RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


def _tool_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


class MCPServer:
    """A minimal MCP server for protocol revision 2026-07-28 that exposes tools.

    The constructor and the helpers _dump, _error and _result are given (they
    build the response envelope). Implement `handle`, which maps ONE line of
    input (one JSON-RPC message) to ONE line of output, or None when no response
    is due. `serve_stdio` below wires it to stdin/stdout. Tip: raise _RpcError
    deep inside and turn it into an error response in one place.

    The 2026-07-28 revision is stateless: there is no initialize handshake, and
    EVERY request carries params._meta with the protocol version and the client
    capabilities. Implement exactly these rules, in this order:

    1. Not valid JSON -> error -32700 with "id": null.
    2. Not a JSON object (a batch array, a number...) -> -32600 with "id": null.
    3. No "id" key -> a notification: return None, whatever it contains.
       An "id" that is not a string or an integer (null, float, bool, list) -> -32600, "id": null.
    4. "jsonrpc" != "2.0", or "method" not a string -> -32600 (echo the id).
    5. "params" present but not an object -> -32602.
    6. method "initialize" (a legacy client) -> -32022 with data
       {"supported": SUPPORTED_VERSIONS, "requested": params.get("protocolVersion")}.
       (The spec leaves this code implementation-defined but says the error SHOULD
       name the supported versions; this course fixes it to -32022.)
    7. params._meta not an object, or missing either required key
       (META_VERSION, META_CAPS) -> -32602. A non-string version -> -32602.
       A version not in SUPPORTED_VERSIONS -> -32022 with data
       {"supported": [...], "requested": <version>}.
    8. "server/discover" -> result {"resultType": "complete", "supportedVersions",
       "capabilities": {"tools": {}}, "instructions" (only if set), "ttlMs",
       "cacheScope": "public"}.
    9. "tools/list" -> {"resultType": "complete", "tools": [{"name", "description",
       "inputSchema"}, ...], "ttlMs", "cacheScope": "public"} plus "nextCursor" when
       more pages remain. Order is the constructor's order on every call (clients
       cache it, and the LLM prompt cache depends on it). At most page_size tools
       per page. The cursor is an opaque string you produce; a cursor that is not
       a string or that you did not produce -> -32602.
    10. "tools/call" -> params.name must be a string and params.arguments (default
        {}) an object, else -32602. Unknown tool -> -32602 (a protocol error).
        Arguments that fail validate_args(tool.input_schema, ...) -> a RESULT with
        "isError": true whose text lists the errors. fn raising -> a RESULT with
        "isError": true and text "<ExceptionType>: <message>". Success -> result
        {"resultType": "complete", "content": [{"type": "text", "text": ...}],
        "isError": false}; when fn returns a non-str, the text is json.dumps(value)
        and the result also carries "structuredContent": value. Tool errors are
        results, not protocol errors, so the model can read them and retry.
    11. Any other method -> -32601. An unexpected exception in the server -> -32603.

    Every result also carries "_meta": {META_SERVER_INFO: {"name", "version"}}.
    Responses echo the request id unchanged (1 stays 1, "a" stays "a") and are
    compact JSON on a single line: json.dumps with ensure_ascii=True, so even
    U+2028 in a tool's output can't split the line for a client using splitlines().
    Errors are {"jsonrpc": "2.0", "id": ..., "error": {"code", "message", "data"?}}.
    Notes: notes.md §4. Spec: modelcontextprotocol.io/specification/2026-07-28.
    """

    SUPPORTED_VERSIONS = (PROTOCOL_VERSION,)

    def __init__(self, name: str, version: str, tools: Sequence[Tool], instructions: str | None = None,
                 page_size: int = 50, ttl_ms: int = 300_000):
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise ValueError("tool names must be unique")
        if page_size < 1 or ttl_ms < 0:
            raise ValueError("page_size >= 1 and ttl_ms >= 0")
        self.name, self.version, self.instructions = name, version, instructions
        self.tools = list(tools)
        self.by_name = {t.name: t for t in self.tools}
        self.page_size, self.ttl_ms = page_size, ttl_ms

    # -- helpers ------------------------------------------------------------
    def _dump(self, msg: dict) -> str:
        return json.dumps(msg, separators=(",", ":"), ensure_ascii=True)

    def _error(self, id_: Any, code: int, message: str, data: Any = None) -> str:
        err = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return self._dump({"jsonrpc": "2.0", "id": id_, "error": err})

    def _result(self, id_: Any, result: dict) -> str:
        result = {"resultType": "complete", **result,
                  "_meta": {META_SERVER_INFO: {"name": self.name, "version": self.version}}}
        return self._dump({"jsonrpc": "2.0", "id": id_, "result": result})

    def _cursor(self, offset: int) -> str:
        return base64.urlsafe_b64encode(json.dumps({"offset": offset}).encode()).decode()

    def _offset(self, cursor: Any) -> int:
        try:
            if not isinstance(cursor, str):
                raise ValueError
            offset = json.loads(base64.urlsafe_b64decode(cursor.encode()))["offset"]
            if not isinstance(offset, int) or isinstance(offset, bool) or not 0 < offset < len(self.tools):
                raise ValueError
            return offset
        except (ValueError, KeyError, TypeError, binascii.Error):
            raise _RpcError(INVALID_PARAMS, "Invalid cursor") from None

    # -- methods ------------------------------------------------------------
    def _discover(self, params: dict) -> dict:
        out = {"supportedVersions": list(self.SUPPORTED_VERSIONS), "capabilities": {"tools": {}}}
        if self.instructions:
            out["instructions"] = self.instructions
        return {**out, "ttlMs": self.ttl_ms, "cacheScope": "public"}

    def _list(self, params: dict) -> dict:
        start = self._offset(params["cursor"]) if "cursor" in params else 0
        page = self.tools[start:start + self.page_size]
        out = {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.input_schema} for t in page]}
        if start + self.page_size < len(self.tools):
            out["nextCursor"] = self._cursor(start + self.page_size)
        return {**out, "ttlMs": self.ttl_ms, "cacheScope": "public"}

    def _call(self, params: dict) -> dict:
        name, args = params.get("name"), params.get("arguments", {})
        if not isinstance(name, str):
            raise _RpcError(INVALID_PARAMS, "params.name must be a string")
        if not isinstance(args, dict):
            raise _RpcError(INVALID_PARAMS, "params.arguments must be an object")
        tool = self.by_name.get(name)
        if tool is None:
            raise _RpcError(INVALID_PARAMS, f"Unknown tool: {name}")
        errors = validate_args(tool.input_schema, args)
        if errors:  # input validation failures are tool execution errors (the model can fix them)
            return {"content": [{"type": "text", "text": "Invalid arguments: " + "; ".join(errors)}], "isError": True}
        try:
            value = tool.fn(**args)
            text = _tool_text(value)
        except Exception as e:  # API and business-logic failures: also results, not protocol errors
            return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
        out = {"content": [{"type": "text", "text": text}], "isError": False}
        if not isinstance(value, str):
            out["structuredContent"] = value  # machine-readable copy; the text block is for old clients
        return out

    def handle(self, line: str) -> str | None:
        try:
            msg = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            return self._error(None, PARSE_ERROR, "Parse error")
        if not isinstance(msg, dict):
            return self._error(None, INVALID_REQUEST, "Invalid Request: expected one JSON object")
        if "id" not in msg:
            return None  # a notification never gets a response
        id_ = msg["id"]
        if isinstance(id_, bool) or not isinstance(id_, (str, int)):
            return self._error(None, INVALID_REQUEST, "Invalid Request: id must be a string or an integer")
        try:
            if msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
                raise _RpcError(INVALID_REQUEST, "Invalid Request")
            method, params = msg["method"], msg.get("params", {})
            if not isinstance(params, dict):
                raise _RpcError(INVALID_PARAMS, "params must be an object")
            if method == "initialize":  # legacy handshake: tell the client what we do speak
                raise _RpcError(UNSUPPORTED_PROTOCOL_VERSION, "Unsupported protocol version",
                                {"supported": list(self.SUPPORTED_VERSIONS), "requested": params.get("protocolVersion")})
            meta = params.get("_meta")
            if not isinstance(meta, dict) or META_VERSION not in meta or META_CAPS not in meta:
                raise _RpcError(INVALID_PARAMS, f"params._meta must carry {META_VERSION} and {META_CAPS}")
            requested = meta[META_VERSION]
            if not isinstance(requested, str):
                raise _RpcError(INVALID_PARAMS, "protocol version must be a string")
            if requested not in self.SUPPORTED_VERSIONS:
                raise _RpcError(UNSUPPORTED_PROTOCOL_VERSION, "Unsupported protocol version",
                                {"supported": list(self.SUPPORTED_VERSIONS), "requested": requested})
            handler = {"server/discover": self._discover, "tools/list": self._list, "tools/call": self._call}.get(method)
            if handler is None:
                raise _RpcError(METHOD_NOT_FOUND, "Method not found", {"method": method})
            return self._result(id_, handler(params))
        except _RpcError as e:
            return self._error(id_, e.code, e.message, e.data)
        except Exception as e:  # a bug in the server itself, not in the tool
            return self._error(id_, INTERNAL_ERROR, f"Internal error: {type(e).__name__}")


def serve_stdio(server: MCPServer, stdin: TextIO, stdout: TextIO) -> None:
    """Serve newline-delimited JSON-RPC: one message per input line, one response per output line.

    Skip blank lines. Write each non-None response followed by "\\n" and flush
    at once (the client is waiting). Return when stdin reaches EOF. Never write
    anything else to stdout: logs go to stderr.
    Notes: notes.md §4.
    """
    for line in stdin:
        if not line.strip():
            continue
        out = server.handle(line)
        if out is not None:
            stdout.write(out + "\n")
            stdout.flush()
