# Week 21 · Agents, tool use, MCP, context engineering

> **Phase 6: Applied and production** · ~40 h · [← Week 20](../w20/README.md) · [Week 22 →](../w22/README.md)
> Lecture notes: [notes.md](notes.md) · Build handout: [build/BUILD.md](build/BUILD.md) · Grade yourself: `python check.py weeks/w21`

> 💡 **Big idea:** An agent is a language model in a loop: it asks for a tool, your code runs it, the result goes back into the prompt, and the model decides again. The model only proposes; the harness around it validates, executes, limits and remembers, so almost everything that makes an agent reliable, cheap or safe is ordinary engineering in that harness. Think of a pilot and an air-traffic controller: the pilot flies, but the controller's rules, radio protocol and runway limits decide whether the day goes well.

🎯 **By Sunday you can:**
1. Write the ReAct policy over the augmented action space, trace a two-hop HotpotQA trajectory by hand, and parse a ReAct completion while discarding the observation the model invented (Exercise 2).
2. Implement an MCP server for protocol revision 2026-07-28 over stdio, with tools generated from typed Python functions, that passes all 13 checks of `build/evaluate.py --server`.
3. Derive the cost of an agent loop, $\sum_t I_t = NP + (a+o)N(N-1)/2$, its prompt-cached price $wI_N + r\sum_{t<N}I_t$, and the break-even for clearing old tool results, $S^* = (w-r)A/(rC)$, and confirm each numerically.
4. Derive the Toolformer filter and the unbiased pass^k estimator, and implement both so that the tests pass.
5. Build a HotpotQA research agent whose tools live in your own MCP server and reach support recall@8 ≥ 0.80 and exact match ≥ 0.30 on the first 100 dev questions.
6. Name the three conditions of the lethal trifecta and design a tool set that removes one of them.

## ⏱ Hour budget

| Block | Hours |
|---|---|
| 📺 Lectures (includes the 🏢 MLU AGAPP time-box or its free alternative) | 9 |
| 📖 Reading + 📄 papers + 📝 notes | 6 |
| 🎓 Assignment + 🛠 Build (CMU 11-768 Assignment 1, Parts 1–2: 5 h; build 10 h) | 15 |
| 🧪 Exercises + debug drills | 6 |
| 🔍 Code reading | 2 |
| 🎤 Interview | 2 |
| **Total** | **40** |

## 📺 Watch

| | Resource | What exactly | Time |
|---|---|---|---|
| ⭐ | [CMU 11-768 *AI Agents* (Fall 2026, Neubig and Fried)](https://www.cmu-agents.com/) 🆓, [Lecture 1: What are Agents and How Do They Work?](https://www.youtube.com/watch?v=UwfjzyLnvMg) | The course overview; its listed readings are this week's two papers and the code reading (68 min) | 1.25 h |
| ⭐ | CMU 11-768 [Lecture 2: Tool Use for Language Model Agents](https://www.youtube.com/watch?v=jXChFB4JSyw) 🆓 | What a tool is and how a model calls one; its readings include Toolformer, CodeAct and XGrammar (constrained decoding). Watch before Exercises 4–6 (57 min) | 1 h |
| ⭐ | [Berkeley CS294-196 *LLM Agents* (Fall 2024)](https://llmagents-learning.org/f24) 🆓, [Shunyu Yao: LLM Agents, History and Overview](https://www.youtube.com/watch?v=RM6ZArd2nVc) | The ReAct author on why reasoning and acting belong in one loop, and where the field went next (69 min) | 1.25 h |
| ⭐ | CMU 11-768 [Lecture 3: Long Context Modeling for Agents](https://www.youtube.com/watch?v=AiwCCvFW1uE) 🆓 | Context management for long-running agents: the lecture behind notes §5, Exercises 3 and 8 and Assignment 1 Part 2 (76 min) | 1.5 h |
| | CMU 11-768 [Lecture 4: Memory and Skills for Agents](https://www.youtube.com/watch?v=6zigF2a-2Pw) 🆓 | Skills with progressive disclosure (Assignment 1 Part 1, step 4) and agent memory; its readings include MemGPT and Agent Workflow Memory (75 min) | 1.5 h |
| | 🏢 MLU AGAPP, 2.5 h time-box (see [🏢 Internal](#-internal)). **Free alternative of the same length:** [Berkeley CS294-196 *Agentic AI* (Fall 2025)](https://agenticai-learning.org/f25), [Dawn Song: Agentic AI Safety & Security](https://www.youtube.com/watch?v=CvZDJxd4LKM) (109 min) and [Clay Bavor: Practical Lessons from Deploying Real-World AI Agents](https://www.youtube.com/watch?v=sfJM4LaiYsM) (47 min) | one or the other | 2.5 h |

## 🎓 University assignment

**CMU 11-768 *AI Agents* Assignment 1: Build an Agent Harness (Fall 2026)**, Parts 1–2 this week. [Course site](https://www.cmu-agents.com/) · [Repo and handout](https://github.com/cmu-agents/assignment-1)

```bash
git clone --recurse-submodules https://github.com/cmu-agents/assignment-1 ~/ml-assignments/cmu-11768-a1
cd ~/ml-assignments/cmu-11768-a1 && git checkout 67498d87e36f7b45a2a4ce82d65d1139fb6a51c0
make setup          # uv sync, the chess_app submodule and a source check; needs uv (https://docs.astral.sh/uv/)
uv run pytest tests/test_agent.py tests/test_infrastructure.py tests/test_smoke.py   # gate: Parts 1-2 (offline, free)
make test           # every public test (Modal tests are deselected); tests/test_chess_agent.py is Part 3 and fails until you do it
```

You build a coding agent's harness from TODOs in `src/assignment/agent/`. **Part 1** (Mon–Wed, 2.75 h): build the prompt, write the ReAct loop with a step limit, execute the `execute` and `send_message` tools with malformed JSON and unknown tools turned into recoverable observations, and load skills with progressive disclosure (only names and descriptions in the prompt, the body on `invoke_skill`). **Part 2** (Thu, 1.25 h): model-generated context compaction that keeps the system and task messages and the latest complete tool step. Saturday (1 h): get the Part 1–2 public tests in `tests/test_agent.py` green. The handout warns that public tests are not proof of correctness: the course's private tests also cover cleanup on failure, malformed skills and transport errors.

What isn't free: the end-to-end runs (`make run-code-agent`, `make run-swebench-agent`) execute your agent's commands in a [Modal](https://modal.com/) sandbox and call an OpenAI-compatible LLM (the default is `deepseek/deepseek-v4-flash-0731`). Enrolled CMU students receive credits; everyone else would pay for both, so those runs are optional this week and the gate is the offline Part 1–2 tests. Part 3 (a chess agent with programmatic tool calling) is 🔥. The exercises and the build deliberately do not repeat the assignment's tests (the ReAct loop, malformed tool calls, compaction); they cover the protocol, the schemas, the costs and the papers instead. Honor code: the course asks that you not post assignment solutions publicly unless the instructors give permission, so keep your repo private.

## 📖 Read

| | Resource | Sections | Time |
|---|---|---|---|
| ⭐ | [notes.md](notes.md): this week's lecture notes | all, running every code block | 1.5 h |
| ⭐ | Anthropic, [*Building effective agents*](https://www.anthropic.com/research/building-effective-agents) (Dec 2024) 🆓 | All, including Appendix 2 on prompt-engineering your tools: workflows versus agents and the five workflow patterns | 0.5 h |
| ⭐ | Anthropic, [*Effective context engineering for AI agents*](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) (Sep 2025) 🆓 | All: context rot, the attention budget, just-in-time retrieval, compaction, structured notes, sub-agents | 0.5 h |
| ⭐ | ReAct (2022) and Toolformer (2023), with the paper guides | see 📄 | 2.75 h |
| ⭐ | [MCP specification, revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) 🆓 | [Key changes](https://modelcontextprotocol.io/specification/2026-07-28/changelog), [Versioning](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning), [Transports](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports) (stdio only), [Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools): the source for Exercise 9 | 0.5 h |
| | SWE-agent skim card | see 📄 | 0.25 h |
| | Claude API docs: [Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) and [Context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing) 🆓 | Reference for Exercises 3 and 8: cache prices and breakpoints, the `clear_tool_uses_20250919` parameters | (reference) |
| | [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/unit1/introduction) 🆓 | Optional swap: if agents are new to you, do Unit 1 (what an agent is, tools, the Thought-Action-Observation cycle) on Saturday instead of the Yao lecture. Unit 2 (frameworks) and Unit 4 are 🔥 | (swap) |

## 📄 Papers

| Paper | Depth | Guide | Exercise |
|---|---|---|---|
| Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (ICLR 2023) | deep | [papers/react.md](../../papers/react.md) | `exercises.py` #2; the build's agent |
| Schick et al., *Toolformer: Language Models Can Teach Themselves to Use Tools* (NeurIPS 2023) | deep | [papers/toolformer.md](../../papers/toolformer.md) | `exercises.py` #7 |

**Skim card: SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (Yang et al., NeurIPS 2024).** What: a coding agent whose tools (a 100-line file viewer, search commands, an edit command guarded by a linter) are designed for a language model, an *agent-computer interface*. Why: tools are prompts, and their design moves results as much as the model does; it is the idea behind this week's tool descriptions and error messages. Key result: with GPT-4 Turbo it resolves 12.5% of SWE-bench issues and reaches 87.7% pass@1 on HumanEvalFix. Look at Fig. 3 (the integrated viewer and editor) and Table 3: on SWE-bench Lite, removing the linter guardrail drops resolution from 18.0% to 15.0%, and having no edit command at all to 10.3%. [arXiv:2405.15793](https://arxiv.org/abs/2405.15793)
- Q1: Why does *rejecting* an edit that fails the linter help, when the model would see the broken file on its next step anyway?
- Q2: Which of SWE-agent's interface rules (concise output, guardrails, informative errors) does your build's `open_page` follow, and which does it break?

## 🏢 Internal

| Resource | What | Time |
|---|---|---|
| [MLU: *Agentic AI Applications: From Concept to Code* (AGAPP)](https://portal.mlu.aws.dev/courses/agapp/) 🏢 | Self-paced, about 4 h in total including three labs; the portal lists the topics (chain-of-thought, ReAct and reflection patterns, Strands Agents, MCP, controls and evaluation) but no per-module or per-lab times. Take the ReAct and tool-use material and the MCP lab; leave the rest for 🔥. It is worth it for building the same loop with AWS's agent SDK | 2.5 h time-box, counted in 📺 |
| [Broadcast: *Tool Design & MCP Integration*](https://broadcast.amazon.com/videos/2155963) 🏢 | A GenAI Innovation Center session on writing tool descriptions, structured error categories returned with `isError`, least-privilege tool sets and MCP configuration; a practitioner's version of notes §3–4. Broadcast shows no duration | inside the time-box |
| [Broadcast: *ReAct: Synergizing Reasoning and Acting in Language Models*](https://broadcast.amazon.com/videos/1738592) and [*Augmented Language Modelling*](https://broadcast.amazon.com/videos/908504) (LMAI Reading Group, REALM and Toolformer) 🏢 | Paper presentations that pair with the two guides; see each guide's 🏢 section | optional, inside 📄 |
| MLU [*Agentic AI: Context Management* (AGCON)](https://portal.mlu.aws.dev/courses/agcon/) and [*Agentic AI: Multi-Agent Collaboration* (AGMAC)](https://portal.mlu.aws.dev/courses/agmac/) 🏢 | About 5 h and 4 h; context filtering, memory and agent metrics (tool success rate, loop and retry counts), then orchestration patterns. Good follow-ups, beyond this week's 40 h | 🔥 |

## 🔍 Code reading

**[SWE-agent/mini-swe-agent: `src/minisweagent/agents/default.py`](https://github.com/SWE-agent/mini-swe-agent/blob/04d809ceab9df28f9adaed044884180159172930/src/minisweagent/agents/default.py#L88-L157)** (commit `04d809c`, MIT) and its runner [`environments/local.py`](https://github.com/SWE-agent/mini-swe-agent/blob/04d809ceab9df28f9adaed044884180159172930/src/minisweagent/environments/local.py#L24-L92). A complete, competitive coding agent whose loop fits on one screen: read `run()`, `query()` and `execute_actions()` (lines 88–157) and `execute()`, `_check_finished()` and `_run()` in `local.py`. Answer before checking [notes.md](notes.md#code-reading-answers):
1. Trace every way `run()` ends. Which exceptions carry the final `exit` message, and where is each raised?
2. Why does the `FormatError` branch add the reply's cost itself (line 102), and why does the counter of consecutive format errors reset after a clean step?
3. `query()` checks the limits before calling the model (line 132). With `step_limit=3`, how many model calls happen? Can the cost limit be overshot, and by how much?
4. `execute_actions()` runs a reply's actions one after another. What would break if you ran them in a thread pool, and when would parallel execution be safe (compare debug drill D1)?
5. `_run()` uses `shell=True` on the host and kills the process group on timeout. When is that acceptable, what does the repository offer instead, and why is the trajectory saved in a `finally` block after every step?

## 🧪 Exercises

Run: `pytest weeks/w21 -q` (tests) · `python check.py weeks/w21` (gate)

| # | Exercise | File | Concept / paper |
|---|---|---|---|
| 1 | `pass_hat_k` | `exercises.py` | τ-bench's pass^k = C(c,k)/C(n,k), unbiased and overflow-free (notes §7) |
| 2 | `parse_react_step` | `exercises.py` | The ReAct text format; discard the model's invented observation (ReAct §3.1, Appendix C; notes §2) |
| 3 | `loop_cost` | `exercises.py` | The quadratic cost of an agent loop and its prompt-cached price (notes §5) |
| 4 | `safe_calculator` | `exercises.py` | A calculator tool without `eval`: an AST allowlist and limits checked before computing (notes §3, §8) |
| 5 | `function_to_tool` | `exercises.py` | A typed Python function → an MCP tool and its JSON Schema (notes §3) |
| 6 | `validate_args` | `exercises.py` | A JSON Schema 2020-12 subset with JSON semantics, every error at its path (notes §3) |
| 7 | `toolformer_weights`, `toolformer_loss`, `toolformer_keep` | `exercises.py` | Toolformer's weighted loss and filter, §2 and §4.1 ([guide](../../papers/toolformer.md)) |
| 8 | `clear_tool_results` | `exercises.py` | Context editing: clear old tool results, but only when it pays (notes §5) |
| 9 | `MCPServer.handle`, `serve_stdio` | `exercises.py` | A stateless MCP 2026-07-28 server over stdio (notes §4) |
| D1 | 🐛 With several lookups in one turn, the agent sometimes gives one city's number to another, differently each run | `debug_parallel_tools.py` | find and fix the silent bug |
| D2 | 🐛 Cache reads are near zero on every step and the bill is higher than with no caching | `debug_prompt_cache.py` | find and fix the silent bug |

## 🛠 Build: a HotpotQA research agent with tools and your own MCP server

Serve `search` and `open_page` over the 66,581 Wikipedia paragraphs of the HotpotQA dev set from an MCP server built with your Exercises 5, 6 and 9; write the client that starts it as a subprocess and speaks MCP over a pipe; then write the agent loop that lets an LLM (qwen3:8b in Ollama, or any OpenAI-compatible endpoint) answer two-hop questions with those tools, using your Exercise 8 to keep the context small. You log six experiments: two baselines that need no LLM, tool descriptions, the step budget, context editing, failure modes and pass^k. **Target:** MCP conformance 13/13, support recall@8 ≥ 0.80 (the scripted two-hop baseline scores 0.74) and exact match ≥ 0.30 on the first 100 dev questions, measured by `python weeks/w21/build/evaluate.py --data … --pred … --server "…"`. **Compute:** a laptop CPU for the index (2–3 s, about 0.65 GB) plus a local 8B model, $0. Full handout: [build/BUILD.md](build/BUILD.md).

## 🎤 Interview

- **Timed coding (25 min):** an MCP server. Delete your `MCPServer.handle` and `serve_stdio`, rewrite them from the docstring, then run `pytest weeks/w21 -k "mcp_server or serve_stdio"`.
- **Timed coding (20 min):** a JSON Schema validator. Same drill with `validate_args`: `pytest weeks/w21 -k validate_args`.
- **System design (45 min):** design an LLM agent for an online retailer's customer support that answers order questions and can issue refunds under company policy, for 50,000 conversations a day. Rubric: requirements · data · model · training · evaluation · serving · cost · risks. Spend the last 30 min of the 2 h comparing your answer with the model answer: [notes.md](notes.md#system-design-outline).

## 🆕 State of the art (December 2026)

- **MCP revision 2026-07-28 (stateless MCP)**: removes the `initialize` handshake and sessions; every request carries its protocol version and client capabilities in `params._meta`, servers must implement `server/discover`, list results carry `ttlMs` and `cacheScope`, and an unsupported version returns error −32022 with the versions the server does support. Stateless servers can sit behind ordinary load balancers, which is why Exercise 9 is written this way. Source: https://modelcontextprotocol.io/specification/2026-07-28/changelog (verified 2026-12-08)
- **MCP Python SDK v2.0.0**: released with the 2026-07-28 revision; it speaks the new revision and still serves earlier ones, renames `FastMCP` to `MCPServer` and adds a first-class `Client`. Compare its decorator-generated schemas with your Exercise 5. Source: https://github.com/modelcontextprotocol/python-sdk/releases/tag/v2.0.0 (verified 2026-12-08)
- **Where agent prompts lose the prefix cache**: Malvankar and Castro measure production Claude Code traces and 19 harnesses: traffic is almost append-only, and the misses come from rewrites of earlier history (which no cache size fixes) and from evictions. Batching history rewrites cut prefill per call by 40% on 100 live SWE-bench tasks with no measurable change in success. Debug drill D2 at production scale. Source: https://arxiv.org/abs/2612.11419 (verified 2026-12-08)
- **Cache engineering for agents**: instead of rewriting the transcript (which forces a re-prefill, notes §5), the agent drops selected KV-cache entries; a rolling drop of old tool responses scores 1.7 points higher and costs 27.7% less than threshold-triggered summarization. Source: https://arxiv.org/abs/2610.28577 (verified 2026-12-08)
- **What small local agents do after a failed tool call**: across 15 open models from 0.36B to 8B, exact repetition of a failed call ranged from 0% to 70%; replacing the error text with a generic message cut success by 9.6 points, and removing the failed call lowered repetition overall but raised it for Llama 3.1 8B from 21% to 61%. Informative errors matter (notes §3), and small models need testing, not assumptions. Source: https://arxiv.org/abs/2612.08648 (verified 2026-12-08)
- **Programmatic tool calling**: across 14 models on BFCL v4, letting the model call tools from code matches or beats native JSON tool calls for 11, with the GPT-5.6 family gaining 10.6%. It is Part 3 of the CMU assignment and a build stretch goal. Source: https://arxiv.org/abs/2608.06370 (verified 2026-12-08)

## 🔥 Stretch

- CMU 11-768 Assignment 1, Part 3: the `ChessAgent`, with `play_move`, `simulate_move` and programmatic tool calling through `run_python` (needs Modal and LLM credits).
- [Hugging Face Agents Course, Unit 4](https://huggingface.co/learn/agents-course/unit4/introduction): build an agent for 20 level-1 GAIA questions, graded by the course's scoring API; a certificate above 30%. Unit 2 compares smolagents, LlamaIndex and LangGraph if you want to see the frameworks.
- CMU 11-768 [Lecture 6: Agents for Coding and Software Development](https://www.youtube.com/watch?v=1BWeH1oOM7k) (79 min), [Lecture 13: Agentic Safety](https://www.youtube.com/watch?v=Mbonnq-PUGM) and [Lecture 14: Lessons from Building OpenHands](https://www.youtube.com/watch?v=VAzZkT68h2Q) (69 min).
- MLU AGCON and AGMAC (see 🏢).
- Simon Willison, [*The lethal trifecta for AI agents*](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/), and Debenedetti et al., [*Defeating Prompt Injections by Design* (CaMeL)](https://arxiv.org/abs/2503.18813): add a "fetch URL" tool to your build and try to make a planted page exfiltrate the question. Then remove one leg of the trifecta.
- [τ-bench](https://arxiv.org/abs/2406.12045) (Yao et al., 2024): reproduce pass^k for one domain with an open model.
- The build's 🔥 list: a `lookup` tool, programmatic tool calling, the official SDK as a client, a dense retriever.

## 🗓 Day by day

- **Mon (4.5 h):** CMU Lecture 1 (1.25) · notes §0–2 (0.5) · ReAct with the guide (1.5) · Exercises 1 and 2 (0.75) · Assignment 1 setup and handout (0.5)
- **Tue (4.5 h):** CMU Lecture 2 (1) · notes §3 (0.25) · *Building effective agents* (0.5) · Exercises 4 and 5 (1.25) · Assignment 1 Part 1, steps 1–3: prompt, loop, tools (1.5)
- **Wed (4.5 h):** CMU Lecture 4 (1.5) · MCP specification (0.5) · notes §4 (0.25) · Exercise 9 (1) · Exercise 6, first half (0.5) · Assignment 1 Part 1, step 4: skills (0.75)
- **Thu (4.5 h):** CMU Lecture 3 (1.5) · notes §5 (0.25) · *Effective context engineering* (0.5) · Exercises 3 and 8 (1) · Assignment 1 Part 2: compaction (1.25)
- **Fri (4.5 h):** 🏢 MLU AGAPP, or the free Berkeley pair (2.5) · Toolformer with the guide (1.25) · notes §6–8 (0.25) · Exercise 7 (0.5)
- **Sat (9 h):** Yao lecture (1.25) · SWE-agent skim card (0.25) · debug drills D1 and D2, with notes §9 (0.75) · Exercise 6, second half (0.25) · Assignment 1: the Part 1–2 public tests green (1) · Build Parts 1–2: server, conformance 13/13, client, both baselines (3) · Build Part 3: the agent loop, first 30-question run (2.5)
- **Sun (8.5 h):** Build: the 100-question run, experiments 2–6, `evaluate.py` PASS, write-up (4.5) · code reading (2) · interview drills (2)

Total: 40 h.

## ✅ Gate (all required before Week 22)

- [ ] `python check.py weeks/w21` shows ✅
- [ ] CMU 11-768 Assignment 1: the Part 1–2 public tests pass (`uv run pytest tests/test_agent.py tests/test_infrastructure.py tests/test_smoke.py`)
- [ ] `python weeks/w21/build/evaluate.py --data … --pred … --server "…"` prints `build target: PASS`, and your experiment log and write-up are in your journal
- [ ] Answer without notes (answers: [notes.md](notes.md#gate-answers)):
  1. Draw the agent loop. Which parts are the model and which are the harness?
  2. Write ReAct's policy over the augmented action space. What does a thought change, and what doesn't it?
  3. Is an unknown tool a protocol error or a tool result? A missing page? A missing `_meta`? Why does the distinction matter?
  4. Why is the cost of an agent loop quadratic in the number of steps, and what does prompt caching change? When does it change nothing?
  5. When does clearing old tool results pay for the cache it invalidates?
  6. Name three agent failure modes and one fix for each.

## 🆘 Stuck?

- **`evaluate.py --server` says the server sent no response:** run the `serve` command yourself, paste `{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}` and press Enter. A traceback means Part 1 isn't done; silence means you never flush stdout.
- **"stdout carries only JSON-RPC lines" fails:** something prints to stdout (a `print`, a progress bar, a library warning). In `serve`, everything except responses goes to stderr.
- **The model answers without calling any tool:** small models do this. Make the system prompt and the tool descriptions say *when* to use each tool; Ollama's OpenAI-compatible API accepts `tools` but not `tool_choice`, so you can't force a call ([Ollama docs](https://docs.ollama.com/api/openai-compatibility)).
- **Answers contain `<think>` blocks or whole sentences:** `final_answer()` strips thinking and keeps the text after the last `Answer:`; check that your system prompt asks for that format. EM is strict: "the United States" and "American" don't match.
- **The agent repeats the same search forever:** that is ReAct's top failure mode. Keep the step limit, and make a repeated call return something new (for example "you already searched this; try the entity's exact name").
- **`download` stops with "429 Too Many Requests":** the Hugging Face API is rate-limiting you. Run the same command again a minute later; it resumes from its page cache.
- **The D1 tests time out or fail on timing:** your fix made the calls sequential. They must still run concurrently; only the order of the results must change.
- **`make setup` fails in the CMU repo:** it checks the pinned `chess_app` submodule. Clone with `--recurse-submodules`, or run `git submodule update --init --recursive`.
- **`check.py` is below 100%:** run `pytest weeks/w21 -k <name> -q`. Each assertion message names the likely mistake.
