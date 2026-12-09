# Build: a HotpotQA research agent with tools and your own MCP server

**Time:** about 10 h (Saturday and Sunday) · **Compute:** a laptop. The search index takes 2–3 s, and the server process peaks at about 0.65 GB of RAM; the model runs in Ollama (qwen3:8b needs about 6 GB of free RAM or VRAM) or behind any OpenAI-compatible endpoint · **Cost:** $0 with a local model

## Goal

Build the three layers of a 2026 agent yourself and make them work together on a real multi-hop benchmark:

1. **A tool server.** An MCP server (protocol revision 2026-07-28, stdio transport) that exposes `search` and `open_page` over the 66,581 Wikipedia paragraphs of the HotpotQA dev set, built from your Exercises 5, 6 and 9.
2. **A client.** The MCP client that starts the server as a subprocess, discovers it, lists its tools and calls them.
3. **An agent.** A ReAct-style loop in which an LLM reads the tool list, calls the tools, reads the results, recovers from its own mistakes and answers, with your Exercise 8 keeping the context small.

Why it matters: this is the architecture of every coding assistant and research agent you will build or debug. Each layer fails in its own way. A server that prints one log line to stdout breaks the protocol, an error reported in the wrong place leaves the model unable to recover, and a loop without a step limit runs forever. You will see each of these failures this weekend, on purpose.

HotpotQA questions need two Wikipedia pages: "Were Scott Derrickson and Ed Wood of the same nationality?" needs both men's pages; "Who directed the film that starred X?" needs the film's page and then the director's. One search with the whole question often finds only the first page. Finding the second one is what makes this an agent problem.

## Setup

```bash
cd ~/ml-learning
python weeks/w21/build/starter.py download --data ~/ml-data/w21     # 7,405 questions, ~75 requests, 86 MB on disk
# If the API answers "429 Too Many Requests" for more than a minute, run the same command again: it resumes.

# The model: install Ollama (https://ollama.com/download), then
ollama pull qwen3:8b                      # 5.2 GB, supports tool calling, 40K context
curl -s localhost:11434/v1/models       # Ollama's OpenAI-compatible API (the starter's default --base-url), on your machine only
```

The data comes from the Hugging Face datasets-server API (`hotpotqa/hotpot_qa`, config `distractor`, split `validation`, CC BY-SA 4.0); the original CMU download links are dead. The corpus is every paragraph that appears in any dev question's context: the 2 gold pages and 8 distractors of each of 7,405 questions, de-duplicated by title. That is far smaller than all of Wikipedia (HotpotQA's "full wiki" setting), but each question's distractors were chosen by bigram TF-IDF similarity to the question, so they look relevant and retrieval is still hard.

No GPU or Ollama? Any OpenAI-compatible endpoint works: `--base-url` and `--model`, with the key in the `OPENAI_API_KEY` environment variable. A hosted endpoint is 💲: estimate the bill with your Exercise 3 first. With a 700-token prompt and 6 steps that each add about 500 tokens, `loop_cost(700, [(100, 400)] * 6, ...)` gives 11,700 input tokens per question, about 1.2 million per 100 questions before thinking tokens; check the provider's price page, then compare with the `input_tokens` the starter logs. Free alternative: Ollama on a Colab GPU runtime.

## Deliverables

1. **Part 1, the server** (`make_server` in `starter.py`). Use your `function_to_tool` on the two given functions, write both tool descriptions yourself (they are the model's only manual), and return your `MCPServer`. Check it:
   `python weeks/w21/build/evaluate.py --server "python weeks/w21/build/starter.py serve --data ~/ml-data/w21"`
2. **Part 2, the client** (`McpClient.request`). Then run both baselines, which need no LLM:
   `python weeks/w21/build/starter.py run --data ~/ml-data/w21 --policy oneshot` (and `--policy scripted`).
3. **Part 3, the agent** (`run_llm_agent`): the loop, with errors returned to the model as text, a step limit, truncated observations and your `clear_tool_results`. Run it on the first 100 dev questions:
   `python weeks/w21/build/starter.py run --data ~/ml-data/w21 --policy llm --model qwen3:8b`
4. **The experiment log** (below) in your journal, with a table of numbers for every experiment.
5. **A one-page write-up:** what your agent does well, the three most common failure modes with one trajectory each, and what you would change first.

## Target

| Metric (first 100 dev questions) | Target | Measured by |
|---|---|---|
| MCP conformance | 13/13 checks | `evaluate.py --server "…"` |
| Support recall@8: mean share of the 2 gold pages among the first 8 distinct pages the agent opened | ≥ 0.80 | `evaluate.py --data … --pred …` |
| Exact match (HotpotQA answer normalization) | ≥ 0.30 | `evaluate.py --data … --pred …` |

Run both checks together; `evaluate.py` prints `build target: PASS` only when all three pass:

```bash
python weeks/w21/build/evaluate.py --data ~/ml-data/w21 --pred ~/ml-data/w21/pred_llm.jsonl \
    --server "python weeks/w21/build/starter.py serve --data ~/ml-data/w21"
```

### How the targets were set

**Conformance (calibrated).** The reference server (`solutions/weeks/w21/build/starter.py` with the solution exercises) passes 13/13. Four near-miss servers fail, each as it should: one extra `print` to stdout fails 12/13, tool failures reported as protocol errors fail 11/13, a `tools/list` without `ttlMs` and `cacheScope` fails 12/13, and a server that answers notifications fails 10/13. The untouched starter (Part 1 not done) scores 1/13.

**Support recall@8 (calibrated against two baselines that need no LLM).** Both run through the reference MCP server and client; each run of 100 questions takes 4–5 s on a laptop CPU. Re-measured in review on 2026-12-08 from a fresh download: the same four recall values and both-pages shares.

| Policy (8 pages opened) | Recall@8, first 100 | Both pages found | Recall@8, first 500 | Recall@8, first 2,000 |
|---|---|---|---|---|
| `oneshot`: BM25 with the whole question, open the top 8 | 0.720 | 0.49 | 0.744 | 0.747 |
| `scripted`: open the top 4, search again with the question plus the best page's text, open the 4 best new pages | 0.740 | 0.56 | 0.771 | 0.772 |

The standard error over 100 questions is about 0.03, so 0.80 is about two standard errors above the better baseline and well inside what interleaving retrieval with reasoning has been shown to buy: IRCoT improves retrieval by up to 21 points across HotpotQA, 2WikiMultihopQA, MuSiQue and IIRC ([Trivedi et al. 2023](https://arxiv.org/abs/2212.10509), abstract). An agent that just opens the top hits scores like `oneshot`; to pass, it has to search for the second entity on purpose. Near-misses fail: a run with recall 0.79 prints `FAIL`, and so does a run that finds both gold pages but only as its 9th and 10th pages opened (only the first 8 distinct pages count).

**Exact match (cited, not calibrated here).** 0.30 is one-shot RAG (top 3 passages) with Qwen2.5-7B on HotpotQA in [Search-R1](https://arxiv.org/abs/2503.09516), Table 2 (0.299; their IRCoT baseline scores 0.133 and their RL-trained Search-R1-base 0.433). Their setup is harder in one way (the 2018 Wikipedia dump of Karpukhin et al. 2020, about 21 million passages, instead of this week's 66,581 paragraphs) and easier in another (a dense E5 retriever instead of BM25). The HotpotQA training questions in Search-R1's RL training mix matter for its 0.433, not for the untrained RAG baseline that sets the target. Your agent must at least match a plain retrieve-then-read pipeline of a similar-size model. This number could not be measured on the authoring machine, which has no local LLM; the evaluator itself was tested end to end with a scripted fake model (EM 1.000 when it answers with the gold string, 0.290 → `FAIL` when it answers 29 of 100).

## Experiments (the log)

1. **Baselines.** Run `oneshot` and `scripted` and record their recall. Read five questions where `scripted` beats `oneshot`: what did the second search find?
2. **Tool descriptions are prompts.** Run 30 questions with your descriptions, then with one-line descriptions ("Search." and "Open a page.") and the `Args:` sections removed. Compare recall, exact match, steps and tool errors. Anthropic reports spending more time on tool definitions than on the overall prompt when building its SWE-bench agent (*Building effective agents*, Appendix 2); measure whether that matters here.
3. **Step budget.** `--max-steps 4`, 8 and 12 on 30 questions: accuracy, mean steps, the share stopped by `max_steps`. Find one trajectory that loops (the same call twice in a row) and quote it.
4. **Context editing.** Log `cleared` and the input tokens. Rerun 30 questions with `trigger=2000` in `run_llm_agent`: how many tool results get cleared, how many input tokens you save, and does accuracy change? Use your Exercise 3 `loop_cost` to estimate what the saving is worth at a 0.1× cache-read price.
5. **Failure analysis.** Label 20 wrong answers with the categories of ReAct's Table 2 (search result error, reasoning error, hallucination, label ambiguity) and compare your shares with the paper's.
6. **Reliability.** Run 10 questions 5 times each at temperature 0.7 (`make_chat(..., temperature=0.7)`) and report pass^1, pass^3 and pass^5 with your Exercise 1 `pass_hat_k`. How much lower is pass^5 than pass^1?

## Rubric (100 points)

| Part | Points | What earns them |
|---|---|---|
| Correctness | 35 | Conformance 13/13 (10); the client and agent handle bad JSON, unknown tools, tool errors and the step limit without crashing (15); nothing but JSON-RPC on the server's stdout, logs on stderr (5); `clear_tool_results` wired in and its effect logged (5) |
| Target met | 25 | Support recall@8 ≥ 0.80 (12); exact match ≥ 0.30 (13). Partial credit in proportion, if the log explains the gap |
| Experiment log | 20 | All six experiments, with numbers, on the same question subset, and each with one sentence on what it shows |
| Write-up | 20 | Three failure modes, each with a real trajectory; a concrete next change justified by your numbers |

## 🔥 Stretch

- Add a `lookup(title, keyword)` tool, ReAct's third action (the next sentence containing `keyword` on that page), and measure whether it lowers the tokens per question.
- Programmatic tool calling: give the model one `run_python` tool whose code may call `search` and `open_page`, sandboxed, and compare it with JSON tool calls (*The Bitter Lesson of Tool Calling*, arXiv 2608.06370).
- Run the server under the official MCP Python SDK client (`pip install "mcp[cli]"` in a separate environment, v2.x speaks 2026-07-28) and fix whatever your server gets wrong.
- Replace BM25 with your Week 20 dense retriever and report recall@8 for `oneshot`, `scripted` and the agent.
- Run the full 7,405 questions with the best configuration and report the 95% confidence interval of exact match.
