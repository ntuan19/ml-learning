# 📝 Exam 2 · Sequence models and pretraining (Weeks 6–12)

> **Phase 2: Sequence models and pretraining** · 3 hours · closed notes · Part A written (100 points) + Part B coding (100 points) · pass mark **80% on each part** · taken on the Sunday of [Week 12](../../weeks/w12/README.md)

This exam checks that you can reason about a language model from the bottom up before you move on: word vectors and recurrent LMs (Week 6), attention and the Transformer (Week 7), tokenizers and the LM itself (Week 8), optimizers and precision (Week 9), FlashAttention and parallelism (Week 10), scaling laws and modern blocks (Week 11), and pretraining data (Week 12). It is meant to be as hard as a midterm in a top graduate program, and fair: every question uses only ideas from the seven weeks' notes and exercises, and every coding problem states its full specification in its docstring.

## Instructions

- **Time.** 3 hours in one sitting, with a timer running. The guide is Part A **95 minutes** and Part B **85 minutes**. You may do the parts in either order and move time between them, but stop at 3:00.
- **Closed notes.** No notes, books, web, course files (other than this file and `exams/e2/exam.py`), your own weekly code, or AI assistants. For Part A you need pen, paper and a basic scientific calculator (no programmable or graphing calculator, no computer). For Part B you need an editor, a terminal and Python; Python's `help()` on library functions is allowed.
- **Show your work in Part A.** Each question gives its points and a time guide. A bare final number earns at most half the points: the rubric rewards the derivation, the setup and the reasoning, and gives partial credit for each step. Logarithms are natural unless written $\log_2$.
- **Part B is graded by tests.** Run `python exams/e2/test_exam.py` as often as you like; it prints your weighted score. Don't open `test_exam.py` (it contains reference implementations) or anything under `solutions/`.
- **Passing.** You pass when you score **at least 80/100 on Part A and at least 80/100 on Part B**. The parts are graded separately: a strong Part A doesn't make up for a weak Part B, or the other way round.
- **Grading.** After the timer stops, grade Part A with the rubric in [`solutions/exams/e2/answers.md`](../../solutions/exams/e2/answers.md) (strictly; better, swap with a study partner), and Part B with `python exams/e2/test_exam.py`. Then read [After the exam](#after-the-exam-grading-and-the-review-week).

---

## Part A · Written (100 points, 95 minutes)

| Question | Topic | Weeks | Points | Minutes |
|---|---|---|---|---|
| A1 | Word vectors | 6 | 8 | 8 |
| A2 | Recurrent language models | 6 | 7 | 7 |
| A3 | Attention by hand | 7 | 9 | 9 |
| A4 | Tokenizers | 8 | 9 | 9 |
| A5 | Counting a model | 8, 11 | 9 | 8 |
| A6 | Optimizers and precision | 9 | 10 | 10 |
| A7 | FlashAttention | 7, 10 | 8 | 7 |
| A8 | Parallelism | 10 | 9 | 8 |
| A9 | Scaling laws and modern blocks | 11 | 9 | 9 |
| A10 | Data | 12 | 8 | 7 |
| A11 | Debugging by reading | 7, 9, 11 | 8 | 7 |
| A12 | Design trade-offs | 8, 11, 12 | 6 | 6 |
| | **Total** | | **100** | **95** |

### A1 · Word vectors (8 points, 8 min)

Skip-gram with negative sampling (SGNS): each observed (word, context) pair is a positive, and each positive brings $k$ negatives drawn from a noise distribution $P_n$.

**(a)** (3 points) The word $w$ occurs in $\#(w) = 100$ (word, context) pairs, and $\#(w, c) = 8$ of them have context $c$. Treat the score $x = v_w\cdot u_c$ as a free parameter. Write the part of the expected SGNS objective that depends on $x$, and derive its maximizer $x^*$ in terms of $\#(w,c)$, $\#(w)$, $k$ and $P_n(c)$. Evaluate $x^*$ and $\sigma(x^*)$ for $k = 4$ with $P_n(c) = 0.01$, and again with $P_n(c) = 0.02$. For which $k$ is $x^* \le 0$ when $P_n(c) = 0.01$?

**(b)** (2 points) Subsampling with $t = 10^{-4}$ in a corpus of $N = 10^6$ tokens, where "of" occurs 1,600 times and "otter" 100 times. Give each word's keep probability and expected surviving count, and the ratio of their counts before and after. Then compare how much more often "of" is drawn as a negative than "otter" under the unigram distribution and under the 3/4-power distribution.

**(c)** (3 points) Hierarchical softmax over four words A, B, C, D with counts 2, 3, 4, 10. Build the Huffman tree and give each word's code length. Compute the expected number of sigmoid evaluations per training pair (weighted by frequency), and compare it with the entropy of the unigram distribution in bits. Check the Kraft sum $\sum_w 2^{-L(w)}$. In one sentence: why do the hierarchical-softmax probabilities of all words sum to 1 with no normalizing constant?

### A2 · Recurrent language models (7 points, 7 min)

**(a)** (3 points) A linear RNN $h_t = Wh_{t-1} + Ux_t$ with $W = \begin{pmatrix}0 & 2\\ 0.5 & 0\end{pmatrix}$. Backpropagation through time multiplies the gradient by $W^\top$ at each step back. Give $\lVert W\rVert_2$ and the eigenvalues of $W$. Starting from $\partial L/\partial h_{10} = (1, 0)$, give the norm of $\partial L/\partial h_t$ for $t = 9, 8, \dots, 0$ (a pattern is enough), and compare $\lVert\partial L/\partial h_0\rVert$ with the bound $\lVert W\rVert_2^{10}$. Which property of $W$ decides whether gradients vanish or explode over long spans, and why is the norm bound loose here?

**(b)** (2 points) An LSTM cell with $c_t = f_t\odot c_{t-1}$ (no input written) and a forget gate $f_t = \sigma(b_f)$ whose other pre-activation terms are zero. Which constant $b_f$ keeps a fraction $e^{-1}$ of the memory after 100 steps? What fraction survives 100 steps with $b_f = 0$? What is the trap when you set this bias in `torch.nn.LSTM`?

**(c)** (2 points) Stateful truncated BPTT on a stream of $N = 1{,}000{,}001$ token ids, with $B = 8$ rows and chunks of $T = 125$. Give the row length $n$, the number of chunks, and the stream index of the input at row $b = 3$, column 0 of chunk 2 (all 0-based), and of its target. What goes wrong if the rows are made with `stream[:B*n].reshape(n, B).T`?

### A3 · Attention by hand (9 points, 9 min)

One query attends over two keys with scaled dot-product attention, $d = 2$: $S = Kq/\sqrt d$, $P = \mathrm{softmax}(S)$, $O = \sum_j P_jv_j$. Take $q = (\sqrt2\ln3,\ 0)$, $k_1 = (1, 0)$, $k_2 = (0, 1)$, $v_1 = (2, 0)$, $v_2 = (0, 4)$, and an upstream gradient $\bar O = (1, -1)$.

**(a)** (2 points) Compute $S$, $P$ and $O$.

**(b)** (4 points) Backward pass. Compute $\bar v_1, \bar v_2$; $\bar P_j = v_j\cdot\bar O$; $D = \bar O\cdot O$; $\bar S = P\odot(\bar P - D)$; and $\bar q$, $\bar k_1$, $\bar k_2$. Show that $\sum_j \bar S_j = 0$ and say why it must hold. Why is $D$ computed from $O$ rather than from $P$ in FlashAttention's backward pass?

**(c)** (1 point) Cached decoding: 3 new queries attend to 7 keys (4 cached, then the 3 new ones). How many (query, key) pairs does a correct causal mask allow? How many does `torch.ones(3, 7, dtype=torch.bool).tril()` allow, and what does the first new token see?

**(d)** (2 points) Label smoothing with $V = 5$ classes and $\varepsilon = 0.1$, target $q = (1-\varepsilon)\,\mathrm{onehot}(y) + \varepsilon/V$. What is the smallest training loss a model can reach on one example, and which prediction reaches it? At that prediction, what are the hard-label NLL and perplexity of the true token? What does that mean when you compare the validation perplexity of a smoothed and an unsmoothed model?

### A4 · Tokenizers (9 points, 9 min)

**(a)** (3 points) Learn BPE on the word counts {tat: 4, tart: 3, art: 5, rat: 2}: characters as initial symbols, no end-of-word marker, pairs counted within words, and ties broken by the **lexicographically greatest** pair. Give the initial pair counts, the first four merges with their counts, the final segmentation of each training word, and the segmentation of the unseen word "tartar". Which merge would come first under the paper's rule instead, taking the first maximal pair met when you scan the words in the order given and each word left to right?

**(b)** (2 points) BPE-dropout with $p = 0.2$ on "aab", with the merges (a, a) rank 0, (a, b) rank 1, (aa, b) rank 2. At each step each candidate occurrence is dropped independently, the best surviving one is applied, and encoding stops if none survive. Give the distribution over segmentations and the expected number of tokens. An implementation redraws the coins until something survives: which segmentations can it never return?

**(c)** (2 points) A byte-level model emits token 1 = bytes `48 E2 82` and then token 2 = bytes `AC 21` (the text is "H€!", and "€" is `E2 82 AC` in UTF-8). What does a correct streaming detokenizer print after each token? What does decoding each token on its own with `errors="replace"` print?

**(d)** (2 points) Two models with different tokenizers are evaluated on the same text. A: 2.9 nats per token at 4.4 bytes per token. B: 3.4 nats per token at 5.2 bytes per token. Give each model's token-level perplexity and bits per byte. Which model is better, and why does perplexity mislead here?

### A5 · Counting a model (9 points, 8 min)

A Llama-style decoder: vocabulary $V = 32{,}000$, $d = 2048$, $L = 24$ layers, $H = 16$ query heads of $d_h = 128$, grouped-query attention with $H_{kv} = 4$ key/value heads, a SwiGLU FFN with $d_{ff} = 5632$, RMSNorm with a weight only (two per layer plus a final one), no biases, RoPE (no parameters), and an untied embedding and LM head.

**(a)** (3 points) Count the parameters per layer (attention, FFN, norms) and in total.

**(b)** (2 points) Replace every FFN by a mixture of experts: a router ($d\times E$, no bias), $E = 16$ routed SwiGLU experts with $d_e = 1408$, one shared expert of the same size, and top-2 routing. Give the total and active parameters of one MoE block (the router and the experts, without attention and norms) and of the whole model.

**(c)** (2 points) Training FLOPs per token of the dense model at context $T = 4096$. Give $N_{flop}$ (weights that every token passes through: count the LM head, not the embedding or the norms), $6N_{flop}$, the attention term $12LTd_{attn}$ with $d_{attn} = Hd_h$, its share of $6N_{flop}$, and the context length at which the two are equal.

**(d)** (2 points) KV-cache bytes per token in bf16 for this model; for the same model with full multi-head attention; and with multi-head latent attention that caches a 512-dimensional latent plus a 64-dimensional decoupled RoPE key per layer. How many GiB does a batch of 8 sequences of 32,768 tokens need with GQA and with MHA?

### A6 · Optimizers and precision (10 points, 10 min)

**(a)** (3 points) Gradient descent with momentum on one direction of the quadratic $\tfrac h2x^2$. EMA momentum: $m_t = \beta m_{t-1} + (1-\beta)hx_{t-1}$, $x_t = x_{t-1} - \eta m_t$. Write the $2\times2$ matrix that maps $(x_{t-1}, m_{t-1})$ to $(x_t, m_t)$ and its trace and determinant. Use the fact that such a recursion is stable when $|\det| < 1$ and $|\mathrm{tr}| < 1 + \det$ to derive the largest stable $\eta h$. Repeat for heavy-ball momentum $m_t = \beta m_{t-1} + hx_{t-1}$. Evaluate both limits at $\beta = 0.9$ and $\beta = 0.95$.

**(b)** (3 points) A weight $\theta$ that the loss never uses (its loss gradient is exactly 0), with $\theta_0 = 1$. (i) `torch.optim.Adam` with `lr=1e-3`, `betas=(0.9, 0.999)`, `eps=1e-8` and `weight_decay=λ`, which adds $\lambda\theta$ to the gradient (L2). Give $\theta_1$, show that the trajectory does not depend on $\lambda$ (as long as $\lambda\theta \gg$ `eps`), and estimate when $\theta$ halves. (ii) `torch.optim.AdamW` with `lr=1e-3` and `weight_decay=0.1`: give $\theta$ after 1,000 steps and the step at which it halves. What does this say about L2 regularization in Adam?

**(c)** (2 points) Newton–Schulz with the cubic $\varphi(s) = 1.5s - 0.5s^3$ acting on each singular value. Iterate it three times from $s = 0.5$. Compute $\varphi(1.9)$, and explain why Muon divides the gradient by its Frobenius norm first. An orthogonalized update for a $768\times3072$ weight has which RMS, and which factor scales it to the RMS of 0.2 that Moonlight matches to AdamW?

**(d)** (2 points) bf16 weights updated with round-to-nearest. (i) $w = 1.0$ receives $+0.001$ per step for 100 steps: the final value? (ii) $w = 0.3$ (stored as 0.30078125) receives $+0.0011$ per step for 10 steps: the final value, against the exact one? (iii) With stochastic rounding in (i): the mean and standard deviation of the final value?

### A7 · FlashAttention (8 points, 7 min)

**(a)** (3 points) The online softmax for one query over five keys in two chunks. Scores $s = (-\infty, -\infty, \ln2, 0 \mid \ln4)$ (the first two keys are masked) and scalar values $v = (0, 0, 6, 2 \mid 10)$. Run the $(m, \ell, \mathrm{acc})$ recurrence over chunk 1 (keys 1–4) and then chunk 2 (key 5): give the state after each chunk, the output $O$ and the log-sum-exp. Then merge the two chunks' independent results $(O_1, \mathrm{lse}_1)$ and $(O_2, \mathrm{lse}_2)$ with the LSE merge and check that you get the same $O$. What should a chunk whose keys are all masked return, and what goes wrong in $e^{m_{old} - m_{new}}$ if the code doesn't guard it?

**(b)** (3 points) Causal FlashAttention forward with $N = 4096$ and $128\times128$ tiles: how many (query tile, key tile) pairs are computed if fully masked tiles are skipped, and what fraction of the full grid is that? Chunked prefill: 256 new queries at the end of a 4,096-token sequence (3,840 keys already cached), same tiles. How many tiles are computed with the correct bottom-right mask, and how many with a top-left mask?

**(c)** (2 points) Standard attention moves $\Theta(Nd + N^2)$ elements between HBM and SRAM, and FlashAttention $\Theta(N^2d^2/M)$. Evaluate the ratio (constants 1) for $N = 4096$, $d = 128$ and $M = 65{,}536$ elements. What is its limit as $N\to\infty$, and what does that say about head dimension and SRAM size?

### A8 · Parallelism (9 points, 8 min)

**(a)** (3 points) A ring all-reduce of $S = 2$ GB of gradients over $n = 8$ GPUs, with latency $\alpha = 20\,\mu$s per message and link bandwidth $1/\beta = 50$ GB/s: $T = 2(n-1)(\alpha + S\beta/n)$. Give $T$, the algorithm bandwidth and the bus bandwidth. How much pure latency is added if the gradients are all-reduced as 300 separate tensors instead of one? With buckets of $b$ bytes, the latency share of a bucket's time is about $n\alpha/(b\beta)$: evaluate it at 25 MB, and give the bucket size that brings it to 5%.

**(b)** (3 points) ZeRO with $\Psi = 3$B parameters, mixed-precision Adam ($K = 12$ bytes of optimizer state per parameter) and $N_d = 16$ data-parallel GPUs. Give the model-state memory per GPU for plain DP and ZeRO stages 1, 2 and 3. With 10 GB of activations on a 24 GB GPU, which stages fit? How does each stage's communication per step compare with DP's?

**(c)** (3 points) GPipe with $K = 8$ stages and $M$ micro-batches. Give the bubble fraction at $M = 32$ and the smallest $M$ that brings it to 10% or below. With a fixed global batch, why can't you make $M$ as large as you like?

### A9 · Scaling laws and modern blocks (9 points, 9 min)

**(a)** (3 points) Fit $L(N, D) = E + A/N^\alpha + B/D^\beta$ with $C = 6ND$, $\alpha = 0.3$ and $\beta = 0.2$. Derive the exponents in $N^*\propto C^a$ and $D^*\propto C^b$. With 10 times the compute, by what factors do $N^*$ and $D^*$ grow? At the optimum, what is the ratio $(A/N^\alpha)/(B/D^\beta)$? With which power of $C$ does the reducible loss fall, and by what factor per 10 times the compute?

**(b)** (2 points) An IsoFLOP slice at $C = 6\times10^{18}$ gives losses 3.30, 3.10 and 3.20 at $\ln N = 18, 19, 20$. Fit a parabola in $x = \ln N - 19$ and give the vertex, $N^*$, $L^*$, $D^*$ and $D^*/N^*$.

**(c)** (2 points) Show that RoPE scores depend only on the offset: for a single 2-D pair, $\langle R_mq, R_nk\rangle$ is a function of $n - m$. A model computes the angle $m\theta_0$ ($\theta_0 = 1$ radian per position) in bf16 at position $m = 20{,}000$. What is the bf16 spacing there, and the worst-case angle error? What is the fix?

**(d)** (2 points) DeepSeek-V3 bias-only load balancing with four experts. One batch sends (3, 9, 6, 6) tokens to them; the update speed is $\gamma = 0.01$ and the biases start at 0. Give the new biases. Which computation uses the bias and which does not, and why is this better than an auxiliary balance loss?

### A10 · Data (8 points, 7 min)

**(a)** (3 points) MinHash LSH with 120 hash functions in $b$ bands of $r$ rows. For $(b, r) = (8, 15)$, $(12, 10)$ and $(20, 6)$, give the approximate threshold $(1/b)^{1/r}$. For $(12, 10)$, give the probability that a pair becomes a candidate at Jaccard similarity $s = 0.5, 0.7, 0.8, 0.9$. What is the standard deviation of the 120-hash MinHash estimate of a Jaccard similarity of 0.9?

**(b)** (2 points) A Bloom filter for exact deduplication of $n = 10^9$ paragraphs at a false-positive rate of $10^{-3}$: the optimal number of bits $m$ (in bits and GB) and of hash functions $k$. What is the false-positive rate with that $m$ if you use $k = 5$?

**(c)** (2 points) A quality classifier trained on balanced classes (reference text against crawl) outputs $P(y = 1\mid x) = 0.9$. Which density ratio $p_+(x)/p_-(x)$ does that imply? And if the same output came from a classifier trained on 90% reference and 10% crawl?

**(d)** (1 point) An ablation with 4 seeds per arm: all 4 runs on filtered data beat all 4 on unfiltered data. Give the exact one-sided permutation p-value.

### A11 · Debugging by reading (8 points, 7 min)

This code trains a GPT with RoPE and a KV cache, then generates greedily. `STEPS = 10_000` and `ACCUM = 4`. `rope(x, start)` rotates positions `start .. start+T-1` of `x` correctly; `cache.append(k, v)` concatenates along the sequence axis and returns all keys and values so far; `GPT` stacks pre-norm blocks of `Attn` and an MLP, has no dropout, and is correct apart from what is shown. Batches contain no padding. It runs without an error. It has exactly **four bugs** that change the numbers it prints or the text it generates. For each one, give the line(s), the symptom you would see, and a one-line fix. (2 points each.)

```
 1  class Attn(nn.Module):
 2      def __init__(self, d, H):
 3          super().__init__(); self.H, self.hd = H, d // H
 4          self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
 5      def forward(self, x, cache=None, start_pos=0):          # x: (B, T, d)
 6          B, T, _ = x.shape
 7          q, k, v = self.qkv(x).view(B, T, 3, self.H, self.hd).permute(2, 0, 3, 1, 4)  # each (B, H, T, hd)
 8          q, k = rope(q, start_pos), rope(k, start_pos)
 9          if cache is not None:
10              k, v = cache.append(k, v)                         # (B, H, S, hd): all keys so far
11          S = k.shape[2]
12          att = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
13          mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
14          att.masked_fill(~mask, float("-inf"))
15          y = att.softmax(-1) @ v
16          return self.o(y.transpose(1, 2).reshape(B, T, -1))
17
18  model = GPT(vocab=32000, d=768, H=12, L=12).cuda().to(torch.bfloat16)
19  opt = torch.optim.AdamW(model.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=0.1)
20  warm_cos = lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS))
21  sched = torch.optim.lr_scheduler.LambdaLR(opt, warm_cos)
22  for step in range(STEPS):
23      for micro in range(ACCUM):
24          xy = next(batches).cuda()                            # (8, 1025) int64 token ids
25          logits = model(xy[:, :-1]).float()
26          loss = F.cross_entropy(logits.flatten(0, 1), xy[:, 1:].flatten()) / ACCUM
27          loss.backward()
28          sched.step()
29      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
30      opt.step()
31      opt.zero_grad(set_to_none=True)
32      if step % 500 == 0: print(step, ACCUM * loss.item(), sched.get_last_lr()[0])
33
34  @torch.no_grad()
35  def generate(model, prompt, n_new):                          # prompt: (1, P) int64
36      model.eval(); cache = model.new_cache()
37      logits = model(prompt, cache=cache, start_pos=0)
38      out = prompt
39      for _ in range(n_new):
40          nxt = logits[:, -1].argmax(-1, keepdim=True)
41          out = torch.cat([out, nxt], dim=1)
42          logits = model(nxt, cache=cache, start_pos=out.shape[1])
43      return out
```

### A12 · Design trade-offs (6 points, 6 min)

Answer each in two or three sentences, with numbers where they decide the question.

**(a)** (2 points) You serve an 8B model ($L = 32$, 32 query heads of $d_h = 128$) at 32K context on one 80 GB GPU with 64 GiB left for a bf16 KV cache. Compare MHA, GQA with 8 KV heads, and MLA with a 512-dimensional latent plus a 64-dimensional RoPE key per layer: bytes per token, GiB per 32K sequence, and how many sequences fit. What does MLA cost you in return?

**(b)** (2 points) A 1B-parameter multilingual model with $d = 2048$ and untied embeddings: a 32K or a 128K vocabulary? Give the embedding-plus-head parameters and the LM-head FLOPs per token for each, and say what you would measure to decide.

**(c)** (2 points) You have a 1T-token crawl pool scored by a quality classifier and a budget of 400B training tokens. Train on the top 10% repeated for 4 epochs, or on the top 40% once? Say which you expect to win, why, and the experiment that would settle it.

---

## Part B · Coding (100 points, 85 minutes)

Open [`exams/e2/exam.py`](exam.py). It has five stubs that raise `NotImplementedError` (plus a provided helper, `feature_buckets`, for B2). Each docstring is the complete specification: shapes, dtypes, equations, edge cases and constraints. Write your code in that file; private helper functions are fine.

| Problem | Function | Weeks | Points | Minutes (guide) |
|---|---|---|---|---|
| B1 | `sgns_sgd_step`: one SGD step of skip-gram with negative sampling, with hand-derived gradients and repeated ids | 6, 11 | 14 | 10 |
| B2 | `dsir_select`: data selection by importance resampling, with hashed n-gram densities and Gumbel top-k | 6, 12 | 18 | 14 |
| B3 | `unigram_lattice`: the unigram tokenizer's lattice: partition function, Viterbi, bits per character and exact sampling | 6, 8 | 20 | 16 |
| B4 | `flash_decode`: split-KV decoding attention with GQA, ragged cache lengths and an LSE merge | 7, 10, 11 | 22 | 20 |
| B5 | `zero1_adamw_step`: a simulated ZeRO-1 AdamW step with flat padded shards, token-weighted gradients and global-norm clipping | 9, 10 | 26 | 25 |
| | **Total** | | **100** | **85** |

- **Grade yourself** with `python exams/e2/test_exam.py`. A problem scores its points times the share of its tests that pass, and the script prints the total. `python -m pytest exams/e2 -q -k b4` runs one problem's tests. Everything runs on the CPU in a few seconds.
- **Allowed:** NumPy and PyTorch, as imported at the top of `exam.py`, and Python's `help()`. **Not allowed:** notes, your weekly code, the web, AI assistants, and opening `test_exam.py` or `solutions/`.
- **Constraints count.** A few docstring constraints can't be measured by a test (for example "no autograd" in B1, or "never expand K/V" in B4). When you grade yourself, read your code against them: [the answer key](../../solutions/exams/e2/answers.md#part-b-constraint-checks) lists them, and each broken one costs half that problem's points.
- **Strategy:** read all five docstrings first (5 minutes), and do them in order of confidence. A clean, correct solution to four problems beats five half-done ones. B2, B3 and B5 fix a random-number or memory-layout protocol exactly: follow it to the letter, because the tests compare against it. Test edge cases yourself in a scratch cell before you rerun the grader.

---

## After the exam: grading and the review week

1. **Grade.** Part A against the rubric, strictly. Part B with `python exams/e2/test_exam.py`, then the constraint checks. Write both scores in your journal.
2. **Pass (≥ 80 on both parts):** go on to [Week 13](../../weeks/w13/README.md). Still redo every question where you lost more than a third of its points, without notes, the following evening.
3. **Fail (< 80 on either part):** take a **review week** before Week 13, built from the questions you missed. Repeat it until you pass:
   - **List the misses:** every Part A question where you scored under 70% of its points, and every Part B problem under 80%.
   - **Map them to the weeks** with the table below. That gives the notes sections to re-read and the exercises to redo.
   - **Budget the week like any other (about 40 h):** about 50% re-learning (read the sections with a pen and rerun every code block), 30% redoing the listed exercises from blank stubs (`git stash` your old solutions first) and the debug drills, and 20% for that week's ✅ gate questions out loud, a one-page derivation sheet per missed topic, and the retake.
   - **Retake at the end of the week, under exam conditions.** Part A: the failed questions with the **retake variants** in [`answers.md`](../../solutions/exams/e2/answers.md#retake-variants) (new numbers; don't read the worked answers first), plus the questions you missed. Part B: save your attempt elsewhere, restore the blank file with `git checkout -- exams/e2/exam.py`, and redo the failed problems from scratch in their time guide.

| Item | Week | Notes sections to re-read | Exercises and drills to redo |
|---|---|---|---|
| A1 | 6 | §2.2, §2.3, §2.4, §3.1, §3.2 | Ex 2 `word2vec_tables`, Ex 4 `sgns_loss`, Ex 6a–6b `huffman_codes`, `hs_log_probs`; D1 `debug_sgns` |
| A2 | 6 | §6.1, §6.2, §6.3 | Ex 8 `tbptt_batches`, Ex 9 `lstm_cell`, Ex 10 `rnn_bptt`; D2 `debug_charrnn` |
| A3 | 7 | §2, §3, §7, §9.1 | Ex 3 `scaled_dot_product_attention`, Ex 4 `label_smoothed_cross_entropy`, Ex 9 `attention_backward` |
| A4 | 8 | §2, §3, §6, §7.1, §8 | Ex 1 `lm_metrics`, Ex 2 `StreamingDetokenizer`, Ex 3 `learn_bpe_sennrich`, Ex 4 `bpe_dropout_encode`; D1 `debug_bpe_merge` |
| A5 | 8, 11 | W8 §10; W11 §1.1–§1.3, §6.1, §6.2, §7.1 | W11 Ex 1 `param_counts`, `kv_cache_bytes`, Ex 2 `forward_flops`; W9 Ex 2 `train_flops_per_token` |
| A6 | 9 | §2.2, §3.1, §7.1–§7.3, §8.2, §8.3 | Ex 5 `stochastic_round_bf16`, Ex 7 `newton_schulz`, Ex 8 `Muon`; D2 `debug_bf16_master` |
| A7 | 7, 10 | W7 §8; W10 §3.2–§3.4, §3.6 | W10 Ex 4 `online_logsumexp`, Ex 5 `merge_attention_states`, Ex 7 `flash_attention_forward`; W10 D1 `debug_flash_causal` |
| A8 | 10 | §4.1, §4.2, §6.1, §6.2, §7 | Ex 2 `zero_accounting`, Ex 3 `ring_collective_time`, Ex 9 `BucketedDDP` |
| A9 | 11 | §2.2, §2.5, §3.2, §3.4, §7.3 | Ex 3 `chinchilla_optimal`, Ex 4 `rope`, Ex 6 `isoflop_minimum`, Ex 7 `update_router_bias` |
| A10 | 12 | §4.1, §5.2–§5.4, §8 | Ex 4 `lsh_match_probability`, `choose_lsh_params`, Ex 7 `bloom_params`, Ex 8 `quality_scores` |
| A11 | 7, 9, 11 | W7 §3, §9.3; W9 §4.2, §7.2; W11 §3.3 | W7 D1 `debug_causal_lm`, D2 `debug_kv_generate`; W9 D1 `debug_accum_schedule`, D2 `debug_bf16_master`; W11 D1 `debug_kv_rope` |
| A12 | 8, 11, 12 | W8 §8, §10; W11 §6; W12 §4.1, §8 | W11 Ex 10 `mla_attention`; W8 Ex 1 `lm_metrics` |
| B1 | 6, 11 | W6 §2.2; W11 §7.4 | W6 Ex 4 `sgns_loss`; W11 Ex 8 `moe_forward` |
| B2 | 6, 12 | W6 §2.3; W12 §4.1, §7 | W12 Ex 8 `hashed_ngram_ids`, `quality_scores`; W12 D2 `debug_hashed_features` |
| B3 | 6, 8 | W6 §5.1; W8 §7.2, §8 | W8 Ex 8 `unigram_viterbi`, Ex 10 `unigram_em_step` |
| B4 | 7, 10, 11 | W7 §9.3; W10 §3.2, §3.4; W11 §6.1 | W7 Ex 7 `KVCache`; W10 Ex 5 `merge_attention_states`; W11 Ex 5 `gqa_attention` |
| B5 | 9, 10 | W9 §2, §4.1, §4.2; W10 §6.3 | W9 Ex 6 `accumulate_gradients`; W10 Ex 10 `ZeroOneAdamW` |
