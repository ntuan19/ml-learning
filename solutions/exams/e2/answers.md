# Exam 2 · Answer key and grading rubric

Worked answers for [Part A](../../../exams/e2/exam.md#part-a--written-100-points-95-minutes), a rubric for each question, notes and the constraint checks for Part B, and retake variants. Every number below was computed and checked in Python (NumPy and PyTorch): Huffman trees, BPE merges and BPE-dropout by enumeration, the attention backward pass with autograd, the Adam and AdamW trajectories with `torch.optim`, and bf16 rounding with real bf16 tensors.

**How to grade Part A.** Grade each part against its rubric line. Give the points for a step when it is present and correct, even if a later step goes wrong; deduct once for an arithmetic slip and carry the wrong value forward (no double penalty). A bare final answer without the derivation it asks for earns at most half the points. Numeric answers within rounding of the key are correct. Pass: at least 80 of 100.

| Q | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | A9 | A10 | A11 | A12 | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Points | 8 | 7 | 9 | 9 | 9 | 10 | 8 | 9 | 9 | 8 | 8 | 6 | 100 |

---

## A1 · Word vectors (8)

**(a)** Each of the $\#(w)$ pairs with center $w$ draws $k$ negatives, and each is $c$ with probability $P_n(c)$. The terms of the expected objective that contain $x = v_w\cdot u_c$ are

$$\ell(x) = \#(w,c)\log\sigma(x) + k\,\#(w)\,P_n(c)\log\sigma(-x).$$

With $\frac{d}{dx}\log\sigma(x) = 1 - \sigma(x)$ and $\frac{d}{dx}\log\sigma(-x) = -\sigma(x)$:

$$\ell'(x) = \#(w,c)\,(1-\sigma(x)) - k\,\#(w)P_n(c)\,\sigma(x) = 0 \iff e^{x} = \frac{\sigma}{1-\sigma} = \frac{\#(w,c)}{k\,\#(w)\,P_n(c)},$$

so $x^* = \ln\dfrac{\#(w,c)}{\#(w)P_n(c)} - \ln k$. It is a maximum because $\ell'' = -(\#(w,c) + k\#(w)P_n(c))\,\sigma(1-\sigma) < 0$. With the unigram distribution for $P_n$ this is $\mathrm{PMI}(w,c) - \ln k$. Numbers: $8/(4\cdot100\cdot0.01) = 2$, so $x^* = \ln 2 = 0.693$ and $\sigma(x^*) = 2/3$. With $P_n(c) = 0.02$: $x^* = \ln 1 = 0$ and $\sigma = 1/2$. With $P_n(c) = 0.01$, $x^* \le 0$ exactly when $k \ge 8/(100\cdot0.01) = 8$.

*Rubric (3):* 1 for $\ell(x)$ with the expected negative count $k\#(w)P_n(c)$; 1 for the derivation of $e^{x^*}$; 0.5 for the four numbers; 0.5 for $k \ge 8$.

**(b)** Keep probability $\min(1, \sqrt{t/f})$. "of": $f = 1.6\times10^{-3}$, keep $\sqrt{10^{-4}/1.6\times10^{-3}} = 0.25$, so 400 survive. "otter": $f = 10^{-4}$, keep $\min(1, 1) = 1$, so all 100 survive. The count ratio drops from 16 to 4 (surviving counts go like $N\sqrt{tf}$, the square root of the frequency). As negatives, "of" is drawn 16 times as often as "otter" under the unigram distribution and $16^{3/4} = 8$ times as often under the 3/4 power.

*Rubric (2):* 1 for both keep probabilities and survivors; 0.5 for 16 → 4; 0.5 for 16 against 8.

**(c)** Huffman merges the two smallest counts each time: $2 + 3 = 5$ (A, B); $4 + 5 = 9$ (C with {A, B}); $9 + 10 = 19$ (with D). Code lengths: A 3, B 3, C 2, D 1. Expected sigmoid evaluations per pair: $(2\cdot3 + 3\cdot3 + 4\cdot2 + 10\cdot1)/19 = 33/19 = 1.737$. The entropy is $-\sum_w p_w\log_2 p_w = 1.723$ bits, so $H \le \mathbb E[L] < H + 1$ as for any optimal prefix code (here only 0.014 bits above). Kraft: $2^{-3} + 2^{-3} + 2^{-2} + 2^{-1} = 1$, as for every full binary tree. A full softmax would need 4 dot products and a normalizer; the tree has $|V| - 1 = 3$ inner vectors. Normalization: each inner node splits the probability that reaches it into $\sigma(x)$ and $\sigma(-x) = 1 - \sigma(x)$, so by induction over the tree the leaf probabilities sum to 1.

*Rubric (3):* 1 for the tree and the lengths; 1 for $\mathbb E[L] = 1.737$ and $H = 1.723$ with the comparison; 0.5 for Kraft; 0.5 for the normalization sentence.

## A2 · Recurrent language models (7)

**(a)** $W^\top W = \mathrm{diag}(0.25, 4)$, so the singular values are 2 and 0.5 and $\lVert W\rVert_2 = 2$. The trace is 0 and the determinant $-1$, so the eigenvalues are $\pm1$ (indeed $W^2 = I$). Back through one step, $W^\top(1, 0) = (0, 2)$ (norm 2), then $W^\top(0, 2) = (1, 0)$ (norm 1). The norms for $t = 9, 8, \dots, 0$ alternate $2, 1, 2, 1, \dots$, and after an even number of steps $\partial L/\partial h_0 = (W^\top)^{10}(1, 0) = (1, 0)$: norm 1, against the bound $2^{10} = 1024$. The long-run behaviour is set by the **spectral radius** $\rho(W) = 1$: $\lVert (W^\top)^k\rVert^{1/k} \to \rho(W)$, so gradients over $k$ steps scale like $\rho^k$ and vanish for $\rho < 1$ or explode for $\rho > 1$. The norm bound is tight only for normal matrices; this $W$ is non-normal, so one step can stretch by 2 but the next shrinks by 2.

*Rubric (3):* 1 for $\lVert W\rVert_2$ and the eigenvalues; 1 for the alternating norms and 1 against 1024; 1 for the spectral-radius explanation (accept non-normality or Gelfand's formula).

**(b)** We need $\sigma(b_f)^{100} = e^{-1}$, so $\sigma(b_f) = e^{-0.01} = 0.99005$ and $b_f = \ln\frac{0.99005}{0.00995} = 4.600$. With $b_f = 0$, $0.5^{100} = 7.9\times10^{-31}$ survives: nothing. The trap: `nn.LSTM` has two bias vectors, `bias_ih_l0` and `bias_hh_l0`, which are added, and the forget gate is the second quarter `[H:2H]` of each (gate order i, f, g, o). Setting both to 4.6 gives $b_f = 9.2$, which keeps 99% after 100 steps (the cell can barely forget). Set one to 4.6 and the other to 0, or 2.3 each.

*Rubric (2):* 1 for $b_f = 4.6$ with the derivation; 0.5 for $7.9\times10^{-31}$; 0.5 for the two added biases.

**(c)** $n = \lfloor (N-1)/B\rfloor = \lfloor 10^6/8\rfloor = 125{,}000$, so $125{,}000/125 = 1{,}000$ chunks. Row 3 starts at $3n = 375{,}000$, and column 0 of chunk 2 is column 250 of the row: input index 375,250, target 375,251. With `reshape(n, B).T`, row $b$ is `stream[b], stream[b+8], stream[b+16], ...`. The target is still the next token of each input, but the state carried from column $t$ to column $t + 1$ has read a token 8 positions back, so every row's history is a strided sequence of every 8th token: the context is the wrong text, and the model can learn little beyond bigram statistics.

*Rubric (2):* 1 for $n$, the chunk count and both indices; 1 for the stride explanation.

## A3 · Attention by hand (9)

**(a)** $S = Kq/\sqrt2 = (\ln3, 0)$, $P = (3/4, 1/4)$, $O = \tfrac34(2, 0) + \tfrac14(0, 4) = (1.5, 1)$.

*Rubric (2):* 1 for $S$ and $P$; 1 for $O$.

**(b)** $\bar v_j = P_j\bar O$: $\bar v_1 = (0.75, -0.75)$, $\bar v_2 = (0.25, -0.25)$. $\bar P = (v_1\cdot\bar O, v_2\cdot\bar O) = (2, -4)$. $D = \bar O\cdot O = 1.5 - 1 = 0.5$ (check: $\sum_j P_j\bar P_j = 1.5 - 1$). $\bar S = P\odot(\bar P - D) = (0.75\cdot1.5,\ 0.25\cdot(-4.5)) = (1.125, -1.125)$. Then $\bar q = \sum_j\bar S_jk_j/\sqrt2 = (1.125, -1.125)/\sqrt2 = (0.7955, -0.7955)$ and $\bar k_j = \bar S_j\,q/\sqrt2$ with $q/\sqrt2 = (\ln3, 0)$: $\bar k_1 = (1.125\ln3, 0) = (1.2359, 0)$, $\bar k_2 = (-1.2359, 0)$. The sum: $\sum_j\bar S_j = \sum_jP_j\bar P_j - D\sum_jP_j = D - D = 0$. It must hold because softmax is unchanged when the same constant is added to every score, so the gradient with respect to the scores is orthogonal to $\mathbf 1$. $D$ comes from $O$ because $D = \sum_jP_j\bar P_j = \sum_jP_j\,v_j\cdot\bar O = O\cdot\bar O$: it needs only $O$ and $\bar O$ ($N\times d$), never the $N\times N$ matrix $P$, which FlashAttention doesn't store. The backward pass computes $D$ once per row and then recomputes $P$ tile by tile.

*Rubric (4):* 1 for $\bar v$ and $\bar P$; 1 for $D$ and $\bar S$; 1 for $\bar q$, $\bar k_1$, $\bar k_2$; 0.5 for the zero sum with the reason; 0.5 for why $D$ uses $O$.

**(c)** The correct (bottom-right) mask lets new query $i$, at absolute position $4 + i$, see keys $0..4+i$: $5 + 6 + 7 = 18$ pairs. `tril()` aligns the triangle to the top-left: $1 + 2 + 3 = 6$ pairs, and the first new token sees only key 0, the first cached token, not the rest of the prompt or itself.

*Rubric (1):* 0.5 for 18; 0.5 for 6 with what the first token sees.

**(d)** $q_y = 0.9 + 0.02 = 0.92$ and the other four are 0.02. The loss is $H(q, p) = H(q) + \mathrm{KL}(q\Vert p) \ge H(q)$, with equality at $p = q$: the minimum is $H(q) = -0.92\ln0.92 - 4\cdot0.02\ln0.02 = 0.0767 + 0.3130 = 0.3897$ nats. At $p = q$, the hard-label NLL is $-\ln0.92 = 0.0834$ and the perplexity $1/0.92 = 1.087$. So a smoothed model is under-confident by design: compare models by NLL or perplexity on hard labels (never the smoothed training loss), and expect the smoothed model's perplexity to be a little worse even when its accuracy or BLEU is better (Vaswani et al.: smoothing "hurts perplexity").

*Rubric (2):* 1 for $H(q) = 0.390$ at $p = q$ with the reason; 0.5 for 0.0834 and 1.087; 0.5 for the comparison point.

## A4 · Tokenizers (9)

**(a)** Initial counts: (t, a) 7 (tat 4 + tart 3), (a, t) 6 (tat 4 + rat 2), (a, r) 8 (tart 3 + art 5), (r, t) 8 (tart 3 + art 5), (r, a) 2 (rat). The merges:

1. (r, t), 8: the tie with (a, r) goes to the greater pair, since "r" > "a". Words: `t a t`, `t a rt`, `a rt`, `r a t`.
2. (a, rt), 8 (tart 3 + art 5), ahead of (t, a) 7. Words: `t a t`, `t art`, `art`, `r a t`.
3. (a, t), 6 (tat 4 + rat 2); (t, a) has fallen to 4 and (t, art) is 3. Words: `t at`, `t art`, `art`, `r at`.
4. (t, at), 4, ahead of (t, art) 3 and (r, at) 2.

Final segmentations: tat → `tat`, tart → `t art`, art → `art`, rat → `r at`. "tartar" = `t a r t a r` → (r, t): `t a rt a r` → (a, rt): `t art a r`; no (a, t) or (t, at) is left, so `t | art | a | r`. Under the paper's rule the scan meets (t, a) 7 and (a, t) 6 in "tat", then (a, r) with 8 in "tart" before (r, t): **(a, r)** is merged first, and every later merge can change.

*Rubric (3):* 0.5 for the initial counts; 1 for merges 1–2, including the tie; 0.5 for merges 3–4; 0.5 for the segmentations, including "tartar"; 0.5 for (a, r).

**(b)** Step 1 has two candidates, (a, a) at position 0 (rank 0) and (a, b) at position 1 (rank 1).

- (a, a) survives (0.8): `aa b`. Step 2's only candidate is (aa, b): it survives (0.8) to give `aab`, P = 0.64, or is dropped and encoding stops at `aa b`, P = 0.16.
- (a, a) dropped, (a, b) survives ($0.2\times0.8$): `a ab`. (a, ab) is not a merge, so stop: P = 0.16.
- Both dropped ($0.2^2$): `a a b`, P = 0.04.

The expected number of tokens is $0.64\cdot1 + 0.32\cdot2 + 0.04\cdot3 = 1.40$. Redrawing until something survives never returns `aa b` or `a a b` (it returns `aab` with probability $0.8/0.96 = 0.833$ and `a ab` with 0.167).

*Rubric (2):* 1 for the distribution; 0.5 for 1.40; 0.5 for the two segmentations it never returns.

**(c)** Streaming: after token 1 it prints "H" and holds `E2 82`, an incomplete 3-byte sequence; after token 2 it prints "€!". Decoding each token on its own prints `'H�'` and then `'�!'`, so the user sees "H��!" and the euro sign is lost.

*Rubric (2):* 1 for each behaviour.

**(d)** Perplexity per token: A $e^{2.9} = 18.2$, B $e^{3.4} = 30.0$. Bits per byte = nats per token / ($\ln2\cdot$ bytes per token): A $2.9/(0.6931\cdot4.4) = 0.951$, B $3.4/(0.6931\cdot5.2) = 0.943$. **B is better**: it spends fewer bits per byte of the same text. Perplexity is per token, and B's tokens carry more bytes each, so each one is harder to predict. Across tokenizers, compare only per byte (or per character).

*Rubric (2):* 0.5 for the perplexities; 1 for both BPB values; 0.5 for the conclusion and the reason.

## A5 · Counting a model (9)

**(a)** Attention: $W_q$ and $W_o$ are $2048\times2048$ ($2\times4{,}194{,}304$), and $W_k$ and $W_v$ are $2048\times512$ ($2\times1{,}048{,}576$): **10,485,760**. FFN: $3\cdot2048\cdot5632 =$ **34,603,008**. Norms: $2\cdot2048 = 4{,}096$. Per layer: **45,092,864**. Total: $24\times45{,}092{,}864 = 1{,}082{,}228{,}736$, plus the embedding and the head ($2\times65{,}536{,}000$) and the final norm (2,048): **1,213,302,784** ≈ 1.21B.

*Rubric (3):* 1 for attention, with the smaller K and V; 1 for the FFN and norms; 1 for the total.

**(b)** One expert has $3\cdot2048\cdot1408 = 8{,}650{,}752$ parameters, and the router $2048\cdot16 = 32{,}768$. Per MoE block: total $32{,}768 + 17\times8{,}650{,}752 =$ **147,095,552**; active (router, 2 routed experts and the shared one) $32{,}768 + 3\times8{,}650{,}752 =$ **25,985,024**. (With the layer's attention and norms added: 157,585,408 total and 36,474,880 active; accept these too.) Model: total $24\times(10{,}485{,}760 + 147{,}095{,}552 + 4{,}096) + 131{,}074{,}048 =$ **3,913,123,840** ≈ 3.91B; active $24\times(10{,}485{,}760 + 25{,}985{,}024 + 4{,}096) + 131{,}074{,}048 =$ **1,006,471,168** ≈ 1.01B.

*Rubric (2):* 1 for the per-layer numbers; 1 for the model totals.

**(c)** $N_{flop} = 24\times(10{,}485{,}760 + 34{,}603{,}008) + 65{,}536{,}000 = 1{,}147{,}666{,}432$, so $6N_{flop} = 6.886\times10^9$. Attention: $12\cdot24\cdot4096\cdot2048 = 2.416\times10^9$, which is **35.1%** of $6N_{flop}$ (9.30 GFLOPs per token in all). The two are equal at $T = 6N_{flop}/(12Ld_{attn}) = 6{,}885{,}998{,}592/589{,}824 =$ **11,675**.

*Rubric (2):* 1 for $N_{flop}$ and $6N$; 0.5 for the attention term and its share; 0.5 for $T$.

**(d)** GQA: $2\,(K, V)\cdot L\cdot H_{kv}\cdot d_h\cdot 2$ bytes $= 2\cdot24\cdot4\cdot128\cdot2 =$ **49,152 B** (48 KiB). MHA: **196,608 B** (192 KiB, 4 times as much). MLA: $24\cdot(512 + 64)\cdot2 =$ **27,648 B** (27 KiB). A batch of $8\times32{,}768 = 262{,}144$ tokens needs **12 GiB** with GQA and **48 GiB** with MHA (MLA: 6.75 GiB).

*Rubric (2):* 1 for the three per-token numbers; 1 for the two batch sizes.

## A6 · Optimizers and precision (10)

**(a)** EMA momentum: $x_t = (1 - \eta h(1-\beta))\,x_{t-1} - \eta\beta\,m_{t-1}$ and $m_t = (1-\beta)h\,x_{t-1} + \beta\,m_{t-1}$, so

$$A = \begin{pmatrix}1 - \eta h(1-\beta) & -\eta\beta\\ (1-\beta)h & \beta\end{pmatrix},\quad \mathrm{tr}A = 1 + \beta - \eta h(1-\beta),\quad \det A = \beta(1 - \eta h(1-\beta)) + \eta\beta h(1-\beta) = \beta.$$

$|\det| = \beta < 1$ holds. $\mathrm{tr} < 1 + \beta$ holds for every $\eta h > 0$, and $\mathrm{tr} > -(1+\beta)$ gives $\eta h(1-\beta) < 2(1+\beta)$:

$$\eta h < \frac{2(1+\beta)}{1-\beta} = 38\ (\beta = 0.9),\quad 78\ (\beta = 0.95).$$

Heavy ball: $x_t = (1 - \eta h)x_{t-1} - \eta\beta m_{t-1}$ and $m_t = hx_{t-1} + \beta m_{t-1}$, with trace $1 + \beta - \eta h$ and determinant $\beta$, so $\eta h < 2(1+\beta)$: 3.8 and 3.9. The two forms are the same dynamics with $\eta_{heavy} = \eta_{EMA}(1-\beta)$, which is why the EMA limit is $1/(1-\beta)$ times larger.

*Rubric (3):* 1 for the matrix, trace and determinant; 1 for the EMA limit; 0.5 for the heavy-ball limit; 0.5 for the four numbers.

**(b)** (i) The gradient is $g_t = \lambda\theta_t$. Step 1: $\hat m_1 = g_1$ and $\hat v_1 = g_1^2$, so the step is $\mathrm{lr}\cdot g_1/(|g_1| + \epsilon) \approx \mathrm{lr}$ and $\theta_1 = 0.999$. Invariance: scaling every gradient by $\lambda$ scales $\hat m$ by $\lambda$ and $\sqrt{\hat v}$ by $\lambda$, so $\hat m/(\sqrt{\hat v} + \epsilon)$ is unchanged while $\lambda\theta \gg \epsilon$. By induction (since $g_t = \lambda\theta_t$), the trajectory $\theta_t$ is the same for every $\lambda$. Halving: early on each step moves $\theta$ by about lr, so roughly 500 steps. It is a little slower, because the gradient shrinks with $\theta$ while $\hat v$ (a memory of about 1,000 steps) remembers the larger early gradients, so $\hat m/\sqrt{\hat v} < 1$. The exact values (simulated): $\theta_{100} = 0.9017$, $\theta_{500} = 0.5605$, and $\theta$ halves at step 584, identically for $\lambda = 0.01$, 0.1 and 1. (ii) AdamW: $\theta_t = (1 - \mathrm{lr}\cdot\lambda)^t = (1 - 10^{-4})^t$, so $\theta_{1000} = 0.9048$, and it halves after $\ln2/10^{-4} \approx 6{,}931$ steps. The meaning: in Adam, L2 is normalized away. Its strength doesn't depend on $\lambda$, and for weights with real gradients the decay term is divided by $\sqrt{\hat v}$, so it is weakest where the gradients are large. AdamW decouples the decay ($\theta \leftarrow \theta(1 - \mathrm{lr}\,\lambda)$), so $\lambda$ means what it says (Loshchilov and Hutter).

*Rubric (3):* 0.5 for $\theta_1$; 1 for the invariance argument; 0.5 for the halving estimate (accept 500–700 with a reason); 0.5 for the AdamW numbers; 0.5 for the meaning.

**(c)** $\varphi(0.5) = 0.6875$, $\varphi(0.6875) = 0.8688$, $\varphi(0.8688) = 0.9753$. $\varphi(1.9) = 2.85 - 3.4295 = -0.5795$. $\varphi$ maps $(0, \sqrt3)$ into $(0, 1]$, with its maximum $\varphi(1) = 1$, but above $\sqrt3 = 1.732$ singular values turn negative, and beyond about 2.2 the iteration grows without bound. Dividing by $\lVert G\rVert_F \ge \lVert G\rVert_2$ puts every singular value in $(0, 1]$. A $768\times3072$ orthogonalized update has 768 singular values equal to 1, so $\lVert O\rVert_F = \sqrt{768}$ and $\mathrm{RMS} = \sqrt{768/(768\cdot3072)} = 1/\sqrt{3072} = 0.0180$. Scale by $0.2\sqrt{3072} = 11.09$.

*Rubric (2):* 0.5 for the iterates; 0.5 for $\varphi(1.9)$ and the Frobenius reason; 1 for the RMS and the scale.

**(d)** (i) The bf16 spacing on $[1, 2)$ is $2^{-7} = 0.0078$. Half an ulp (0.0039) exceeds 0.001, so every step rounds back to 1.0: **1.0** after 100 steps, a complete stall. (ii) On $[0.25, 0.5)$ the spacing is $2^{-9} = 0.001953$, and $0.0011$ exceeds half an ulp (0.000977), so every step rounds **up** a full ulp: $0.30078125 + 10\times0.001953125 =$ **0.3203125**, against the exact $0.30078125 + 0.011 = 0.31178$. Round-to-nearest is biased either way: it stalls or overshoots. (iii) Each step rounds up with probability $0.001/0.0078125 = 0.128$, independently, and the ulp stays $2^{-7}$ on $[1, 2)$. The number of up-roundings is Binomial(100, 0.128), with mean 12.8 ulps, so $\mathbb E[w] = 1.1$ exactly (unbiased). The standard deviation is $\sqrt{100\cdot0.128\cdot0.872} = 3.34$ ulps $= 0.0261$.

*Rubric (2):* 0.5 for (i); 0.5 for (ii); 1 for (iii).

## A7 · FlashAttention (8)

**(a)** Chunk 1: $m = \ln2$, $\ell = 0 + 0 + e^0 + e^{-\ln2} = 1.5$, $\mathrm{acc} = 1\cdot6 + 0.5\cdot2 = 7$. Chunk 2: $m_{new} = \ln4$, so the old state is rescaled by $e^{\ln2 - \ln4} = 0.5$: $\ell = 0.75 + 1 = 1.75$ and $\mathrm{acc} = 3.5 + 10 = 13.5$. So $O = 13.5/1.75 = 54/7 = 7.714$ and $\mathrm{lse} = \ln4 + \ln1.75 = \ln7 = 1.946$. Independently: $(O_1, \mathrm{lse}_1) = (7/1.5, \ln2 + \ln1.5) = (14/3, \ln3)$ and $(O_2, \mathrm{lse}_2) = (10, \ln4)$. Merge: $\mathrm{lse} = \ln(e^{\ln3} + e^{\ln4}) = \ln7$ and $O = e^{\mathrm{lse}_1 - \mathrm{lse}}O_1 + e^{\mathrm{lse}_2 - \mathrm{lse}}O_2 = \tfrac37\cdot\tfrac{14}3 + \tfrac47\cdot10 = 54/7$, as before. An all-masked chunk must return $(O, \mathrm{lse}) = (0, -\infty)$: its merge weight $e^{-\infty - \mathrm{lse}} = 0$ makes it the identity. Unguarded, a running max that is still $-\infty$ (the first chunk of a row all masked, as for the early query rows of causal attention) gives $e^{-\infty - (-\infty)} = e^{\text{NaN}}$, and the NaN poisons $\ell$ and acc for the rest of the row; a fully masked row also gives $0/0$. The guard: use a safe max (0 in place of $-\infty$) in the exponents, and set $O = 0$ where $\ell = 0$.

*Rubric (3):* 1 for the states; 0.5 for $O$ and lse; 1 for the merge; 0.5 for the masked chunk and the NaN.

**(b)** There are 32 tiles per side, and a tile is computed when its key-tile index is at most its query-tile index: $32\cdot33/2 =$ **528** of 1,024 (51.6%). Chunked prefill: the queries sit at absolute positions 3,840–4,095, in two query tiles. With the bottom-right mask, the tile at 3,840–3,967 needs key tiles 0–30 (31 tiles) and the one at 3,968–4,095 needs tiles 0–31 (32): **63**. With a top-left mask, query rows 0–127 see key tile 0 only and rows 128–255 tiles 0–1: **3** tiles, which compute the wrong answer: each new token sees at most 256 keys and ignores nearly all of the 3,840 cached ones.

*Rubric (3):* 1 for 528 and the fraction; 1 for 63; 1 for 3 with the consequence.

**(c)** Standard: $Nd + N^2 = 524{,}288 + 16{,}777{,}216 = 17{,}301{,}504$. Flash: $N^2d^2/M = 16{,}777{,}216\cdot16{,}384/65{,}536 = 4{,}194{,}304$. Ratio **4.125**. As $N\to\infty$ the ratio tends to $M/d^2 = 4$: both are $\Theta(N^2)$ in traffic, and FlashAttention's saving factor is set by how many $d$-dimensional rows SRAM holds per pass. Larger SRAM or smaller heads help ($d = 64$ gives 16). The other win is memory: $O(N)$ instead of the $O(N^2)$ score matrix.

*Rubric (2):* 1 for the ratio; 1 for the limit and what it means.

## A8 · Parallelism (9)

**(a)** $S\beta/n = 2\times10^9/(8\cdot50\times10^9) = 5$ ms, so $T = 14\times(0.02 + 5)$ ms $=$ **70.28 ms**. algbw $= S/T =$ **28.46 GB/s**; busbw $=$ algbw $\cdot 2(n-1)/n =$ **49.80 GB/s**, close to the 50 GB/s link (the gap is latency). With 300 separate tensors, each all-reduce pays $2(n-1)\alpha = 0.28$ ms of latency: **84 ms** extra (83.7 ms if you count the 299 extra messages; accept either), more than the whole bandwidth time. Bucket share $n\alpha/(b\beta) = 8\cdot20\times10^{-6}\cdot50\times10^9/(25\times10^6) =$ **0.32** at 25 MB (the exact share, $\alpha/(\alpha + b\beta/n) = 20/82.5$, is 0.24). For 5%: $b = n\alpha/(0.05\beta) =$ **160 MB** (exactly, 152 MB).

*Rubric (3):* 1 for $T$; 1 for algbw and busbw; 0.5 for the 300-tensor latency; 0.5 for the bucket numbers.

**(b)** Model states per GPU: DP $16\Psi =$ **48 GB**; ZeRO-1 $4\Psi + 12\Psi/16 = 12 + 2.25 =$ **14.25 GB**; ZeRO-2 $2\Psi + 14\Psi/16 = 6 + 2.625 =$ **8.625 GB**; ZeRO-3 $16\Psi/16 =$ **3 GB**. With 10 GB of activations: 58, 24.25, 18.625 and 13 GB, so **ZeRO-2 and ZeRO-3 fit** in 24 GB. ZeRO-1 misses by 0.25 GB, and buffers and fragmentation make it worse. Communication: DP's all-reduce moves $2\Psi$ per rank. ZeRO-1 and ZeRO-2 do a reduce-scatter ($\Psi$) and a parameter all-gather ($\Psi$): $2\Psi$, the same as DP. ZeRO-3 all-gathers the parameters again in the backward pass: $3\Psi$, 1.5 times DP.

*Rubric (3):* 1.5 for the four memories; 0.5 for which fit; 1 for the communication.

**(c)** The bubble is $(K-1)/(M+K-1) = 7/39 =$ **17.9%** at $M = 32$. For 10% or less, $7/(M+7) \le 0.1$ needs $M \ge$ **63**. With a fixed global batch the micro-batch shrinks as $M$ grows. Small micro-batches have low arithmetic intensity (each stage's matmuls become memory-bound and utilization falls), per-micro-batch overheads (point-to-point latency, kernel launches) grow, and GPipe keeps the activations of all $M$ micro-batches in flight. $M$ also can't exceed the global batch.

*Rubric (3):* 1 for the bubble; 1 for $M = 63$; 1 for the reason.

## A9 · Scaling laws and modern blocks (9)

**(a)** Substitute $D = C/(6N)$: $f(N) = AN^{-\alpha} + B(6N/C)^\beta$, and $f'(N) = 0$ gives $\alpha AN^{-\alpha} = \beta BD^{-\beta}$. Then $N^{\alpha+\beta}\propto C^\beta$, so $N^*\propto C^{\beta/(\alpha+\beta)} = C^{0.4}$ and $D^*\propto C^{\alpha/(\alpha+\beta)} = C^{0.6}$. With 10 times the compute: $N^*\times10^{0.4} = 2.512$ and $D^*\times10^{0.6} = 3.981$. At the optimum $(A/N^\alpha)/(B/D^\beta) = \beta/\alpha = 2/3$. The reducible loss is $AN^{*-\alpha}(1 + \alpha/\beta) \propto C^{-\alpha\beta/(\alpha+\beta)} = C^{-0.12}$: a factor $10^{-0.12} = 0.759$ per 10 times the compute.

*Rubric (3):* 1.5 for the derivation and exponents; 0.5 for the factors; 0.5 for the ratio; 0.5 for the loss exponent and factor.

**(b)** With $L(x) = L_0 + bx + ax^2$ through $(-1, 3.30)$, $(0, 3.10)$, $(1, 3.20)$: $L_0 = 3.10$, $a = (3.30 + 3.20 - 6.20)/2 = 0.15$, $b = (3.20 - 3.30)/2 = -0.05$. Vertex $x^* = -b/(2a) = 1/6$: $\ln N^* = 19.167$, $N^* = 2.11\times10^8$. $L^* = L_0 - b^2/(4a) = 3.10 - 0.0025/0.6 = 3.0958$. $D^* = C/(6N^*) = 10^{18}/2.109\times10^8 = 4.74\times10^9$, so $D^*/N^* = 22.5$ (close to Chinchilla's 20).

*Rubric (2):* 1 for the fit and the vertex; 1 for $N^*$, $L^*$, $D^*$ and the ratio.

**(c)** With $R_m$ the rotation by $m\theta$: $\langle R_mq, R_nk\rangle = q^\top R_m^\top R_nk = q^\top R_{n-m}k$, because $R_m^\top = R_{-m}$ and rotations compose by adding angles. bf16 has 8 significant bits, and $20{,}000\in[2^{14}, 2^{15})$, so the spacing is $2^{14-7} =$ **128**: $m$ rounds by up to 64, and the angle $m\theta_0$ by up to **64 rad** (about ten turns), which randomizes the fast pairs. The fix: compute positions times frequencies in float32 (spacing 0.002 at 20,000) or float64, and cast only cos and sin (or the rotated $q$ and $k$) to bf16.

*Rubric (2):* 1 for the proof; 0.5 for the spacing and the error; 0.5 for the fix.

**(d)** The mean load is 6, so $b_i \leftarrow b_i + \gamma\,\mathrm{sign}(\bar c - c_i)$ gives **(+0.01, −0.01, 0, 0)**. The bias is added to the affinities only to choose the top-k experts. The gate weights that multiply the expert outputs use the unbiased sigmoid affinities, normalized over the selected experts, and no gradient flows through the bias. An auxiliary loss adds a gradient that competes with the LM loss: too large a coefficient hurts quality, too small doesn't balance. The bias steers routing without changing the objective.

*Rubric (2):* 1 for the update; 0.5 for where the bias is and isn't used; 0.5 for the reason.

## A10 · Data (8)

**(a)** Thresholds $(1/b)^{1/r}$: $(8, 15)$ **0.871**, $(12, 10)$ **0.780**, $(20, 6)$ **0.607**. For $(12, 10)$, $P(s) = 1 - (1 - s^{10})^{12}$: **0.0117** at 0.5, **0.291** at 0.7, **0.744** at 0.8 and **0.9942** at 0.9. The MinHash estimate is a mean of 120 Bernoulli($J$) matches: $\sqrt{0.9\cdot0.1/120} =$ **0.0274**.

*Rubric (3):* 1 for the thresholds; 1.5 for the four probabilities; 0.5 for the standard deviation.

**(b)** $m = -n\ln\varepsilon/(\ln2)^2 = 10^9\cdot6.9078/0.48045 =$ **1.438 × 10¹⁰ bits = 1.80 GB** (1.67 GiB; 14.4 bits per item), and $k = (m/n)\ln2 = 9.97 \to$ **10**. With $k = 5$: $(1 - e^{-kn/m})^k = (1 - e^{-0.3478})^5 = 0.2937^5 =$ **0.00219**, 2.2 times worse.

*Rubric (2):* 1 for $m$ and $k$; 1 for the rate at $k = 5$.

**(c)** The posterior odds are $\frac{\pi}{1-\pi}\cdot\frac{p_+}{p_-}$. Balanced classes: odds $0.9/0.1 = 9 = 1\cdot p_+/p_-$, so the ratio is **9**. With $\pi = 0.9$ the prior odds are 9, so the ratio is $9/9 =$ **1**: the document is equally likely under both distributions, and the high score only reflects the prior.

*Rubric (2):* 1 for each.

**(d)** Under the null, all $\binom84 = 70$ assignments of the 8 results to the two labels are equally likely, and exactly one puts the four filtered runs on top: $p = 1/70 =$ **0.0143**.

*Rubric (1).*

## A11 · Debugging by reading (8)

Two points per bug: 0.5 for the line, 1 for a specific symptom, 0.5 for the fix.

1. **Line 14: the mask is never applied.** `masked_fill` returns a new tensor, and the result is thrown away, so training attends to future tokens. The training loss falls far below any honest value (towards 0 on real text, below $\ln V$ on random tokens), while generated text is poor: at generation time the future isn't there to copy. Cached decoding with $T = 1$ needs no mask, so generation runs without an error. Fix: `att = att.masked_fill(~mask, float("-inf"))`.
2. **Line 18: bf16 master weights.** `.to(torch.bfloat16)` makes the parameters, and so AdamW's moments, bf16. AdamW's updates are about the learning rate in size, so once the cosine schedule brings them below half a bf16 ulp (for a typical weight of 0.02, half an ulp is $2^{-14}\approx6\times10^{-5}$), the weights stop moving. The loss plateaus well above an fp32 run as the learning rate decays, with no error. Fix: keep fp32 parameters (`GPT(...).cuda()`) and run the forward pass under `torch.autocast("cuda", dtype=torch.bfloat16)`.
3. **Line 28: the scheduler steps once per micro-batch.** The schedule runs `ACCUM` = 4 times too fast: warmup is over at optimizer step 125, and the learning rate reaches 0 at step 2,500 and stays there (`min(s, STEPS)`). The printed learning rate reads 0 from step 2,500 on, and the loss stops improving for the last 75% of the run. PyTorch also warns that `lr_scheduler.step()` was called before `optimizer.step()`. Fix: call `sched.step()` once, after `opt.step()`.
4. **Line 42: the position is off by one.** After line 41 the new token sits at position `out.shape[1] - 1`, so its query and key are rotated one position too far, and so is every later token: a phantom gap between the prompt and the continuation. Cached generation disagrees with uncached generation (recomputing `model(out)`) from the second generated token on. Fix: `start_pos=out.shape[1] - 1` (the cache length before the append).

Not bugs: line 7's `permute(2, 0, 3, 1, 4)` (it gives three `(B, H, T, hd)` tensors), rotating keys before caching on lines 8–10 (the cache stores rotated keys), line 13's bottom-right mask (`diagonal=S - T` is the plain causal mask when $S = T$ and correct with a cache), `.float()` before the loss, the input/target shift and the division by `ACCUM` (equal micro-batches, no padding), clipping after all micro-batches and before the step, `zero_grad` after the step, and printing `ACCUM * loss` (the last micro-batch's mean loss). Deduct 0.5 for each of these reported as a bug, down to a minimum of 0 for the question.

## A12 · Design trade-offs (6)

One point for the numbers or the choice, one for the quantitative reason.

**(a)** Per token: MHA $2\cdot32\cdot32\cdot128\cdot2 =$ 524,288 B (512 KiB); GQA-8 131,072 B (128 KiB); MLA $32\cdot(512 + 64)\cdot2 =$ 36,864 B (36 KiB). Per 32K sequence: 16, 4 and 1.125 GiB. In 64 GiB: **4, 16 and 56 sequences**. MLA's price: it must be built into pretraining (or converted and fine-tuned); decode uses the absorbed form, whose scores are 576-dimensional dot products per head (more FLOPs per token, affordable while decode is bandwidth-bound), and prefill uses the naive form; RoPE needs the decoupled key; and kernel and tooling support is narrower. For an existing 8B model, GQA; for a new model where concurrency matters, MLA.

**(b)** Embedding plus head, $2Vd$: 32K → 131M parameters (13% of 1B); 128K → 524M (about half the model). LM-head FLOPs per token (forward) $2dV$: 0.131 against 0.524 GFLOP, next to about 2 GFLOP for the rest of a 1B model. A larger vocabulary compresses non-Latin scripts better (fewer tokens per byte: shorter sequences, cheaper attention, more text per context), but at 1B it spends a large share of the parameters on embeddings, and rare tokens stay under-trained. Either choice is defensible (32K–64K is the usual answer at 1B, and tying the embeddings halves the cost). Decide by measuring bytes per token per language on held-out text, and the **bits per byte** (not perplexity) of small equal-FLOP runs with each vocabulary.

**(c)** Expect the top 10% repeated 4 times to match or beat the top 40% once. Up to about 4 epochs, repeated tokens are worth almost as much as fresh ones (data-constrained scaling), and a tight classifier cut beats a loose one (DCLM: the top 10% beat 15% and 20%). Beyond about 4 epochs the returns fall fast. The risks are lost diversity, memorization of repeated documents, and the classifier's biases amplified four times. Settle it with an **equal-token ablation**: the same model, schedule and token budget at a small scale, with the same repetition factor (the top 10% of a proportionally smaller pool repeated 4 times, against the top 40% once), at least 3 seeds per arm, scored by bits per byte on a held-out, decontaminated validation set and on downstream tasks.

---

## Part B notes

The reference solutions are in [`exam.py`](exam.py), with the key lines commented. What each problem tests, and the mistakes its tests catch:

- **B1 `sgns_sgd_step`.** With $s_o = u_o\cdot v$ and $s_i = u_i\cdot v$: $\partial J/\partial s_o = -\sigma(-s_o)/B$ and $\partial J/\partial s_i = \sigma(s_i)/B$; $\bar v = g_ou_o + \sum_ig_iu_i$, $\bar u_o = g_ov$, $\bar u_i = g_iv$. Ids repeat, so scatter with `index_add_` (centers into $V$; contexts and the flattened negatives into $U$): `V[ids] -= ...` writes each index once and loses the repeats (the autograd test catches it). The loss uses `-F.logsigmoid`, because `log(sigmoid(-200))` is `-inf` in float32. With $k = 0$ the negative terms are empty sums.
- **B2 `dsir_select`.** `np.bincount(..., minlength=n_buckets)` over the concatenated feature ids of each set, add-alpha smoothing, one log-ratio vector, and `log_w` as the sum of the log ratio over each document's features (0 for an empty document). Keys `log_w + g` with one `default_rng(seed).gumbel(size=n)` draw, ordered by `np.lexsort((arange(n), -keys))[:k]`. The tests check the exact protocol and, over 3,000 seeds, that the first pick has probability $w_i/\sum_jw_j$; uniform, normal or reseeded noise fails them.
- **B3 `unigram_lattice`.** The forward recursion $a(j) = \mathrm{logsumexp}_i\,[a(i) + \log p(\text{text}[i{:}j])]$ looks back at most the longest piece, and Viterbi is the same with max. If $a(n) = -\infty$, raise. Backward sampling follows the protocol literally (candidates by increasing start, one `rng.random()` per step, `searchsorted(..., side="right")`, the last candidate as fallback). "a" × 3000 has $Z \approx 10^{-478}$: only log space survives.
- **B4 `flash_decode`.** View the queries as `(B, H_kv, g, d)` and score each chunk with one `einsum` against the unexpanded cache. Mask with `torch.where` (garbage times 0 is still NaN), use a safe row max, and merge with `logaddexp`, guarding $-\infty - (-\infty)$. An empty sequence gives `(0, -inf)`. The result must not depend on `n_splits` (1 to 40 are tested).
- **B5 `zero1_adamw_step`.** Divide the summed gradients by the total token count, not the mean of per-rank means (tokens 1, 10 and 100 are tested). Pad the flat buffer to $n\lceil P/n\rceil$, compute the global norm across shards, and follow PyTorch's AdamW order exactly: decay first, the denominator $\sqrt v/\sqrt{1-\beta_2^t} + \epsilon$, and the step $\mathrm{lr}/(1-\beta_1^t)$. Results must be identical for 1, 2, 4, 7 and 30 ranks, and match `torch.optim.AdamW` with `clip_grad_norm_` over three steps.

## Part B constraint checks

The tests measure correctness, stability and the protocols. When you grade yourself, also read your code against these constraints, which the tests can't see. Each broken one costs **half that problem's points**, applied after the test score.

| Problem | Check by reading |
|---|---|
| B1 | Closed-form gradients: no `.backward()` and no `torch.autograd`; no Python loop over the batch. |
| B2 | Counts vectorized over buckets (`np.bincount` or `np.add.at`), no Python loop over buckets; a loop over documents is fine. |
| B3 | $O(\lvert\text{text}\rvert\cdot L_{max})$ dynamic programming; no enumeration of segmentations (no recursion over all splits, no `itertools`). |
| B4 | The loop over chunks is the only Python loop; no `repeat_interleave`, `repeat` or `expand` of the cache. |
| B5 | No `torch.optim` and no `clip_grad_norm_`; each rank's update touches only its own $s$-element shard. |

---

## Retake variants

For the review-week retake: same questions, new numbers. Work them under the time guide, then check the final values below and grade with the rubric above.

- **A1'.** $\#(w) = 200$, $\#(w, c) = 12$, $k = 5$, $P_n(c) = 0.004$ and then 0.012. → $x^* = \ln3$ ($\sigma = 0.75$) and $x^* = 0$ ($\sigma = 0.5$); $x^* \le 0$ for $k \ge 15$. Subsampling, $t = 10^{-4}$, $N = 10^6$, counts 2,500 and 50 → keep 0.2 (500 survive) and 1 (50 survive), ratio 50 → 10; noise ratio 50 against $50^{3/4} = 18.8$. Huffman on counts (1, 1, 2, 4, 8) → lengths (4, 4, 3, 2, 1), $\mathbb E[L] = 1.875 = H$ (dyadic probabilities), Kraft sum 1.
- **A2'.** $W = \begin{pmatrix}0 & 3\\ 1/3 & 0\end{pmatrix}$ → $\lVert W\rVert_2 = 3$, eigenvalues $\pm1$, norms $3, 1, 3, \dots$, and 1 at $t = 0$ against $3^{10} = 59{,}049$. Keep $e^{-1}$ over 200 steps → $b_f = 5.296$; with $b_f = 0$, $0.5^{200} = 6.2\times10^{-61}$. $N = 2{,}000{,}001$, $B = 16$, $T = 250$ → $n = 125{,}000$, 500 chunks; row 5, column 0 of chunk 3 → index 625,750, target 625,751.
- **A3'.** $q = (\sqrt2\ln4, 0)$, $k_1 = (1, 0)$, $k_2 = (0, 1)$, $v_1 = (4, 0)$, $v_2 = (0, 2)$, $\bar O = (1, -1)$. → $S = (\ln4, 0)$, $P = (0.8, 0.2)$, $O = (3.2, 0.4)$; $\bar v_1 = (0.8, -0.8)$, $\bar v_2 = (0.2, -0.2)$; $\bar P = (4, -2)$, $D = 2.8$, $\bar S = (0.96, -0.96)$; $\bar q = (0.6788, -0.6788)$, $\bar k_1 = (1.3308, 0)$, $\bar k_2 = (-1.3308, 0)$. Four new queries over 10 keys → 34 pairs (bottom-right) against 10 (top-left). Label smoothing with $V = 10$, $\varepsilon = 0.2$ → $q_y = 0.82$, minimum loss $H(q) = 0.8669$, hard-label NLL 0.1985, perplexity 1.2195.
- **A4'.** Word counts {ana: 2, nan: 3, anna: 2, an: 4}, ties to the greatest pair. → Initial counts (a, n) 11, (n, a) 7, (n, n) 2. Merges: (a, n) 11; (n, an) 3; (n, a) 2, a three-way tie with (an, a) and (an, n); (an, na) 2, a tie with (an, a). Final: `an a`, `nan`, `anna`, `an`; "nanna" → `nan na`. The paper's rule picks (an, a) at merge 3 instead. BPE-dropout on "abb" with (b, b) rank 0, (a, b) rank 1, (a, bb) rank 2 and $p = 0.3$ → `abb` 0.49, `a bb` 0.21, `ab b` 0.21, `a b b` 0.09; 1.60 tokens on average; redrawing never returns `a bb` or `a b b`. Tokens `63 61 66 C3` and `A9 21` ("café!") → streaming prints "caf" and then "é!"; decoding each token alone gives `'caf�'` and `'�!'`. A: 2.5 nats per token at 3.6 bytes per token; B: 3.1 nats at 4.6 bytes → perplexities 12.2 and 22.2, bits per byte 1.002 and 0.972 (B is better).
- **A5'.** $V = 50{,}000$, $d = 1024$, $L = 16$, $H = 8$, $d_h = 128$, $H_{kv} = 2$, $d_{ff} = 2816$, untied. → Attention 2,621,440, FFN 8,650,752, 11,274,240 per layer, 282,788,864 in total. MoE with $E = 8$, $d_e = 704$, one shared expert, top-2 → 19,472,384 total and 6,496,256 active per layer; the model has 455,934,976 total and 248,316,928 active. At $T = 2048$: $N_{flop} = 231{,}555{,}072$, $6N = 1.389\times10^9$, attention $4.03\times10^8$ (29.0%), equal at $T = 7{,}067$. KV per token: GQA 16,384 B, MHA 65,536 B, MLA (a 256-dimensional latent + 64) 10,240 B. A batch of 16 sequences of 16,384 tokens → 4 GiB (GQA) against 16 GiB (MHA).
- **A6'.** $\beta = 0.8$ → EMA limit 18, heavy ball 3.6. Adam-L2 with betas (0.9, 0.99) → $\theta_1 = 0.999$, $\theta_{100} = 0.9015$, $\theta_{500} = 0.5367$, halves at step 543 for every $\lambda$. AdamW with `lr=1e-3` and `weight_decay=0.2` → $\theta_{1000} = 0.8187$, halves after about 3,466 steps. Newton–Schulz from 0.3 → 0.4365, 0.6132, 0.8045; $\varphi(2.0) = -1$ and $\varphi(2.2) = -2.024$. A $1024\times4096$ weight → RMS $1/64 = 0.0156$, scale 12.8. bf16: $2.0 + 0.003$ for 100 steps → stays 2.0 (half-ulp 0.0078). 0.6 (stored 0.6015625) $+ 0.0021$ for 10 steps → 0.640625 against the exact 0.6225625. Stochastic rounding in the first case → $p = 0.192$, mean 2.3, standard deviation 3.94 ulps = 0.0615.
- **A7'.** Scores $(\ln3, -\infty \mid 0, \ln2)$, values $(4, 0 \mid 1, 7)$. → $(m, \ell, \mathrm{acc}) = (\ln3, 1, 4)$ after chunk 1 and $(\ln3, 2, 9)$ after chunk 2; $O = 4.5$, lse $= \ln6 = 1.792$; chunk 2 alone gives $(5, \ln3)$, and the merge gives $(3\cdot4 + 3\cdot5)/6 = 4.5$. $N = 8192$ in $128\times128$ tiles → 2,080 of 4,096 (50.8%); 384 new queries at the end of 8,192 tokens → 189 tiles (bottom-right) against 6 (top-left). IO with $N = 8192$, $d = 64$, $M = 65{,}536$ → ratio 16.125, limit 16.
- **A8'.** $S = 4$ GB, $n = 16$, $\alpha = 10\,\mu$s, 100 GB/s → $T = 75.3$ ms, algbw 53.1 GB/s, busbw 99.6 GB/s; 500 tensors add 0.15 s; bucket share 0.64 at 25 MB, 5% at 320 MB. ZeRO with $\Psi = 7$B, $N_d = 64$ → 112, 29.31, 15.53 and 1.75 GB; with 20 GB of activations on a 40 GB GPU → 132, 49.3, 35.5 and 21.75 GB, so ZeRO-2 and ZeRO-3 fit. GPipe with $K = 4$, $M = 16$ → bubble 15.8%; 5% needs $M \ge 57$.
- **A9'.** $\alpha = 0.34$, $\beta = 0.28$ → $a = 0.452$, $b = 0.548$; 10 times the compute → $N^*\times2.829$, $D^*\times3.535$; term ratio $\beta/\alpha = 0.824$; loss $\propto C^{-0.1535}$, a factor of 0.702 per 10 times. IsoFLOP at $C = 2.5\times10^{20}$ with losses 2.95, 2.80, 2.90 at $\ln N = 20, 21, 22$ → $x^* = 0.1$, $N^* = 1.46\times10^9$, $L^* = 2.7988$, $D^* = 2.86\times10^{10}$, $D/N = 19.6$. bf16 at position 40,000 → spacing 256, angle error up to 128 rad. Loads (10, 2, 4, 8, 6, 6) with $\gamma = 0.001$ → biases $(-0.001, +0.001, +0.001, -0.001, 0, 0)$.
- **A10'.** 128 hashes: $(16, 8)$, $(8, 16)$, $(32, 4)$ → thresholds 0.707, 0.878, 0.420; for $(16, 8)$, $P(s)$ = 0.0607, 0.613, 0.947 and 0.9999 at 0.5, 0.7, 0.8, 0.9; the standard deviation at $J = 0.8$ is 0.0354. Bloom with $n = 5\times10^9$ and $\varepsilon = 10^{-4}$ → $m = 9.59\times10^{10}$ bits = 11.98 GB, $k = 13.3 \to 13$; with $k = 7$ the rate is $2.5\times10^{-4}$. Classifier output 0.8 → ratio 4 (balanced), 16 (trained on 20% positives). 5 seeds per arm → $p = 1/252 = 0.00397$.
- **A11 and A12** have no variants: redo Week 7's D1 and D2 (`debug_causal_lm`, `debug_kv_generate`), Week 9's D1 and D2 (`debug_accum_schedule`, `debug_bf16_master`) and Week 11's D1 (`debug_kv_rope`) from their buggy files, and write the three trade-offs again from memory with your own numbers.
