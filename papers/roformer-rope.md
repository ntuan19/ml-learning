# RoFormer: Enhanced Transformer with Rotary Position Embedding

**Jianlin Su, Yu Lu, Shengfeng Pan et al. (Zhuiyi Technology), arXiv 2021 (v5, November 2023)** · [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) · Week [w11](../weeks/w11/README.md) · Exercise: `weeks/w11/exercises.py` #4 (`rope`, `rope_permutation`), used again in #10 (MLA) and in `debug_kv_rope.py`

> **Why it matters:** RoPE is the position encoding of nearly every open LLM since Llama (2023): Llama, Qwen, DeepSeek, Mistral, OLMo. It encodes absolute positions by rotating queries and keys, and the attention score then depends only on their relative position. It adds no parameters and works with a KV cache.

## Reading map (~0.5 h for §3.1–3.2 and §3.4.2; ~1.5 h for every Read row)

Section numbers and titles are copied from the paper (arXiv v5).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | Absolute versus relative encodings, and the claimed properties |
| §2.1 Preliminary, §2.2 Absolute position embedding, §2.3 Relative position embedding | Skim | Eqs. 1–10: what RoPE replaces. Eq. 10 is the additive relative form |
| §3.1 Formulation | Read | Eq. 11: the goal, a score that depends on $m - n$ only |
| §3.2 Rotary position embedding: §3.2.1 A 2D case, §3.2.2 General form | Read carefully | Eqs. 12–16. The whole method |
| §3.3 Properties of RoPE | Read | Long-term decay; RoPE with linear attention (eqs. 17–19) |
| §3.4 Theoretical Explanation: §3.4.1 Derivation of RoPE under 2D | Skim | Eqs. 20–33: RoPE derived as the solution of eq. 11 in 2D |
| §3.4.2 Computational efficient realization of rotary matrix multiplication | Read carefully | Eq. 34, the form you implement in Exercise 4 |
| §3.4.3 Long-term decay of RoPE (Fig. 2) | Read | Eqs. 35–37: why the score bound shrinks with distance |
| §4 Experiments and Evaluation (§4.1 Machine Translation, §4.2 Pre-training Language Modeling, §4.3 Fine-tuning on GLUE tasks, §4.4 Performer with RoPE, §4.5 Evaluation on Chinese Data) | Skim | Small gains and faster convergence; the long-text Chinese results in §4.5 |
| §5 Conclusions | Read | The authors' own admission: no theory for why it converges faster |

The paper writes $\theta_i = 10000^{-2(i-1)/d}$ with $i$ from 1 in §3.2.2 and $\theta_i = 10000^{-2i/d}$ in §3.3; the code (and this course) uses pairs $i = 0, \ldots, d/2 - 1$ with $\theta_i = 10000^{-2i/d}$, which is the same set.

## The key idea in plain English

Treat each pair of coordinates in a query or key as the hand of a clock. The token at position $m$ turns pair $i$ by $m\theta_i$, so different pairs act like the second, minute and hour hands, turning at speeds from 1 radian per token down to about $10^{-4}$. A dot product between two rotated vectors depends only on the angle *between* their hands, so the attention score between positions $m$ and $n$ depends only on $m - n$, even though each vector was rotated by its absolute position. Compare learned absolute embeddings, which add a different vector to every position and leave it to the model to work out offsets. RoPE builds the offset into the geometry, changes no norms, adds no parameters, and leaves values untouched.

## Key equations

$$\langle f_q(x_m, m), f_k(x_n, n)\rangle = g(x_m, x_n, m - n) \tag{11}$$

the requirement: the score between a query at $m$ and a key at $n$ is some function of the two token vectors and their offset only.

$$f_{\{q,k\}}(x_m, m) = R^d_{\Theta,m} W_{\{q,k\}} x_m \tag{14}$$

with $R^d_{\Theta,m}$ the block-diagonal matrix of $d/2$ rotations by $m\theta_1, \ldots, m\theta_{d/2}$ (eq. 15) and $\Theta = \{\theta_i = 10000^{-2(i-1)/d}\}$.

$$q_m^\top k_n = (R^d_{\Theta,m}W_q x_m)^\top (R^d_{\Theta,n}W_k x_n) = x_m^\top W_q R^d_{\Theta, n-m} W_k x_n \tag{16}$$

because $R_m^\top R_n = R_{n-m}$ for rotations.

$$R^d_{\Theta,m}x = \begin{pmatrix}x_1\\x_2\\x_3\\x_4\\\vdots\end{pmatrix}\otimes\begin{pmatrix}\cos m\theta_1\\\cos m\theta_1\\\cos m\theta_2\\\cos m\theta_2\\\vdots\end{pmatrix} + \begin{pmatrix}-x_2\\x_1\\-x_4\\x_3\\\vdots\end{pmatrix}\otimes\begin{pmatrix}\sin m\theta_1\\\sin m\theta_1\\\sin m\theta_2\\\sin m\theta_2\\\vdots\end{pmatrix} \tag{34}$$

the efficient form, $\otimes$ being elementwise multiplication. Equivalently, pair $i$ as a complex number $z_i = x_{2i-1} + \mathrm{i}x_{2i}$ becomes $z_i e^{\mathrm{i}m\theta_i}$.

$$(R^d_{\Theta,m}W_q x_m)^\top(R^d_{\Theta,n}W_k x_n) = \operatorname{Re}\left[\sum_{i=0}^{d/2-1} q_{[2i:2i+1]}\,k^*_{[2i:2i+1]}\,e^{\mathrm{i}(m-n)\theta_i}\right] \tag{35}$$

**Shape walk-through.** Queries of shape (batch, heads, seq, $d_h$) with $d_h = 64$ have 32 pairs. Precompute a (seq, 32) table of angles $m\theta_i$ in float32, take cos and sin, and broadcast over batch and heads. In a decode step with 100 cached tokens, the single new token uses row 100 of the table, not row 0.

## What to notice in the results

- **Fig. 2 (with §3.4.3)**: the upper bound of the relative score falls as the distance grows. That's the long-term decay property, and it comes from the spread of frequencies, not from any learned weight.
- **§4.2 and §4.4 (Fig. 3)**: RoFormer's pretraining loss falls faster than BERT's, and Performer with RoPE converges faster than without. The gains are modest and the paper offers no theory for them (§5); adoption came from simplicity and length behavior.
- **§4.5.2, Table 4**: on Chinese data, pretraining accuracy rises from 65.0% to 67.4% across stages as the maximum sequence length goes from 512 to 1536, which the authors read as RoPE handling long text well. It is a training-curve observation, not a controlled ablation.

## 🏢 Internal pairing

[Reading group Session 21 (09/11/2023): *RoFormer: Enhanced Transformer with Rotary Position Embedding*](https://broadcast.amazon.com/videos/867468) 🏢: a walk-through of §2–§3, in particular the 2D complex-number view (eqs. 12–13) and eqs. 15–16, with a discussion of absolute versus relative encodings. About 45 min (estimated from its transcript; Broadcast shows no duration).

## Since then (as of December 2026)

- **The default.** Llama (2023) made RoPE standard; Llama 3 raised the base to 500,000 for long context ([arXiv:2407.21783](https://arxiv.org/abs/2407.21783), §3.2); Qwen, DeepSeek and OLMo use it too.
- **Context extension by rescaling frequencies.** Position interpolation ([arXiv:2306.15595](https://arxiv.org/abs/2306.15595)) and YaRN ([arXiv:2309.00071](https://arxiv.org/abs/2309.00071)) stretch a trained model's window by changing $\theta_i$; DeepSeek-V3's inference code applies YaRN-style scaling (`rope_factor`, `mscale` in `inference/model.py`).
- **Decoupled RoPE.** MLA (DeepSeek-V2/V3) can't absorb its key projection through a position-dependent rotation, so it adds a small RoPE-only key shared by all heads (DeepSeek-V3 eq. 3; `weeks/w11/notes.md` §6.3).
- **Two layouts.** Eq. 34's interleaved pairs (Meta, DeepSeek) and the "rotate half" layout of Hugging Face and GPT-NeoX are the same operation up to a permutation of head dimensions; mixing them is a classic checkpoint-conversion bug (Exercise 4).

## Questions

1. Prove eq. 16 from the properties of 2×2 rotation matrices.
2. Why does RoPE rotate queries and keys but not values?
3. A model trained with the interleaved layout is served by code that uses the rotate-half layout, without converting the weights. What happens, and how do you convert correctly?
4. Why must the angles be computed in float32 even when the model runs in bf16?
5. What is the wavelength of the slowest pair for $d_h = 128$ and base 10,000, and what does raising the base to 500,000 change?

<details><summary>Answers</summary>

1. Each block is $R(\phi) = \begin{pmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{pmatrix}$, with $R(\phi)^\top = R(-\phi)$ and $R(a)R(b) = R(a+b)$. Block-diagonal matrices multiply block by block, so $R^{d\top}_{\Theta,m}R^d_{\Theta,n} = R^d_{\Theta,n-m}$, and the score is $x_m^\top W_q^\top R^d_{\Theta,n-m}W_kx_n$ (written in eq. 16 without the transpose on $W_q$).
2. Position should change *which* tokens a head attends to (the scores), not the content it reads out. Rotating values would make the output depend on absolute position. Leaving $v$ alone also keeps the weighted sum of values position-free.
3. Each head's coordinates get paired wrongly, so the rotation mixes the wrong dimensions: scores lose their relative-position structure and outputs become fluent-looking nonsense, with no error. Convert by permuting each head's rows of $W_q$ and $W_k$ with $p = (0, 2, 4, \ldots, 1, 3, 5, \ldots)$ (`rope_permutation`); since $\langle Pq, Pk\rangle = \langle q, k\rangle$, scores are unchanged.
4. Angles $m\theta_i$ reach tens of thousands of radians. bf16 keeps 8 significant bits, so between 16,384 and 32,768 its representable values are 128 apart, and an angle can be off by 64 radians, scrambling the fast pairs. float32 is accurate to about 0.002 radians there.
5. $2\pi\cdot 10000^{126/128} \approx 54{,}410$ tokens. With base 500,000 it becomes about 2.56M tokens, so even the slowest pair doesn't wrap within a 128K context and distant positions stay distinguishable.

</details>
