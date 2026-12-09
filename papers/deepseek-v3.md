# DeepSeek-V3 Technical Report

**DeepSeek-AI, technical report, December 2024** · [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) · Week [w11](../weeks/w11/README.md) · Exercises: `weeks/w11/exercises.py` #7 (routing and balancing, eqs. 13–20), #8 (MoE layer), #10 (MLA, eqs. 1–11), #1 (active parameters and the MLA cache) · Code reading: `inference/model.py` (README 🔍)

> **Why it matters:** DeepSeek-V3 is the reference design of a 2025–2026 open frontier model: a 671B-parameter MoE that activates 37B per token, multi-head latent attention for a small KV cache, and load balancing without a balancing loss. Its full training took 2.788M H800 GPU-hours. Most later open models (DeepSeek-V4, Kimi K2/K3, many others) start from these choices.

## Reading map (~0.75 h for §2.1.1–2.1.2, §4.2 and §4.5.2–4.5.3; ~2.5 h in full)

Section numbers and titles are copied from the report (arXiv v2). This week is about the architecture; the systems sections are for W14–W16.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The contributions list and the cost table (2.788M GPU-hours) |
| §2.1 Basic Architecture (Fig. 2) | Read | The block: MLA plus DeepSeekMoE |
| §2.1.1 Multi-Head Latent Attention | Read carefully | Eqs. 1–11. Exercise 10 |
| §2.1.2 DeepSeekMoE with Auxiliary-Loss-Free Load Balancing | Read carefully | Eqs. 12–16 (routing), the bias update, eqs. 17–20 (sequence-wise loss), node-limited routing, no token dropping. Exercises 7–8 |
| §2.2 Multi-Token Prediction (Fig. 3) | Skim | Eqs. 21–25: one extra token predicted per position; used for speculative decoding |
| §3.1–3.3 Compute Clusters, Training Framework, FP8 Training | Skim | DualPipe, all-to-all kernels, fine-grained FP8 scaling: come back in W15–W16 |
| §3.4 Inference and Deployment (§3.4.1 Prefilling, §3.4.2 Decoding) | Skim | Redundant experts and how MoE is served |
| §3.5 Suggestions on Hardware Design | Skip | |
| §4.1 Data Construction, §4.3 Long Context Extension | Skim | 14.8T tokens; YaRN to 128K |
| §4.2 Hyper-Parameters | Read | Every number in the architecture: 61 layers, $d = 7168$, 128 heads, $d_c = 512$, $d^R_h = 64$, 256 routed + 1 shared expert, 8 active, $\gamma = 0.001$, $\alpha = 0.0001$ |
| §4.4 Evaluations | Skim | |
| §4.5.2 Ablation Studies for the Auxiliary-Loss-Free Balancing Strategy (Table 5) | Read | The evidence for bias-only balancing |
| §4.5.3 Batch-Wise Load Balance VS. Sequence-Wise Load Balance (Fig. 9) | Read | Why balancing per batch lets experts specialize |
| §5 Post-Training, §6 Conclusion | Skip | W19–W22 territory |

## The key idea in plain English

Two memory problems shape the design. Serving is limited by the KV cache, so attention caches one 512-number latent per token and layer, plus a 64-number position key shared by all heads, instead of 128 heads' worth of keys and values: about 57× less than full multi-head attention. Training a huge model is limited by FLOPs per token, so the FFN is split into 256 small routed experts and one shared expert, and each token uses 8 of the 256. Mixture-of-experts layers drift toward a few overloaded experts. V3 fixes that like a thermostat rather than a penalty: each expert has a bias that is nudged down when it was overloaded and up when it was idle, and the bias only affects which experts get picked, never how much their outputs count. Because no gradient is involved, balancing doesn't fight the language-modeling objective.

## Key equations

**MLA (§2.1.1).** For token $t$ with hidden state $h_t\in\mathbb R^d$, $n_h$ heads of size $d_h$:

$$c^{KV}_t = W^{DKV}h_t \tag{1}$$
$$[k^C_{t,1}; \ldots; k^C_{t,n_h}] = k^C_t = W^{UK}c^{KV}_t \tag{2}$$
$$k^R_t = \operatorname{RoPE}(W^{KR}h_t) \tag{3}$$
$$k_{t,i} = [k^C_{t,i}; k^R_t] \tag{4}$$
$$[v^C_{t,1}; \ldots; v^C_{t,n_h}] = v^C_t = W^{UV}c^{KV}_t \tag{5}$$

$c^{KV}_t\in\mathbb R^{d_c}$ is the compressed latent ($d_c = 512 \ll d_hn_h = 16{,}384$); only $c^{KV}_t$ and $k^R_t\in\mathbb R^{d^R_h}$ are cached. Queries are compressed the same way (eqs. 6–9: $c^Q_t = W^{DQ}h_t$, $q^C_t = W^{UQ}c^Q_t$, $q^R_t = \operatorname{RoPE}(W^{QR}c^Q_t)$, $q_{t,i} = [q^C_{t,i}; q^R_{t,i}]$), then

$$o_{t,i} = \sum_{j=1}^{t}\operatorname{Softmax}_j\left(\frac{q_{t,i}^\top k_{j,i}}{\sqrt{d_h + d^R_h}}\right)v^C_{j,i} \tag{10}$$
$$u_t = W^O[o_{t,1}; \ldots; o_{t,n_h}] \tag{11}$$

At inference $W^{UK}$ is folded into the query and $W^{UV}$ into the output, so attention runs over the cached latents directly (notes §6.2).

**Routing (§2.1.2).** With $N_s$ shared and $N_r$ routed experts and $K_r$ active:

$$h'_t = u_t + \sum_{i=1}^{N_s}\mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\,\mathrm{FFN}^{(r)}_i(u_t) \tag{12}$$
$$g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r}g'_{j,t}} \tag{13}$$
$$g'_{i,t} = \begin{cases}s_{i,t}, & s_{i,t}\in\operatorname{Topk}(\{s_{j,t}\}, K_r)\\ 0, & \text{otherwise}\end{cases} \tag{14}$$
$$s_{i,t} = \operatorname{Sigmoid}(u_t^\top e_i) \tag{15}$$

with $e_i$ expert $i$'s centroid. For balancing, selection uses a bias $b_i$ but gates don't:

$$g'_{i,t} = \begin{cases}s_{i,t}, & s_{i,t} + b_i\in\operatorname{Topk}(\{s_{j,t} + b_j\}, K_r)\\ 0, & \text{otherwise}\end{cases} \tag{16}$$

After each step, $b_i \leftarrow b_i - \gamma$ if expert $i$ is overloaded and $b_i\leftarrow b_i + \gamma$ if underloaded (bias update speed $\gamma$).

**Complementary sequence-wise balance loss**, for a sequence of $T$ tokens:

$$\mathcal L_{Bal} = \alpha\sum_{i=1}^{N_r}f_iP_i \tag{17}$$
$$f_i = \frac{N_r}{K_rT}\sum_{t=1}^T\mathbb 1\big(s_{i,t}\in\operatorname{Topk}(\{s_{j,t}\}, K_r)\big) \tag{18}$$
$$s'_{i,t} = \frac{s_{i,t}}{\sum_{j=1}^{N_r}s_{j,t}} \tag{19}$$
$$P_i = \frac1T\sum_{t=1}^Ts'_{i,t} \tag{20}$$

Perfectly balanced routing gives $f_i = 1$, $P_i = 1/N_r$ and $\mathcal L_{Bal} = \alpha$; collapse onto $K_r$ experts gives $\alpha N_r/K_r$.

**Numbers to keep (§4.2).** 61 layers, $d = 7168$, $n_h = 128$, $d_h = 128$, $d_c = 512$, $d'_c = 1536$, $d^R_h = 64$; first 3 layers dense, then MoE with 1 shared and 256 routed experts of width 2048, 8 active, at most 4 nodes per token; $\gamma = 0.001$ for the first 14.3T tokens and 0 for the last 500B; $\alpha = 0.0001$. Cache: $512 + 64 = 576$ elements per token per layer, 70,272 bytes per token over 61 layers in bf16.

## What to notice in the results

- **Table 5 (§4.5.2)**: at two scales (15.7B total on 1.33T tokens, 228.7B on 578B tokens), removing the auxiliary losses and adding the bias update improves most benchmarks, and Pile-test BPB drops from 0.727 to 0.724 and 0.656 to 0.652.
- **§4.5.3 and Fig. 9**: with bias balancing, experts specialize by domain (Wikipedia, GitHub, DM Mathematics). A *batch*-wise auxiliary loss matches the bias method (validation loss 2.253 vs 2.253 at 1B, 2.080 vs 2.080 at 3B) while a sequence-wise loss is slightly worse (2.258, 2.085). The scope of balancing matters more than the mechanism.
- **The cost table in §1**: 2.664M H800 GPU-hours for pretraining, 2.788M in total.

## 🏢 Internal pairing

[*DeepSeek-V3 – A Breakthrough in Efficient LLM Training and Inference*](https://broadcast.amazon.com/videos/1442660) 🏢: a reading-group walk-through of the report, covering MLA, the MoE design with shared experts, and auxiliary-loss-free balancing, and how hardware limits drove the choices. About 75 min (estimated from its transcript; Broadcast shows no duration).

## Since then (as of December 2026)

- **DeepSeek-V4** ([arXiv:2606.19348](https://arxiv.org/abs/2606.19348)): a preview of two MoE models (1.6T total / 49B active, and 284B / 13B) with 1M-token context, a hybrid of compressed sparse attention and heavily compressed attention, manifold-constrained hyper-connections, and the Muon optimizer (W9).
- **DeepSeek-V4.1-Flash** ([arXiv:2609.19969](https://arxiv.org/abs/2609.19969), September 2026): cross-layer KV reuse and FP4 KV caching bring the global KV cache to 890 bytes per token, about 1/4 of V4-Flash's.
- **QK-Normed MLA** ([arXiv:2606.16310](https://arxiv.org/abs/2606.16310), June 2026): QK RMSNorm without caching full keys, by absorbing the static key weight into the query side and keeping one inverse-RMS scalar per token.
- **Load balancing as feedback control** ([arXiv:2611.09252](https://arxiv.org/abs/2611.09252), November 2026): the auxiliary loss acts like a proportional controller and V3's bias update like an integral one; a pure-integral PID-Balancer restores balance better after a data-mixture shift.
- **Kimi K3** ([arXiv:2607.24653](https://arxiv.org/abs/2607.24653), July 2026): 2.8T total / 104B active, 16 of 896 routed experts per token: the same fine-grained direction, much sparser.

## Questions

1. Why can $W^{UK}$ be absorbed into the query at inference, and why does that fail for a RoPE'd key?
2. Count V3's cached elements per token per layer, and compare them with GQA using 8 KV heads of size 128.
3. In eq. 16, why is the bias added for selection but not to the gate value?
4. What problem does the sequence-wise loss (eq. 17) solve that the bias doesn't, and why is its $\alpha$ so small?
5. What does §4.5.3 suggest is the real reason bias balancing beats a sequence-wise auxiliary loss?

<details><summary>Answers</summary>

1. The content score is $q^{C\top}_{t,i}W^{UK}_ic_s = (W^{UK\top}_iq^C_{t,i})^\top c_s$: a fixed matrix sits between the query and the cached latent, so you fold it into the query once per new token. With RoPE the score would be $q^\top R_{s-t}W^{UK}c_s$, and the rotation between them depends on the position pair, so no single matrix can be precomputed. Hence the separate shared RoPE key $k^R$.
2. $d_c + d^R_h = 512 + 64 = 576$. GQA with 8 KV heads of 128 caches $2\cdot8\cdot128 = 2048$, about 3.6× more; full multi-head attention with 128 heads caches 32,768.
3. The bias is a control signal for load, not information about the token. Adding it to the gate would change the layer's output whenever balancing acts, which is exactly the interference with the LM objective that the method avoids; keeping gates as $s_{i,t}$ means balancing only reshuffles which experts get used.
4. The bias balances load over a whole batch, which still allows one sequence to pile onto a few experts (bad for per-device load within a sequence). The sequence-wise loss guards against that extreme. It is set tiny ($10^{-4}$) so its gradient barely touches the LM objective; it is a safety net, not the main mechanism.
5. Scope: a batch-wise auxiliary loss performs as well as the bias method, while a sequence-wise one is slightly worse. Balancing over a batch lets experts specialize by domain (Fig. 9) instead of forcing every sequence to use every expert.

</details>
