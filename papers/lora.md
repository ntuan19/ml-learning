# LoRA: Low-Rank Adaptation of Large Language Models

**Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen (Microsoft), ICLR 2022** · [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) · Week [w13](../weeks/w13/README.md) · Exercise: `weeks/w13/exercises.py` #5 (also #2, #9 and #10)

> **Why it matters:** LoRA freezes the pretrained weights and learns a low-rank update in their place. It cuts training memory and checkpoint size by orders of magnitude, adds no inference latency once merged, and lets one base model serve thousands of adapters. In 2026 it's still the default way to fine-tune an open model.

## Reading map (~1.25 h)

Section numbers and titles are copied from the paper (arXiv v2, October 2021).

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Read | The hypothesis (updates have a low "intrinsic rank"), Figure 1, and the four advantages: task switching, memory, no latency, composable with other methods |
| §2 Problem Statement | Read | Eqs. (1) and (2): full fine-tuning as maximizing the conditional language-model likelihood, then the same objective over a small parameter set Θ |
| §3 Aren't Existing Solutions Good Enough? | Skim | Why adapters add latency (Table 1) and why prefix tuning eats sequence length |
| §4 Our Method: §4.1 Low-Rank-Parametrized Update Matrices | Read with a pen | Eq. (3), the initialization, the α/r scaling and "No Additional Inference Latency". Exercise 5 implements it |
| §4.2 Applying LoRA to Transformer | Read | Which matrices get adapters (attention only, in the paper), and the practical benefits: 1.2 TB → 350 GB of VRAM and a 350 GB → 35 MB checkpoint on GPT-3 175B |
| §5 Empirical Experiments: §5.1 Baselines | Skim | What "Adapter", "Prefix" and "BitFit" mean in the tables |
| §5.2 RoBERTa base/large, §5.3 DeBERTa XXL, §5.4 GPT-2 medium/large | Skim | Tables 2–3: LoRA matches or beats full fine-tuning with 0.1–1% of the parameters |
| §5.5 Scaling up to GPT-3 175B | Read | Table 4 and Figure 2: 4.7M and 37.7M trainable parameters (Exercise 2 recomputes both) |
| §6 Related Works | Skip | |
| §7 Understanding the Low-Rank Updates: §7.1 Which Weight Matrices in Transformer Should We Apply LoRA to? | Read | Table 5: at a fixed 18M budget, spreading rank over W_q and W_v beats a bigger rank on W_q or W_k alone |
| §7.2 What is the Optimal Rank r for LoRA? | Read | Table 6, eq. (4) and Figures 3–4: subspace similarity between ranks and seeds (Exercise 9) |
| §7.3 How Does the Adaptation Matrix ΔW Compare to W? | Read | Table 7: ΔW amplifies directions W doesn't emphasize, by about 21.5× at r = 4 (Exercise 9) |
| §8 Conclusion and Future Work | Skim | |
| App. B Inference Latency Introduced by Adapter Layers; App. F.3 Low-Data Regime | Skim | Why merging matters; LoRA with 100 to 16k examples |
| App. G Measuring Similarity Between Subspaces; App. H.4 Amplification Factor | Read | The definitions behind eq. (4) and Table 7 |

## The key idea in plain English

When you fine-tune a big model, the change to each weight matrix seems to need only a few directions. So instead of learning a full $d \times k$ update, learn two thin matrices whose product is that update: $B$ ($d \times r$) times $A$ ($r \times k$) with $r$ as small as 1 to 64. Freeze the original weights. Start $B$ at zero so training begins from the pretrained model exactly. After training, add $BA$ into the weights and the model runs as fast as before. **Analogy:** instead of repainting a mural, paint a few strokes on a sheet of glass in front of it. The glass is light to carry, you can keep one per customer, and you can bake it into the mural when you are sure.

## Key equations

**Full fine-tuning** maximizes the conditional language-model likelihood over all parameters $\Phi$, starting from $\Phi_0$:

$$\max_{\Phi} \sum_{(x,y)\in\mathcal{Z}} \sum_{t=1}^{|y|} \log P_{\Phi}(y_t \mid x, y_{<t}) \tag{1}$$

**Parameter-efficient fine-tuning** encodes the update $\Delta\Phi = \Delta\Phi(\Theta)$ with a much smaller $\Theta$, $|\Theta| \ll |\Phi_0|$:

$$\max_{\Theta} \sum_{(x,y)\in\mathcal{Z}} \sum_{t=1}^{|y|} \log p_{\Phi_0 + \Delta\Phi(\Theta)}(y_t \mid x, y_{<t}) \tag{2}$$

Here $\mathcal{Z}$ is the set of (context, target) pairs, $x$ is the context (the prompt) and $y$ is the target (the answer). The loss is on the target only: this is the masked SFT loss of the notes' §3.

**LoRA's forward pass** for a frozen $W_0 \in \mathbb{R}^{d\times k}$:

$$h = W_0 x + \Delta W x = W_0 x + B A x \tag{3}$$

with $B \in \mathbb{R}^{d\times r}$, $A \in \mathbb{R}^{r\times k}$ and $r \ll \min(d,k)$. $A$ starts as a random Gaussian and $B$ as zero, and $\Delta W x$ is scaled by $\alpha/r$, where $\alpha$ is a constant. The paper sets $\alpha$ to the first $r$ it tries and doesn't tune it. Then $\partial L/\partial A = (\alpha/r) B^\top G^\top X = 0$ at step 0 (notes §5).

**Subspace similarity** between the top-$i$ and top-$j$ right singular vectors of two learned $A$ matrices:

$$\phi(A_{r=8}, A_{r=64}, i, j) = \frac{\lVert U_{A_{r=8}}^{i\top} U_{A_{r=64}}^{j}\rVert_F^2}{\min(i,j)} \in [0,1] \tag{4}$$

$U^i_A$ is the matrix of the top $i$ right singular vectors (columns). $\phi = 1$ means one subspace contains the other, and $\phi = 0$ means they are orthogonal. The paper writes eq. (4) for $A_{r=8}$ and $A_{r=64}$, but it applies to any pair.

**Amplification factor** (§7.3 and App. H.4): $\lVert\Delta W\rVert_F / \lVert U^\top W V\rVert_F$, with $U, V$ the top-$r$ left and right singular vectors of $\Delta W$. The paper writes $V^\top$ for the right-singular matrix. Table 7 gives $6.91 / 0.32 \approx 21.5$ for $r = 4$ in GPT-3's 48th layer.

**Shapes walk-through.** For Qwen2.5-0.5B's `q_proj` ($k = d = 896$) at $r = 16$: $A$ is 16 × 896 and $B$ is 896 × 16, which is 28,672 parameters against 802,816 for the full matrix (3.6%). For `k_proj` with grouped-query attention ($d = 128$): 16 × (896 + 128) = 16,384.

## What to notice in the results

- **Table 4 (GPT-3 175B):** LoRA with 4.7M parameters matches or beats full fine-tuning (175B parameters) on WikiSQL, MNLI-m and SAMSum. The 37.7M version is barely different from 4.7M: rank isn't the bottleneck here.
- **Figure 2:** prefix-based methods get *worse* with more trainable parameters, and LoRA doesn't. That's evidence that the low-rank parametrization, not just the count, matters.
- **Table 5:** with 18M parameters, putting all the rank into W_q or W_k alone (r = 8) is clearly worse, while W_q and W_v at r = 4 or all four at r = 2 do best. In 2026 practice that becomes all linear layers, MLP included (LoRA Without Regret).
- **Table 7:** $\lVert U^\top W_q V^\top\rVert_F$ is 0.32 using ΔW's directions, 21.67 using W's own top directions and 0.02 using random ones. So ΔW is correlated with W (more than random) but points away from W's top directions.

## 🏢 Internal pairing

[Paper Reading: Parameter-efficient fine-tuning with a spotlight on LoRA](https://broadcast.amazon.com/videos/717860) 🏢. It's a reading-group talk of about 20 minutes plus discussion on PEFT methods and LoRA. Watch it after your first pass over §4 and §7.

## Since then (as of December 2026)

- **QLoRA** (Dettmers et al., 2023; [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)) trains LoRA on a 4-bit NF4 base. It fine-tuned 65B models on one 48 GB GPU (README skim card, Exercise 7).
- **rsLoRA** ([arXiv:2312.03732](https://arxiv.org/abs/2312.03732)) argues the α/r factor makes large ranks learn too slowly, and scales by α/√r instead (`use_rslora=True` in PEFT).
- **DoRA** ([arXiv:2402.09353](https://arxiv.org/abs/2402.09353)) splits each weight into magnitude and direction and applies LoRA to the direction.
- **LoRA Learns Less and Forgets Less** ([arXiv:2405.09673](https://arxiv.org/abs/2405.09673)) finds that on code and math, in both instruction tuning and continued pretraining, LoRA underperforms full fine-tuning but forgets less of the base model's abilities.
- **Serving many adapters:** S-LoRA ([arXiv:2311.03285](https://arxiv.org/abs/2311.03285)) and Punica ([arXiv:2310.18547](https://arxiv.org/abs/2310.18547)) batch requests for different adapters over one base model (Exercise 10). vLLM and PEFT 0.22's hotswapping build on this.
- **LoRA Without Regret** ([Thinking Machines, September 2025](https://thinkingmachines.ai/blog/lora/)) shows LoRA matching full fine-tuning on small and medium SFT datasets when applied to all layers, with an optimal LR about 10× higher, less tolerance for large batches, and rank 1 enough for RL.
- **Not Intruders, but Over-Amplified Directions** ([arXiv:2612.03595](https://arxiv.org/abs/2612.03595), December 2026) shows that scaling a fine-tuned update back toward the pretrained weights reduces forgetting for both LoRA and full fine-tuning. It then shrinks only the update's "over-amplified" SVD directions, which cost much pretraining loss and help the task little. It's a different measure from Table 7's amplification factor, but the same habit of reading ΔW direction by direction.

## Questions

1. Why must one of $A$ and $B$ start at zero, and why not both?
2. How many trainable parameters does LoRA add to GPT-3 175B with $r_q = r_v = 1$, and where does the 4.7M in Table 4 come from?
3. Why does a merged LoRA model have no extra inference latency, while an adapter layer (§3) does? When would you *not* merge?
4. Table 6 shows r = 1 is competitive for W_q and W_v. What does Figure 3 (eq. 4) add to that observation, and why might large datasets still need a higher rank?
5. Table 7 says ΔW is "not a copy" of W's top directions. Explain the three numbers 0.32, 21.67 and 0.02, and what an amplification factor of 21.5 means.

<details><summary>Answers</summary>

1. With $B = 0$, $\Delta W = 0$, so training starts from the pretrained model and the first steps are well behaved. A random $A$ keeps $\partial L/\partial B = (\alpha/r) G^\top X A^\top$ nonzero, so $B$ learns at once. $\partial L/\partial A$ is zero until $B$ moves. If both started at zero, both gradients would be zero forever (a saddle point). If both were random, the model would start away from the pretrained weights.
2. Each adapted $d\times d$ matrix adds $r(d + d)$. With $d = 12{,}288$, $r = 1$, two matrices per layer and 96 layers: $1 \cdot 24{,}576 \cdot 2 \cdot 96 = 4{,}718{,}592 \approx 4.7$M. With $r = 8$ it's 37.7M. The App. F table also lists $r_v = 2$ alone as a 4.7M configuration.
3. $W = W_0 + (\alpha/r)BA$ is an ordinary matrix of the same shape, so a merged model runs the same matmuls as the base. An adapter layer inserts extra sequential layers, which adds latency at small batch sizes, where GPUs are latency-bound (App. B). Don't merge when one deployment serves many adapters (multi-tenant serving, Exercise 10), when you swap tasks per request, or when the base is quantized and merging would need requantization.
4. Figure 3 shows that the top singular directions learned at r = 8 and r = 64 overlap strongly (φ > 0.5 for the top direction), while the remaining directions look like noise. So the useful update lives in a very low-dimensional subspace. Those GPT-3 tasks were small or medium. With much more data or harder skills, the update needs more capacity, as LoRA Without Regret and "LoRA Learns Less and Forgets Less" find.
5. They are $\lVert U^\top W_q V^\top\rVert_F$ for three choices of $U, V$. **0.32** uses ΔW's top-4 directions, so W has very little energy where ΔW acts. **21.67** uses W's own top-4 directions, which is where W's energy is. **0.02** uses random directions. ΔW is therefore correlated with W (0.32 is more than random) but doesn't repeat W's dominant directions. An amplification factor of $6.91/0.32 \approx 21.5$ means ΔW boosts a few weak, task-relevant directions of W by about 20×.

</details>
