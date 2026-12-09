# Muon is Scalable for LLM Training

**Jingyuan Liu, Jianlin Su, Xingcheng Yao et al. (Moonshot AI and UCLA), technical report 2025** · [arXiv:2502.16982](https://arxiv.org/abs/2502.16982) (v1, 24 February 2025) · read with Keller Jordan's post [*Muon: An optimizer for hidden layers in neural networks*](https://kellerjordan.github.io/posts/muon/) (8 December 2024) · Week [w09](../weeks/w09/README.md) · Exercises: `weeks/w09/exercises.py` #7 (Newton–Schulz), #8 (Muon) and #3 (which parameters)

> **Why it matters:** Muon set the NanoGPT speed record in October 2024 by orthogonalizing each weight matrix's momentum. This report is what turned it from a small-model trick into a default: two fixes (weight decay, and scaling the update to AdamW's size) make it work at scale with AdamW's hyperparameters, at about half the training FLOPs.

## Reading map (~1 h, with Jordan's post)

Section numbers and titles are copied from the paper (arXiv v1 HTML). Subsection headings without numbers are given as they appear.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| Jordan's post: "Definition", "Why is it good to orthogonalize the update?", "Runtime analysis", "Empirical considerations" | Read first (20 min) | The original algorithm, the quintic coefficients, the $Tm/B$ overhead bound and the rules for which parameters get Muon |
| §1 Introduction | Skim | The two claims: weight decay and update-RMS matching make Muon scale |
| §2.1 Background: *The Muon Optimizer*, *Newton-Schulz Iterations for Matrix Orthogonalization*, *Steepest Descent Under Norm Constraints* | Read | Eqs. (1) and (2), and the Nesterov footnote (footnote 1). Exercises 7–8 |
| §2.2 Scaling Up Muon: *Weight Decay*, *Consistent update RMS* (Lemma 1), *Matching update RMS of AdamW*, *Other Hyper-parameters* | Read carefully | Eqs. (3) and (4). The heart of the paper |
| §2.3 Distributed Muon | Skim | Why NS needs the full matrix, and how they gather it under ZeRO-1 (Algorithm 1). The 🏢 talk goes deeper |
| §3.1 Consistent Update RMS (*Analysis*, Table 1) | Read | The ablation that justifies eq. (4) |
| §3.2 Scaling Law of Muon (Table 2, Table 3, Fig. 3) | Read | The "about 2×" claim, and how they built a fair AdamW baseline |
| §3.3 Pretraining with Muon | Skim | Moonlight: a 3B-activated, 16B-total MoE trained on 5.7T tokens |
| §3.4 Dynamics of Singular Spectrum | Skim | SVD entropy of the weights: Muon's matrices use more directions |
| §3.5 Supervised Finetuning (SFT) with Muon (§3.5.1, §3.5.2) | Skim | The pretrain/fine-tune optimizer mismatch |
| §4 Discussions, §5 Conclusions | Skim | Open problems |
| App. A Update RMS: *Proof of Lemma 1* | Read | Five lines; reproduce it on paper |
| App. B–F | Skip | Baseline grid search, architecture, stability plots, comparisons, spectra |

## The key idea in plain English

A gradient matrix is usually nearly low-rank: a few directions dominate, and a step along it mostly reinforces what the layer already does. Muon keeps the directions of the momentum matrix ($U$ and $V$ in its SVD) and sets every singular value to about 1, so quiet but useful directions move as much as loud ones. Think of a mixing desk: you keep which instruments are playing, but set every fader to the same level. Doing this exactly needs an SVD, which is slow on GPUs, so Muon uses five Newton–Schulz steps, a polynomial in matmuls that pushes every singular value into a band around 1. This report adds two things for scale: decoupled weight decay, without which weights and activations keep growing in long runs, and a per-matrix scale, $0.2\sqrt{\max(A,B)}$, that makes Muon's update the same size as AdamW's, so the learning rate and weight decay tuned for AdamW carry over unchanged.

## Key equations

$$M_t = \mu M_{t-1} + \nabla\mathcal L_t(W_{t-1}),\qquad O_t = \text{Newton–Schulz}(M_t),\qquad W_t = W_{t-1} - \eta_t O_t \tag{1}$$

where $W_t \in \mathbb R^{A\times B}$ is one weight matrix at step $t$, $M_t$ its momentum ($M_0 = 0$), $\mu = 0.95$ the momentum coefficient and $\eta_t$ the learning rate. In practice (footnote 1) the Newton–Schulz input is the Nesterov look-ahead $\mu M_t + \nabla\mathcal L_t(W_{t-1})$ instead of $M_t$.

$$X_k = aX_{k-1} + b\,(X_{k-1}X_{k-1}^\top)X_{k-1} + c\,(X_{k-1}X_{k-1}^\top)^2X_{k-1} \tag{2}$$

with $X_0 = M_t/\lVert M_t\rVert_F$, $(a, b, c) = (3.4445, -4.7750, 2.0315)$ and $N = 5$ steps; $O_t = X_N$. If $X = USV^\top$, each step maps $S \mapsto aS + bS^3 + cS^5$ and keeps $U$, $V$ (notes §8.2).

$$W_t = W_{t-1} - \eta_t\,(O_t + \lambda W_{t-1}) \tag{3}$$

adds AdamW-style decoupled weight decay with coefficient $\lambda$.

**Lemma 1.** For a full-rank $A\times B$ matrix, the Muon update has $\mathrm{RMS}(O_t) = \sqrt{1/\max(A,B)}$. *Proof sketch (App. A):* $O = UV^\top$ has $\min(A,B)$ unit singular values, so $\lVert O\rVert_F^2 = \min(A,B)$ and $\mathrm{RMS}^2 = \min(A,B)/(AB) = 1/\max(A,B)$.

$$W_t = W_{t-1} - \eta_t\,\bigl(0.2\cdot O_t\cdot\sqrt{\max(A,B)} + \lambda W_{t-1}\bigr) \tag{4}$$

scales every matrix's update to RMS 0.2, inside the 0.2–0.4 range the authors observe for AdamW. Eqs. (5)–(7) in §3.1 are the ablation variants: (5) scales by $\sqrt H$ for every matrix (the baseline), (6) normalizes by the measured RMS ("Update Norm"), (7) is (4) again ("Adjusted LR").

**Worked example.** An MLP up-projection of shape $1024\times4096$: Lemma 1 gives $\mathrm{RMS}(O) = 1/64 = 0.0156$; eq. (4) multiplies by $0.2\cdot64 = 12.8$, so the update RMS is $0.2$. A $1024\times1024$ attention projection has $\mathrm{RMS}(O) = 1/32$ and scale $6.4$: also $0.2$. Without the scale, the MLP matrix would get half the relative update of the attention matrix at the same learning rate.

## What to notice in the results

- **Table 1** (§3.1): an 800M model whose MLP is $[H, 4H]$. Both RMS fixes lower validation loss from 2.812 to 2.789, and roughly double the MLP weights' RMS, as $\sqrt{\max(H,4H)}/\sqrt H = 2$ predicts.
- **Table 3** (§3.2): fitted scaling laws, LM loss $2.506\,C^{-0.052}$ for Muon against $2.608\,C^{-0.054}$ for AdamW, with Muon reusing AdamW's tuned hyperparameters (Table 2). The paper reads this as Muon needing about 52% of AdamW's training FLOPs at compute-optimal settings. Note how much effort went into the AdamW baseline (App. B): that's the standard Jordan's post demands.
- **§2.2 Other Hyper-parameters:** 10 NS steps orthogonalize more accurately than 5 but don't train better; momentum 0.95 needed no tuning.
- **§3.5 (Tables 6–7):** Muon pretraining plus Muon fine-tuning is best on all four benchmarks. When the two optimizers differ, Muon fine-tuning shows no consistent advantage over AdamW (AdamW→Muon beats AdamW→AdamW on MMLU, HumanEval and MBPP but loses on GSM8K), and on the public, AdamW-pretrained Qwen2.5-7B it only matches AdamW. If you fine-tune open checkpoints, don't expect Muon to help much there; its gain comes from pretraining.

## 🏢 Internal pairing

[*Reducing Communication Overhead in Muon*](https://broadcast.amazon.com/videos/1734440) (Broadcast, an intern's final presentation; about 1 h by our estimate from the transcript, since the page doesn't show a duration, with the talk taking roughly the first 35–40 minutes and the rest Q&A). It motivates Muon over AdamW, explains Newton–Schulz and the RMS-matching trick, and then focuses on what §2.3 only sketches: Newton–Schulz needs each full matrix on one device, which costs communication under sharded optimizers, and how to reduce it. Watch it after §2.3. Free alternative of the same length: Jeremy Bernstein's [*Deriving Muon*](https://jeremybernste.in/writing/deriving-muon), worked through with pen and paper.

## Since then (as of December 2026)

- **PyTorch ships it.** `torch.optim.Muon` offers Keller's original scaling, the Moonlight eq. (4) scaling (`adjust_lr_fn="match_rms_adamw"`) and Bernstein's $\sqrt{A/B}$; PyTorch 2.15 (28 October 2026) fixed it overwriting its momentum with bf16 gradients and added a functional `torch.optim.functional.muon`. [Release notes](https://github.com/pytorch/pytorch/releases/tag/v2.15.0) (verified 2026-12-08). Week 9's code reading is this file.
- **The speed run kept refining it:** Polar Express coefficients replaced Newton–Schulz (record #38, September 2025), then NorMuon (#41, [arXiv:2510.05491](https://arxiv.org/abs/2510.05491)), cautious weight decay (#43), and the ANVIL optimizer stack in the current record (#92, 0.665 min, August 2026). [modded-nanogpt README](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71) (verified 2026-12-08).
- **Dynamics:** *Muon Sublates the Edge of Stability in LLM Pretraining* (September 2026) studies stochastic, no-momentum Muon from 22M to 1B parameters and finds a split picture: generalized sharpness still saturates at the stability edge, but loss balance and update alignment behave differently and need their own description, which matters for designing learning-rate schedules. [arXiv:2609.34915](https://arxiv.org/abs/2609.34915) (verified 2026-12-08)
- **Weight decay timing:** *Delayed Effects of Temporary Weight Decay in Muon Pretraining* (November 2026) shows a decay window can raise the loss when it ends yet lower the final loss, so schedules must be judged at the final budget; a schedule tuned at 162M transfers to 1.4B. [arXiv:2611.17876](https://arxiv.org/abs/2611.17876) (verified 2026-12-08)
- **Stale momentum:** *When Momentum Becomes Stale* (7 December 2026) shows Muon's momentum from a previous data mixture keeps shaping updates long after a data switch, because finite Newton–Schulz saturates on strong stale directions, and that clearing only Muon's matrix momentum at a known switch lowers the removed data's final loss by about 0.13 nats per token without hurting the new data, at no cost. [arXiv:2612.10927](https://arxiv.org/abs/2612.10927) (verified 2026-12-08)

## Questions

1. Derive Lemma 1, then the scale that gives update RMS 0.2 for a $4096\times1024$ matrix.
2. Why does Muon need weight decay at scale, when Jordan's original speed-run version didn't use it?
3. Show that feeding $g + \mu M$ or $(1-\mu)(g + \mu M)$ into Newton–Schulz gives the same $O_t$. Which implementation detail of `torch.optim.Muon` does this explain?
4. Why do embeddings and the output head stay on AdamW, even though they are 2-D?
5. The paper sets $N = 5$ Newton–Schulz steps even though $N = 10$ orthogonalizes more accurately. Why might the less accurate version train just as well? Estimate the FLOP overhead of 5 steps for a $4096\times4096$ layer at 4M tokens per batch.

<details><summary>Answers</summary>

1. $O = UV^\top$ has $r = \min(A,B)$ singular values equal to 1, so $\lVert O\rVert_F^2 = r$ and $\mathrm{RMS} = \sqrt{r/(AB)} = 1/\sqrt{\max(A,B)}$. For $4096\times1024$: RMS $= 1/64$, so the scale is $0.2\cdot\sqrt{4096} = 12.8$, which is eq. (4).
2. Muon's update has a fixed size (every singular value about 1) no matter how small the gradient is, so without decay nothing pulls the weights back and their norm keeps growing over a long run. The paper saw the weights' and layer outputs' RMS grow past bf16's high-precision range (§2.2). A 10-minute speed run is too short for that to matter.
3. Newton–Schulz starts by dividing by the Frobenius norm, so any positive multiple of the input gives the same $X_0$ and the same output. PyTorch stores an EMA buffer (`buf.lerp_(grad, 1 - momentum)`) whose value is $(1-\mu)$ times the docstring's sum, and its Nesterov line gives $(1-\mu)(g + \mu M)$; the update is identical, only the stored buffer differs.
4. An embedding is a lookup table: each row is updated only when its token appears, and the rows have no shared linear-map structure to orthogonalize. Jordan reports that AdamW works better for both the embedding and the classifier head empirically; for the embedding, modular-norm theory agrees (Large et al. 2024, cited in the post). Exercise 3 routes them by module type.
5. The optimizer only needs singular values in a band around 1 (Jordan's coefficients give about 0.7 to 1.2); the exact polar factor isn't what makes the step good, and the band costs half the steps. Overhead is at most $Tm/B = 5\cdot4096/4{,}000{,}000 \approx 0.5\%$.

</details>
