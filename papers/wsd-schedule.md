# Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations

**Alexander Hägele, Elie Bakouch, Atli Kosson, Loubna Ben Allal, Leandro Von Werra, Martin Jaggi (EPFL and Hugging Face), NeurIPS 2024 (spotlight)** · [arXiv:2405.18392](https://arxiv.org/abs/2405.18392) · Week [w09](../weeks/w09/README.md) · Exercise: `weeks/w09/exercises.py` #1 (`wsd_lr`)

> **Why it matters:** Cosine schedules tie every checkpoint to one planned training length. This paper shows that a constant learning rate plus a short cooldown (warmup-stable-decay, WSD) matches cosine, lets you extend a run or branch a cooldown from any checkpoint, and makes scaling-law studies cost about half as much. In 2026 it is the default way to schedule runs whose length isn't fixed in advance.

## Reading map (~0.75 h)

Section numbers and titles are copied from the paper (arXiv HTML). The paper numbers only one general equation, (1), and tags the cooldown shape as (1-sqrt); results are in figures and "Takeaway" boxes, which this guide cites.

| Section | Read / Skim / Skip | Why |
|---|---|---|
| §1 Introduction | Skim | The problem: cosine needs the length in advance |
| §2 Background: Cosine Learning Rate Schedule for LLMs | Skim | Why cosine must be stretched to the full length to work (Fig. 2) |
| §3 A Different Route: Constant Learning Rate with Cooldown | Read | Eq. (1), the schedule |
| §3.1 The Advantages | Read | Continual training, branching cooldowns |
| §3.2 Experimental Comparison | Read carefully | Figs. 3–6: cooldown matches cosine; the (1-sqrt) shape; how long to cool down; Takeaways 1–4 |
| §3.3 Scaling Up: 1B and 8B Models | Skim | The finding holds at 1B (100B and 460B tokens) and 8B, on downstream benchmarks too |
| §4 Do We Even Need to Cooldown? §4.1 Stochastic Weight Averaging (SWA), §4.2 Schedule-Free Optimizer (SFO) | Read §4.1, skim §4.2 | Averaging closes part of the gap (Takeaway 5); schedule-free is sensitive to its betas |
| §5 The Implications for Scaling Law Research | Read | Fig. 13: scaling laws for a fraction of the compute (Takeaway 6) |
| §6 Limitations, §7 Related work, §8 Conclusion | Skim | |
| App. A Experimental Details (A.1–A.3), App. B Additional Results (B.1–B.5) | Skip, except B.1 | B.1 compares cooldown shapes |

## The key idea in plain English

With a constant learning rate, the iterate keeps bouncing around the floor of a valley, and the width of the bounce grows with the rate. Lowering the rate at the end lets it settle, and the loss drops sharply, cashing in the progress made along the valley during the constant phase. Cosine does this settling gradually over the whole run, which is why you have to know the run's length in advance. WSD does it only at the end, in a cooldown of 10–20% of the steps. It's like cruising at highway speed and braking only for the last exit: you can decide later where that exit is, and you can even pull off at an earlier exit (branch a cooldown from a saved checkpoint) to see where you'd be at a smaller budget.

## Key equations

$$\eta(n) = \begin{cases} \dfrac{n}{N_{\text{warmup}}}\cdot\eta_{\max} & \text{if } n < N_{\text{warmup}} \\[4pt] \eta_{\max} & \text{if } N_{\text{warmup}} < n \le N - N_{\text{decay}} \\[4pt] f(n, N, N_{\text{decay}})\cdot\eta_{\max} & \text{if } n > N - N_{\text{decay}} \end{cases} \tag{1}$$

$$f(n, N, N_{\text{decay}}) = 1 - \sqrt{\frac{n - (N - N_{\text{decay}})}{N_{\text{decay}}}} \tag{1-sqrt}$$

where $n$ is the step, $N$ the total number of steps, $N_{\text{warmup}}$ the warmup length, $N_{\text{decay}}$ the cooldown length and $\eta_{\max}$ the peak rate. The linear cooldown is $f = 1 - x$ with $x = (n - (N - N_{\text{decay}}))/N_{\text{decay}}$. Exercise 1 adds a floor $\eta_{\min}$ and a cosine-shaped cooldown for comparison.

**Worked example.** $N = 10{,}000$, $N_{\text{decay}} = 2{,}000$ (20%), $\eta_{\max} = 1$. Steps 1 through 8,000 after warmup are at 1.0. At step 8,500 ($x = 0.25$) linear gives 0.75 and (1-sqrt) gives 0.5; at step 9,000 ($x = 0.5$) linear gives 0.5 and (1-sqrt) 0.293. (1-sqrt) spends most of the cooldown at low rates, where the loss falls fastest.

## What to notice in the results

- **Fig. 3** (§3.2, 210M model on SlimPajama): constant + 20% linear cooldown matches the best cosine run at several lengths, and is slightly less sensitive to the learning rate; the best constant rate is about half cosine's best peak rate.
- **Fig. 4**: over 200K steps (about 20B tokens) with a 20% cooldown branched every 20K steps, (1-sqrt) beats linear, and the gap grows with training length (Takeaway 2).
- **Figs. 5–6**: gains from a longer cooldown plateau around 20% of steps; on a long 20B-token run, a (1-sqrt) cooldown of only 5% (10K of 200K steps) nearly matches cosine (Takeaway 3).
- **Fig. 7**: interpolating linearly between the weights before and after a cooldown shows the same smooth drop, so the cooldown moves the model into a connected basin (Takeaway 4).
- **§4.1**: averaging weights over windows of 500 steps improves every point of a constant-rate run, but does not fully match a cooldown (Takeaway 5).
- **Fig. 13** (§5): reusing constant-rate runs and branching cooldowns cuts the FLOPs and GPU-hours of a scaling-law study roughly in half; for the Chinchilla grid they estimate $2.36\times10^{23}$ FLOPs instead of $5.59\times10^{23}$.

## 🏢 Internal pairing

No reading-group recording of this paper found (searched Broadcast for WSD and cooldown schedules, 2026-12-08). The closest is a research reading-group session, [*Logarithmic-time Schedules for Scaling Language Models with Momentum*](https://broadcast.amazon.com/videos/1870930) (Broadcast, 12 March 2026; about 30 min, estimated from the transcript). The group discusses a paper that schedules Adam's momentum and weight decay as functions of the step count, and spends most of the time on how to judge such a claim: which ablations isolate each change, whether extra hyperparameters overfit a small validation set, and whether small-batch results transfer. Watch it after this guide as a lesson in reading schedule papers critically; it counts as 🔥, outside the 40 h.

## Since then (as of December 2026)

- **The speed run uses a WSD shape:** modded-nanogpt's track-1 schedule at commit `4ea6b93` holds the learning rate and then decays it linearly over the last 80% of the main stages to a floor of 0.30, scaled up with the batch-size schedule. [schedule.py](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/schedule.py) (verified 2026-12-08)
- **WSqD, a horizon-free schedule** (July 2026): replaces WSD's constant phase with a shifted inverse-square-root base, keeping the final linear cooldown, so the peak rate doesn't have to be re-tuned when training is extended; it is minimax-optimal in the stochastic convex setting and matches tuned WSD in LLM experiments. [arXiv:2607.10959](https://arxiv.org/abs/2607.10959) (verified 2026-12-08)
- **Scaling laws with WSD:** *Deriving Scaling Laws for OpenEuroLLM Models* (August 2026) fits optimal learning rates and batch sizes under WSD and tests whether they transfer between the stable and decay phases. [arXiv:2608.28308](https://arxiv.org/abs/2608.28308) (verified 2026-12-08)
- **Batch size as a schedule too:** *Towards joint scaling laws with optimal batch size schedules* (July 2026) derives a closed-form optimal batch-size schedule for a given learning-rate schedule. [arXiv:2607.27731](https://arxiv.org/abs/2607.27731) (verified 2026-12-08)

## Questions

1. Write $\eta(n)$ for $N = 1000$, $N_{\text{warmup}} = 100$, 20% (1-sqrt) cooldown and $\eta_{\max} = 3\times10^{-3}$ at $n = 50, 500, 900, 1000$.
2. Why does cosine need to know $N$, and what goes wrong if you train a cosine run longer than planned?
3. Explain in your own words why the loss drops sharply during the cooldown, using Fig. 7.
4. How does WSD make a scaling-law study cheaper? Be concrete about which runs are shared.
5. The paper finds the best constant rate is about half cosine's best peak. Give a reason this is plausible.

<details><summary>Answers</summary>

1. $n = 50$: $1.5\times10^{-3}$ (halfway through warmup). $n = 500$: $3\times10^{-3}$ (stable). $n = 900$: $x = (900 - 800)/200 = 0.5$, so $3\times10^{-3}(1 - \sqrt{0.5}) = 8.8\times10^{-4}$. $n = 1000$: 0.
2. Its shape is defined over $[0, N]$; the rate only reaches its minimum at $N$, and every checkpoint before that is at a rate chosen for $N$. Training past $N$ at the final, low rate makes little progress, and rewarming the rate causes loss spikes that recover only slowly (§2). So to train longer you restart with a larger $N$.
3. At a constant rate, gradient noise keeps the iterate bouncing across the valley floor. Lowering the rate shrinks the bounce, so the iterate settles towards the bottom of the basin it is already in. Fig. 7 shows the loss falling smoothly along the straight line from the pre-cooldown to the post-cooldown weights, which suggests the cooldown moves the model into a connected basin rather than finding a new one.
4. Train each model size once at a constant rate, save checkpoints at several token counts, and branch a short cooldown from each. One long run per size replaces several full cosine runs (one per data budget), cutting FLOPs and GPU-hours roughly in half (Fig. 13).
5. Cosine spends most of its run below its peak (its average rate is half the peak), so the peak can be higher for the same average step size. A constant schedule runs at its rate throughout, so a lower value gives similar overall progress and stability.

</details>
