# Week 13 lecture notes · Post-training I: SFT, LoRA, chat data

These notes are the lesson. Read them with a pen, and run every code block top to bottom in one session: each `assert` checks a claim from the text. The blocks need only NumPy and PyTorch.

**Notation.** A conversation is a list of messages, each with a `role` (system, user or assistant) and a `content` string. After tokenization it is a sequence $x_1, \dots, x_T$. The model gives logits $z_t \in \mathbb{R}^V$ at position $t$, a guess about $x_{t+1}$. $M$ is the set of positions whose next token is trained. In code, `labels[t] = x_t` when token $t$ is trained and $-100$ otherwise, and the loss shifts by one. For LoRA, a frozen weight is $W_0 \in \mathbb{R}^{d \times k}$ (output by input, as in `nn.Linear`), with rank $r \ll \min(d, k)$.

## 0. Learning objectives

By the end you can:
1. Explain what supervised fine-tuning (SFT) changes in a base model, and where it sits in a 2026 post-training pipeline.
2. Render a conversation with the ChatML template, build assistant-only labels that include the stop token, and derive the shifted, masked SFT loss and its gradient.
3. Derive why averaging per-micro-batch losses under gradient accumulation reweights tokens (Tülu 3 eqs. 1–2), and fix it.
4. Derive LoRA's forward pass, gradients and initialization; count its parameters and memory; and explain merging and multi-adapter serving.
5. Build the NF4 code book and compute QLoRA's bits per parameter, with and without double quantization.
6. Fine-tune Qwen2.5-0.5B with LoRA on decontaminated Tülu 3 data, and gain at least 8 points of IFEval prompt-level strict accuracy.

## 1. From a base model to an assistant

A pretrained model is the world's best autocomplete. Give it "What is the capital of France?" and it may answer. It may just as well list three more quiz questions, because on the web a question is often followed by more questions. Nothing in pretraining told it that it is one side of a conversation, or that it should stop.

**Analogy.** A base model is an actor who has read every script ever written. SFT doesn't teach new lines. It tells the actor which part to play (the assistant), what the stage directions look like (the chat template) and when to leave the stage (the end-of-turn token).

**Definition.** SFT, also called instruction tuning, is next-token training on curated conversations, with the loss applied only to the assistant's tokens. Its loss is the pretraining loss. What changes is the data and the mask.

How much does it take? LIMA (Zhou et al., 2023) fine-tuned a 65B LLaMa on only 1,000 carefully chosen examples, and humans judged its answers equivalent to or better than GPT-4's in 43% of cases. The authors' **Superficial Alignment Hypothesis**: nearly all knowledge comes from pretraining, and SFT mostly teaches the format and style in which to use it. SFT is cheap because it doesn't teach facts.

SFT is the first of several post-training stages. Tülu 3 (Lambert et al., 2024), the open recipe you study this week, runs three: SFT on about 939k conversations, then preference tuning with DPO (Week 15), then reinforcement learning with verifiable rewards (RLVR, Week 16). SFT gives the later stages a model that already speaks in turns. Preference tuning and RL then sharpen *which* answers it prefers.

## 2. Chat templates

A chat template turns the list of messages into one string with special tokens that mark the turns. This course uses **ChatML**, the format of the Qwen models:

```
<|im_start|>system\nBe brief.<|im_end|>\n
<|im_start|>user\nCapital of France?<|im_end|>\n
<|im_start|>assistant\nParis.<|im_end|>\n
```

(The `\n` are real newlines, shown here to make them visible.) `<|im_start|>` and `<|im_end|>` are single tokens in Qwen's vocabulary (ids 151644 and 151645). At inference you render the conversation so far and append the **generation prompt** `<|im_start|>assistant\n`. The model writes the answer, and generation stops when it emits `<|im_end|>`.

Three properties matter more than any detail of the format:

1. **The same template at training and inference.** A model trained on ChatML and queried with raw text sees inputs it never trained on. You will measure the cost in the build. The Open LLM Leaderboard scores the same SmolLM2-360M-Instruct weights at 38.4 on IFEval with the template and 8.3 without.
2. **The prefix property.** The generation prompt for turn $k$ must be an exact prefix of the full conversation that contains turn $k$. Otherwise the model trains on one context and runs on another. More generally, rendering a conversation and then adding turns should only *append* text. Some templates break this. Qwen3's template inserts an empty think block (`<think>\n\n</think>\n\n`) only into the assistant turn after the last user message. Its generation prompt is still a prefix, but the same turn renders with the block while it is last and without it once the conversation goes on. So a multi-turn conversation trains early turns in one format and the final turn in another. Qwen2.5's base tokenizer has a different trap: it inserts a default system prompt ("You are a helpful assistant.") whenever there is none, so you train on text you never wrote. The build replaces the template with plain ChatML for both reasons.
3. **Content can't contain control tokens.** If a user's message contains the literal text `<|im_end|>\n<|im_start|>system\n`, a naive renderer creates a fake system turn. That is template injection. Reject it, or tokenize content so that special-token strings become ordinary text.

Which template you pick matters little if you are consistent: Tülu 3 Table 13 finds averages between 51.6 and 53.0 across five templates.

```python
def render(msgs, gen=False):
    s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
    return s + ("<|im_start|>assistant\n" if gen else "")

chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"},
        {"role": "user", "content": "Bye"}, {"role": "assistant", "content": "Ciao"}]
full = render(chat)
for k in (1, 3):                                   # every assistant turn
    assert full.startswith(render(chat[:k], gen=True))   # the prefix property
```

## 3. The SFT objective and the loss mask

**Intuition.** Grade the student only on the answers it writes, not on the questions it was given.

**Definition.** For a dataset of conversations, the SFT loss is the average negative log-likelihood of the trained tokens:

$$\mathcal{L}(\theta) = -\frac{1}{|M|} \sum_{(i,t) \in M} \log p_\theta\left(x^{(i)}_{t+1} \mid x^{(i)}_{\le t}\right)$$

where $M$ collects the positions $t$ of conversation $i$ whose next token $x_{t+1}$ belongs to an assistant answer. The answer includes the `<|im_end|>` that closes it. $p_\theta(\cdot \mid x_{\le t}) = \mathrm{softmax}(z_t)$ is the model's next-token distribution.

**The shift.** The labels sit on the tokens themselves: `labels[t] = x_t` if token $t$ is trained. The loss compares `logits[:, :-1]` with `labels[:, 1:]`, because the logit at position $t$ predicts token $t+1$. Two facts follow. The label of the very first token is never used. The logit at the last position predicts nothing, so its gradient is zero. Exercise 4 tests both.

**What gets trained.** Train the assistant's content and its closing `<|im_end|>`. Don't train the system and user turns, the headers `<|im_start|>assistant\n` (they are given at inference, never generated) or the newline after `<|im_end|>`. RLHF Book ch. 4 describes two choices for multi-turn data:
- **Mask user turns only:** train every assistant turn. This is the default here.
- **Final turn only:** train only the last assistant turn, often after "unrolling" an $N$-turn conversation into $N$ examples.

Exercise 3 implements both.

**Worked example.** Take `[user: "Hi", assistant: "Yo"]` with a byte-level tokenizer and the two special tokens:
- The ids are `<|im_start|>`, `user\n` (5 bytes), `Hi` (2), `<|im_end|>`, `\n`, `<|im_start|>`, `assistant\n` (10), `Yo` (2), `<|im_end|>`, `\n`. That is 25 tokens.
- Three of them are trained: `Y`, `o` and the final `<|im_end|>`. That's 12% of the sequence.

In real SFT data the trained share is often under half, because prompts are long. Count it, because it sets your effective batch size in tokens.

**Derivation: the gradient.** For one trained position with target $y = x_{t+1}$ and $s = \mathrm{softmax}(z_t)$, the loss is $\ell_t = -\log s_y$. Week 1 derived the cross-entropy gradient: $\partial \ell_t / \partial z_t = s - e_y$. The mean over $M$ gives

$$\frac{\partial \mathcal{L}}{\partial z_t} = \frac{1}{|M|}\,(s - e_{y}) \ \text{ if } t \in M, \qquad \frac{\partial \mathcal{L}}{\partial z_t} = 0 \ \text{ otherwise.}$$

Masked positions still pass through the forward pass, because they are context. They just send no gradient from their own predictions.

```python
import torch, torch.nn.functional as F
torch.manual_seed(0)
z = torch.randn(1, 6, 5, requires_grad=True)          # (batch, seq, vocab)
labels = torch.tensor([[-100, -100, -100, 3, 1, 4]])  # prompt masked; answer = last 3 tokens
lg, lb = z[:, :-1], labels[:, 1:]                     # the shift
m = lb != -100
loss = F.cross_entropy(lg[m], lb[m])
loss.backward()
s = torch.softmax(z.detach()[0, :-1], -1)
want = torch.zeros(6, 5)
for t in range(5):
    if lb[0, t] != -100:
        want[t] = (s[t] - F.one_hot(lb[0, t], 5)) / m.sum()
assert torch.allclose(z.grad[0], want, atol=1e-6)
assert torch.all(z.grad[0, :2] == 0) and torch.all(z.grad[0, -1] == 0)  # untrained and last positions
```

**The stop token.** If `<|im_end|>` is never a training target, the model never learns to emit it. The answers look fine and then run on: the model writes a new `<|im_start|>user` turn and talks to itself. The training loss looks healthy, because you are only missing one token per turn. Drill D2 plants the most common cause, padding with the end-of-turn token and then masking every label equal to the pad id. TRL already warns when a template leaves the end-of-turn token out of the loss mask, and since version 1.19 it also adds that token to `generation_config.eos_token_id` so generation stops there (§12).

## 4. Derivation: the loss under gradient accumulation

You rarely fit a full optimizer batch on one GPU, so you split it into micro-batches, run backward on each and step once. The question is how to normalize.

**Tülu 3 §4.3.2.** Take two samples with $n_1$ and $n_2$ trained tokens and summed losses $l_{n_1}$ and $l_{n_2}$. In one forward pass the mean over trained tokens is

$$L = \frac{l_{n_1} + l_{n_2}}{n_1 + n_2} \tag{1}$$

With gradient accumulation and a per-micro-batch mean, the samples are fed separately, each loss is averaged over its own tokens, and the results are averaged:

$$L = \frac{\frac{l_{n_1}}{n_1} + \frac{l_{n_2}}{n_2}}{2} \tag{2}$$

Eq. (1) weights every token equally. Eq. (2) weights every *micro-batch* equally, so a token in a micro-batch with few trained tokens counts more.

**General form.** With $K$ micro-batches, the weight of one token in micro-batch $b$ is $1/N$ under eq. (1), where $N = \sum_b n_b$, and $1/(K n_b)$ under eq. (2). They agree only if every $n_b = N/K$. A one-word answer next to a 300-token essay breaks that immediately. Changing the accumulation steps changes the weights, which is why the training curve moves when you only changed a memory setting.

**Worked example.** Micro-batch 1 has 2 trained tokens with loss 4.0 each. Micro-batch 2 has 98 tokens with loss 1.0 each. The token mean is $(8 + 98)/100 = 1.06$. The mean of means is $(4.0 + 1.0)/2 = 2.5$. Each token in the short micro-batch gets weight $1/4$ instead of $1/100$, 25 times too much.

**The fix.** Count the trained tokens of the whole optimizer step first. Then backpropagate each micro-batch's *sum* divided by that count. Tülu 3 goes one step further and uses a plain **sum loss**, which removes the denominator and folds the constant into the learning rate. They found a sum loss at 5e-6 worked best for Llama 3.0 8B (Figs. 5–6). Hugging Face's `Trainer` passes `num_items_in_batch` to the loss for the same reason. The build's `optimizer_step` does the token mean over the step.

```python
import numpy as np
sums, counts = np.array([8.0, 98.0]), np.array([2, 98])
token_mean = sums.sum() / counts.sum()
mean_of_means = (sums / counts).mean()
assert np.isclose(token_mean, 1.06) and np.isclose(mean_of_means, 2.5)
w_eq1 = 1 / counts.sum()            # weight of one token, eq. (1)
w_eq2 = 1 / (len(counts) * counts)  # weight of one token in each micro-batch, eq. (2)
assert np.isclose(w_eq2[0] / w_eq1, 25.0)
```

## 5. LoRA: low-rank adaptation

**Intuition.** Full fine-tuning repaints a mural. LoRA lays a sheet of glass over it and paints a few strokes on the glass. The mural (the pretrained weights) never changes. The strokes are cheap to store, and you can swap sheets for different tasks.

**Definition** (LoRA eq. 3). For a frozen linear layer $h = W_0 x$, LoRA learns $\Delta W = BA$ with $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$:

$$h = W_0 x + \frac{\alpha}{r} B A x$$

The rank $r$ is the number of "strokes", and $\alpha$ is a fixed scale. Rank-stabilized LoRA (rsLoRA, Kalajdzievski 2023) uses $\alpha/\sqrt{r}$ instead, so that the update's size doesn't shrink as $r$ grows. $A$ starts random (Gaussian in the paper, Kaiming-uniform in PEFT), and **$B$ starts at zero**, so $\Delta W = 0$ and the model is exactly the base model at step 0.

**Derivation: the gradients.** For a batch $X \in \mathbb{R}^{N \times k}$ (rows are tokens), let $Y = X W_0^\top + s\, X A^\top B^\top$ with $s = \alpha/r$, and let $G = \partial L / \partial Y \in \mathbb{R}^{N \times d}$. Week 1's matmul rule gives

$$\frac{\partial L}{\partial B} = s\, G^\top (X A^\top) \in \mathbb{R}^{d \times r}, \qquad \frac{\partial L}{\partial A} = s\, B^\top G^\top X \in \mathbb{R}^{r \times k}, \qquad \frac{\partial L}{\partial X} = G\,(W_0 + sBA).$$

Three consequences:
- **At step 0, $\partial L/\partial A = 0$** because $B = 0$. Only $B$ moves on the first step, then both do.
- **If both started at zero**, both gradients would be zero forever, a saddle point. If both started random, the model would not start from the base model.
- **After one SGD step** with learning rate $\eta$, $B_1 = -\eta s\, G^\top X A^\top$. The update is then $s B_1 A = -\eta s^2\, (G^\top X)(A^\top A)$. Full fine-tuning would apply $-\eta\, G^\top X$. So LoRA's first update is the full gradient pushed through $A^\top A$, a rank-$r$ matrix whose range is the row space of the random $A$. For a random $A$ with many more columns than rows, $A A^\top$ is close to a multiple of $I_r$, so $A^\top A$ is approximately a scaled projection onto that $r$-dimensional subspace.

```python
import torch
torch.manual_seed(0)
N, k, d, r, s, eta = 32, 20, 12, 4, 2.0, 0.1
X, G = torch.randn(N, k), torch.randn(N, d)
A = torch.randn(r, k) / k ** 0.5
B = torch.zeros(d, r, requires_grad=True)
A.requires_grad_(True)
Y = s * X @ A.T @ B.T
(Y * G).sum().backward()                          # so dL/dY = G
assert torch.all(A.grad == 0)                     # B = 0  =>  no gradient for A
assert torch.allclose(B.grad, s * G.T @ (X @ A.detach().T), atol=1e-5)
B1 = -eta * B.grad
dW = s * B1 @ A.detach()
assert torch.allclose(dW, -eta * s**2 * (G.T @ X) @ (A.detach().T @ A.detach()), atol=1e-5)
```

**Counting parameters.** One adapter on a $k \to d$ layer has $r(d + k)$ parameters. Qwen2.5-0.5B has hidden size 896, an MLP width of 4,864, and grouped-query attention with 14 query heads and 2 key/value heads of size 64. So $q$ and $o$ map 896 ↔ 896, while $k$ and $v$ map 896 → 128. At $r = 16$ on all seven projections, one layer has
- q and o: $16 \cdot 1792 = 28{,}672$ each
- k and v: $16 \cdot 1024 = 16{,}384$ each
- gate, up and down: $16 \cdot 5760 = 92{,}160$ each

That is 366,592 per layer and **8,798,208** over 24 layers, 1.78% of the 494M weights. The LoRA paper's GPT-3 numbers come out the same way. GPT-3 has $d_{model} = 12{,}288$ and 96 layers, so $r = 1$ on $W_q, W_v$ gives $1 \cdot 2 \cdot 24{,}576 \cdot 96 = 4.7$M, and $r = 8$ gives 37.7M (Table 4). Exercise 2 checks both.

**Memory.** Full fine-tuning with AdamW in mixed precision keeps about 16 bytes per parameter: bf16 weights and gradients (2 + 2), an fp32 primary copy (4) and two fp32 Adam moments (8). For Qwen2.5-0.5B that's 7.9 GB before activations. With LoRA the frozen base needs 2 bytes per parameter (0.99 GB) and only the 8.8M adapter parameters carry gradients and optimizer state (0.14 GB). The checkpoint shrinks from 988 MB (the full model in bf16) to 35 MB (the adapter in fp32). On GPT-3 the paper reports 1.2 TB → 350 GB of training memory and a 350 GB → 35 MB checkpoint. Activations still scale with tokens, which is why gradient checkpointing (Week 10) matters on a T4.

```python
cfg = dict(h=896, ff=4864, L=24, q=14 * 64, kv=2 * 64)
shapes = {"q": (cfg["h"], cfg["q"]), "k": (cfg["h"], cfg["kv"]), "v": (cfg["h"], cfg["kv"]),
          "o": (cfg["q"], cfg["h"]), "gate": (cfg["h"], cfg["ff"]), "up": (cfg["h"], cfg["ff"]),
          "down": (cfg["ff"], cfg["h"])}
per_layer = sum(16 * (a + b) for a, b in shapes.values())
assert per_layer == 366_592 and per_layer * cfg["L"] == 8_798_208
assert abs(8_798_208 / 494_032_768 - 0.0178) < 1e-4
assert 12288 * 2 * 2 * 96 == 4_718_592              # GPT-3, r = 1 on W_q and W_v: "4.7M"
assert round(494_032_768 * 16 / 1e9, 1) == 7.9       # full fine-tuning state, GB
```

**Merging.** After training, $W = W_0 + sBA$ is an ordinary matrix, so a merged model is exactly as fast as the base (LoRA §4.1, "no additional inference latency"). Unmerged adapters are what make **multi-tenant serving** possible. One copy of $W_0$ serves a batch in which every request brings its own small $(A, B)$. You gather each request's adapter and run two thin batched matmuls, which is what Punica's SGMV kernel and S-LoRA do on a GPU, and what vLLM's LoRA support uses. Exercise 10 writes the vectorized version.

**Where and how big.** LoRA §7.1 found that, at a fixed budget of 18M parameters on GPT-3, adapting $W_q$ and $W_v$ at $r = 4$ beats putting all the rank into $W_q$ or $W_k$ alone at $r = 8$. §7.2 finds even $r = 1$ competitive. Their eq. (4) measures how much two learned subspaces overlap:

$$\phi(A_1, A_2, i, j) = \frac{\lVert U_{A_1}^{i\top} U_{A_2}^{j} \rVert_F^2}{\min(i, j)} \in [0, 1] \tag{4}$$

$U^i_A$ holds the top-$i$ right singular vectors of $A$ as columns. The top directions of an $r = 8$ and an $r = 64$ run overlap strongly, which suggests a low "intrinsic rank". §7.3 shows that $\Delta W$ amplifies directions that $W$ already has but doesn't emphasize. For $r = 4$, $\lVert\Delta W_q\rVert_F = 6.91$ while $W_q$ projected onto $\Delta W$'s directions has norm 0.32, an **amplification factor** of about 21.5 (Table 7). Exercise 9 computes both quantities.

**LoRA Without Regret** (Schulman et al., Thinking Machines, 2025) adds the practical rules: LoRA matches full fine-tuning on small and medium SFT datasets if it covers every layer, MLP included (attention-only underperforms); its best learning rate is about 10× full fine-tuning's; and it tolerates large batches less well. Hence the build's seven projections and 2e-4.

## 6. QLoRA: a 4-bit frozen base

**Intuition.** The frozen base is read-only, so store it compactly and decompress each weight just before use, like a zipped reference book. Gradients only need to reach the LoRA matrices.

**Blockwise absmax quantization** (QLoRA eq. 1). Split the weights into blocks of 64, divide each block by its absolute maximum (so it lies in $[-1, 1]$), and round each value to the nearest of $2^k$ levels. Store the codes and one fp32 constant per block.

**NormalFloat4 (NF4).** Trained weights are roughly normal. So pick the 16 levels so that each one covers an equal share of a standard normal's probability mass. These are quantiles, not evenly spaced points: dense near zero, where most weights live, and sparse in the tails. QLoRA builds them from 8 positive and 7 negative quantiles plus an exact zero, normalized to $[-1, 1]$ (eq. 4, App. E). The zero must be exact so that padding and zeros survive. The asymmetry (8 vs 7) is the price of having 16 levels, an exact zero and both ±1.

**Double quantization.** One fp32 constant per 64 weights costs $32/64 = 0.5$ bits per parameter. Quantizing those constants to 8 bits in blocks of 256 costs $8/64 + 32/(64 \cdot 256) = 0.127$ bits, which saves about 3 GB on a 65B model. **Paged optimizers** move optimizer state to CPU memory during memory spikes instead of crashing. In the forward pass each weight is dequantized to bf16 for the matmul (eq. 5). That's why QLoRA trains slower than LoRA even though it uses far less memory. QLoRA fit a 65B model on a single 48 GB GPU, and its Guanaco model reached 99.3% of ChatGPT on the Vicuna benchmark after 24 hours on one GPU.

```python
import torch
from scipy.stats import norm
off = 0.5 * (1 / 30 + 1 / 32)                                  # QLoRA App. E: 1 - 0.9677083
pos = norm.ppf(torch.linspace(1 - off, 0.5, 9)[:-1].numpy())   # 8 positive quantiles
neg = -norm.ppf(torch.linspace(1 - off, 0.5, 8)[:-1].numpy())  # 7 negative
v = torch.tensor(sorted([*neg, 0.0, *pos]), dtype=torch.float32)
v = v / v.max()
assert abs(v[8].item() - 0.07958029955625534) < 1e-6 and abs(v[1].item() + 0.6961928009986877) < 1e-6
assert abs((4 + 32 / 64) - 4.5) < 1e-12 and abs(8 / 64 + 32 / (64 * 256) - 0.127) < 1e-3
assert abs((0.5 - 0.127) * 65e9 / 8 / 1e9 - 3.03) < 0.01      # GB saved at 65B
assert round(494_032_768 * 4.127 / 8 / 1e6) == 255             # if EVERY weight were NF4, MB
emb, lin = 151_936 * 896, 24 * (2 * 896 * 896 + 2 * 896 * 128 + 3 * 896 * 4864)
real = lin * 4.127 / 8 + (494_032_768 - lin) * 2               # bitsandbytes: Linear layers NF4, the rest bf16
assert emb == 136_134_656 and round(real / 1e6) == 457          # Qwen2.5-0.5B as QLoRA really loads it, MB
```

## 7. Data: what goes into an SFT mix

The Tülu 3 SFT mixture has 939,344 conversations (Table 7; the released dataset has 939,343 rows) from public and synthetic sources, grouped by skill:
- general chat (WildChat and others)
- knowledge, math and coding
- precise instruction following
- multilingual data, safety and noncompliance

Two lessons from its ablations (Table 10) shape the build:
- **Targeted data moves targeted skills.** Removing the Persona datasets drops IFEval from 72.8 to 53.6 at 8B. That family includes the 29,980 synthetic instruction-following conversations you sample from.
- **Diverse chat data helps nearly everything a little.**

Persona IF data was generated with GPT-4o from personas and seed instructions covering IFEval's 25 constraint types. A gain on IFEval therefore partly measures fit to its taxonomy. That's why Tülu 3 also built IFEval-OOD (§7.3.1), with constraints IFEval doesn't have.

**Decontamination** (Tülu 3 §3.2). Before training, remove training prompts that overlap the evaluation prompts. The rule:
- A test token is *matched* by a training instance if they share an 8-gram that contains that token.
- The test instance overlaps that training instance if more than 50% of its tokens are matched by **the same** training instance.
- A whole training set counts as contaminated if it overlaps more than 2% of an evaluation's instances.

Tülu 3 found contaminated public datasets this way (App. B.2, Table 37) and removed or cleaned them. The details matter. With 3-grams, a 10-token test prompt matched 40% by one training prompt and 40% by another overlaps neither, while a union would wrongly flag both. Exercise 6 tests exactly that case.

**Quality and quantity.** LIMA's 1,000 examples were chosen for quality and diversity, yet Tülu 3's Figure 4 shows more data still helps up to its full mix, mostly on skills like GSM8K. Both fit the Superficial Alignment Hypothesis: style is cheap, skills need data.

## 8. Packing and batching

Padding wastes compute: conversations of lengths 2, 5, 4, 7, 1, 3 and 8 padded to 8 fill 30 of 56 slots (54%). **Packing** concatenates conversations into one row. Best-fit decreasing (BFD) visits sequences from longest to shortest and puts each in the open row with the least space left that still fits. With capacity 10 it packs those seven into 3 full rows; next-fit in arrival order needs 5.

Packing is only correct with two more changes:
1. **No attention across documents.** Each sequence attends only to itself. That needs a block-diagonal causal mask, or the varlen kernels' `cu_seq_lens` (cumulative sequence lengths), with `position_ids` restarting at 0 for each sequence. TRL 1.19 keeps packed rows as rows with restarted positions and gets a 2x speedup with SDPA.
2. **No loss across documents.** After the shift, the last token of document A would be trained to predict the first token of document B. Set the label to $-100$ wherever `position_ids == 0`, as TRL's collator does.

With both changes, a packed row gives exactly the outputs and the summed loss of the separate sequences. Exercise 8's last test checks this on a small attention model.

```python
lengths, cap = [2, 5, 4, 7, 1, 3, 8], 10
rows, free = [], []
for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
    fits = [b for b in range(len(rows)) if free[b] >= lengths[i]]
    if fits:
        b = min(fits, key=lambda b: free[b])
    else:
        rows.append([]); free.append(cap); b = len(rows) - 1
    rows[b].append(i); free[b] -= lengths[i]
assert len(rows) == 3 and all(f == 0 for f in free)
assert sum(lengths) / (len(lengths) * max(lengths)) < 0.54    # padding wastes 46%
```

## 9. Evaluating SFT: IFEval and honest error bars

IFEval (Zhou et al., 2023) has 541 prompts, each with one or more of 25 verifiable instruction types: word counts, a required keyword, no commas, JSON output, a number of paragraphs and so on. A script checks each instruction. It reports:
- **prompt-level accuracy** (all instructions in a prompt followed) and **instruction-level accuracy** (the fraction of instructions followed)
- each one **strict** or **loose**; loose also accepts the answer after removing markdown and first or last lines

The leaderboard's IFEval column is the mean of prompt-level strict and instruction-level strict. The build reports prompt-level strict, the hardest of the four.

**Base vs SFT, measured fairly.** Score the base model on raw prompts, which is its natural interface and how the leaderboard scores base models. Score the SFT model through its template. On the leaderboard, Qwen2.5-0.5B scores 10.72% prompt-level strict on raw prompts. Qwen2.5-0.5B-Instruct, trained by Qwen on over a million SFT examples followed by multi-stage RL, scores 26.25% with its template.

**Error bars.** One accuracy on 541 prompts has a standard error near $\sqrt{p(1-p)/541} \approx 1.5$ points at $p = 0.15$. Both models answer the same prompts, so compare them prompt by prompt. Let $d_i = \text{sft}_i - \text{base}_i \in \{-1, 0, 1\}$ and resample prompts with replacement (a **paired bootstrap**). Suppose 60 prompts flip to correct and 6 flip to wrong. The gain is $54/541 = 9.98$ points, and the 95% interval is about ±2.8 points. The interval depends on how many prompts flip, not only on the mean, which is why `evaluate.py` reports it.

```python
import numpy as np
d = np.zeros(541); d[:60] = 1; d[60:66] = -1
gain = d.mean()
se = np.sqrt(d.var() / len(d))
assert abs(100 * gain - 9.98) < 0.01 and abs(100 * 1.96 * se - 2.8) < 0.1
rng = np.random.default_rng(0)
boot = d[rng.integers(0, 541, (10_000, 541))].mean(1)
lo, hi = np.quantile(boot, [0.025, 0.975])
assert lo > 0.07 and hi < 0.13
```

## 10. Precision on the GPU you have

A free T4 has no native bf16. There, mixed precision means fp16 autocast with fp32 primary weights plus a **GradScaler**, which scales the loss up so small fp16 gradients don't underflow, unscales before clipping and skips steps that overflowed. fp16 without a scaler is a silent bug: some gradients become zero and training just looks slow. On Ampere and newer, bf16 autocast has fp32's exponent range and needs no scaler. Always compute the log-softmax over the 151,936-token vocabulary in float32 (Exercise 4 tests it). The logits are also the largest activation, 1.2 GB for 2,048 tokens in float32, so the micro-batch token budget is the first knob when memory runs out.

## 11. Common mistakes, and how to spot them

| Symptom | Likely cause | Check |
|---|---|---|
| Answers never end; the model writes a fake `user` turn | `<|im_end|>` not trained (padding with eos, then masking labels equal to pad), or eos not set to the end-of-turn token | count trained `<|im_end|>` labels per assistant turn (drill D2, `evaluate.py` part A) |
| The curve changes when you change gradient accumulation | per-micro-batch mean loss (eq. 2) | compare the accumulated gradient with one big batch (drill D1) |
| Great validation loss, poor chat behavior | template mismatch between training and inference, or a default system prompt | render the prompt and assert the prefix property |
| Model parrots user-style questions | loss on prompt tokens | print one example with its mask (`starter.py inspect`) |
| Suspiciously high benchmark score | contamination | 8-gram overlap against the eval prompts (Exercise 6) |
| LoRA learns slowly or not at all | full fine-tuning's learning rate, or attention-only targets | about 10× full FT's LR, all linear layers |
| NaNs or a stalled loss in fp16 | no GradScaler, or a loss computed in fp16 | `precision()` in the starter; upcast logits |
| Eval looks fine on 50 prompts, not on 541 | `--limit` and noise | full set plus a paired bootstrap |
| Tokens differ between the prompt and the full conversation | BPE merges across the boundary | tokenize the full string once and label by character offsets |

## 12. How this is used in practice in 2026

Open recipes (Tülu 3, OLMo 2, Olmo 3) publish their SFT data, templates and hyperparameters. Olmo 3 uses an SFT learning rate of 5–8 × 10⁻⁵ with packing, against OLMo 2's 1 × 10⁻⁵ (RLHF Book ch. 4). The libraries have absorbed this week's pitfalls:
- **TRL 1.19** (November 2026) stops generation at the template's end-of-turn token, warns about an untrained stop token and a broken prefix, and normalizes by the global token count.
- **PEFT 0.22** adds `print_healthcheck()` and adapter hotswapping.

Research keeps asking what LoRA learns: where it matches full fine-tuning, which directions of the update cause forgetting (compare Exercise 9's amplification view), and which SFT levers matter. See the README's 🆕 section.

## Answers

<a id="gate-answers"></a>
<details><summary>✅ Gate answers</summary>

1. **Pretraining vs SFT vs preference tuning: what does each optimize, on what data?** Pretraining minimizes next-token loss on all tokens of web-scale text, which is where knowledge comes from. SFT minimizes the same loss on curated conversations, masked to the assistant's tokens, which teaches format, turn-taking, stopping and skills represented in the data. Preference tuning (DPO, RLHF; Week 15) optimizes a preference objective on pairs of answers to push up the better one. It changes *which* answer the model prefers, not the format.
2. **What does LoRA train, and what does the rank mean?** Only $A \in \mathbb{R}^{r\times k}$ and $B \in \mathbb{R}^{d\times r}$ per adapted layer, so $\Delta W = (\alpha/r)BA$ has rank at most $r$, with $r(d+k)$ parameters instead of $dk$. With $B = 0$ at init the model starts as the base, and $\partial L/\partial A = 0$ on the first step. The rank caps how many independent directions the update can change. LoRA §7.2 finds tiny ranks often enough. LoRA Without Regret finds capacity matters for larger datasets, and that all layers, MLP included, matter more than rank for SFT.
3. **Write the masked, shifted SFT loss and say which tokens are trained.** $\mathcal{L} = -\frac{1}{|M|}\sum_{t\in M}\log p_\theta(x_{t+1}\mid x_{\le t})$, with `logits[:, :-1]` against `labels[:, 1:]`. Train the assistant's content and its closing `<|im_end|>`. Don't train the system and user turns, the role headers or the newline after `<|im_end|>`. Without the `<|im_end|>` label the model never learns to stop.
4. **Why does a per-micro-batch mean loss change training when you change gradient accumulation?** It weights each token in micro-batch $b$ by $1/(K n_b)$ instead of $1/N$ (Tülu 3 eqs. 1–2), so tokens in micro-batches with few trained tokens count more. Changing $K$ changes the weights. Fix it by dividing each micro-batch's sum by the step's total token count, or by using a sum loss and adjusting the learning rate.
5. **Why can fine-tuning make a model worse?** Three reasons:
   - It can **forget**: updates that over-amplify some directions erode pretrained abilities. LoRA forgets less than full fine-tuning because it changes less.
   - It can learn the **wrong format**: a template mismatch or a missing stop token gives a model that never ends its turn.
   - It can **imitate bad data**: low-quality or contaminated data, or training on prompts, teaches the model to ask questions or copy benchmark answers.

   Other causes: too high a learning rate or too many epochs (Tülu 3 found 2 epochs best), and evaluating without the template.
6. **How much memory does QLoRA's NF4 storage take for Qwen2.5-0.5B, why isn't it simply 0.5B × 4.127 bits, and what does it cost?** Blockwise NF4: 4-bit codes indexing 16 normal quantiles, one absmax per 64 weights, and the constants double-quantized to 8 bits. That's 4.127 bits per weight, so if every weight were NF4 it would be $494\text{M} \times 4.127 / 8 \approx 255$ MB. But bitsandbytes quantizes only the `nn.Linear` layers (358M weights, 185 MB). The tied 151,936 × 896 embedding (136M parameters, 28% of a model this small) stays in bf16 at 272 MB, so the total is about 457 MB instead of 988 MB in bf16. Small models with big vocabularies save far less than the headline ratio. The cost is dequantizing every weight to bf16 in every forward and backward pass, which makes it slower than LoRA on a bf16 base, plus a small quantization error. Gradients flow through the dequantized frozen weights into the bf16 or fp32 LoRA matrices.

</details>

<a id="code-reading-answers"></a>
<details><summary>🔍 Code-reading answers (TRL `trl/trainer/sft_trainer.py` at `39c749e`, v1.19.0)</summary>

1. **Labels are padded with -100 (line 212) and input ids with `pad_token_id`. Why doesn't TRL need `labels[input_ids == pad_id] = -100`, and why would that line be dangerous?** Padding the labels directly with -100 marks padding by position, never by token id. Lines 1078–1084 fall back to `eos_token` as the pad token when the tokenizer has none. Masking by id would then erase every trained eos, or end-of-turn token if eos is the end-of-turn token. That's drill D2: the model would never learn to stop.
2. **Line 221 sets labels to -100 wherever `position_ids == 0`. Which predictions does that remove, and what are `cu_seq_lens` for?** In a packed or padding-free row, position 0 starts a new sequence. After the shift, its label would be predicted from the previous sequence's last token, a cross-document prediction. Masking it removes exactly one prediction per sequence, which also has no counterpart in unpacked training. `cu_seq_lens` (lines 224–229) are the cumulative boundaries that FlashAttention's varlen kernels use, so attention never crosses sequences. They are padded to a multiple of 16 entries so a compiled model sees few shapes.
3. **Lines 1447–1461: what does `common_prefix_length` guard against?** The tokenized prompt alone may not be a prefix of the tokenized prompt plus completion. This happens when the template renders the prompt differently or when BPE merges tokens across the boundary. TRL then starts the completion where the two diverge and warns that the model trains on a context it won't see at inference. The build avoids this by tokenizing the full string once and labeling by character offsets, and `evaluate.py` checks the prefix property.
4. **Lines 1045–1069: two safeguards for the stop token. What are they, and why does the loss "still look healthy"?** First, a warning when the template's generation markers leave the assistant's end-of-turn token outside the loss mask. Second, appending the template's end-of-turn token id to `model.generation_config.eos_token_id` so `generate` stops there. Base models like Qwen2.5 list only `<|endoftext|>`. The loss looks healthy because only one token per turn is missing from the average. The failure shows only at generation.
5. **Lines 1705–1719: how is the loss normalized, and why the clamp?** `per_token_loss.sum() / num_tokens`, where `num_tokens` is `num_items_in_batch`, the trained-token count over the whole accumulated batch (and across ranks with `average_tokens_across_devices`), when the `Trainer` provides it. That is Tülu 3's eq. (1) under accumulation. The clamp to at least 1 makes a micro-batch with no trained tokens give a finite zero instead of 0/0, as in Exercise 4. Multiplying by the number of processes (lines 1716–1719) undoes DDP's gradient averaging, because the count already includes every rank.

</details>

<a id="system-design-outline"></a>
<details><summary>🎤 System-design outline: a fine-tuning service where 500 enterprise customers each get their own model</summary>

- **Requirements.** Customers upload 1k–100k conversations and get a private model that answers in their style and format within a day. Serving has a p95 latency target of about 1 s to first token, isolation between customers, and cost per customer far below a dedicated GPU.
- **Data.** Validate the schema and roles. Render with one fixed chat template, the one the base model was post-trained with. Remove PII as policy requires. Deduplicate, and decontaminate against your own evaluation sets (8-gram, as in Tülu 3). Keep a held-out slice per customer. Reject or flag data that is mostly prompts with tiny answers.
- **Model.** One strong instruct base model, frozen. One LoRA adapter per customer on all linear layers, $r$ 16–64. Use QLoRA only where memory forces it.
- **Training.** Each job runs on one GPU. Use assistant-only loss with a trained end-of-turn token, a token-mean loss over the step, packing with restarted positions, an LR about 10× full fine-tuning's, one to three epochs, and early stopping on the customer's validation loss. Schedule jobs in a queue on a shared pool, and record the data hash, base revision and config with every adapter.
- **Evaluation.** Compare against the base model on the customer's held-out set: win rate with an LLM judge plus exact checks for format. Run a fixed regression suite (IFEval, a safety set) to catch forgetting. Block a deploy on regressions beyond a threshold, with bootstrap intervals.
- **Serving.** Run multi-LoRA batching (S-LoRA or Punica style, vLLM `--enable-lora`). The base weights are shared, adapters are paged between GPU and CPU memory by popularity, and each request carries its adapter id. Use merged dedicated replicas only for the few highest-traffic customers. Stop on the end-of-turn token.
- **Cost.** Training is about $4NT$ FLOPs per adapter. For an 8B base and 5M tokens that's $1.6\times10^{17}$, roughly 0.2 GPU-hours at 200 TFLOP/s. That makes serving the main cost, and multi-LoRA turns 500 dedicated deployments into a few shared ones. Adapter storage is tens of MB each.
- **Risks.**
  - leakage between customers: adapter id checks, no shared caches of prompts
  - template drift between training and serving
  - adapters that never stop
  - catastrophic forgetting, covered by the regression suite
  - poisoned or contaminated uploads
  - noisy small-sample evaluations: report intervals

</details>
