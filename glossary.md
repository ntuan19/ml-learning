# 📖 Plain-English Glossary

Each term has a one-line definition and an analogy (**think of it as…**). Terms are grouped in the order you'll meet them.

---

## 1. Core ML (Weeks 1–3)

| Term | Plain English | Think of it as… |
|---|---|---|
| **Model** | A function with adjustable knobs that turns inputs into predictions | A recipe whose ingredient amounts you tune |
| **Parameters / weights** | The adjustable knobs, learned from data | The ingredient amounts |
| **Training** | Adjusting the weights so predictions improve | Tasting and adjusting the recipe over and over |
| **Feature / label** | An input column / the answer you want to predict | Clues / the answer to the riddle |
| **Loss** | One number saying how wrong the model is | Your score in golf: lower is better |
| **Gradient** | The direction that increases the loss fastest. Go the opposite way. | The slope under your feet on a foggy hill |
| **Gradient descent** | Repeatedly step a little way downhill on the loss | Walking down a hill in fog by feeling the slope |
| **Learning rate** | How big each downhill step is | Stride length: too big and you overshoot, too small and it takes forever |
| **Overfitting** | Memorizing the training data instead of learning the pattern | A student who memorized past exams but can't solve new problems |
| **Underfitting** | The model is too simple to capture the pattern | Fitting a straight line to a curve |
| **Bias vs. variance** | Error from being too simple vs. too sensitive to the particular data | An archer who always misses left vs. one whose arrows scatter everywhere |
| **Train / validation / test split** | Data you learn from / tune on / report the final score on | Homework / practice exam / the real exam |
| **Cross-validation** | Rotating which part of the data is used for validation, then averaging | Taking several practice exams instead of one |
| **Data leakage** | Information about the answer sneaks into the training inputs | Peeking at the answer key |
| **Precision / recall** | Of the items flagged, how many were right / of all the right items, how many were found | A fishing net that catches only fish (precision) vs. catches every fish (recall) |
| **Logistic regression** | A linear model plus a sigmoid, which outputs a probability | A weighted vote squashed into the range 0–1 |
| **Decision tree / gradient boosting** | Yes/no questions arranged in a tree / many small trees, each fixing the previous ones' mistakes | 20 Questions / a team of specialists who each fix the last one's errors |

## 2. Deep learning (Weeks 4–6)

| Term | Plain English | Think of it as… |
|---|---|---|
| **Neuron / layer** | Weighted sum followed by a nonlinearity / many of those side by side | One voter / a committee |
| **Activation (ReLU, tanh, GELU)** | The "bend" applied after each layer | Without it, the whole deep network collapses into one straight line |
| **Backpropagation** | Using the chain rule to compute every weight's gradient, from the output backwards | Tracing blame for a mistake back through a chain of command |
| **Epoch / batch** | One full pass over the data / a chunk of examples processed together | One read-through of the textbook / one page at a time |
| **Optimizer (SGD, Adam, AdamW)** | The rule for how gradients update the weights | The driving style: Adam adapts its speed per road |
| **Initialization** | The starting values of the weights | Where you start on the hill. A bad start can leave you stuck. |
| **BatchNorm / LayerNorm** | Rescaling activations to a stable range | Volume normalization so no signal is too loud or too quiet |
| **Residual (skip) connection** | Adding a layer's input to its output | An express lane that lets signals and gradients bypass the traffic |
| **Dropout / regularization** | Ways to discourage memorization | Practicing with random teammates benched so nobody becomes a crutch |
| **CNN** | A network that slides small filters over an image | A magnifying glass scanning for edges, then shapes, then objects |
| **Transfer learning** | Starting from a model trained on a big dataset, then fine-tuning | Hiring an experienced chef and teaching them your menu |

## 3. LLMs (Weeks 5–9)

| Term | Plain English | Think of it as… |
|---|---|---|
| **Token** | The chunk of text an LLM reads: a word, part of a word, or a symbol | The LEGO bricks of text |
| **Tokenizer / BPE** | Splits text into tokens. BPE builds its vocabulary by merging frequent pairs. | Inventing abbreviations for the letter combinations you write most often |
| **Embedding** | A vector representing a token or text, where similar meanings are nearby | GPS coordinates on a map of meaning |
| **Language model** | Predicts the next token given the previous ones | Autocomplete on steroids |
| **Logits / softmax** | Raw scores for each possible next token / turning those scores into probabilities | Votes / vote shares that add up to 100% |
| **Temperature** | How random the sampling is | Low means cautious and predictable; high means creative and chaotic |
| **Attention** | Each token takes a weighted mix of information from other tokens | In a meeting, everyone listens most to whoever is relevant to them |
| **Query / Key / Value** | What I'm looking for / what I contain / what I'll share | A search query / a document's title / the document's content |
| **Multi-head attention** | Several attention operations run in parallel, each learning different relations | Several readers each focused on something different: grammar, names, topic |
| **Causal mask** | Prevents tokens from seeing future tokens | Covering the rest of the page while reading line by line |
| **Positional encoding** | Tells the model the order of the tokens | Page numbers on shuffled pages |
| **Transformer** | Stacked blocks of attention + MLP + residual connections + normalization | The engine inside every modern LLM |
| **Context window** | The maximum number of tokens the model can see at once | The size of its working desk |
| **Pretraining** | Next-token prediction on a huge amount of text | Reading the whole library |
| **Perplexity / NLL** | How surprised the model is by real text (lower is better) | How often your autocomplete guesses wrong |
| **SFT (supervised fine-tuning)** | Training on instruction → ideal-response examples | Apprenticeship with worked examples |
| **RLHF / DPO** | Tuning the model toward answers people prefer (DPO does it without RL) | A coach saying "this answer is better than that one" |
| **LoRA / QLoRA** | Training small add-on matrices instead of all the weights (QLoRA also stores the base model in 4-bit) | Sticky notes on a textbook instead of rewriting it |
| **KV cache** | Saved Keys and Values from earlier tokens, so they aren't recomputed | Notes from earlier in a conversation, so you don't reread it all |
| **Prefill vs. decode** | Processing the prompt all at once vs. generating one token at a time | Reading the question vs. writing the answer word by word |
| **Quantization** | Storing weights in fewer bits (16 → 8 → 4) | Compressing a photo: much smaller, slightly blurrier |
| **Hallucination** | Fluent but false output | Confidently making things up |
| **Scaling laws** | Loss falls predictably as model size, data and compute grow | A reliable exchange rate between compute and quality |

## 4. Applied LLMs (Weeks 10–12)

| Term | Plain English | Think of it as… |
|---|---|---|
| **Prompt / system prompt** | The input instructions / standing instructions that apply to every turn | The task brief / the job description |
| **RAG** | Retrieve relevant documents and put them in the prompt | An open-book exam |
| **Chunking** | Splitting documents into retrievable pieces | Cutting a book into index cards |
| **Vector database / index** | Stores embeddings for fast similarity search | A library sorted by meaning instead of title |
| **BM25** | Classic keyword-matching search | Ctrl+F with smart word weighting |
| **Reranker** | A second model that re-orders the retrieved results more carefully | A careful editor reviewing a quick first pass |
| **Recall@k / nDCG** | Did the right document appear in the top k? / are the best documents ranked highest? | Did the answer make the shortlist? / is it near the top? |
| **Agent** | An LLM in a loop that calls tools until the task is done | An assistant who can use a calculator, search and code |
| **Tool use / function calling** | The model outputs a structured call, your code runs it and returns the result | The model fills in a form, and your program does the work |
| **Eval** | A test set plus a grader that measures quality | Unit tests for AI behavior |
| **LLM-as-judge** | Using an LLM to grade outputs (check it against human labels) | A teaching assistant grading, spot-checked by the professor |

## 5. Hardware and kernels (S1–S6)

| Term | Plain English | Think of it as… |
|---|---|---|
| **FLOP/s** | Math operations per second | How fast the kitchen can cook |
| **Memory bandwidth** | Bytes moved per second between memory and compute | How fast ingredients arrive from the warehouse |
| **Arithmetic intensity** | FLOPs per byte moved | Dishes cooked per delivery truck |
| **Roofline** | Speed = min(compute limit, intensity × bandwidth) | You're limited by either the chef or the delivery trucks |
| **Compute-bound / memory-bound** | Limited by math / limited by data movement | The chef is the bottleneck / the trucks are |
| **HBM / SRAM** | Big, slower off-chip memory / small, fast on-chip memory | The warehouse / the countertop |
| **Kernel** | A function that runs on the GPU or accelerator | One kitchen station's recipe |
| **CUDA** | NVIDIA's platform and language for writing GPU code | The kitchen's operating manual |
| **Thread / warp / block / grid** | One worker / 32 workers in lockstep / a team sharing fast memory / all the teams | A cook / a squad doing the same move / a station crew / the whole kitchen |
| **SM (Streaming Multiprocessor)** | A GPU's main building block; an H100 has 132 | One kitchen station with its own crew and countertop |
| **CUDA core / Tensor Core** | General math lane / unit that multiplies small matrices in one step | A knife / an industrial food processor |
| **Shared memory** | Fast memory shared by one thread block | The station's countertop |
| **Coalescing** | Neighboring threads read neighboring addresses, so reads merge into a few transactions | One truck delivers the whole order, instead of 32 trucks each carrying one item |
| **Occupancy** | How many warps are active per SM, which lets the GPU hide memory waits | Enough cooks queued that someone is always cooking while others wait for ingredients |
| **Tiling** | Loading a block of data into fast memory once and reusing it | Bringing a full tray to the counter instead of fetching one item at a time |
| **Kernel fusion** | Doing several operations in one kernel so data stays on-chip | Chopping, seasoning and frying without putting the food back in the fridge in between |
| **Triton** | A Python language for writing GPU kernels at the block level | High-level kitchen instructions that a sous-chef expands into details |
| **FlashAttention** | Attention computed in tiles so the N×N score matrix never reaches HBM | Solving a giant puzzle section by section on the counter |
| **Systolic array** | A grid of multiply-add units with data pulsing through | An assembly line where every worker passes partial results to the next |
| **TPU / Trainium** | Google's / AWS's AI chips built around systolic matrix engines | Factories designed for one product: matrix math |
| **NeuronCore** | Trainium's compute core: Tensor, Vector, Scalar and GpSimd engines | A station with specialist machines for different jobs |
| **SBUF / PSUM** | Trainium's on-chip scratchpad / buffer where matmul results accumulate | The work counter / the tally board |
| **NKI** | Neuron Kernel Interface: a Python language for writing Trainium kernels | Triton, but for Trainium |
| **Scratchpad vs. cache** | Memory managed by software vs. by hardware | You plan the counter yourself vs. a helper guesses what you'll need |
| **BF16 / FP8 / INT4** | Number formats with fewer bits: faster and smaller, less precise | Rounding to fewer decimal places |
| **Data / tensor / pipeline parallelism** | Copy the model across chips / split each layer / split the layers | Many kitchens with the same menu / one dish split across chefs / an assembly line of courses |
| **All-reduce** | Every chip ends up with the sum of every chip's data | Every team pools its tallies so each one has the grand total |
| **NVLink / NeuronLink / EFA** | Fast chip-to-chip links / network between machines | Hallways between kitchens / roads between buildings |
| **PagedAttention** | Stores the KV cache in fixed-size pages, like OS virtual memory | Valet parking that packs cars efficiently instead of reserving whole rows |
