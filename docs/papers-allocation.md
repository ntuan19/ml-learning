# Paper allocation

Each **deep** paper belongs to exactly one week, and only that week's author writes `papers/<slug>.md`. Other weeks can link to it but must not write it. **Skim** papers get an inline card in the week README, not a file.

arXiv IDs are best-known values. **Verify each one** (title and authors on the abs page) before using it. If an ID is wrong, use the correct one and note it in your final report. If a paper is unavailable, pick the closest verified equivalent and report the swap.

| Week | Deep (slug · paper · expected link) | Skim cards |
|---|---|---|
| w01 | `matrix-calculus` · Parr & Howard, *The Matrix Calculus You Need for Deep Learning* (2018) · arXiv 1802.01528 | — |
| w02 | `domingos-useful-things` · Domingos, *A Few Useful Things to Know About Machine Learning* (CACM 2012) · homes.cs.washington.edu/~pedrod/papers/cacm12.pdf | Efron, *Bootstrap Methods* (1979) |
| w03 | `xgboost` · Chen & Guestrin (2016) · 1603.02754; `double-descent` · Belkin et al., *Reconciling modern ML practice and the bias-variance trade-off* (2019) · 1812.11118 | Breiman, *Statistical Modeling: The Two Cultures* (2001) |
| w04 | `glorot-init` · Glorot & Bengio (AISTATS 2010); `he-init` · He et al., *Delving Deep into Rectifiers* (2015) · 1502.01852 | Rumelhart, Hinton & Williams (1986) |
| w05 | `resnet` · He et al. (2015) · 1512.03385; `batchnorm` · Ioffe & Szegedy (2015) · 1502.03167; `adam-adamw` · Kingma & Ba (2014) · 1412.6980 + Loshchilov & Hutter (2017) · 1711.05101 | Dropout, Srivastava et al. (JMLR 2014) |
| w06 | `word2vec` · Mikolov et al. (2013) · 1310.4546; `bengio-nplm` · Bengio et al. (JMLR 2003) | GloVe (2014); seq2seq, Sutskever et al. (2014) · 1409.3215 |
| w07 | `bahdanau-attention` · Bahdanau et al. (2014) · 1409.0473; `transformer` · Vaswani et al. (2017) · 1706.03762 | Xiong et al., *On Layer Normalization in the Transformer Architecture* (2020) · 2002.04745 |
| w08 | `bpe-sennrich` · Sennrich et al. (2015) · 1508.07909; `gpt2` · Radford et al. (2019) | Byte Latent Transformer (2024) · 2412.09871 |
| w09 | `muon` · Liu et al., *Muon is Scalable for LLM Training* (2025) · 2502.16982 (+ Keller Jordan's Muon post); `wsd-schedule` · Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* (2024) · 2405.18392 | GPT-3 (2020) · 2005.14165 |
| w10 | `flashattention` · Dao et al. (2022) · 2205.14135; `zero` · Rajbhandari et al. (2019) · 1910.02054 | GPipe (2018) · 1811.06965 |
| w11 | `chinchilla` · Hoffmann et al. (2022) · 2203.15556; `roformer-rope` · Su et al. (2021) · 2104.09864; `deepseek-v3` · DeepSeek-AI (2024) · 2412.19437 | Kaplan et al. scaling laws (2020) · 2001.08361; GQA (2023) · 2305.13245 |
| w12 | `fineweb` · Penedo et al. (2024) · 2406.17557; `dclm` · Li et al. (2024) · 2406.11794 | Lee et al., *Deduplicating Training Data Makes LMs Better* (2021) · 2107.06499 |
| w13 | `tulu3` · Lambert et al. (2024) · 2411.15124; `lora` · Hu et al. (2021) · 2106.09685 | QLoRA (2023) · 2305.14314; LIMA (2023) · 2305.11206 |
| w14 | `ppo` · Schulman et al. (2017) · 1707.06347; `gae` · Schulman et al. (2015) · 1506.02438 | DAgger, Ross et al. (2011) · 1011.0686 |
| w15 | `instructgpt` · Ouyang et al. (2022) · 2203.02155; `dpo` · Rafailov et al. (2023) · 2305.18290 | Stiennon et al., *Learning to Summarize from Human Feedback* (2020) · 2009.01325; Huang et al., *The N+ Implementation Details of RLHF with PPO* (2024) · 2403.17031 |
| w16 | `deepseekmath-grpo` · Shao et al. (2024) · 2402.03300; `deepseek-r1` · DeepSeek-AI (2025) · 2501.12948; `dapo` · Yu et al. (2025) · 2503.14476 | Dr. GRPO, Liu et al., *Understanding R1-Zero-Like Training* (2025) · 2503.20783; GSPO (2025) · 2507.18071 |
| w17 | `llama3` · Llama Team, *The Llama 3 Herd of Models* (2024) · 2407.21783; `distillation` · Hinton et al. (2015) · 1503.02531 | OLMo 2 (2024) · 2501.00656 |
| w18 | `ddpm` · Ho et al. (2020) · 2006.11239; `flow-matching` · Lipman et al. (2022) · 2210.02747 | DiT (2022) · 2212.09748; Latent Diffusion (2021) · 2112.10752 |
| w19 | `vit` · Dosovitskiy et al. (2020) · 2010.11929; `clip` · Radford et al. (2021) · 2103.00020 | LLaVA (2023) · 2304.08485; SigLIP (2023) · 2303.15343 |
| w20 | `rag` · Lewis et al. (2020) · 2005.11401; `colbert` · Khattab & Zaharia (2020) · 2004.12832 | DPR (2020) · 2004.04906 |
| w21 | `react` · Yao et al. (2022) · 2210.03629; `toolformer` · Schick et al. (2023) · 2302.04761 | SWE-agent (2024) · 2405.15793 |
| w22 | `llm-as-judge` · Zheng et al., *Judging LLM-as-a-Judge with MT-Bench* (2023) · 2306.05685; `contamination` · Oren et al., *Proving Test Set Contamination in Black Box LMs* (2023) · 2310.17623 | HELM (2022) · 2211.09110 |
| w23 | `pagedattention` · Kwon et al. (2023) · 2309.06180; `speculative-decoding` · Leviathan et al. (2022) · 2211.17192 | EAGLE-3 (2025) · 2503.01840; AWQ (2023) · 2306.00978; DistServe (2024) · 2401.09670 |
| w24 | `ml-tech-debt` · Sculley et al., *Hidden Technical Debt in ML Systems* (NeurIPS 2015) | Breck et al., *The ML Test Score* (2017) |
| h1 | `roofline` · Williams, Waterman & Patterson, *Roofline* (CACM 2009) | — |
| h2 | `autodiff-survey` · Baydin et al., *Automatic Differentiation in ML: a Survey* (2015) · 1502.05767 | — |
| h3 | `pytorch` · Paszke et al. (2019) · 1912.01703 | TVM (2018) · 1802.04799 |
| h4 | `volta-microbench` · Jia et al., *Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking* (2018) · 1804.06826 | — |
| h5 | `thunderkittens` · Spector et al. (2024) · 2410.20399 | *Dissecting the NVIDIA Hopper Architecture* (2024) · 2402.13499 |
| h6 | `flashattention-2` · Dao (2023) · 2307.08691; `flashattention-3` · Shah et al. (2024) · 2407.08608 | Triton, Tillet et al. (MAPL 2019) |
| h7 | `tpu-v1` · Jouppi et al. (2017) · 1704.04760 | TPU v4 (2023) · 2304.01433 |
| h8 | `megatron-lm` · Shoeybi et al. (2019) · 1909.08053; `horovod` · Sergeev & Del Balso (2018) · 1802.05799 | Narayanan et al., *Efficient Large-Scale LM Training on GPU Clusters* (2021) · 2104.04473 |
