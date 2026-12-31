# Sampling, guidance and post-training for text-to-image models (January 2025 to December 2026)

Reading guide. "T2I" means the number was measured on text-to-image. "Class-cond." means it was measured only on class-conditional ImageNet (IN) or on CIFAR-10/FFHQ. "NFE" means number of network evaluations; "50x2" means 50 steps with two evaluations each because of classifier-free guidance (CFG). "IR" means ImageReward. GenEval, HPS and ImageReward values are comparable only inside one paper: papers use different resolutions, prompt sets and score scales. Unless a venue is given, treat 2026 items as author-reported preprints.

## Few-step and one-step generation: how many steps are needed now, and what is lost?

### Takeaway
Four steps now match the many-step teacher on prompt-following benchmarks for most distilled T2I models, and the best 2025-2026 methods come within about 0.01 to 0.05 GenEval at one step. All of these methods need extra training, and the main remaining loss is diversity between seeds (plus fine detail at one step), which benchmark scores mostly hide.

### Cited Findings

#### Distillation of existing T2I models (needs extra training, starts from a trained teacher)
- SANA-Sprint (March 2025) combines continuous-time consistency distillation (sCM) with latent adversarial distillation (LADD) to cut a pre-trained flow model from 20 steps to 1-4 — [SANA-Sprint](https://arxiv.org/abs/2503.09641)
- SANA-Sprint, T2I, 1024x1024, latency on one A100. Teacher SANA 1.6B: 20 steps, 1.2 s, FID 5.76, GenEval 0.66. Sprint 1.6B: 4 steps 0.31 s, FID 6.54, GenEval 0.77; 2 steps FID 6.50, GenEval 0.77; 1 step 0.21 s, FID 7.69, GenEval 0.76. Sprint 0.6B at 1 step: 0.21 s, FID 7.04, GenEval 0.72 — [SANA-Sprint](https://arxiv.org/abs/2503.09641)
- Same table, other models at 1024x1024. SDXL 50 steps 6.5 s, FID 6.63, GenEval 0.55; FLUX-dev 50 steps 23.0 s, FID 10.15, GenEval 0.67. SDXL-DMD2 4 steps 0.54 s, FID 6.82, GenEval 0.60; 1 step FID 7.10, GenEval 0.59. FLUX-schnell 4 steps 2.10 s, FID 7.94, GenEval 0.71; 1 step FID 7.26, GenEval 0.69. SDXL-LCM falls from FID 10.81 at 4 steps to 50.51 at 1 step. SD3.5-Turbo falls from FID 11.97 at 4 steps to 51.47 at 2 steps — [SANA-Sprint](https://arxiv.org/abs/2503.09641)
- Loss ablation: sCM alone FID 8.93, LADD alone 12.20, both 8.11 — [SANA-Sprint](https://arxiv.org/abs/2503.09641)
- rCM (ICLR 2026) adds score distillation (the DMD loss) to sCM as a regulariser with weight 0.01. It targets sCM's weakness in fine detail, needs no GAN, and samples in 1-4 steps, 15-50x faster than the teacher — [rCM](https://arxiv.org/abs/2510.08431)
- rCM, T2I GenEval, Cosmos-Predict2 at 1360x768. Teacher at 35x2 NFE: 0.6B 0.81, 2B 0.83, 14B 0.84. rCM at 4 NFE: 0.79, 0.81, 0.83. DMD2 at 4 NFE: 0.6B 0.77, 2B 0.80. Training takes 25k-80k iterations at batch 256-1024 — [rCM](https://arxiv.org/abs/2510.08431)
- rCM's table also gives 4-NFE GenEval at 1024 for SDXL-based students (teacher SDXL 50x2: 0.55): LCM 0.50, Lightning 0.53, Hyper-SD 0.58, DMD2 0.58. SDXL-Turbo at 512 scores 0.56. SD3.5-L-Turbo scores 0.68 against 0.71 for its teacher, and FLUX-schnell 0.69 against 0.66 for FLUX.1-dev — [rCM](https://arxiv.org/abs/2510.08431)
- TwinFlow (ICLR 2026) uses a self-adversarial objective with no auxiliary networks. T2I on Qwen-Image-20B: original at 50x2 NFE GenEval 0.87, DPG 88.32, WISE 0.62. TwinFlow at 1 NFE: 0.86, 86.52, 0.54; with longer full training 0.89, 87.54, 0.57. At 2 NFE: 0.87, 87.64, 0.57 — [TwinFlow](https://arxiv.org/abs/2512.05150)
- On the same Qwen-Image model, other methods scored GenEval: DMD 0.81, SiD 0.77, VSD 0.67 at 1 NFE; sCM 0.62 and MeanFlow 0.44 at 4 NFE (both in JVP-free form) — [TwinFlow](https://arxiv.org/abs/2512.05150)
- A later independent re-evaluation gives TwinFlow-20B at 1 NFE a lower GenEval of 0.83 (contradicts the 0.86-0.89 above), DPG 86.8, HPSv3 11.99. In the same table: Qwen-Image-Lightning 1 NFE 0.86 / 87.8 / 10.87; SDXL-DMD2 0.56 / 74.2 / 9.68 against SDXL 50x2 0.54 / 73.9 / 10.11; FLUX-schnell 0.68 / 85.6 / 12.46 against FLUX-dev 0.68 / 83.8 / 13.46; SANA-Sprint 1.6B 0.73 / 80.2 / 11.84; SD3.5-L-Turbo at 1 step 0.50 / 70.1 / 0.61 — [Sphere Encoder T2I](https://arxiv.org/abs/2612.06311)
- 1.x-Distill (April 2026), T2I at 1024, no training images needed. SD3-M teacher at 28x2 NFE: ImageReward 1.0429, HPSv2 30.72, PickScore 22.56, DPG 85.46. Student at 1.75 effective NFE: 1.1312, 32.26, 22.52, DPG 86.13. Latency falls from 20.83 s to 0.66 s. FID to the teacher is 15.79, against 19.30 for TDM and 41.66 for PCM at 2 steps. Cost: 27+44 GPU-hours (SD3-M), 40+64 (SD3.5-L) — [1.x-Distill](https://arxiv.org/abs/2604.04018)
- CAMR (December 2026) removes the auxiliary score network of DMD2. SD3-M, 1024, 4 NFE: ImageReward 1.021 and HPSv2.1 32.32, against teacher (28x2) 1.019 and 29.70, and DMD2 0.930 and 30.58. Training costs 4.1 A100-hours against 20.5 for DMD2. Diversity is lower: LPIPS 0.622, against 0.661 for DMD2 and 0.709 for the teacher — [CAMR](https://arxiv.org/abs/2612.14481)
- RTDMD (May 2026) joins distillation with reward training. SD3-M, 1024, 4 NFE: ImageReward 1.3024 against 1.0759 for the 100-NFE teacher; SD3.5-M GenEval 0.94 at 4 NFE against 0.63 for the base; FLUX.2 4B GenEval 0.9046 against 0.7631. GenEval was itself a training reward in the last two results, so they do not show a general gain — [RTDMD](https://arxiv.org/abs/2605.26108)
- Qwen-Image-Flash (June 2026) reports a 4-step recipe that uses the base model as teacher for the first three steps and a mix of base and post-trained teacher for the last — [Qwen-Image-Flash](https://arxiv.org/abs/2606.03746)

#### Pixel-space and U-Net evidence (T2I)
- DMA2 (September 2026) distils pixel-space T2I models at 512x512. The 1.1B DeCo teacher (25 NFE) scores GenEval 0.8216, DPG 81.58, recall 0.311. DMA2 at 4 steps: 0.8232, 83.692, recall 0.4701. At 1 step: GenEval 0.7914, DPG 82.963. DMD2 re-implemented on the same model: 0.7709 at 4 steps, 0.6960 at 1 step — [DMA2](https://arxiv.org/abs/2609.38156)
- Same paper, PixelGen-XXL teacher: GenEval 0.7965, DPG 79.36; 4 steps 0.8112 and 81.708; 1 step 0.8072 and 80.898. Training: 20k steps, 8 GPUs, batch 32 — [DMA2](https://arxiv.org/abs/2609.38156)
- Key pixel-space finding: distribution matching should use a high-noise band (noise level drawn from 0.02-0.35 on the paper's scale) and not the full range used in latent space. Its frozen DINOv2 adversary costs 0.72 s per step against 1.82 s for DMD2 — [DMA2](https://arxiv.org/abs/2609.38156)
- S-Finish (December 2026) needs no training of its own: it uses a public distilled student for only the last step of a normal sampler. SD1.5 U-Net, 4 steps, DPM-Solver++, CFG 5: HPSv2.1 0.2088 (8 NFE) to 0.2471 (7 NFE, Hyper-SD finisher), KID x1000 8.15 to 3.47. At 8 steps HPSv2.1 goes from 0.2431 to 0.2540. Raters preferred it 85% and 87% of the time on SD1.5, and 64% on SD3 — [S-Finish](https://arxiv.org/abs/2612.05142)
- Background, U-Net: DMD2 on SDXL at 4 steps reaches FID 19.32 against 19.36 for the 100-pass teacher, with diversity 0.61 against 0.64. On SD1.5 at 512, 1-step FID is 8.35 against 8.59 for the 50-step teacher — [DMD2](https://arxiv.org/abs/2405.14867)
- Background, U-Net: SDXL-Lightning combines progressive and adversarial distillation and released both LoRA and full U-Net weights — [SDXL-Lightning](https://arxiv.org/abs/2402.13929). LADD produced SD3-Turbo, which uses four unguided steps — [LADD](https://arxiv.org/abs/2403.12015)

#### MeanFlow and follow-ups
- Class-cond. IN-256 only, 1 NFE, trained from scratch: MeanFlow FID 3.43 (May 2025) — [MeanFlow](https://arxiv.org/abs/2505.13447); improved MeanFlow 1.72 (December 2025) — [iMF](https://arxiv.org/abs/2512.02012); pixel MeanFlow, with no latent space, 2.22 at 256 and 2.48 at 512 (January 2026) — [pMF](https://arxiv.org/abs/2601.22158); SBM 1.6 in a representation-autoencoder latent (November 2026) — [SBM](https://arxiv.org/abs/2611.28286)
- Consistent Distribution Matching (October 2026) is data-free and reaches FID 2.04 at 1 NFE and 1.37 at 4 NFE on class-cond. IN-256 — [CDM](https://arxiv.org/abs/2610.09221)
- Plain MeanFlow does not transfer directly to T2I. On FLUX.1-lite (teacher at 28 steps: GenEval 53.58, DPG 80.20), MeanFlow at 4/2/1 NFE gives GenEval 51.41 / 29.49 / 0.78 and DPG 80.03 / 71.09 / 27.55. sCM gives GenEval 52.29 / 52.81 / 43.28 and DPG 77.85 / 79.06 / 75.12 — [T2I distillation guide](https://arxiv.org/abs/2512.13006)
- EMF (CVPR 2026) makes MeanFlow work on a 3B BLIP3o-NEXT T2I model. Teacher at 30 steps: GenEval 0.91, DPG 82.05. EMF at 1/2/4 steps: GenEval 0.74 / 0.85 / 0.90, DPG 77.36 / 79.44 / 81.20. The undistilled model at 1/2/4 steps: 0.46 / 0.63 / 0.86 — [EMF](https://arxiv.org/abs/2604.18168)
- EMF argues that the text encoder must give discriminative features: the same method on SANA-1.5 (Gemma encoder) reached only 0.50 at 4 steps against 0.81 at 20 steps — [EMF](https://arxiv.org/abs/2604.18168)
- A May 2026 method (discrete warm-up plus trajectory distribution alignment) gives FLUX.1-dev at 4 NFE GenEval 0.69, against 0.66 at 50 steps, 0.66 for schnell at 4 steps, 0.67 for Hyper-Flux at 8 and 0.68 for pi-Flow at 4. It also scales to the 80B HunyuanImage 3.0 — [2605.17834](https://arxiv.org/abs/2605.17834)

#### Trained for few steps from the start (no teacher)
- SBM-XL, T2I at 1 NFE: GenEval 0.856 (SBM-B 0.833), against 0.883 for MiniT2I-L/16 at 200 NFE and 0.842 for MiniT2I-B/16-MF at 4 NFE. SBM images are decoded at 256 and the baselines at 512 — [SBM](https://arxiv.org/abs/2611.28286)
- Sphere Encoder T2I (December 2026), 918M parameters, 512x512, 1 NFE without guidance: GenEval 0.82, DPG 78.8, HPSv3 10.02 — [Sphere Encoder T2I](https://arxiv.org/abs/2612.06311)
- Class-cond. background: sCM at 2 steps reaches FID 2.06 on CIFAR-10, 1.48 on IN-64 and 1.88 on IN-512, within 10% of the best diffusion models — [sCM](https://arxiv.org/abs/2410.11081)
- Class-cond.: inductive moment matching trains in one stage from scratch, FID 1.99 on IN-256 at 8 steps and 1.98 on CIFAR-10 at 2 steps — [IMM](https://arxiv.org/abs/2503.07565)
- Shortcut models use one network and one training phase, conditioned on the step size, so the step count can be chosen at sampling time — [Shortcut models](https://arxiv.org/abs/2410.12557)

#### The diversity loss
- ReSeed (October 2026) finds that most diversity is lost in the first, high-noise step. FLUX.1-dev at 28 steps has DINO diversity 0.242; a 4-step SenseFlow student 0.158, restored to 0.234 (+48.3%) by an adapter used only in the first step. FID improves from 40.22 to 34.65 (teacher 33.49). On SD3-M with DMD: 0.214 to 0.294 (teacher 0.269). It trains 0.00196% of FLUX's parameters on 8,000 prompt-noise pairs and adds at most 0.41% time — [ReSeed](https://arxiv.org/abs/2610.37110)
- GAD (ICML 2026) restores sensitivity to the noise by matching Jacobian-vector products between teacher and student — [GAD](https://arxiv.org/abs/2606.01651)
- rCM claims more diversity than DMD2, shown mainly by example on video — [rCM](https://arxiv.org/abs/2510.08431). CAMR shows the opposite trade for its own method: cheaper and higher reward scores but less diverse than DMD2 — [CAMR](https://arxiv.org/abs/2612.14481)
- Benchmark caution: a matched-setting study of eight models (March 2026) finds that tuning CFG for FID in the few-step regime can improve FID while lowering CLIP and PickScore, and that one-step models close the numeric gap while visible distortions remain — [2603.14186](https://arxiv.org/abs/2603.14186)

### Inferences
- Practical step counts at the end of 2026: 4 steps is the safe setting (GenEval within about 0.02 of the teacher, or above it, for rCM, DMA2, EMF, SANA-Sprint). Two steps is usually close. One step works for the newest methods or very large models, with visible cost in detail and variety.
- A student that beats its teacher on GenEval, HPS or ImageReward should not be read as "better images". Distillation bakes in guidance, and preference scores favour strong guidance (see the guidance section).
- Method ranking for T2I at one step, on the evidence above: distribution matching or adversarial terms are needed; pure consistency or MeanFlow objectives lose the most when moved from ImageNet to open prompts.
- For a small pixel-space U-Net, distillation is a later project: it needs a good teacher first. DMA2 is the most relevant recipe because it is pixel-space, but its models are 1B-class transformers and not small U-Nets.

### Gaps
- No 2025-2026 paper was found that distils a small pixel-space, epsilon-prediction U-Net for T2I.
- Diversity is measured with different metrics (LPIPS, DINO, Vendi, recall), so methods cannot be ranked across papers.
- Most late-2026 results (CAMR, DMA2, S-Finish, ReSeed, SBM, Sphere Encoder T2I) are author-reported and had no independent replication that was found.
- The effect of one-step distillation on rendered text and rare objects was not covered in the tables read.

## Better samplers, schedules and caching without training: what speed-ups are measured, and which work with U-Nets and pixel-space models?

### Takeaway
Replacing first-order sampling (Euler, DDIM) with a multistep solver is the largest free gain and is proven on pixel-space U-Nets: on FFHQ-64 at 10 evaluations, FID falls from 18.31 (Euler) to 3.82 (UniPC). Feature caching gives roughly 3-6x on 50-step latent transformers but only about 1.3-1.6x on pixel-space U-Nets before quality drops, and new caching work targets transformers almost exclusively.

### Cited Findings

#### Solvers and corrections (work on an existing model as it is)
- Pixel-space U-Net (EDM), unconditional FFHQ-64, FID at 4 / 6 / 8 / 10 NFE. Euler 57.47 / 35.31 / 24.40 / 18.31; DPM-Solver++(2M) 29.57 / 13.47 / 7.92 / 5.53; UniPC(3M) 44.87 / 12.99 / 5.53 / 3.82; iPNDM(4M) 28.43 / 9.98 / 5.44 / 3.93. These are the plain solvers, before the paper's own correction — [ENCORE](https://arxiv.org/abs/2612.47778)
- ENCORE (30 December 2026; code released) corrects per-frequency-band power and feature means after each step. With it the same FFHQ-64 numbers become: Euler 38.72 / 23.49 / 16.74 / 13.30; DPM-Solver++ 23.97 / 10.96 / 6.60 / 5.22; UniPC 31.87 / 12.10 / 5.28 / 3.67; iPNDM 23.31 / 8.55 / 4.96 / 4.01 (slightly worse than plain iPNDM at 10 NFE) — [ENCORE](https://arxiv.org/abs/2612.47778)
- ENCORE cost: no training and no extra NFE, but one calibration on 1,000 pairs (66 s on CIFAR-10 and 240 s on IN-64 for the 64-step targets, RTX 4090), then 0.26-2.10% more time per sample — [ENCORE](https://arxiv.org/abs/2612.47778)
- ENCORE on T2I. SD1.4, COCO-30k FID at 4 / 6 / 8 / 10 NFE: 23.49 / 18.00 / 16.97 / 16.55 to 20.67 / 16.18 / 14.55 / 15.23. SD3-M, 1024, 8 NFE: FID 28.15 to 24.03, ImageReward 0.410 to 0.495. SD3.5-M: 25.02 to 21.66, 0.519 to 0.670 — [ENCORE](https://arxiv.org/abs/2612.47778)
- On SD1.5 at 512 and 4 steps, UniPC reaches FID 19.57 against 22.36 for DPM-Solver++ (background, 2024) — [DMD2](https://arxiv.org/abs/2405.14867)

#### Optimised time steps (work on an existing model as it is, after an offline search)
- OYS (August 2026) finds timesteps with Bayesian optimisation. On **DeepFloyd IF, a pixel-space T2I model**, with DPM-Solver++: HPS 0.267 at 50 steps, 0.258 at 10, 0.215 at 5 with default steps, 0.225 at 5 with AYS, 0.252 at 5 with OYS (preferred 83.99% of the time). FID: 27.73 at 50 steps; at 5 steps 34.91 default, 27.61 AYS, 25.68 OYS — [OYS](https://arxiv.org/abs/2608.18040)
- OYS on latent U-Nets at 5 steps. SD1.5: HPS default 0.230, AYS 0.231, OYS 0.238 (50 steps 0.262), but FID is slightly worse (24.87 against 24.36). SDXL: 0.229 default, 0.210 AYS, 0.245 OYS (50 steps 0.275). It also helps a distilled model: SDXL-Turbo at 3 steps 0.287 to 0.298 — [OYS](https://arxiv.org/abs/2608.18040)
- LeSAMP (July 2026) has an LLM set the per-step schedule and guidance. On FLUX.1-dev and SD3.5 it wins up to 68.12% by preference scores but at most 59.46% in a user study, and the LLM itself needs RL training — [LeSAMP](https://arxiv.org/abs/2607.23488)
- MrFlow (July 2026, no training) generates at low resolution, upscales with a GAN, then refines. T2I at 1024: Qwen-Image 10.3x faster with GenEval 0.86 against 0.88; FLUX.1-dev 5.78x faster with 0.65 against 0.66, though OneIG falls from 0.44 to 0.39 — [MrFlow](https://arxiv.org/abs/2607.01642)
- Other 2026 training-free solvers: AREX, an exponential integrator for flow models (October 2026) — [AREX](https://arxiv.org/abs/2610.03483); INDIS, which adapts the step grid to each sample and covers pixel and latent models (March 2026) — [INDIS](https://arxiv.org/abs/2603.17671)

#### Feature caching for U-Nets (works on an existing model as it is)
- DeepCache reuses high-level U-Net features between steps and depends on the U-Net's skip connections. T2I, SD1.5 at 512, 50 PLMS steps: 2.15x faster with CLIP score 29.51 to 29.46 (PartiPrompts); 2.3x faster with a CLIP drop of 0.05 in the headline result — [DeepCache](https://arxiv.org/abs/2312.00858)
- DeepCache on **pixel-space DDPM U-Nets** (100 DDIM steps) gains less. CIFAR-10 FID from 4.16: 4.35 at 1.40x, 4.70 at 1.61x, 5.73 at 1.85x, 9.74 at 2.07x. LSUN-Bedroom 256 from 6.70: 6.69 at 1.29x, 7.20 at 1.43x, 9.49 at 1.48x. LSUN-Church from 10.87: 11.31 at 1.29x, 13.68 at 1.48x — [DeepCache](https://arxiv.org/abs/2312.00858)
- DeepCache on a latent class-cond. U-Net (LDM-4-G, IN-256): 4.12x faster, FID 3.37 to 3.59. At equal throughput it only ties with DDIM run at fewer steps (59 steps: FID 3.59 for both) — [DeepCache](https://arxiv.org/abs/2312.00858)

#### Feature caching for transformers (works on an existing model as it is)
- TeaCache (CVPR 2025) decides when to reuse outputs from the timestep embedding; up to 4.41x faster on Open-Sora-Plan video with a 0.07% VBench loss — [TeaCache](https://arxiv.org/abs/2411.19108)
- TaylorSeer (ICCV 2025) predicts features by Taylor expansion. T2I, FLUX.1-dev, 50 steps, ImageReward 0.9898 on DrawBench: 1.0181 at 2.61x. TeaCache 0.9687 at 2.28x and 0.9670 at 2.83x. Simply using 34% of the steps: 0.9346 at 2.82x — [TaylorSeer](https://arxiv.org/abs/2503.06923)
- DPCache (CVPR 2026), FLUX.1-dev, full run 39.54 s and ImageReward 0.979: 1.007 at 3.54x, 0.958 at 4.87x. At a similar speed TeaCache gives 0.864 (4.60x), TaylorSeer 0.793 (4.78x) and 22% of the steps 0.786 (4.42x) — [DPCache](https://arxiv.org/abs/2602.22654)
- PACE (December 2026), FLUX.1-dev at 1024, full run 22.5 s: ImageReward 0.964 in 12.7 s (25 NFE) and 0.927 in 5.6 s (8 NFE). Plain 8-step sampling gives 0.721 in 3.6 s and TeaCache 0.871 in 5.8 s — [PACE](https://arxiv.org/abs/2612.29356)
- Headline speed-ups claimed in 2026: Spectrum up to 4.79x on FLUX (CVPR 2026) — [Spectrum](https://arxiv.org/abs/2603.01623); IdealCache 6.35x on Qwen-Image (NeurIPS 2026) — [IdealCache](https://arxiv.org/abs/2611.10340); LearniBridge 5.87x on FLUX (ICML 2026), but it trains a LoRA on 3-5 samples — [LearniBridge](https://arxiv.org/abs/2606.26778)
- Independent comparison at high speed-up, 1024: TeaCache on FLUX.1-dev GenEval 0.63 at 4.47x and 0.45 at 7.57x (full model 0.66). On Qwen-Image 0.81 at 4.61x and 0.26 at 8.93x (full model 0.88) — [MrFlow](https://arxiv.org/abs/2607.01642)
- Caching can break rendered text without changing the usual scores. On Z-Image, TaylorSeer at 2.9x fewer operations lowers word accuracy from 62% to 46% while ImageReward and CLIP hardly move. The loss sits in the guidance term, and running fewer steps at the same compute keeps the text — [GuideCache](https://arxiv.org/abs/2611.25382)
- A 2026 paper notes that DeepCache's skip-connection design does not apply directly to flat transformer stacks — [SpectralCache](https://arxiv.org/abs/2603.05315)

### Inferences
- For an existing epsilon-prediction pixel-space U-Net, the order of value is: (1) replace DDIM with UniPC or DPM-Solver++ at 10-25 steps, (2) tune the timesteps, (3) only then consider DeepCache. Euler in the ENCORE table is first-order like deterministic DDIM, so the gap from 18.31 to about 3.8 is a fair guide to what a DDIM user can gain at 10 steps. The gap shrinks as the number of steps rises.
- At very few steps UniPC is not always best (44.87 against 29.57 for DPM-Solver++ at 4 NFE on FFHQ-64), so the solver should be tested at the step count that will be used.
- The large caching speed-ups assume 50 steps. A model already running 10-20 steps with a multistep solver has less redundancy left, so the two speed-ups do not multiply fully.
- With strong guidance, second-order DPM-Solver++ is the usual safe choice; the FFHQ numbers above are without guidance.

### Gaps
- No 2025-2026 caching paper was found that reports results on a U-Net or on pixel-space T2I. The best evidence for that case is still DeepCache (2024).
- ENCORE's pixel-space tests are unconditional or class-conditional (FFHQ-64, CIFAR-10, IN-64). Its T2I tests are latent models.
- No single study compares DDIM, DPM-Solver++, UniPC and tuned timesteps on one pixel-space T2I model at several guidance strengths.
- The original DPM-Solver++ and UniPC papers (2022-2023) were not re-read; their numbers here come from later comparisons.

## Classifier-free guidance improvements: what does each solve, what is gained, and which are a few lines of code in an epsilon-prediction DDIM sampler?

### Takeaway
Many 2024-2026 guidance variants report gains over CFG, but two independent 2026 evaluations found that most of the T2I gain disappears once effective guidance strength is matched, and no method wins consistently. The low-risk additions for an epsilon-prediction DDIM sampler are limited-interval guidance (saves compute), CFG rescale or APG (only if images are over-saturated), and CFG++ (a one-term change with small gains).

### Cited Findings

#### Independent evaluations (read these before the per-method claims)
- "Guidance Matters" (February 2026) shows that preference models favour larger CFG scales, so a method that simply guides harder looks better. It compares against CFG at a matched "effective" scale. SDXL at scale 5.5, win rate against plain CFG, then against matched CFG: Z-Sampling 73 then 69, CFG++ 61 then 58, SAG 60 then 52, SEG 52 then 47, PAG 52 then 45, FreeU 46 then 40, APG 41 then 38 — [Guidance Matters](https://arxiv.org/abs/2602.22570)
- Same paper, other models. SD2.1: CFG++ 67 then 56, APG 30 then 44. SD3.5: Z-Sampling 42 then 47. SDXL GenEval: CFG 55.84, CFG++ 58.20 (matched CFG 58.13), APG 55.95 (matched CFG 59.57). COCO-30K FID on SDXL: CFG 13.56, CFG++ 17.27 — [Guidance Matters](https://arxiv.org/abs/2602.22570)
- Guidance trades variety for prompt match: on SDXL, OneIG diversity falls from 0.4399 at scale 5.5 to 0.4043 at scale 10, while alignment rises from 0.5638 to 0.5936 — [Guidance Matters](https://arxiv.org/abs/2602.22570)
- "Revisiting CFG" (August 2026) tests eight methods on SD3.5-M (25 steps) and FLUX.2 klein 4B Base (30 steps) and finds none that consistently improves on CFG. GenEval, SD3.5-M / FLUX.2 (error margins 0.027 and 0.028): no guidance 0.367 / 0.346, CFG 0.655 / 0.786, APG 0.671 / 0.792, CFG++ 0.617 / 0.704, CFG-Zero* 0.638 / 0.726, TCFG 0.644 / 0.774, SAG 0.715 / 0.762, SEG 0.623 / 0.724, PAG 0.595 / 0.735 — [Revisiting CFG](https://arxiv.org/abs/2608.16786)
- A third 2026 comparison: SDXL at scale 5, HPSv3 for CFG 8.096, CFG++ 7.962, LF-CFG 7.045, and its own Spectral Correction Guidance 8.437 (human preference 59.5% and 58.8%, time 13.78 s to 15.44 s). On SD3.5, CFG++ collapses (HPSv3 of -4.826 against 9.406 for CFG) — [Spectral Correction Guidance](https://arxiv.org/abs/2610.02753)

#### Problem: over-saturation at high scales
- APG (ICLR 2025) splits the guidance update into parts parallel and orthogonal to the conditional clean-image prediction, reduces the parallel part, and adds a norm limit and negative momentum. T2I, FID / recall / saturation: SDXL at scale 15 26.29 / 0.49 / 0.28 to 25.35 / 0.50 / 0.18; SD2.1 at scale 10 27.53 / 0.41 / 0.36 to 22.21 / 0.49 / 0.27. Class-cond. DiT-XL/2 at scale 4: FID 19.14 to 9.34; with DDIM 17.45 to 6.69 — [APG](https://arxiv.org/abs/2410.02416)
- APG settings: SD2.1 eta 0, norm limit 7.5, momentum -0.75; SDXL norm limit 15, momentum -0.5. It acts on clean-image (x0) predictions, so an epsilon model must convert first. No extra evaluations; needs no training — [APG](https://arxiv.org/abs/2410.02416)
- Partial independent support for APG at very high scales: SD3 at scale 15, FID 59.30 for CFG against 45.02 for APG, time 1.03 s to 1.06 s — [LF-CFG](https://arxiv.org/abs/2506.21452). Contradicted at normal scales, where APG loses to matched CFG on SDXL — [Guidance Matters](https://arxiv.org/abs/2602.22570)
- CFG rescale (background, 2023) scales the guided prediction back to the standard deviation of the conditional one, then blends with the plain CFG result. Suggested scale 7.5 and blend 0.7. The reported FID change of 22.96 to 21.66 on SD2.1-base includes other fixes (zero-terminal SNR, v-prediction, trailing steps) and is not rescale alone — [CFG rescale](https://arxiv.org/abs/2305.08891)
- Dynamic thresholding (Imagen, 2022, background) was designed for **pixel-space** models. At each step it sets s to a chosen percentile of the absolute pixel values in the clean-image prediction; if s is above 1 it clips to [-s, s] and divides by s. The authors report better photorealism and alignment, especially at very large scales, and call static clipping to [-1, 1] "essential" for large guidance weights — [Imagen](https://arxiv.org/abs/2205.11487)
- LF-CFG (June 2025) reduces low-frequency guidance that has become redundant. T2I at scale 15: SD2.1 FID 39.85 to 33.76, SDXL 112.68 to 94.20, SD3 59.30 to 43.44, for 2% more time — [LF-CFG](https://arxiv.org/abs/2506.21452). Contradicted at normal scale by the SDXL HPSv3 result above — [Spectral Correction Guidance](https://arxiv.org/abs/2610.02753)

#### Problem: low diversity, and guidance where it hurts
- Limited-interval guidance (NeurIPS 2024) applies CFG only at middle noise levels. Class-cond. IN-512: EDM2-XXL FID 1.81 to 1.40, EDM2-S 2.23 to 1.68; DiT-XL/2 3.04 to 2.40. On SDXL it is shown only by example (32 Heun steps, scale 16), with more than 20% speed-up because steps outside the interval need one evaluation — [Limited interval](https://arxiv.org/abs/2404.07724)
- Later T2I tests of the interval are less positive. SDXL ImageReward 0.437 against 0.595 for frequency-decoupled guidance — [FDG](https://arxiv.org/abs/2506.19713). On FLUX.1-dev it barely raises diversity: Vendi 2.77 to 2.88, DINO 0.57 to 0.57 — [Feature self-guidance](https://arxiv.org/abs/2606.27371)
- Autoguidance (NeurIPS 2024) replaces the unconditional branch with a smaller or less trained version of the same model, which separates image quality from prompt match and keeps variety. Class-cond.: IN-64 FID 1.01, IN-512 1.25. It also works for unconditional models. T2I is shown only by example, on the **pixel-space** DeepFloyd IF. It needs a second weaker model or an early checkpoint, and still costs two evaluations — [Autoguidance](https://arxiv.org/abs/2406.02507)
- FDG (June 2025) uses separate scales for low and high frequencies. Class-cond. DiT-XL/2 with DDIM: FID 6.91 to 4.84, recall 0.60 to 0.69. T2I SDXL-Lightning ImageReward 0.573 to 0.672. No training — [FDG](https://arxiv.org/abs/2506.19713)
- Feature self-guidance (ECCV 2026) pushes a batch apart in feature space early in sampling. FLUX.1-dev: DINO diversity 0.57 to 0.68, Vendi 2.77 to 3.57, latency 1.59 s to 1.70 s, at a cost in PickScore (23.37 to 22.92) and CLIPScore (32.43 to 32.05). It edits transformer blocks and does not port directly to a U-Net. CADS, which adds noise to the condition, loses alignment on FLUX in the same table (CLIPScore 18.05) — [Feature self-guidance](https://arxiv.org/abs/2606.27371)

#### Problem: sampling path errors and weak prompt match
- CFG++ (2024) changes one term of DDIM: it re-adds noise with the unconditional epsilon and not the guided one, and uses a scale between 0 and 1. T2I, SD1.5, 50 DDIM steps, COCO-10k FID / CLIP: scale 2 equivalent 13.84 / 0.298 to 12.75 / 0.303; scale 7.5 equivalent 17.71 / 0.312 to 17.47 / 0.312; scale 12.5 equivalent FID 21.23 to 20.88. SDXL-Lightning ImageReward 0.777 to 0.968 — [CFG++](https://arxiv.org/abs/2406.08070)
- CFG-Zero* (March 2025) is for flow-matching models: it rescales the unconditional velocity by a projection factor and zeroes the first step or steps. T2I aesthetic / CLIP: SD3.5 6.96 / 34.60 to 7.10 / 34.68; FLUX 7.06 / 34.60 to 7.12 / 34.69; SD3 6.73 / 34.00 to 6.80 / 34.11. The zeroing helps only under-trained models (no gain at 160 epochs: 2.84 against 2.85) — [CFG-Zero*](https://arxiv.org/abs/2503.18886). Contradicted by the lower GenEval above (0.638 against 0.655; 0.726 against 0.786) — [Revisiting CFG](https://arxiv.org/abs/2608.16786)
- SMC-CFG (CVPR 2026) treats guidance as a control problem. T2I at 1024: SD3.5 ImageReward 0.8889 to 0.9486 and FID 21.42 to 20.04; FLUX-dev 0.8749 to 1.0558 and 27.32 to 26.40; time 44.78 s to 45.09 s — [CFG-Ctrl](https://arxiv.org/abs/2603.03281)
- CDG (CVPR 2026) replaces the empty prompt with a degraded copy of the prompt. SD3 FID 35.69 to 34.05 and VQA 91.44 to 92.40; SD3.5 34.56 to 33.07 and 91.94 to 92.61; 3.6% more time — [CDG](https://arxiv.org/abs/2603.10780)
- SFG (October 2026) suppresses image-to-text feedback in joint-attention transformers. With CFG: SD3.5-M GenEval 0.6890 to 0.7110, FLUX 0.6661 to 0.7479. Not applicable to U-Net cross-attention, where text features are not updated by the image — [SFG](https://arxiv.org/abs/2610.13941)

#### Problem: double cost (needs extra training)
- Guidance distillation (background, 2022) trains a student to give the guided output in one evaluation — [Guidance distillation](https://arxiv.org/abs/2210.03142)
- GFT (ICML 2025) trains a guidance-free model directly with small code changes and halves sampling cost — [GFT](https://arxiv.org/abs/2501.15420)
- SCALE (NeurIPS 2026) compares single-pass methods on SD1.5 (T2I), PickScore / HPSv2.1 / ImageReward / FID-30k: no guidance 18.90 / 0.187 / -1.30 / 22.47; guidance distillation 20.56 / 0.252 / 0.06 / 15.12; GFT 20.50 / 0.248 / 0.02 / 12.50; SCALE 20.73 / 0.261 / 0.30 / 16.52. Class-cond. DiT-XL/2 at 50 NFE: FID 1.87 against 2.17 for CFG at 50x2 — [SCALE](https://arxiv.org/abs/2610.23263)
- Model-guidance builds guidance into the training target: class-cond. IN-256 FID 1.34 and twice the inference speed — [Model-guidance](https://arxiv.org/abs/2502.12154)
- Preference-guided sampling (February 2026) uses a preference-tuned model as the positive branch and the base model as the negative one; on SDXL it wins 70.3% on average against the base — [PGD](https://arxiv.org/abs/2602.18799)

#### What fits in a few lines of an epsilon-prediction DDIM sampler
- Limited interval: one `if` on the timestep; skips the unconditional pass outside the interval — [Limited interval](https://arxiv.org/abs/2404.07724)
- CFG++: `x0 = (x - sqrt(1-ab_t)*eps_guided)/sqrt(ab_t); x_prev = sqrt(ab_prev)*x0 + sqrt(1-ab_prev)*eps_uncond`, with `eps_guided = eps_uncond + lam*(eps_cond - eps_uncond)` and lam between 0 and 1. It is derived for epsilon-prediction DDIM — [CFG++](https://arxiv.org/abs/2406.08070)
- CFG rescale: `cfg = neg + w*(pos-neg); f = std(pos)/std(cfg); out = cfg*(phi*f + 1 - phi)`, per sample — [CFG rescale](https://arxiv.org/abs/2305.08891)
- Dynamic thresholding: percentile, clip and divide on the x0 prediction — [Imagen](https://arxiv.org/abs/2205.11487)
- APG: about 15-20 lines (momentum buffer, norm limit, projection), on x0 predictions — [APG](https://arxiv.org/abs/2410.02416)
- Autoguidance: the same line as CFG, with the unconditional prediction replaced by a weaker checkpoint's prediction; needs that checkpoint in memory — [Autoguidance](https://arxiv.org/abs/2406.02507)

### Inferences
- CFG tuning comes first. The first thing to try is a sweep of the scale (and an interval), because much of the published gain of other methods equals a change of effective scale.
- For a pixel-space epsilon model, clipping or dynamic thresholding of the x0 prediction is cheap and was designed for exactly that setting. It does not carry over directly to latent models, whose values have no fixed [-1, 1] range.
- APG, rescale and dynamic thresholding solve the same symptom (over-saturation at high scale). One is enough, and none is needed if the scale is moderate.
- CFG++ results conflict. On epsilon-prediction models they are small gains (SD1.5, SD2.1) or mixed (SDXL: higher win rate, but worse COCO FID in one study and slightly lower HPSv3 in another). On flow-matching models (SD3.5, FLUX.2) they are losses or collapse. CFG++ is therefore a better fit for an epsilon-prediction DDIM model than for a flow model, but it must be tested.
- Autoguidance is attractive for a small project because early checkpoints already exist, but its T2I benefit has not been quantified in the original paper.

### Gaps
- No quantitative T2I result for limited-interval guidance or autoguidance appears in their original papers.
- Dynamic thresholding is supported by curves and examples; no single-number gain was extracted, and no 2025-2026 re-evaluation was found.
- CFG-Zero* was derived and tested for flow matching. No test on an epsilon-prediction DDIM model was found.
- None of the independent evaluations used a pixel-space T2I model.
- Whether CFG++ and multistep solvers (UniPC, DPM-Solver++) combine well was not checked.

## Improvement after training: what gains do preference tuning and reward learning give, and what goes wrong?

### Takeaway
Online reinforcement learning (RL) gives the largest measured T2I gains of any post-training step: SD3.5-M GenEval rises from 0.63 to about 0.95 or more. It also reliably reduces variety and can damage qualities the reward does not measure, so 2026 work focuses on cheaper training, mixed rewards, and limiting where the tuned model is active.

### Cited Findings

#### Methods and gains (all need extra training on an existing model; all T2I)
- Diffusion-DPO (background, 2023) trains offline on 851K Pick-a-Pic preference pairs, with no image sampling during training. SDXL-DPO was preferred over SDXL base 70.0% of the time on PartiPrompts and 64.7% on HPSv2 prompts — [Diffusion-DPO](https://arxiv.org/abs/2311.12908)
- Flow-GRPO (NeurIPS 2025) brings online RL to flow models by adding noise to the sampler. SD3.5-M at 512 with LoRA on 24 A800 GPUs: GenEval 0.63 to 0.95, text rendering accuracy 0.59 to 0.92, PickScore 21.72 to 23.31. FLUX.1-dev ImageReward 0.85 to 1.32 — [Flow-GRPO](https://arxiv.org/abs/2505.05470)
- DanceGRPO (May 2025) supports both epsilon-prediction diffusion and rectified flow, so it is the GRPO variant that covers older diffusion models — [DanceGRPO](https://arxiv.org/abs/2505.07818)
- MixGRPO (July 2025) adds noise only in a sliding window of steps. FLUX: HPSv2.1 0.313 to 0.369 (DanceGRPO 0.356), ImageReward 1.088 to 1.645 (DanceGRPO 1.436), time per iteration 291 s to 149 s, and 83-112 s for its Flash versions — [MixGRPO](https://arxiv.org/abs/2507.21802)
- DiffusionNFT (ICLR 2026) trains on the forward process, needs no likelihoods and no CFG. SD3.5-M at 512: GenEval 0.24 (no CFG) to 0.98 within 1k iterations, against 0.95 for Flow-GRPO after more than 5k; 3x to 25x more efficient in wall-clock time — [DiffusionNFT](https://arxiv.org/abs/2509.16117)
- DiffusionNFT with several rewards (1.7k iterations) against the base with CFG: GenEval 0.94 / 0.63, text 0.91 / 0.59, PickScore 23.80 / 22.34, HPSv2.1 0.331 / 0.279, ImageReward 1.49 / 0.85. Training on the text reward alone generalises badly — [DiffusionNFT](https://arxiv.org/abs/2509.16117)
- 2026 follow-ups. RVM contains DiffusionNFT as a special case and is cheaper (August) — [RVM](https://arxiv.org/abs/2608.23664); lambda-GRPO stabilises training (September) — [lambda-GRPO](https://arxiv.org/abs/2609.22041); Uni-TMPO uses a mode-covering objective and reports first place on FLUX for reward and for both diversity metrics (September) — [Uni-TMPO](https://arxiv.org/abs/2609.34688)
- For few-step models, DiffusionPOND applies RL at 4 NFE to SD3.5-M-Turbo and leads few-step baselines on 6 of 7 metrics (December 2026) — [DiffusionPOND](https://arxiv.org/abs/2612.03900)

#### Industry use in 2026
- Qwen-Image-2.0-RL (June 2026) combines GRPO with on-policy distillation: Qwen-Image-Bench 57.84 (+2.61) and arena Elo 1193 (+78). Training on all timesteps caused rapid reward hacking, so the team restricted RL to high-noise steps — [Qwen-Image-2.0-RL](https://arxiv.org/abs/2606.27608)
- Combined preference and rubric rewards (October 2026) add 69 Elo to FLUX.2-dev. The tuned Ideogram-4 reached Elo 1223.5, the top open model as of 4 September 2026. Simple weighted averaging of rewards was not the best way to combine them — [Preference and rubric rewards](https://arxiv.org/abs/2610.02967)

#### Reward models
- HPSv3 (ICCV 2025) was trained on 1.17M annotated pairs with a vision-language backbone. Agreement with human preferences on its own HPDv3 test: HPSv3 76.9%, PickScore 65.6%, HPSv2 65.3%, ImageReward 58.6%, CLIP 48.6%. On the PickScore test: 72.8% against 70.5% for PickScore — [HPSv3](https://arxiv.org/abs/2508.03789)
- Rank correlation with human ranking of models: HPSv3 0.94, HPSv2 0.87, PickScore 0.81, ImageReward 0.77, aesthetic score 0.76, CLIP 0.30 — [HPSv3](https://arxiv.org/abs/2508.03789)
- Preference scores are biased toward high guidance — [Guidance Matters](https://arxiv.org/abs/2602.22570)

#### Known problems
- Reward hacking in Flow-GRPO without a KL penalty: GenEval still 0.95, but aesthetic score 5.39 to 4.93, image quality (DeQA) 4.07 to 2.77 and ImageReward 0.87 to 0.44. With the penalty: 5.25, 4.01 and 1.03 — [Flow-GRPO](https://arxiv.org/abs/2505.05470)
- The Flow-GRPO paper claims very little reward hacking — [Flow-GRPO](https://arxiv.org/abs/2505.05470). Contradicted when the reward is a preference score: FLUX tuned on HPSv2.1 gains HPS (0.310 to 0.367) but loses GenEval (0.663 to 0.517) and style coverage (0.179 to 0.044). The authors call this "Preference Mode Collapse". Their D2-Align keeps GenEval at 0.636 with HPS 0.343 — [D2-Align, CVPR 2026](https://arxiv.org/abs/2512.24146)
- Training only on HPSv2.1 lowers the FLUX CLIP score from 0.388 to 0.349 (DanceGRPO) or 0.372 (MixGRPO) — [MixGRPO](https://arxiv.org/abs/2507.21802)
- MOSAIC (December 2026) audits 12 public tuned models: 5 give fewer distinct correct images than their base when a user draws 8. The loss is up to 39% (SD3.5-M Flow-GRPO without KL), 20% with KL and 14% for SDXL-DPO. A training-free mix of tuned model, base model and rewritten prompts recovers 93% of the loss — [MOSAIC](https://arxiv.org/abs/2612.44956)
- Late activation (December 2026), a fix with no retraining: the variety loss happens in the first high-noise steps, so the tuned adapter is switched off there. For DiffusionNFT on SD3.5-M, diversity had fallen to 38% of the base; switching the adapter on only below t = 0.96 keeps 96% of the reward gain with 25% more diversity and no extra evaluations. For the released Flow-GRPO it keeps 81% with 20% more — [Late activation](https://arxiv.org/abs/2612.02142)
- That paper's own RL training took about 151 H100-hours (500 rollouts on 4 H100s, about 2 days), a useful scale for cost — [Late activation](https://arxiv.org/abs/2612.02142)
- What RL teaches (November 2026): on four of six GenEval skills one tuned image equals drawing 4-10 base images and keeping a correct one, so RL mainly sharpens what the base can already do. Spatial relations are different: success within 32 tries rises from 0.69 to 1.00 — [What RL teaches](https://arxiv.org/abs/2611.33316)

### Inferences
- Offline DPO is the cheapest entry point (no sampling in training) but gives smaller gains than online RL. Online RL suits counting, position and rendered text, where the reward can be checked automatically.
- Good practice from the evidence: several rewards at once, a KL penalty, and restricting where the tuned weights act. The advice on noise levels differs by goal: Qwen restricts RL *to* high-noise steps to stop hacking, while late activation turns the adapter *off* at the very first high-noise steps to save variety. These are not direct opposites, because the ranges and models differ, but they should not be merged into one rule.
- GenEval near 0.95 after RL is not comparable with GenEval of a model that was not trained on it.
- A weak base model limits RL: most of the gain is sharpening. For a small model still learning basic composition, more base training is likely to help more than RL.

### Gaps
- No post-training study was found on a small pixel-space U-Net. DanceGRPO's support for epsilon-prediction is confirmed at method level; its Stable Diffusion numbers were not extracted.
- Flow-GRPO reports training cost in GPU-hours only in a figure, so no number is given here.
- Many gains are measured with the same or a related metric to the one used as reward. Human studies are rare outside the industry reports.
- Uni-TMPO, RVM and lambda-GRPO are described from abstracts, without checked tables.

## Choosing or refining at generation time: what do more samples, noise search and prompt rewriting gain and cost?

### Takeaway
Drawing a few images and keeping the best is the simplest gain that needs no training: SD3.5-M GenEval rises from 0.68 with one image to 0.76 with best-of-4, at four times the cost. Quality of the judge matters more than the search method, and rewriting prompts with an LLM adds about 0.05-0.10 GenEval for almost no image compute, mostly on large models trained with long captions.

### Cited Findings

#### Noise search and best-of-N (no training; works on an existing model)
- Noise search on FLUX.1-dev at 1024 (CVPR 2025), DrawBench. No search (30 NFE): aesthetic 5.79, CLIP 0.71, ImageReward 0.97, LLM grade 84.29. Random search with a combined judge (2,880 extra NFE): 6.06, 0.77, 1.41, 88.18 — [Noise search](https://arxiv.org/abs/2501.09732)
- Same paper, T2I-CompBench with an ImageReward judge (1,920 NFE): color 0.7692 to 0.8303, spatial 0.2429 to 0.3151, counting 0.6167 to 0.6789. An aesthetic judge lowers texture from 0.6287 to 0.5826, which is the search version of reward hacking. Random search beat the more complex search methods — [Noise search](https://arxiv.org/abs/2501.09732)
- A small model plus search can match a large one: PixArt-Sigma with DDIM and search reached FLUX's ImageReward (0.97) and a higher LLM grade (85.62 against 84.29) with about 9% of the compute — [Noise search](https://arxiv.org/abs/2501.09732)
- Keystone (November 2026), SD3.5-M GenEval: one image (40 NFE) 0.68; best-of-2 (80) 0.73; best-of-4 (160) 0.76. Its own method asks typed count and position questions on step-8 previews and stops early: 0.80 at 73 NFE and 0.82 at 144 — [Keystone](https://arxiv.org/abs/2611.25530)
- Flash-BoN (July 2026): with wall-clock time fixed, plain best-of-N beats guided search on FLUX (GenAI-Bench area under curve 0.60 against 0.57, 0.51 and 0.44), and fast previews raise it to 0.68 — [Flash-BoN](https://arxiv.org/abs/2607.04461)
- Judge quality (December 2026), FLUX.1-dev, 40 candidates: no search 27.7 s, accuracy 56.8; ImageReward as judge 1,097 s, 65.8; HPSv3++ 79.6; the paper's trained judge 86.4, or 83.3 in 107 s with early stopping — [Fortuna](https://arxiv.org/abs/2612.09505)
- Free judge improvement: ranking by the probability of "Yes" and not by the Yes/No answer adds 3.2 and 4.0 points at best-of-4 on SANA-1.6B (random pick 58.4, perfect judge 78.1) — [2612.31920](https://arxiv.org/abs/2612.31920)
- Judges that see all images together are unstable: adding a worse image can change the winner — [2611.38264](https://arxiv.org/abs/2611.38264)
- Cheap one-step previews predict image statistics well (rank correlation up to 0.80) but not prompt match (at most 0.12) — [ProxySearch, NeurIPS 2026](https://arxiv.org/abs/2611.23929)

#### Best-of-N against RL
- SD3.5-M at 512, 40 steps, 398 prompts with human labels (November 2026): best-of-16 with a vision-language judge roughly equals one image from the Flow-GRPO model on prompts without positions, but is 9.3 points behind overall when two automatic judges must both pass an image (5.5 to 6.5 points by human labels). On position prompts, humans found a correct image among 8 base images 52% of the time against 92% for a single RL image — [RL vs best-of-N](https://arxiv.org/abs/2611.33232)

#### Iterative refinement (needs an editing model or a judge in the loop)
- RAISE (CVPR 2026, no training), FLUX.1-dev GenEval: 0.67 to 0.89 with 8 samples and 3 judge calls, and 0.94 with 18.6 samples and 7.3 calls on average — [RAISE](https://arxiv.org/abs/2603.00483). ReflectionFlow, which needs tuning, scores 0.91 with 32 samples and 64 calls in RAISE's table — [ReflectionFlow](https://arxiv.org/abs/2504.16080)
- Test-time scaling study (NeurIPS 2026): Qwen-Image with a budget of 16 images on hard prompts (5-7 requirements): parallel sampling 65.6, step-by-step editing 77.8, hybrid 82.2. A budget of 8 costs 92 GPU-seconds, about $0.017 per prompt, on the 8-step Turbo model. The judge and the editor are the bottleneck — [Test-time scaling](https://arxiv.org/abs/2612.11710)

#### Prompt rewriting (image model unchanged)
- Rewriter trained with iterative DPO on Llama-3-70B (October 2025), GenEval: FLUX.1-dev 0.70 to 0.79 (0.74 with an untrained LLM and examples), schnell 0.67 to 0.75, SD3.5-M 0.70 to 0.76. The position skill on FLUX.1-dev rises from 0.22 to 0.58. A 3B LLM still gives 0.73 on schnell — [2510.12041](https://arxiv.org/abs/2510.12041)
- Rewriting can hurt. In the same paper Janus-Pro falls from 0.79 to 0.68, and a rewriter trained for beauty wins 0.80-0.82 on aesthetics while alignment falls from 0.575 to 0.391 — [2510.12041](https://arxiv.org/abs/2510.12041)
- RePrompt (May 2025), GenEval: FLUX 0.66 to 0.76, against 0.72 with GPT-4 rewriting and 0.68 with an untuned Qwen2.5-3B; SD3 0.69 to 0.75. Latency rises from 20 s to 30 s. Untrained LLM rewriting lowers the counting score (0.75 to 0.63-0.68) — [RePrompt](https://arxiv.org/abs/2505.17540)
- PromptEnhancer (September 2025) trains a chain-of-thought rewriter with RL against 24 kinds of prompt error and reports better alignment on HunyuanImage — [PromptEnhancer](https://arxiv.org/abs/2509.04545)
- With rewritten prompts, TwinFlow's 1-NFE Qwen-Image model goes from GenEval 0.86 to 0.90 — [TwinFlow](https://arxiv.org/abs/2512.05150)

### Inferences
- Best-of-4 with a good judge is the best first step for a model that is already trained. Gains per extra image fall quickly after that, and search with thousands of evaluations is a research setting.
- Combining few-step sampling with best-of-N is natural: four 4-step images cost less than one 25-step image with CFG. Diversity loss in distilled and RL-tuned models reduces the benefit, because the candidates are more alike.
- The judge should match the goal: a question-answering vision-language model for counts, positions and text; a preference score for looks. A single aesthetic score should not be used alone.
- Prompt rewriting helps models trained on long, detailed captions. A small model with a short-caption vocabulary may gain nothing or get worse, as the Janus-Pro result warns; this is a deduction and was not tested.

### Gaps
- No study was found of best-of-N or noise search on a small pixel-space model.
- PromptEnhancer's exact gain was not extracted.
- Costs are reported in different units (NFE, seconds, judge calls), and judge cost is often left out of NFE counts, so methods cannot be compared directly.
- Fortuna, Keystone and the judge papers (November-December 2026) are recent preprints without replication.
