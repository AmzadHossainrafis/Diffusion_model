# Architecture and training of text-to-image models, January 2025 to December 2026

How to read these notes:
- **[T2I]** = measured on text-to-image. **[IN]** = shown only on ImageNet class-conditional generation. **[UNC]** = unconditional or small-image experiments.
- **(abs)** = number taken from the paper's abstract or a project page only. Everything else was read in the paper body, table or blog post.
- FID, FD-DINO, CMMD: lower is better. GenEval, DPG, PRISM, LongText, VQAScore: higher is better. GenEval appears as 0-1 or 0-100 depending on the paper.
- Nearly all sources are arXiv preprints or vendor blogs with self-reported numbers. Scores are not comparable across papers, because data, prompt rewriting, fine-tuning sets and guidance all differ. Only trust comparisons made inside one paper.
- "GPU-hours (calc.)" means I multiplied the GPU count by the stated time. It is not a figure quoted by the source.

**Three sources carry most of the controlled evidence:** i1 (300+ controlled T2I runs, June 2026), Photoroom PRX Part 2 (one-change-at-a-time T2I ablations at 256px, Feb 2026) and MiniT2I (258M-912M pixel-space T2I, June 2026). DiffusionBench (June 2026) is the main warning about trusting ImageNet results.

## 0. Cross-cutting warning: do ImageNet gains transfer to text-to-image?

### Takeaway
Often not at the frontier. One 2026 study trained 21 latent models on both tasks and found that ImageNet FID did not reliably rank text-to-image quality. Broad categories still transferred (semantic latents beat older VAEs, which beat pixel space at short training budgets).

### Cited Findings
- [T2I + IN] DiffusionBench/NanoGen trained 21 latent models under one recipe (~615M params, batch 1024, 100K steps for T2I; 80 epochs on ImageNet-256). Pearson correlation between ImageNet FID and three T2I metrics was -0.377 to -0.580. The authors call this "no strong correlation". — [DiffusionBench, arXiv 2606.24888](https://arxiv.org/abs/2606.24888)
- Lower FID is better, so a perfect agreement would be -1. The result is a weak-to-moderate link in the expected direction, not zero link. The authors removed pixel-space models from this statistic because including them inflates the correlation. — [DiffusionBench](https://arxiv.org/html/2606.24888)
- Concrete ranking flip: an RAE with the SpatialPE-L encoder had one of the better RAE ImageNet FIDs (1.86) but the worst GenEval among the RAEs (0.535). — [DiffusionBench, Tables 2-3](https://arxiv.org/html/2606.24888)
- Category ordering that held on both tasks: improved latents (RAE, FLUX.2-VAE, REPA-E) > traditional latents > pixel space > MeanFlow. — [DiffusionBench](https://arxiv.org/html/2606.24888)
- Speed-ups shrink on T2I. PRX reports that REPA's net time saving on T2I "felt a bit less dramatic" than on ImageNet, and that contrastive flow matching (up to 9x fewer iterations claimed on ImageNet/CC3M) made T2I FID slightly worse (18.20 to 20.03). — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)
- REPA-E claims 17x faster training than REPA on ImageNet (abs), but its own T2I test shows a modest FID gain: 5.43 to 5.02 (ODE) and 5.57 to 4.97 (SDE), MS-COCO, MMDiT + REPA, versus VA-VAE. — [REPA-E, Table 13](https://arxiv.org/html/2504.10483v3)

### Inferences
- Treat any "Nx faster" claim tagged [IN] below as an upper bound for text-to-image.
- GenEval and DPG are also weak referees. MiniT2I moved GenEval from 0.505 to 0.826 with 120K fine-tuning images and no architecture change, and DiffusionBench reached 0.90 GenEval the same way and warned of "metric hacking". Models fine-tuned on BLIP3o-60K should not be compared with pretrain-only models.

**Source quality**
- **Strongest:** i1, PRX Part 2, MiniT2I, DiffusionBench, 2506.08210, 2603.06454 and U-REPA. All change one thing at a time and report baselines.
- **PRX limits:** single runs, no error bars, 100K steps, 1M images. Differences of about 1 FID point may be noise.
- **Newest and least tested:** papers from October to December 2026 (Detour, HiT, MS-pDiT, AnisoFlow, MFlow, Let the Pixels Through, Iris-3B) are weeks to three months old, and I found no independent replication.
- **Not covered here by design:** few-step sampling, guidance methods and post-training reinforcement learning.

### Gaps
- I found no second independent replication of the DiffusionBench correlation result.

## 1. Backbones: U-Net, DiT, MMDiT, single-stream

### Takeaway
Transformers dominate at scale. Dual-stream MMDiT gives the best quality per parameter in the largest controlled study, while single-stream is favoured by several production models for simplicity. U-Nets remain competitive at small scale: their advantage comes mainly from multi-resolution downsampling, and it is measured in faster convergence and better FID per FLOP. No 2025-2026 paper I found runs a clean small, low-resolution, text-to-image U-Net versus DiT comparison.

### Cited Findings
**Cross-attention vs single-stream vs dual-stream**
- [T2I] i1 baselines, 256x256, 500K steps, batch 512, 168M public images, FLUX.2 VAE, T5Gemma-2B text encoder:

| Backbone | Params | DPG | PRISM | LongText |
|---|---|---|---|---|
| Cross-attention | 0.89B | 84.66 | 56.4 | 0.211 |
| Single-stream | 0.82B | 85.89 | 55.6 | 0.293 |
| Dual-stream (MMDiT) | 1.24B | 86.82 | 58.3 | 0.439 |

  Dual-stream also had the best quality-per-parameter and quality-per-training-FLOP curve across five widths (1152-1728). — [i1, Tables 1 and 4, Figs 12 and 41](https://arxiv.org/html/2606.11289v1)
- [T2I] DiT-Air reaches a different conclusion: a plain DiT on concatenated text and image tokens performs comparably to PixArt-style and MMDiT models and is more parameter-efficient; layer-wise sharing cuts size by 66% versus MMDiT "with minimal performance impact" (abs). Data: 1.5B in-house pairs. — [DiT-Air, arXiv 2503.10618](https://arxiv.org/abs/2503.10618)
- [T2I] FuseDiT comparison at about 2.5B params: self-attention DiT GenEval 0.42 / DPG 73.9 / FID 26.16; cross-attention 0.49 / 76.3 / 24.00; deep fusion with a frozen LLM 0.51 / 76.6 / 27.33. Cross-attention was best on FID and close on alignment. — [Deep Fusion study, arXiv 2505.10046](https://arxiv.org/html/2505.10046v1)
- [T2I] Production choices vary. Single-stream: Z-Image 6B ([2511.22699](https://arxiv.org/abs/2511.22699)), ERNIE-Image 8B ([2605.25347](https://arxiv.org/abs/2605.25347)). MMDiT: Lens 3.8B, 48 blocks ([2605.21573](https://arxiv.org/html/2605.21573)). Hybrid: Iris-3B, 8 dual + 16 single blocks ([2610.09450](https://arxiv.org/html/2610.09450)). Sparse MoE: Nucleus-Image, 17B total but about 2B active ([2604.12163](https://arxiv.org/abs/2604.12163)).

**AdaLN / timestep conditioning can be removed**
- [T2I] i1: removing AdaLN entirely cut parameters (cross-attention 0.89B to 0.66B) and slightly helped with a small text adapter (DPG 84.66 to 84.99; dual-stream 86.82 to 87.82). With a larger text adapter the effect was near zero or slightly negative (dual-stream 87.67 to 87.38). — [i1, Table 4](https://arxiv.org/html/2606.11289v1)
- [T2I] MiniT2I, about 260M params, 512x512 with 32px patches, COCO FID after 250K steps on CC12M: MM-DiT 18.7, + 2 text adapter blocks 17.4, then removing AdaLN and spending the parameters on depth (12 to 17 layers) 13.7. — [MiniT2I](https://peppaking8.github.io/minit2i/)
- [T2I] FuseDiT: dropping timestep conditioning gave the best FID (27.33 to 21.27) with GenEval 0.51 to 0.49 and DPG 76.6 to 76.7, and saved about 0.5B params. — [2505.10046, Table 3](https://arxiv.org/html/2505.10046v1)
- [T2I] DiT-Air: sharing AdaLN across layers cut MMDiT/B from 902M to 631M with nearly identical scores (FID 14.7 vs 15.0, GenEval 69.8 vs 69.8). — [DiT-Air, Table 2](https://arxiv.org/html/2503.10618)

**Long skip connections (the U-Net idea inside transformers)**
- [T2I] i1 found long skips "consistently improve performance across model sizes" on MMDiT and also help cross-attention and single-stream backbones, especially on DPG and LongText. Shown as plots, so no single delta to quote. — [i1, Figs 11 and 42](https://arxiv.org/html/2606.11289v1)
- [IN + T2I] A November 2026 paper partly disagrees for pixel-space models. U-Net-style symmetric skips gave FID 52.1, asymmetric skips from the input embedding with a gated MLP ("adaGLU") gave 36.2, versus 38.1 for a JiT-B reference (ImageNet, base size). The full model scales to 1.6B params, FID 1.62 on ImageNet-256, and T2I at 512x512 scores GenEval 0.82 / DPG 84.3. — [Let the Pixels Through, arXiv 2611.32151](https://arxiv.org/html/2611.32151v1)

**U-Nets**
- [IN] Where the U-Net advantage comes from: at matched FLOPs, a reproduced DiT-XL/2 had FID 20.05; adding skips gave 19.86; adding downsampling gave 13.78; with extra tricks 11.02 (400K iterations, no guidance, latent ImageNet-256). Downsampling, not skipping, drove the gain. — [U-REPA, Table 1](https://arxiv.org/html/2503.18414v3)
- [IN] The U-Net advantage is largest at small size. With alignment, at matched FLOPs: B-size 24.4 (transformer) vs 15.3 (U-Net) at 400K; L-size 8.4 at 700K vs 5.8 at 400K; XL-size 5.9 at 4M vs 5.4 at 400K. U-Nets have more parameters at equal FLOPs (954M vs roughly 675M at XL). — [U-REPA, Tables 2-3](https://arxiv.org/html/2503.18414v3)
- [IN + T2I] SnapGen (arXiv Dec 2024, just before the window): a 372M U-Net matched SiT-XL's FID of 2.06 on ImageNet-256 with 38 vs 119 GFLOPs. Its 0.38B T2I U-Net at 1024x1024 scored GenEval 0.61 / DPG 76.3 without distillation and 0.66 / 81.1 with it, versus SDXL (2.6B) at 0.55 / 74.7. Removing self-attention at high-resolution stages improved ImageNet FID from 3.76 to 3.12. — [SnapGen, arXiv 2412.09619](https://arxiv.org/html/2412.09619)
- [T2I] HDM: a U-shaped transformer with cross-attention skips, 343M params, trained to 1024x1024 on four RTX 5090s for $535-620. It is a mostly anime-domain model. — [HDM, arXiv 2509.06068](https://arxiv.org/abs/2509.06068)
- [IN + T2I] Multi-resolution ideas returned in late-2026 pixel transformers: HiT groups tokens hierarchically (FID 1.48, about 40% of JiT's cumulative training compute) (abs) — [2611.22962](https://arxiv.org/abs/2611.22962); MS-pDiT adds scales (FID 4.39 to 2.31 going from two to three scales; T2I GenEval 0.86 / DPG 83.9) (abs) — [2611.08802](https://arxiv.org/abs/2611.08802).

### Inferences
- For a small, low-resolution model a U-Net is a defensible choice. The controlled evidence is ImageNet latent space, not T2I, so this is a reasoned transfer and not a measured result.
- The i1 vs DiT-Air disagreement may reflect data, text encoder and metrics; neither paper tests why. In i1 the cheaper backbones lose about 1-2 DPG points but far more on text rendering (LongText 0.211 vs 0.439), so the choice matters most if rendered text matters.
- AdaLN removal was shown on transformers. No source tested removing timestep conditioning from a U-Net, so I would not carry it over without a test.

### Gaps
- No 2025-2026 paper found that compares a U-Net and a DiT on T2I at 64-256px under about 100M params with matched data.
- HDM: I did not find GenEval/DPG numbers in the sections I read.

## 2. Training objective: flow matching, prediction target, timestep sampling, weighting

### Takeaway
Rectified flow with velocity loss is now the default. What the network should output depends on architecture and patch size: with large pixel patches in a transformer, predicting the clean image is essential; with a U-Net or small patches, predicting velocity is better. Loss weighting matters a lot, and uniform weighting of the clean-image error is a poor choice.

### Cited Findings
**x- vs v- vs noise prediction**
- [IN] JiT, ImageNet-256, 131M params, 16px patches, 200 epochs, FID with velocity loss: x-prediction 8.62, v-prediction 96.53, noise prediction 372.38. At 64x64 with 4px patches all work and v-prediction is marginally best: 3.55 / 3.46 / 3.63. — [JiT, arXiv 2511.13720, Table 2](https://arxiv.org/html/2511.13720v2)
- [T2I] MiniT2I confirms this for text-to-image (512x512, 32px patches, ~260M params, COCO FID, velocity loss): x-prediction 13.7, v-prediction 230.1, noise prediction 524.0. For x-prediction the loss space mattered little (13.7-15.3). — [MiniT2I](https://peppaking8.github.io/minit2i/)
- [UNC] **U-Nets behave the opposite way.** Pixel-space U-Net, FID with velocity-equivalent weighting:

| Dataset | v-prediction | x-prediction | noise prediction |
|---|---|---|---|
| CIFAR-10, 32px | 3.90 | 4.89 | 6.30 |
| CelebA-64 | 4.45 | 14.54 | 659.05 |
| CelebA-128 | 5.62 | 23.0 | not reported |

  The authors conclude that architecture locality and patch size, not image dimension, decide which target wins. — [Training Flow Matching, arXiv 2603.06454, Tables 3-5](https://arxiv.org/html/2603.06454v1)
- [T2I] Iris-3B's ablation (1.3B PixelDiT with a pixel-level head, 16px patches, 256x256) found no x-prediction benefit: tied on GenEval, worse on DPG and FID. The x-prediction arm also used a different timestep distribution, so the test is confounded, as the authors say. — [Iris-3B, arXiv 2610.09450](https://arxiv.org/html/2610.09450)
- [T2I] In FLUX latent space at 256px, x-prediction was mixed: FID 18.20 to 16.80 but CMMD 0.41 to 0.54 and DINO-MMD 0.39 to 0.49 (1.2B model). — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)
- [IN + T2I] Learned hybrids are the late-2026 direction. MFlow finds larger models shift toward velocity prediction (abs) — [2610.23854](https://arxiv.org/abs/2610.23854). AnisoFlow improves JiT from FID 1.90 to 1.55 by learning only the target (abs) — [2611.17767](https://arxiv.org/abs/2611.17767). AsymFlow reaches 1.57 FID (abs) — [2605.12964](https://arxiv.org/abs/2605.12964).

**Loss weighting**
- [UNC] CelebA-64 U-Net, v-prediction, uniform timestep sampling, FID by weighting: SNR-type weight 3.97, velocity weight 4.45, unweighted clean-image error 18.83, classic imaging weight 133.93. On CIFAR-10: 3.71 / 3.90 / 10.29 / 116.18. — [2603.06454, Tables 3-4](https://arxiv.org/html/2603.06454v1)
- [IN] SiD2 uses sigmoid loss weighting as a central part of its pixel-space recipe (FID 1.5 on ImageNet-512) (abs). — [SiD2, arXiv 2410.19324, CVPR 2025](https://arxiv.org/abs/2410.19324)

**Timestep sampling and shifting**
- [IN] Shifting training toward more noise helped JiT-B/16 a great deal: FID 14.44 (no shift), 9.79, 8.62 (mu = -0.8), 8.99 (mu = -1.2). It did not rescue v- or noise prediction. — [JiT, Table 3](https://arxiv.org/html/2511.13720v2)
- [T2I] Logit-normal(0,1) is the common default (used by i1, DiffusionBench, SnapGen and Iris-3B). Shift grows with resolution: Iris-3B used 2 / 3 / 4 at 256 / 512 / 1024; i1 used 3.33 at 1024 and found that the training shift "consistently improves performance" (plotted). — [Iris-3B](https://arxiv.org/html/2610.09450), [i1, Fig 26](https://arxiv.org/html/2606.11289v1)
- [T2I] For high-dimensional semantic latents, removing the dimension-aware noise shift gives "substantially worse performance". — [Scale-RAE, arXiv 2601.16208](https://arxiv.org/html/2601.16208v1)
- [T2I] A numerics trap: storing weights in bf16 (instead of only autocasting) degraded FID from 18.20 to 21.87. — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)

### Inferences
- For a small pixel-space U-Net: rectified flow, velocity prediction, velocity loss, logit-normal sampling is the best-supported starting point. The x-prediction advice from JiT applies to large-patch transformers, not to U-Nets.
- I found no 2025-2026 T2I measurement of min-SNR weighting against flow matching. The SNR-type weighting result above is the closest evidence.

### Gaps
- The U-Net results are unconditional and at 128px or below. No text-conditioned U-Net version was found.
- No clean T2I ablation of logit-normal versus uniform sampling dated 2025-2026 was found.

## 3. Pixel-space diffusion without a VAE

### Takeaway
Pixel-space text-to-image went from trailing to competitive in about 18 months, and small models now work. The evidence on cost and on parity with latent models conflicts: MiniT2I finds parity at far lower per-step cost, while DiffusionBench finds pixel models clearly behind at equal short budgets.

### Cited Findings
**Small-scale T2I results**
- [T2I] MiniT2I (MIT, June 2026): 512x512, public data only (recaptioned CC12M, then 119K fine-tuning images), frozen FLAN-T5-Large (341M), no auxiliary losses.

| Model | Params | Tokens | COCO FID (pretrain) | GenEval (fine-tuned) | DPG (fine-tuned) |
|---|---|---|---|---|---|
| B/32 | 260M | 256 | 13.69 | 0.826 | 82.3 |
| B/16 | 258M | 1024 | 10.51 | 0.873 | 84.2 |
| L/16 | 912M | 1024 | 8.99 | 0.883 | 85.9 |

  B/32 trained in about 3 days on 8 H100s (about 576 GPU-hours, calc.). On the harder PRISM benchmark it is well behind: L/16 62.4 and B/16 55.8 versus SD3-Medium 66.1 and Qwen-Image 74.1, with weak text rendering and named entities, and lower diversity after fine-tuning. — [MiniT2I](https://peppaking8.github.io/minit2i/), [code](https://github.com/PeppaKing8/minit2i-jax)
- [T2I] Pixel vs latent in the same setup: FID 18.7 (pixel, 265 GFLOPs per forward) vs 19.0 (latent, 262 + 1117 GFLOPs for the VAE), B/32. — [MiniT2I](https://peppaking8.github.io/minit2i/)

**Conflicting evidence**
- [T2I] DiffusionBench, 615M params, 100K steps, no fine-tuning, GenEval: JiT 0.516, PixNerd 0.484, PixelGen 0.554, versus FLUX.1-VAE 0.559, SD-VAE 0.578-0.624 (two variants), FLUX.2-VAE 0.675. — [DiffusionBench, Table 3](https://arxiv.org/html/2606.24888)
- [T2I] Iris-3B found no downstream advantage from a pixel-space prior for depth estimation or restoration. — [Iris-3B](https://arxiv.org/abs/2610.09450)
- [T2I] Photoroom says pixel-space training is "more computationally demanding" and that latent models remain cheaper per image. — [PRX Pixel](https://www.photoroom.com/blog/prx-pixel-photoroom-s-open-source-pixel-space-image-model)

**Larger T2I models (self-reported)**

| Model | Params | Resolution | GenEval | DPG | Notes |
|---|---|---|---|---|---|
| [PixNerd-XXL/16](https://arxiv.org/abs/2507.23268) (Jul 2025) | 1.2B (per MiniT2I) | 512 (per MiniT2I) | 0.73 | 80.9 | neural-field patch decoder |
| [PixelDiT-T2I](https://arxiv.org/html/2511.20645v2) (Nov 2025) | 1.3B (per MiniT2I) | 1024 | 0.74 | 83.5 | 26M pairs; 400K steps at 512, 100K at 1024 |
| [DeCo](https://arxiv.org/abs/2511.19365) (Nov 2025, CVPR 2026) | 1.1B (per MiniT2I) | 512 (per MiniT2I) | 0.86 | 81.4 (per MiniT2I) | light pixel decoder for high frequencies |
| [PixelGen](https://arxiv.org/abs/2602.02493) (Feb 2026) | 1.1B (per MiniT2I) | 512 (per MiniT2I) | 0.79 | n/a | 6 days on 8 H800s (about 1,152 GPU-hours, calc.) |
| [Iris-3B](https://arxiv.org/html/2610.09450) (Oct 2026) | 3B | 1024 | 0.798 | 86.52 | no prompt rewriting |
| [Detour](https://arxiv.org/abs/2611.38522) (Nov 2026) | 3.3B | 1024 | 0.88 | 87.4 | abs only; 1.5x fewer iterations for similar alignment |
| [HiDream-O1-Image](https://arxiv.org/abs/2605.11061) (May 2026) | 8B | up to 2048 | not extracted | not extracted | no VAE and no separate text encoder |

**What made pixel space work**
- [IN] x-prediction with large patches: JiT FID 1.82 at 256 and 1.78 at 512 (JiT-G, 600 epochs). Cost stays flat with resolution when patch size scales with it: JiT-B 4.37 / 4.64 / 4.82 at 256 / 512 / 1024. — [JiT, Tables 5-6](https://arxiv.org/html/2511.13720v2)
- [IN] Perceptual losses (LPIPS + DINO) on the predicted clean image: PixelGen FID 5.11 without guidance at 80 epochs versus 5.90 for REPA at 800 epochs. — [PixelGen](https://arxiv.org/html/2602.02493v2). PRX adopted both losses (weights 0.1 and 0.01) and reports a "consistent quality boost" without a number. — [PRX Part 3](https://huggingface.co/blog/Photoroom/prx-part3)
- [T2I] Token routing at 1024x1024 with 32px patches: TREAD improved FID 17.42 to 14.10 and throughput 1.33 to 1.64 batches/s. — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)
- [T2I] Converting a latent model instead of training from scratch: L2P uses 20K synthetic images and 8 GPUs, matches the source on DPG and reaches 93% of its GenEval. — [L2P, arXiv 2605.12013](https://arxiv.org/html/2605.12013)
- [IN] Known flaw: vanilla pixel transformers lack high-frequency detail (-6.69 dB for JiT-H/16); a small post-hoc convolutional refiner cut this to -1.29 dB. — [MFlow, arXiv 2610.23854](https://arxiv.org/html/2610.23854)

### Inferences
- The MiniT2I/DiffusionBench conflict is likely about training length and recipe. DiffusionBench stops at 100K steps with no fine-tuning, where semantic latents converge fastest.
- At low resolution (64-256px) a VAE buys little compute, so pixel space is a natural fit for small models. This is my reasoning; no source measured it for T2I.

### Gaps
- PixelFlow T2I: MiniT2I lists GenEval 0.60 / DPG 77.9 but notes its training data is under-disclosed.

## 4. Representation alignment and semantic latents

### Takeaway
Alignment is the best-replicated training accelerator of the period, and it does help T2I, but by tens of percent in FID and not by the 17-60x quoted on ImageNet. Making the latent space itself semantic (REPA-E VAE, FLUX.2 VAE, RAE) gives larger T2I gains than aligning features. U-Nets benefit when aligned at the middle block. In pixel space, plain REPA is contested.

### Cited Findings
**Measured on T2I**
- PRX-1.2B, FLUX latents, 256x256, 1M synthetic images, 100K steps, batch 256:

| Change | FID | CMMD | DINO-MMD | Batches/s |
|---|---|---|---|---|
| Baseline | 18.20 | 0.41 | 0.39 | 3.95 |
| + REPA (DINOv2) | 16.60 | 0.39 | 0.31 | 3.66 |
| + REPA (DINOv3) | 14.64 | 0.35 | 0.30 | 3.46 |
| REPA-E VAE instead | 12.08 | 0.26 | 0.18 | 3.39 |
| FLUX.2 AE instead | 12.07 | 0.09 | 0.08 | 1.79 |

  — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)
- MM-DiT on MS-COCO 2014, 150K iterations, FID (SDE, with guidance): 5.26, + REPA 4.16, + HASTE 4.09. Without guidance: 11.76 / 7.33 / 6.81. — [HASTE, arXiv 2505.16792, Table 2](https://arxiv.org/html/2505.16792)
- RAE vs FLUX VAE at scale (Qwen-2.5 1.5B + 2.4B DiT): GenEval 49.5 vs 39.6, DPG 76.9 vs 70.5; 4.0x faster on GenEval and 4.6x on DPG. RAE won at every DiT size from 0.5B to 9.8B. In fine-tuning, VAE models overfit after 64 epochs while RAE stayed stable to 256. — [Scale-RAE, arXiv 2601.16208](https://arxiv.org/html/2601.16208v1)
- RAEv2 (0.9B, 256x256, 150K iterations), pretrain GenEval / DPG: FLUX VAE 41.7 / 77.6, RAE 58.4 / 80.1, RAEv2 62.4 / 81.7. After fine-tuning the gap narrows: 78.3 / 81.5 / 82.7 GenEval. — [RAEv2, arXiv 2605.18324, Table 8](https://arxiv.org/html/2605.18324)
- End-to-end tuned VAEs, GenEval at 615M / 100K steps: FLUX.1-VAE 0.559 to 0.625; Qwen-Image-VAE 0.611 to 0.691; SD3.5-VAE 0.640 to 0.637 (no gain on GenEval, but DPG 0.818 to 0.840). — [DiffusionBench, Table 3](https://arxiv.org/html/2606.24888)
- Adding REG gave little on T2I: DINOv2-B 0.628 to 0.608, DINOv3-B 0.636 to 0.642, FLUX.2-VAE 0.675 to 0.687. — [DiffusionBench, Table 3](https://arxiv.org/html/2606.24888)
- Trade-off: the semantic VA-VAE had the best DPG (85.07 vs 84.66 for FLUX.2 VAE) but the worst text rendering (LongText 0.126 vs 0.211), likely from weaker reconstruction (PSNR 27.96 vs 31.46). — [i1, Table 13](https://arxiv.org/html/2606.11289v1)
- RAE decoders need text-rich training data: text reconstruction error 2.640 (ImageNet only) to 1.621 (web + synthetic + text), still behind FLUX VAE at 0.638. — [Scale-RAE, Tables 1-2](https://arxiv.org/html/2601.16208v1)

**When to stop, and which teacher**
- [IN] HASTE: turn alignment off partway. FID with alignment throughout vs stopped early: SiT-B/2 21.3 vs 19.6, SiT-L/2 8.9 vs 7.9 (400K iterations), SiT-XL/2 8.1 vs 5.3 (500K). The XL row at 400K shows the opposite order (5.5 vs 7.3) in the HTML version, which looks like a typesetting error, so treat the XL figures with care. Overall claim: 28x fewer optimization steps, matching REPA's best FID in 500 epochs (abs). — [HASTE, Table 4](https://arxiv.org/html/2505.16792)
- [T2I] PRX independently saw sharper textures after dropping REPA at about 200K steps (qualitative). Iris-3B uses it only in the 256px stage. — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2), [Iris-3B](https://arxiv.org/html/2610.09450)
- [T2I] Teachers and variants conflict. DINOv3 beat DINOv2 for PRX (latent); DINOv2 beat DINOv3 for Iris-3B (pixel). iREPA helped on DINOv2 but hurt on DINOv3 for PRX; its FID lead had almost vanished by 250K steps for Iris-3B; it was best with the EUPE teacher for MiniDog. — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2), [Iris-3B](https://arxiv.org/html/2610.09450), [MiniDog, arXiv 2610.18870](https://arxiv.org/html/2610.18870)
- [IN] iREPA's argument: spatial structure of teacher features predicts generation quality better than classification accuracy, across 27 encoders (abs). — [iREPA, arXiv 2512.10794](https://arxiv.org/abs/2512.10794)

**U-Nets**
- [IN] U-REPA adapts alignment to U-Nets. Aligning at the 8x8 middle stage gave FID 6.25, versus 9.35 at the default early REPA layer and 13.10 at a late layer. Upsampling features after the projection MLP was best (5.72). With guidance: FID 1.48 at 200 epochs and 1.41 at 400, versus 1.42 at 800 epochs for REPA on SiT. ImageNet latent only. — [U-REPA, arXiv 2503.18414, NeurIPS 2025](https://arxiv.org/html/2503.18414v3)

**Pixel space**
- [IN] Plain REPA can hurt pixel transformers: JiT-B/16 at 200 epochs 4.37, + REPA 5.14, PixelREPA (masked adapter) 4.00. At 600 epochs the abstract reports 3.66 to 3.17. — [PixelREPA, arXiv 2603.14366, Table 3](https://arxiv.org/html/2603.14366v1)
- Contradicted by: iREPA reports gains on JiT + REPA (abs) — [2512.10794](https://arxiv.org/abs/2512.10794); PRX and Iris-3B both use REPA in pixel-space T2I — [PRX Part 3](https://huggingface.co/blog/Photoroom/prx-part3), [Iris-3B](https://arxiv.org/html/2610.09450).

**ImageNet headline claims (all [IN], abs)**
- VA-VAE + LightningDiT FID 1.35 ([2501.01423](https://arxiv.org/abs/2501.01423)); REPA-E 17x faster than REPA and 45x than vanilla, FID 1.12 ([2504.10483](https://arxiv.org/abs/2504.10483)); REG 63x faster than SiT-XL/2 and 23x than REPA ([2507.01467](https://arxiv.org/abs/2507.01467)); RAE FID 1.13 with guidance ([2510.11690](https://arxiv.org/abs/2510.11690)); RAEv2 FID 1.06 in 80 epochs, reaching FID 2 in 35 epochs vs 177 for RAE ([2605.18324](https://arxiv.org/abs/2605.18324)); SRA gets comparable gains with no external encoder ([2505.02831, ICLR 2026](https://arxiv.org/abs/2505.02831)).

### Inferences
- For a small latent model, swapping in an end-to-end tuned VAE is the best gain per unit of effort: about a third lower FID for a 14% throughput loss in PRX.
- For a small pixel-space U-Net, middle-block alignment with early stopping is plausible but unproven. U-REPA was latent, and the pixel-space evidence is mixed.

### Gaps
- No source tests REPA on a pixel-space U-Net, or on any U-Net with text conditioning.

## 5. Text conditioning

### Takeaway
Token-level conditioning is what matters; pooled embeddings add little or hurt. There is no agreed best encoder, and studies contradict each other. Two results are robust: how features are extracted and adapted matters as much as which encoder is used, and a modest encoder (T5-Large, 341M) is enough for a small model.

### Cited Findings
**Which encoder: the studies conflict**
- **U-Net evidence** [T2I]: SD2-style U-Net with cross-attention, about 870M params, 256x256, 46M LAION-Aesthetics pairs with upsampled captions, 800K steps, 32 A100s for 7 days per model. VQAScore (last layer): CLIP ViT-H 0.622, T5-XXL 0.741, Qwen2-7B 0.683, Gemma2-9B 0.710, bge-Gemma2 0.737. — [Decoder-only LLM study, arXiv 2506.08210, CVPR 2025](https://arxiv.org/html/2506.08210v1)
- [T2I] Same study: LLMs win only when features are averaged over normalized layers. Mistral-7B 0.675 (last layer) to 0.769; bge-Gemma2 0.737 to 0.789; T5-XXL barely changes (0.741 to 0.747). — [2506.08210, Table 3](https://arxiv.org/html/2506.08210v1)
- [T2I] DiT-Air (321M DiT) found the reverse for T5: CLIP best on most metrics, LLM best on GenEval (0.726 vs CLIP 0.704), T5-XXL worst (0.653). — [DiT-Air, Table 4](https://arxiv.org/html/2503.10618)
- [T2I] i1 (0.89B, 256x256): encoder-decoder T5Gemma models were best, a modern CLIP (FG-CLIP 2) weakest. DPG: T5Gemma-2B 84.66, Qwen3-VL-2B 82.29, Qwen3-VL-4B 82.07. Bigger encoders were not necessarily better. — [i1, Finding 1 and Table 14](https://arxiv.org/html/2606.11289v1)
- [T2I] Lens tested GPT-OSS against Qwen3 0.6B / 1.7B / 4B on 130M pairs and chose GPT-OSS; an English-only trained model then handled Chinese and French prompts (plots, no table). — [Lens](https://arxiv.org/html/2605.21573)

**Small models**
- [T2I] MiniT2I tried T5-XXL, Gemma2-2B and Qwen3-VL-2B on its ~260M model and kept FLAN-T5-Large (341M): larger encoders "inflated the compute bill far more than they improved the numbers" (no table given). — [MiniT2I](https://peppaking8.github.io/minit2i/)
- [T2I] MiniDog: a 22M-parameter DiT with Qwen3-0.6B works on a narrow domain (20 dog breeds, 26K images, 256x256). Captions up to 128 tokens beat 64 (FID 8.32 vs 8.54). — [MiniDog](https://arxiv.org/html/2610.18870)

**Adapters beat stacking encoders**
- [T2I] Replacing i1's 2.6M-param MLP adapter with one transformer block (17.2M): cross-attention DPG 84.66 to 86.33 and LongText 0.211 to 0.414; single-stream 85.89 to 87.64; dual-stream 86.82 to 87.67. More than two blocks gave marginal gains. — [i1, Table 4](https://arxiv.org/html/2606.11289v1)
- [T2I] Most of the benefit of multiple encoders came from extra adapter capacity: feeding the same encoder twice through two adapters raised LongText from 0.211 to 0.309, similar to adding a different encoder. — [i1, Table 3](https://arxiv.org/html/2606.11289v1)
- [T2I] MiniT2I: two text-only adapter blocks improved FID 18.7 to 17.4. — [MiniT2I](https://peppaking8.github.io/minit2i/)

**Pooled vs token-level**
- [T2I] i1: removing the pooled text embedding improved DPG 84.66 to 85.98 and LongText 0.211 to 0.391 (small adapter); near-neutral with a large adapter. — [i1, Table 4](https://arxiv.org/html/2606.11289v1)
- [T2I] U-Net study: adding pooled embeddings gave 0.737 to 0.737 (bge) and 0.710 to 0.698 (sfr-Mistral). — [2506.08210, Table 4](https://arxiv.org/html/2506.08210v1)

**Cross-attention vs joint attention**: see the tables in section 1. Joint attention with separate weights scored highest in i1; cross-attention had the best FID in the FuseDiT study.

### Inferences
- Suggested default for a small U-Net: frozen T5-Large-class encoder, one or two small trainable transformer blocks on the text tokens, then cross-attention, and no pooled path. Each part has T2I evidence, but the combination was never tested on a small U-Net.
- The encoder conflict has a plausible cause. i1 reads only the last hidden layer, which the U-Net study shows handicaps decoder-only LLMs (Mistral-7B gains about 0.09 VQAScore from averaging normalized layers). So i1's preference for T5Gemma over Qwen may partly reflect feature extraction, not encoder quality. DiT-Air instead combined a middle layer with one at about three-quarters depth.

### Gaps
- No encoder ablation was found for models under 200M parameters, apart from MiniDog, which used a single encoder.

## 6. Autoregressive, masked and unified multimodal models

### Takeaway
Unified models improved instruction following, world knowledge and editing. By 2026 most systems pair a language model with a diffusion or flow image head instead of predicting discrete image tokens. For plain text-to-image quality per unit of compute, I found no controlled evidence that they beat dedicated diffusion models.

### Cited Findings
- [T2I] Infinity (bitwise next-scale AR): GenEval 0.73 vs 0.62 for SD3-Medium; 1024x1024 in 0.8 s, 2.6x faster than SD3-Medium (abs). — [2412.04431](https://arxiv.org/abs/2412.04431)
- [T2I] Janus-Pro (discrete AR, 384x384): added about 72M synthetic images for a 1:1 real:synthetic ratio; reports faster convergence and more stable output, without an isolated number. — [2501.17811](https://arxiv.org/html/2501.17811v1)
- [T2I] BAGEL: with a 1.5B LLM, giving generation its own full set of weights (MoT) had lower loss than sharing (dense) or splitting only the FFN (MoE), at identical FLOPs (loss curves only). — [2505.14683](https://arxiv.org/html/2505.14683v3)
- [T2I] NextStep-1: 14B AR model with a 157M flow-matching head on continuous tokens, avoiding quantization (abs). — [2508.10711](https://arxiv.org/abs/2508.10711)
- [T2I] X-Omni states that discrete AR suffers low fidelity and that the field shifted toward diffusion objectives for images; it argues reinforcement learning can repair discrete AR (abs). — [2507.22058](https://arxiv.org/abs/2507.22058)
- [T2I] HunyuanImage 3.0: unified AR framework, 80B-parameter MoE with 13B active (abs). — [2509.23951](https://arxiv.org/abs/2509.23951)
- [T2I] IOMM (March 2026): image-only pretraining followed by a small paired fine-tune reached GenEval 0.89 in about 1,050 H800 GPU-hours, versus 0.82 or 0.88 for BAGEL (the paper quotes both; the higher one may use rewritten prompts). It has 3.6B params in total, of which 1.6B are the generative backbone. — [2603.16139](https://arxiv.org/html/2603.16139v1)
- [T2I] UniDDT (June 2026): GenEval 0.87, DPG 86.9 with a decoupled diffusion decoder. — [2606.16255](https://arxiv.org/html/2606.16255)
- [T2I] Weak spot, long text rendering: LongText Janus-Pro 0.019 and BAGEL 0.373, versus Seedream 3.0 at 0.896. — [Lens, Table 2](https://arxiv.org/html/2605.21573)
- [IN] GEAR trains a discrete tokenizer and AR model end-to-end with alignment: up to 10x faster FID convergence than LlamaGen-REPA (abs). — [2606.32039](https://arxiv.org/abs/2606.32039)
- Background: MAR removed the need for discrete tokens via a diffusion loss ([2406.11838](https://arxiv.org/abs/2406.11838)); Transfusion scaled better than quantizing images ([2408.11039](https://arxiv.org/abs/2408.11039)).

### Inferences
- The ideas that carry over to small models are the continuous image head and image-only pretraining. The unified models themselves are 1.5B parameters and up.

### Gaps
- OpenAI has not published GPT-4o's image architecture, so claims about "GPT-4o-style" designs are speculation.
- No matched-compute AR vs diffusion T2I comparison from 2025-2026 was found.

## 7. Data

### Takeaway
Caption quality and length have the largest effect sizes in this whole report, larger than any architecture change. Unique image count matters much less than expected. Synthetic images speed up early learning but cost realism.

### Cited Findings
**Long, detailed captions**
- [T2I] PRX-1.2B at 256px: switching from long to short captions doubled FID (18.20 to 36.84), with CMMD 0.41 to 0.98 and DINO-MMD 0.39 to 1.14. — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)
- [T2I] ImageNet only (1.2M images, models under 0.5B): replacing "An image of <class>" with long generated captions raised GenEval 0.11 to 0.55 (DiT-I) and 0.17 to 0.55 (TextRIN-I), and FID 20.14 to 6.29 and 85 to 6.16. Prompts were extended at inference. About 500 H100-hours. — [How far can we go with ImageNet, arXiv 2502.21318](https://arxiv.org/html/2502.21318)
- [T2I] Stronger captioners give better alignment, and noisy web captions the worst. — [i1, Fig 13](https://arxiv.org/html/2606.11289v1); [How to Train your T2I Model, arXiv 2506.16679](https://arxiv.org/html/2506.16679v1)

**Length mixing: two workable answers**
- [T2I] i1, GenEval by share of long captions in training:

| Long captions | Short prompt | Rewritten long prompt |
|---|---|---|
| 0% | 0.47 | 0.60 |
| 20% | 0.47 | 0.67 |
| 60% | 0.37 | 0.73 |
| 100% | 0.17 | 0.73 |

  Best result: train on long captions and rewrite prompts at inference. — [i1, Table 5](https://arxiv.org/html/2606.11289v1)
- [T2I] If prompts will not be rewritten, randomized caption lengths gave the best overall balance; dense-only captions traded aesthetics and diversity for alignment (SD v1.1 continued training, reported as plots). — [2506.16679](https://arxiv.org/html/2506.16679v1). PRX suggests finishing with a short stage on mixed lengths. — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)

**How many images**
- [T2I] i1: cutting unique images from 88.1M to 4.4M changed DPG 85.56 to 84.67, PRISM 58.7 to 57.7 and LongText 0.384 to 0.382. On ImageNet-22K, 13.7M to 0.4M was a marginal loss and 0.1M a substantial one. More captions per image helped most when images were few. — [i1, Table 7 and Fig 20](https://arxiv.org/html/2606.11289v1)
- [T2I] Small data overfits: ImageNet-only latent models began overfitting near 200K steps, but the pixel-space JiT did not. CutMix raised SiT GenEval 0.51 to 0.61 and lowered JiT's 0.54 to 0.50. — [2502.21318, Table 2](https://arxiv.org/html/2502.21318)

**Mixing and filtering**
- [T2I] Weighting every dataset equally was a strong default; no single dataset was worth upweighting. Dropping iNaturalist improved DPG 85.14 to 85.56 and LongText 0.335 to 0.384. — [i1, Table 6](https://arxiv.org/html/2606.11289v1)
- [T2I] Text rendering depends on text-rich datasets. — [i1, Fig 16](https://arxiv.org/html/2606.11289v1)

**Synthetic images**
- [T2I] Scale-RAE GenEval by pretraining data: web 25.9, web x2 26.3, synthetic 45.1, synthetic x2 48.0, synthetic + web 49.5. — [Scale-RAE, Table 3](https://arxiv.org/html/2601.16208v1)
- [T2I] PRX, about 1M images each, judged against real photos: synthetic FID 18.20 / CMMD 0.41; real FID 16.6 / CMMD 0.50. Synthetic gave cleaner structure, real gave better texture. — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)

**Small curated fine-tuning sets**
- [T2I] MiniT2I, 119K images for 40K steps: GenEval 0.505 to 0.826, DPG 78.3 to 82.3. Neither set works alone: training only on the small set gave GenEval 0.408. — [MiniT2I](https://peppaking8.github.io/minit2i/)

**New open data**
- GPIC (May 2026): 100M permissively licensed, VLM-captioned training images with a benchmark (abs). — [2605.30341](https://arxiv.org/abs/2605.30341)

### Inferences
- For a small project the order of work is: recaption with a good VLM, generate several captions per image, add some synthetic images, then tune architecture.
- GenEval rises strongly with synthetic data partly because the benchmark rewards clean, object-centred images, so the Scale-RAE gap overstates the real quality difference.

### Gaps
- Lens reports caption-length and VAE ablations only as figures; I could not extract numbers.

## 8. Training efficiency and cost

### Takeaway
A usable small text-to-image model now costs hundreds of GPU-hours, not tens of thousands. Muon is the best-supported optimizer change. Token dropping pays off only when there are many tokens, and it hurts at low resolution.

### Cited Findings
**Optimizers**
- [T2I] Muon vs AdamW at 256px (1.2B): FID 18.20 to 15.55, CMMD 0.41 to 0.36. — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)
- [T2I] Muon improved best FD-DINO by 12.9-19.1% from 1.3B to 15B params on GPIC. At 1.3B: FD-DINO 53.93 to 46.08, but FID only 6.71 to 6.54. Its extra step cost can cancel the gain in wall-clock time; a periodic variant cut step time by 15.7-24.3%. — [Scaling Muon for DiTs, arXiv 2608.20818](https://arxiv.org/html/2608.20818)
- [IN] Small models: Muon lowered unguided FID 23-24% (185M pixel model 46.38 to 35.85; 131M latent model 36.62 to 27.89). — [Repr-MoE, NVIDIA](https://research.nvidia.com/labs/amri/projects/repr-moe/)
- [T2I] Also adopted by Iris-3B, Nucleus-Image and PRX Pixel. i1 and DiffusionBench still used Adam/AdamW. — [Iris-3B](https://arxiv.org/html/2610.09450), [Nucleus-Image](https://arxiv.org/abs/2604.12163), [i1](https://arxiv.org/html/2606.11289v1)

**Token dropping and routing**
- [T2I] Effect depends on token count (PRX):

| Setting | Dense FID | TREAD FID | SPRINT FID | Speed gain (TREAD / SPRINT) |
|---|---|---|---|---|
| 256px, latent | 18.20 | 21.61 | 22.56 | 4% / 6% |
| 1024px, pixel | 17.42 | 14.10 | 16.90 | 23% / 42% |

  Speed gains computed from the reported batches/s; the post itself says "~7-9%" for the 256px case, which does not match its own table. — [PRX Part 2](https://huggingface.co/blog/Photoroom/prx-part2)
- [IN] TREAD 14x convergence speed-up vs DiT at 400K iterations ([2501.04765](https://arxiv.org/abs/2501.04765)); SPRINT 9.8x training savings with up to 75% of tokens dropped ([2510.21986](https://arxiv.org/abs/2510.21986)) (both abs).

**Compression and linear attention**
- [T2I] SANA combined a 32x autoencoder with linear attention for up to 4096px (abs) — [2410.10629](https://arxiv.org/abs/2410.10629). SANA-1.5 grew 1.6B to 4.8B by adding layers, cutting training time 60% vs from scratch, GenEval 0.66 to 0.72. — [2501.18427](https://arxiv.org/html/2501.18427v4)
- [IN] DC-AE 1.5 f64c128 beat DC-AE f32c32 on ImageNet-512 at 4x the speed (abs). — [2508.00413](https://arxiv.org/abs/2508.00413)

**Stacking tricks**
- [IN] SR-DiT (140M params, 400K iterations, no guidance): SiT-B/2 33.0; REG + end-to-end VAE 10.56; + SPRINT 4.58; everything 3.49. — [2512.12386, Table 1](https://arxiv.org/html/2512.12386v1)

**Reported cost to train from scratch**

| Model | Params | Resolution | Images | Compute | Result |
|---|---|---|---|---|---|
| [MiniDog](https://arxiv.org/html/2610.18870) (Oct 2026) | 22M | 256 | 26K, dogs only | 55 min on 4x RTX 3090, about 3 h on one; 10 GiB VRAM minimum | FID 8.32 on its own set |
| [DiffusionBench](https://arxiv.org/html/2606.24888) (Jun 2026) | ~615M | not stated for T2I | BLIP-3o + JourneyDB | ~10 h on 32 H200 (~320 GPU-h, calc.) | GenEval up to 0.691 |
| [Nitro-T-0.6B](https://rocm.blogs.amd.com/artificial-intelligence/nitro-t-diffusion/README.html) (Jul 2025) | 0.61B | 512 | 35M | 440 MI300X-hours | GenEval 0.48 |
| [ImageNet-only T2I](https://arxiv.org/html/2502.21318) (2025) | <0.5B | 256 | 1.2M | 500 H100-hours | GenEval up to 0.61 |
| [MiniT2I-B/32](https://peppaking8.github.io/minit2i/) (Jun 2026) | 260M | 512 | CC12M + 119K | ~3 days on 8 H100 (~576 GPU-h, calc.) | GenEval 0.826 (fine-tuned) |
| [PRX speedrun](https://huggingface.co/blog/Photoroom/prx-part3) (Mar 2026) | not stated | 512 then 1024 | 8.7M synthetic | 24 h on 32 H200, ~$1,500 | no benchmark scores in text |
| [PixelGen](https://arxiv.org/abs/2602.02493) (Feb 2026) | 1.1B | 512 | not extracted | 6 days on 8 H800 (~1,152 GPU-h, calc.) | GenEval 0.79 |
| [HDM](https://arxiv.org/html/2509.06068v1) (Sep 2025) | 343M | up to 1024 | mostly anime | 385 h on 4x RTX 5090 (summed), $535-620 | not extracted |
| [Lens](https://arxiv.org/html/2605.21573) (May 2026) | 3.8B | up to 1440 | 800M | 192K A100-hours | near 6B+ models |
| [Z-Image](https://arxiv.org/abs/2511.22699) (Nov 2025) | 6B | not extracted | not disclosed here | 314K H800-hours, ~$630K | GenEval 0.84 (per Iris-3B) |

- Background: MicroDiT trained for $1,890 in 2.6 days on 8 H100s (2024). — [2407.15811](https://ar5iv.labs.arxiv.org/html/2407.15811)
- i1 used 383.0 + 174.4 + 150.9 hours on a TPU v5p-128 slice for its final 3B model, and 700K+ TPU v6e hours for all experiments. — [i1, Table 10](https://arxiv.org/html/2606.11289v1)

### Inferences
- Combined T2I evidence for a small, low-resolution model, strongest first: long captions; semantic or end-to-end tuned VAE if working in latents; REPA with early stop; Muon; one or two text adapter blocks. Skip token dropping at 256px and below.
- Gains do not add up. SR-DiT and PRX both report incompatibilities or uneven interactions, so each change needs its own check.

### Gaps
- No source reports Muon on a U-Net. Convolution kernels need reshaping to use it, and PRX applied Muon only to 2D matrices.
- The PRX speedrun published curves and samples but no GenEval/DPG table in the text I read.
- Dollar costs depend on assumed rental prices and are not comparable between rows.
