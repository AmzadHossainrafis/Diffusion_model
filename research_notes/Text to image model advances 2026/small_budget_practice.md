# Small-budget practice: which recent text-to-image improvements are realistic for a 24.5M-parameter, 64x64, pixel-space face model

Notes compiled 2026-12-31. Target: DDPM U-Net, about 24.5M parameters, 64x64 pixels, epsilon prediction, linear 1000-step schedule, pretrained without text on 70,000 FFHQ photos (500k steps, batch 64). Zero-initialized cross-attention (32/16/8 px) to frozen CLIP ViT-B/32 tokens will be added, then about 200k fine-tuning steps on one rented consumer GPU.

**How far each source was checked**
- No mark: I read the relevant passage or table in the paper/README text itself.
- † : numbers were extracted by an automated page reader from the source page; I did not re-read the original table. Re-check before quoting to the decimal.
- ‡ : I only saw a search-result summary of the source.
- [card] / [blog] : self-reported model card or blog post, not peer reviewed.

**Scale tags**: "SAME SCALE" = tens of millions of parameters, tens of thousands of images; "LARGER" = 300M to 1B; "MUCH LARGER" = above 1B or millions of images. Findings from the last two may not transfer.

---

## 1. Low-budget text-to-image training, 2025-2026: who trained small models cheaply, and with what result?

### Takeaway
Real precedents now exist at this project's scale: a 22M-parameter text-to-image transformer trained on 26k captioned images in about 3 hours on one RTX 3090 (MiniDog, Oct 2026), and a 58M-parameter 64x64 pixel model conditioned on frozen CLIP B/32 trained in 8.5 hours on one L4 (Pixel DiT). Both used flow matching from scratch, 10% condition dropout and EMA. Neither did what this project plans (add text to an unconditional epsilon-prediction U-Net). Most "cheap" headline projects are still 300M-3B models on many datacenter GPUs.

### Cited Findings

**SAME SCALE**
- MiniDog (arXiv 2610.18870, Oct 2026): 22.06M-parameter LightningDiT; 26,000 recaptioned ImageNet images of 20 dog breeds; 256x256 in latent space; frozen Qwen3-0.6B text encoder; rectified flow; condition dropout 0.1; EMA 0.9995; batch 256; 200 epochs (about 20k steps); AdamW 1e-4. Pretraining takes 55 min on four RTX 3090s or about 3 h on one; needs at least 10 GiB VRAM. FID 8.32 (measured against its own 26k training images). The authors "do not claim technical novelty". — [MiniDog](https://arxiv.org/pdf/2610.18870)
- MiniDog caches image latents and text embeddings once before training (about 15 min on one 3090), so only the denoiser runs in the training loop. — [MiniDog](https://arxiv.org/pdf/2610.18870)
- MiniDog ablations: long captions (max 128 tokens) FID 8.32 vs short (max 64 tokens, about 30-40 words) 8.54; REPA with DINOv2 8.80, iREPA with EUPE 8.32; the "no REPA" curve is worse but only plotted, not tabulated. — [MiniDog](https://arxiv.org/pdf/2610.18870)
- Pixel DiT [card] †: 58.3M-parameter DiT; 64x64 RGB pixel space; frozen CLIP ViT-B/32, but only the pooled 512-d vector; 308,765 captioned pixel-art images; 60k steps at batch 128; one NVIDIA L4, about 8.5 h; rectified flow with velocity target; 10% text dropout; EMA 0.9999; CFG 4.0. No FID or CLIP score reported. The author says compressing the prompt into one pooled vector weakens attribute binding and loses secondary details. — [trkmnu/pixel-dit](https://huggingface.co/trkmnu/pixel-dit)
- Pixel DiT practical lessons [card] †: overfit 8 images first as a sanity check; precompute CLIP embeddings and keep the whole dataset (about 4 GB) in GPU memory to remove the data-loader bottleneck. — [trkmnu/pixel-dit](https://huggingface.co/trkmnu/pixel-dit)
- sprite-gpt [card] †: 61.9M parameters, 64 px pixel space, CLIP ViT-B/32 through cross-attention, 24,134 sprites, 120k steps at batch 128, one RTX 5090. No metrics or ablations published. — [gmmeyer/sprite-gpt](https://huggingface.co/gmmeyer/sprite-gpt)
- mini-diffusion [card] †: 18.5M-parameter epsilon-prediction DDPM U-Net, CelebA 64x64, 22k steps, one overnight laptop run (about 9 h, Apple M5 Pro). FID 30.12 with 10k samples and torchvision Inception weights (author says not comparable with published FID). Conditioning is six binary attributes added to the timestep embedding, not text. 15-20% of samples collapse into noise. — [vous99/mini-diffusion](https://huggingface.co/vous99/mini-diffusion)

**LARGER**
- MiniT2I (June 2026, Kaiming He's group): direct-RGB pixel-space MM-JiT with flow matching and frozen FLAN-T5-Large tokens; deliberately no tokenizer, no auxiliary losses, no RL. B/16 is 258M parameters plus a 341M text encoder, 512x512, GenEval 0.873, DPG-Bench 84.2; pretraining on CC12M, then fine-tuning on a 120K mix. Code is MIT licensed. — [minit2i-jax README](https://github.com/PeppaKing8/minit2i-jax)
- MiniT2I's compute is reported only by a secondary write-up ("eight H100s for about three days") ‡; I could not confirm it in the official README. — [secondary write-up](https://www.besthub.dev/articles/why-dropping-vae-and-private-data-boosts-text-to-image-generation-performance-769c16666196)
- E-MMDiT / Nitro-E (Oct 2025) †: 304M parameters, 25M public images, about 1.5 days on 8 MI300X, Llama 3.2-1B text encoder, REPA in stage 1 only, GenEval 0.66. — [E-MMDiT](https://arxiv.org/html/2510.27135v1)
- Home-made Diffusion Model (Sept 2025) †: 343M parameters, 7.6M anime images, four RTX 5090s, 385 h, $535-620 of rented vast.ai compute, Qwen3-0.6B encoder; qualitative results only, no ablations. — [HDM](https://arxiv.org/html/2509.06068)
- "How far can we go with ImageNet" (2025, revised 2026) †: text-to-image from 1.2M ImageNet images, models from under 0.5B to 1B, about 500 H100 hours, FLAN-T5-XL. — [arXiv 2502.21318](https://arxiv.org/pdf/2502.21318)

**MUCH LARGER**
- MicroDiT (July 2024, CVPR 2025) ‡/†: 1.16B parameters, 37M images, 2.6 days on 8 H100, $1,890 (authors' own estimate), COCO FID 12.7; trick is masking 75% of patches with a patch-mixer. — [arXiv 2407.15811](https://ar5iv.labs.arxiv.org/html/2407.15811)
- Photoroom PRX 24-hour run (March 2026) [blog] †: 32 H200s, about $1,500, pixel space with x-prediction, 512 to 1024 px, REPA with DINOv3, TREAD token routing, LPIPS and DINO perceptual losses, Muon; no numeric metrics in the text. — [PRX part 3](https://huggingface.co/blog/Photoroom/prx-part3)
- PRX ablations (1.2B, 1M synthetic images, 256 px latent, 100k steps) [blog] †: FID baseline 18.2; REPA-DINOv3 14.64; Muon 15.55; x-prediction 16.80; token routing at 256 px made FID worse (21.61 / 22.56) and helped only at 1024 px. — [PRX part 2](https://huggingface.co/blog/Photoroom/prx-part2)

**Representation alignment in pixel space (a caution)**
- PixelREPA paper (March 2026): plain REPA gives worse FID than no REPA for pixel-space JiT at 256x256 as training proceeds, but improves JiT at 32x32. Tested on ImageNet with B/16-class and larger models. — [arXiv 2603.14366](https://arxiv.org/pdf/2603.14366)

**Price of a consumer GPU**
- RTX 4090 rental in December 2026 †: vast.ai median $0.49 per GPU-hour across 16 verified US/Canadian hosts, bandwidth extra (Thunder Compute, a competing provider's blog); vast.ai listings starting at $0.30 on 31 December, with the 13 listed offers centred on about $0.41 (computeprices.com). Prices change hourly. — [Thunder Compute](https://www.thundercompute.com/blog/nvidia-rtx-4090-pricing); [computeprices.com](https://computeprices.com/providers/vast/gpus/rtx4090)

### Inferences
- Samples seen: this project's planned fine-tune is 200k x 64 = 12.8M samples. That is the same order as Pixel DiT (60k x 128 = 7.7M) and sprite-gpt (120k x 128 = 15.4M) and above MiniDog (about 5.2M), all of which started from scratch. The planned length looks sufficient, and possibly more than needed.
- Budget check: 200k steps in 10 h (about $4-5) needs about 5.6 iterations/s at batch 64, including the new attention layers. This is arithmetic, not a measurement; benchmark the first 1,000 steps before committing.
- Caching is the clearest free win. 70,000 images at 64x64 uint8 is about 0.86 GB; CLIP B/32 token embeddings (77 x 512, fp16) are about 5.5 GB per caption set. Both fit in RAM, and probably on a 24 GB card.

| Candidate | Evidence at this scale | Difficulty | Cost | What could go wrong |
|---|---|---|---|---|
| Cache text embeddings and images | Good (MiniDog, Pixel DiT) | Low | Saves money | Must cache every caption variant, plus the empty caption |
| EMA + 10% dropout | Good; already planned | None | None | Restart EMA from the pretrained EMA weights, not from zero |
| REPA / iREPA | Helps a 22M latent model; mixed in pixel space | Medium (teacher, projector, feature cache) | Extra memory and step time | Can hurt pixel models; no test on U-Nets at 64 px found |
| Masking / token routing | None; PRX found it harmful at low resolution | High (needs a transformer) | - | Not suited to a convolutional U-Net |
| Muon | Only at 1.2B | Medium | None | Untested on small conv U-Nets, and in fine-tuning |
| Perceptual losses | Only at much larger scale | Medium | Extra network per step | Needs a clean-image estimate; unstable at high noise with epsilon prediction |

### Gaps
- I found no 2025-2026 speedrun or benchmark for a small text-conditioned model on FFHQ at 64x64.
- The small projects (Pixel DiT, sprite-gpt) publish no FID, CLIP score or ablations, so they prove feasibility, not quality.
- MiniT2I's blog post did not render, so its ablations could not be read.

---

## 2. Adding text conditioning to a pretrained unconditional or class-conditional model

### Takeaway
Zero-initializing the output of new conditioning layers is standard and supported (PixArt-alpha, ControlNet), and pretraining without text followed by text fine-tuning clearly saves steps. Training only the new attention layers at a higher learning rate matched full fine-tuning in one small-data 32-pixel U-Net study. All the direct evidence is from models of 350M parameters or more. The most useful idea for this project is free: keep the original FFHQ checkpoint and use it as the unconditional branch in guidance.

### Cited Findings

**Zero initialization**
- PixArt-alpha (2023; 611M, MUCH LARGER data) †: adds cross-attention to an ImageNet class-conditional DiT and sets the cross-attention output projection to zero, so the layer starts as an identity and the pretrained behaviour is preserved. Learning rate 2e-5 for all stages; the text-image alignment stage was 150k steps on 10M images. — [arXiv 2310.00426](https://ar5iv.labs.arxiv.org/html/2310.00426)
- ControlNet (2023; Stable Diffusion, LARGER): zero convolutions protect the pretrained backbone from random gradients at the start. Replacing them with Gaussian-initialized convolutions destroyed the pretrained backbone of the trainable copy. — [arXiv 2302.05543](https://arxiv.org/pdf/2302.05543)
- ControlNet "sudden convergence": the model does not learn the condition gradually; it abruptly starts to obey it, usually in under 10K steps. Training did not collapse with only 1k images. — [arXiv 2302.05543](https://arxiv.org/pdf/2302.05543)

**Pretraining without text helps**
- Berrada et al. (Nov 2024; LARGER, roughly 600-800M): a model pretrained on class-conditional ImageNet-1k reached FID 7.27 on CC12M after 100k iterations, against 7.54 for a model trained from scratch for 600k iterations. CLIP score 25.62 vs 24.78 †. — [arXiv 2411.03177](https://arxiv.org/pdf/2411.03177)
- Lumos (CVPR 2025; MUCH LARGER): image-only pretraining, then text fine-tuning with 1/10 of the usual text-image pairs, matched or beat comparable text-to-image models. — [arXiv 2412.07767](https://arxiv.org/pdf/2412.07767)
- IOMM (CVPR 2026; 1.6B+): after image-only pretraining, fine-tuning on a mix of captioned and uncaptioned images gave the best GenEval; image-only fine-tuning hurt prompt following. — [arXiv 2603.16139](https://arxiv.org/pdf/2603.16139)

**New layers only versus everything**
- Chang et al. (2024; 350M pixel-space U-Net with T5-small, 32x32 pretraining to 32x64 fine-tuning, batch 16): "we find it more efficient to only finetune weights in the projection and attention layers, without loss of performance compared to finetuning all parameters. Also, a larger finetuning learning rate leads to rapid convergence without hurting performance." Pretraining used 1e-4; fine-tuning used 5e-4 on attention and the text projection. This is the closest match found (pixel space, tiny images, U-Net), though the images were simple icons and object crops. — [arXiv 2403.16394, Appendix D.2](https://arxiv.org/pdf/2403.16394)
- IP-Adapter (2023; SD 1.5): training only new cross-attention layers (22M parameters, backbone frozen) gave results comparable to or better than a fully fine-tuned image-prompt model; 1M steps, batch 64, learning rate 1e-4, about 10M pairs. The new keys and values were initialized from the existing text cross-attention, which this project does not have. — [arXiv 2308.06721](https://arxiv.org/pdf/2308.06721)
- Adapter study (2023; Stable Diffusion): adapters with 0.75% extra parameters were comparable to full fine-tuning on small customization tasks; placing them after cross-attention worked best. — [arXiv 2303.18181](https://arxiv.org/pdf/2303.18181)

**Text through CLIP B/32 in a small U-Net**
- Colorization study (June 2026) †: a 13.4M-parameter U-Net plus 3.1M parameters of cross-attention to frozen CLIP ViT-B/32, trained from scratch on 6,714 images at 256 px with 10% caption dropout, improved PSNR from 19.13 to 20.21, LPIPS from 0.376 to 0.348 and colourfulness from 0.093 to 0.127. This is colorization with an MSE loss, not generation, but it shows a small U-Net can extract useful signal (especially colour) from B/32 tokens with very little data. The two variants also differed in batch size and epochs. — [arXiv 2606.20722](https://arxiv.org/html/2606.20722)

**Guidance after fine-tuning**
- "Unconditional Priors Matter" (March 2025) †: fine-tuning with 5-20% condition dropout degrades the unconditional prediction, and that in turn hurts guided samples. Replacing the fine-tuned model's unconditional prediction with the base model's at sampling time (no training) improved, for example, a class-conditional DiT's FID from 17.12 to 14.51 (SUN397) and 18.31 to 17.67 (Food101), with no gain on Caltech101 (24.05 to 24.15). LARGER models. — [arXiv 2503.20240](https://arxiv.org/html/2503.20240v3)
- Limited guidance interval (April 2024): guidance is harmful at the highest noise levels, mostly unnecessary at the lowest, and useful in the middle; restricting it improved FID on ImageNet-512 from 1.81 to 1.40 and also saves compute. MUCH LARGER models. — [arXiv 2404.07724](https://arxiv.org/pdf/2404.07724)

### Inferences
- **Use the original unconditional FFHQ model as the guidance negative branch.** This project's base model is a full unconditional model of the same data, a better fit than in the cited paper. Cost: 24.5M extra parameters in memory and no extra network passes compared with normal guidance. Risk: both models must use the same schedule, and their outputs must be converted to the same prediction type.
- Guidance only in the middle of the chain is an inference-time change that also saves CPU time, because skipped steps need one network pass instead of two.
- A sensible starting recipe, not directly tested by any source at this scale: new attention and text-projection layers at 1e-4 to 5e-4, pretrained layers frozen or at 1e-5 to 5e-5. If only the new layers are trained, the original FFHQ quality is exactly recoverable by disabling them.
- Expect little visible text effect at first. With zero initialization only the output projection receives a gradient on the first step. Check for a jump in prompt following in roughly the first 10K-20K steps; if nothing has changed by then, suspect a wiring bug (wrong mask, embeddings not passed, optimizer missing the new parameters).
- Since the conditional signal may arrive early, save checkpoints often and stop on a held-out metric rather than always running to 200k.

| Candidate | Evidence at this scale | Difficulty | Cost | What could go wrong |
|---|---|---|---|---|
| Zero-init output projection | Strong but at larger scale | Trivial | None | Zeroing both the output projection and another factor in the chain blocks gradients completely |
| Two learning rates (new layers higher) | One close study (350M pixel U-Net) | Low | None | High rate on old layers can damage the face prior |
| Train new layers only first, then unfreeze | Indirect | Low | Slightly cheaper steps | Text features may be too weak if the backbone never adapts |
| Base model as unconditional branch | Good at larger scale, not here | Low (inference only) | Slight memory | Mismatched schedule or prediction type |
| Guidance interval | Good at larger scale | Low (inference only) | Faster on CPU | Interval must be tuned |

### Gaps
- I found no ablation of zero-initialized text cross-attention added to a small *unconditional* pixel-space U-Net. That exact case appears to be unpublished.
- No source compares separate learning rates for new and old layers in this setting.
- The number of steps needed at 24.5M parameters is unknown; the "under 10K" figure is for spatial conditions on Stable Diffusion, not text.

---

## 3. Text-to-face generation on FFHQ or CelebA-HQ

### Takeaway
There is no good published benchmark for a small, text-only face generator. Published face systems are fine-tunes of Stable Diffusion or models above 1B parameters, and they report FID and CLIP score computed under inconsistent protocols. Attribute-based captions work, but they inherit classifier bias, and FFHQ has no official text annotations.

### Cited Findings
- MMFace-DiT (CVPR 2026; 1.345B, MUCH LARGER) †: captioned CelebA-HQ and FFHQ with InternVL3 using ten prompts per image, filtered by rules, refined by Qwen3, capped at 77 tokens: about 1M captions for 100K images. Trained on two RTX 5000 Ada GPUs (440,700 steps at 256 px). Text+mask FID 16.63 and CLIP score 31.34; text+sketch FID 9.14, CLIP 31.30. ControlNet baselines scored 49.39 / 25.39 (mask). It reports no text-only FID or CLIP result. — [arXiv 2603.29029](https://arxiv.org/html/2603.29029)
- Tarasiou et al., Text2Face (May 2024; Stable Diffusion 2.1 with LoRA, LARGER): built captions by running face-attribute, emotion and similar models, then having an LLM turn the attribute list into sentences; 40k EasyPortrait + 70k FFHQ + 156k LAION-Face; 30k steps at 768 px, learning rate 1e-5, batch 32, 8 V100s for about two days. Evaluation is only visual comparison with the base model. Captions, checkpoints and code are public. — [arXiv 2405.10864](https://arxiv.org/pdf/2405.10864); [code](https://github.com/michaeltrs/Text2Face)
- Same paper, pitfall: the attribute detector's "attractive" label was over 90% women, and the authors warn that captions inherit the biases of the analysis models. — [arXiv 2405.10864](https://arxiv.org/pdf/2405.10864)
- Contrastive-embedding face study (Aug 2025; 105M latent U-Net) †: CelebAMask-HQ attributes, FID 70.98 (attributes only), 63.85 with segmentation masks, but on only 300 test images; training on 27k images scored worse (74.79) than on 2.7k (70.98); no CLIP score or attribute accuracy. — [arXiv 2508.09847](https://arxiv.org/html/2508.09847v1)
- Reference points for *unconditional* 64x64 faces (Min-SNR paper, 2023) †: CelebA 64x64 (162,770 images), 59M U-Net, 500K iterations at batch 128, FID 1.60 with 50K samples; 44M U-ViT-Small 2.87. — [arXiv 2303.09556](https://ar5iv.labs.arxiv.org/html/2303.09556)

### Inferences
- An FID near 70 on 300 images mostly reflects sample-size bias. Do not compare this project's numbers with any of the figures above unless sample count, reference set and resolution match.
- MMFace-DiT's ten captions per image is the strongest signal on caption style for faces: several varied descriptions, all within the 77-token CLIP limit. The present plan has one.
- Attributes that are coarse at 64x64 (hair colour, glasses, smile, hat, age group, beard, background colour) are the realistic control targets. Fine details (earring type, eye colour) occupy a few pixels at most.
- GFPGAN runs after sampling, so its output should not be used to score the generator: it adds detail the model did not produce.

### Gaps
- No source reports attribute accuracy for text-conditioned generation on FFHQ at 64x64.
- No text-only FID or CLIP result on FFHQ was found, even for the large models.

---

## 4. Text encoder choice for a small model

### Takeaway
Keep CLIP ViT-B/32 for the first run. Using its per-token outputs (as planned) matters more than which CLIP is used. The best small-scale evidence says T5-small teaches composition and spatial relations better than CLIP, but face captions rely mostly on attributes, where CLIP is adequate. T5-base/large or a small LLM encoder is a reasonable second experiment, not a fix to make first.

### Cited Findings
- Chang et al. (2024; 350M pixel-space U-Net, 32-64 px, the closest regime): with everything else fixed, CLIP-B/16 consistently trailed T5-small, "suggesting that CLIP would indeed make learning harder and slower". The task was spatial relations between two objects. Probes on CLIP embeddings for position topped out near 75%, and a larger CLIP did not help; T5-small was perfect in distribution. — [arXiv 2403.16394, Appendix E](https://arxiv.org/pdf/2403.16394)
- DiT-Air (March 2025; 321M denoiser, 1.5B images, LARGER) †: CLIP/H (bidirectional) FID 16.0, CLIP score 32.8, GenEval 0.704; a 2.8B LLM 16.0 / 32.0 / 0.726; T5-XXL 17.5 / 31.8 / 0.653. This contradicts Chang et al. on CLIP versus T5; both the scale and the benchmark differ. — [arXiv 2503.10618](https://ar5iv.labs.arxiv.org/html/2503.10618)
- DiT-Air layer choice †: shallow CLIP layers are worst; the middle-to-last layers perform about the same, so penultimate versus last matters little. — [arXiv 2503.10618](https://ar5iv.labs.arxiv.org/html/2503.10618)
- i1 (June 2026; 0.6-1.3B ablation models, 168M images, MUCH LARGER): encoder-decoder T5Gemma-2B was the best single encoder; a modern CLIP-style encoder (FG-CLIP 2) was the weakest of those tested. — [arXiv 2606.11289](https://arxiv.org/pdf/2606.11289)
- i1 †: a larger adapter (one transformer block on the text tokens) raised DPG from 84.66 to 86.33, and the authors found this more useful than combining several encoders. — [arXiv 2606.11289](https://arxiv.org/html/2606.11289)
- Scaling down T5 (March 2025; Flux.1-dev, MUCH LARGER) †: distilled T5-Small (60M) kept image quality (FID 25.10 vs 22.36 for T5-XXL) but lost some attribute binding (colour 72.55 vs 79.11) and failed at rendering text; T5-Base was close to T5-Large (CLIP score 29.79 vs 29.89). — [arXiv 2503.19897](https://arxiv.org/html/2503.19897v1)
- LLM encoders need care: using only the last layer of an LLM was worse than T5; averaging normalized embeddings over all layers fixed that. Tested with LLMs of 1.5-9B. — [arXiv 2506.08210](https://arxiv.org/pdf/2506.08210)
- Small LLM encoders are used in practice at this scale: MiniDog conditions a 22M model on the last hidden layer of Qwen3-0.6B, without an encoder ablation. — [arXiv 2610.18870](https://arxiv.org/pdf/2610.18870)
- Lumos (CVPR 2025; MUCH LARGER): after image-only pretraining, CLIP text embeddings helped early in transfer when the visual prior came from CLIP, but T5 finished ahead. — [arXiv 2412.07767](https://arxiv.org/pdf/2412.07767)
- Pooled CLIP B/32 is a known weak point at 64x64 (see Pixel DiT above) [card] †. — [trkmnu/pixel-dit](https://huggingface.co/trkmnu/pixel-dit)

### Inferences
- For captions of about 23 words, CLIP's 77-token limit is not a constraint. It would become one only with long captions of 60+ words.
- Switching encoder is cheap *before* training (recompute the embedding cache, change the input width of the key/value projections) and expensive after (the attention layers must be retrained).
- A small trainable adapter (one or two transformer blocks on the 77 tokens) is a low-risk addition suggested by i1 and MiniT2I, but it was tested only on models above 250M. At 24.5M it could also overfit.
- On a laptop CPU, a T5-base encoder or a 0.6B LLM is a one-off cost per prompt; the many U-Net passes likely dominate.

| Option | Evidence for small models | Effort | Risk |
|---|---|---|---|
| CLIP B/32 tokens (plan) | Used at 62M (sprite-gpt); no metrics | None | Weak on composition and word order |
| CLIP L/14 | No small-scale comparison found | Low (768-d) | Gain may be negligible |
| T5-small / T5-base | Best small-scale evidence (Chang et al.) | Low (512-d / 768-d) | Benefit shown for spatial relations, not faces |
| Qwen3-0.6B | Used at 22M (MiniDog); no ablation | Medium | Layer choice matters; larger download |
| SigLIP 2 | None found | Low-medium | Untested as a diffusion text encoder |

### Gaps
- No controlled comparison of CLIP B/32, CLIP L/14, SigLIP 2, T5-base and a small LLM was found for a model under 100M parameters.
- Nothing found on SigLIP 2 text features as a diffusion conditioner.
- No encoder comparison on face captions was found.

---

## 5. Noise schedule and objective for a small 64x64 pixel model

### Takeaway
The colour tint is what theory predicts: with this linear schedule the clean-image estimate at the last step magnifies any noise-prediction error by about 157 times. Zero terminal SNR cannot be combined with epsilon prediction, so the real fix is v-prediction plus a rescaled schedule. That conversion has been done by fine-tuning pretrained models, but only with much larger compute. For a few-dollar budget, inference-side fixes and Min-SNR weighting are the safe choices; v-prediction is a worthwhile separate trial from a copy of the checkpoint.

### Cited Findings

**The tint and terminal SNR**
- Lin et al. (2023): the DDPM linear schedule ends at sqrt(alpha-bar) = 0.006353 (SNR 4.04e-5), not zero; the original cosine schedule ends at 4.93e-5; Stable Diffusion's at 0.068265. The leftover signal makes training and sampling inconsistent and pushes results toward medium brightness. — [arXiv 2305.08891](https://arxiv.org/pdf/2305.08891)
- Lin et al.: "When SNR is zero, epsilon prediction becomes a trivial task and epsilon loss cannot guide the model to learn anything meaningful about the data", hence the switch to v-prediction. — [arXiv 2305.08891](https://arxiv.org/pdf/2305.08891)
- mini-diffusion (18.5M, CelebA 64x64, epsilon prediction) [card] † reports the same symptom: per-image brightness and colour casts, blamed on epsilon prediction with non-zero terminal SNR; the author suggests v-prediction with zero terminal SNR but did not test it. — [vous99/mini-diffusion](https://huggingface.co/vous99/mini-diffusion)

**Converting pretrained epsilon models**
- Lin et al. fine-tuned Stable Diffusion 2.1-base (about 866M) to zero terminal SNR + v-prediction: 50k iterations, batch 2048, learning rate 1e-4, EMA 0.9999. COCO FID 21.66 against 22.96 for the same model fine-tuned on the same data without the fixes (23.76 for the original). Also needed "trailing" timesteps (sampling must start at the last step) and guidance rescale of about 0.7. MUCH LARGER compute. — [arXiv 2305.08891](https://arxiv.org/pdf/2305.08891)
- NovelAI (Sept 2024; SDXL) †: converted epsilon to v-prediction with zero terminal SNR; first coherent samples appeared after about 30 minutes, but the full run used about 75k H100 hours and 6M images. Reported fixing colour "mean leakage". MUCH LARGER. — [arXiv 2409.15997](https://arxiv.org/html/2409.15997v1)
- Diff2Flow (CVPR 2025; SD 2.1 866M) †: turns a pretrained diffusion model into a flow-matching model by rescaling timesteps and inputs; converged in as few as 2.5k iterations (batch 64, learning rate 1e-5), whereas naive flow-matching fine-tuning was slower. FID 52.80 vs 56.36 for continued diffusion training. — [arXiv 2506.02221](https://arxiv.org/html/2506.02221v1); [code](https://github.com/CompVis/diff2flow)
- One More Step (CVPR 2024) ‡: adds a small extra network for the terminal step and leaves the base model unchanged; it was designed for latent models such as SD 1.5/2.1/SDXL. — [arXiv 2311.15744](https://arxiv.org/pdf/2311.15744)

**Which schedule is best at 64x64**
- Chen (Jan 2023; ImageNet class-conditional, 64x64): FID 2.04 for the simple 1-t schedule, 2.71 for standard cosine, 2.15 for an adjusted cosine, 2.03 for the best sigmoid. — [arXiv 2301.10972](https://arxiv.org/pdf/2301.10972)
- Improved DDPM (2021) ‡: the linear schedule was sub-optimal at 64x64 and 32x32, motivating cosine. — [arXiv 2102.09672](https://arxiv.org/pdf/2102.09672)
- "Simple diffusion" (2023) ‡: resolution shifting is defined relative to 64x64, so at 64x64 the shift is zero. — [arXiv 2301.11093](https://arxiv.org/pdf/2301.11093)

**Loss weighting**
- Min-SNR (2023) †: weight for epsilon prediction is min(gamma/SNR, 1). U-Net epsilon FID: 8.55 to 7.32 at 200K iterations and 4.21 to 4.14 at 1M; results were insensitive to gamma between 1 and 20. ImageNet-256 latent, LARGER. — [arXiv 2303.09556](https://ar5iv.labs.arxiv.org/html/2303.09556)
- Min-SNR in 64x64 *pixel space* (same paper, Appendix D.1; ImageNet, 88M ViT-B, 800K iterations, batch 512): faster convergence for epsilon prediction too, and also when added to EDM. Shown only as curves, no table. — [arXiv 2303.09556](https://arxiv.org/pdf/2303.09556)

### Inferences

**Why a tiny constant error becomes a tint.** x0_hat = (x_t - sqrt(1 - abar) * eps) / sqrt(abar). Computed from the linear schedule:

| Timestep | sqrt(alpha-bar) | Error amplification into the clean-image estimate |
|---|---|---|
| 999 | 0.00635 | 157x |
| 980 | 0.00768 | 130x |
| 900 | 0.0164 | 61x |
| 800 | 0.0388 | 26x |
| 500 | 0.279 | 3.4x |

A mean error of 0.01 in one colour channel at t=999 shifts that channel's clean estimate by about 1.6 on a scale where the full image range is 2. Fine-tuning with text will not remove this by itself.

**Cheapest mitigations, no retraining (engineering suggestions, not from a paper):**
1. Measure the bias: average the model's predicted noise at the first few sampling steps over many random seeds and compare per-channel means with zero; subtract the constant offset.
2. Clip or dynamically threshold the clean-image estimate at each step, and recompute epsilon from the clipped value.
3. Repeat the measurement after text fine-tuning, for both the conditional and the empty caption. Guidance magnifies any *difference* between the two offsets.

**What can be changed while keeping the pretrained weights:**

| Change | Keep weights? | Basis | Effort | Risk |
|---|---|---|---|---|
| Min-SNR weighting | Yes, just a loss weight | One paper, incl. 64x64 pixels at 88M; from-scratch runs only | Trivial | Small gain; for epsilon it reduces the weight of low-noise steps, so it does *not* directly fix the high-noise tint |
| Guidance rescale, trailing timesteps | Yes, sampling only | Lin et al. | Trivial | Trailing starts at the noisiest step, where the tint originates; combine with the bias fix |
| v-prediction, same linear schedule | Yes, by fine-tuning | Lin et al., NovelAI (much larger) | Low-medium | Temporary quality loss; needs all layers trainable |
| v-prediction + zero terminal SNR | Yes, by fine-tuning | Same | Medium | Must change schedule, sampler and target together; a partial change gives broken colours |
| Flow matching through Diff2Flow mapping | Yes, by fine-tuning | One paper at 866M | Medium-high | More code to get wrong; epsilon case is not written out in the paper |
| Cosine schedule | Probably by fine-tuning (same family of noise levels, different timestep meaning) | No direct evidence | Medium | Remap timesteps by matching SNR, otherwise the time embedding is wrong |
| Flow matching or x-prediction from scratch | No, discards 500k steps | Best small-model precedents use it (Section 1) | Medium | Costs another full pretraining run |

- Lin et al. used 50k x 2048 = 102M samples; this project's whole fine-tune is 12.8M. NovelAI's quick first coherent samples and Diff2Flow's 2.5k iterations suggest conversion may be fast, but that is extrapolation.
- Adding text and changing the prediction type in the same run makes failures hard to diagnose. Do the text run first with epsilon prediction. Then try v-prediction on a copy, briefly, without text.
- v-prediction conflicts with "train only the new layers", because the output target of the whole network changes.
- Mixing the original epsilon model with a v-prediction text model in guidance (Section 2) requires converting both to the same quantity, and it reintroduces the epsilon model's error at the noisiest step.
- Shifted schedules, prominent in 2025-2026 high-resolution work, are not relevant at 64x64.

### Gaps
- No published epsilon-to-v conversion was found for a small pixel-space model, so the number of steps needed is unknown.
- No Min-SNR result on FFHQ 64x64 with a small U-Net was found.
- No source was found for the specific "constant error at the last step" mitigation in the list above.

---

## 6. Caption handling: length, dropout, mixing, short prompts

### Takeaway
This is the best-supported and cheapest improvement available. Give each image several captions of different lengths and sample one at random each step. Training on one caption style makes the model weak on prompts of a different length, and caption variety also reduces copying of training images. Keep dropout at 10%.

### Cited Findings
- i1 (June 2026; MUCH LARGER), GenEval by share of long captions in training. Prompts and captions "should have aligned lengths":

| Share of long captions | 0% | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|---|
| Original short prompts | 0.47 | 0.47 | 0.35 | 0.37 | 0.26 | 0.17 |
| Prompts rewritten to be long | 0.60 | 0.67 | 0.70 | 0.73 | 0.73 | 0.73 |

  — [arXiv 2606.11289, Table 5](https://arxiv.org/pdf/2606.11289)
- i1: simply repeating a short prompt 12 times raised the all-long-caption model from 0.17 to 0.49. — [arXiv 2606.11289](https://arxiv.org/pdf/2606.11289)
- Brack et al. (June 2025; continued training of SD 1.1 on 1M images, LARGER) †: long dense captions improve alignment but reduce aesthetics and diversity on short prompts; randomizing caption length is the recommended balance. Runs with as few as 66k pairs over 15 epochs performed similarly to the full set; degradation appeared below about 5,000 pairs. Extra caption variation *between epochs* showed no clear benefit. Captioning from 256 px images was good enough. — [arXiv 2506.16679](https://arxiv.org/html/2506.16679v1)
- PRX (1.2B, 100k steps) [blog] †: long captions FID 18.20 vs short captions 36.84; their fix for short prompts is a brief final stage on mixed lengths. — [PRX part 2](https://huggingface.co/blog/Photoroom/prx-part2)
- MiniDog (22M, SAME SCALE): the long-caption advantage was small, 8.32 vs 8.54 FID, with its "short" captions already 30-40 words. — [arXiv 2610.18870](https://arxiv.org/pdf/2610.18870)
- Dropout rate, Ho & Salimans (2022; ImageNet 64x64 class-conditional) †: 10% and 20% performed about equally (best FID 1.55 and 1.62); 50% was worse at low guidance and gave lower Inception Score at every strength. — [arXiv 2207.12598](https://ar5iv.labs.arxiv.org/html/2207.12598)
- 10% dropout is also what MiniDog, Pixel DiT and Brack et al. used. — [MiniDog](https://arxiv.org/pdf/2610.18870); [Pixel DiT](https://huggingface.co/trkmnu/pixel-dit); [Brack et al.](https://arxiv.org/html/2506.16679v1)
- Copying: training with 20 captions per image, sampled at random, lowered the training-image similarity score from 0.638 to 0.420 with no duplicated images, the most effective training-time mitigation tested, with minimal effect on FID and CLIP score (SD fine-tuned on 10k LAION images). — [Somepalli et al. 2023, Table 1](https://arxiv.org/pdf/2305.20086)

### Inferences
- The existing captions (about 23 words) are medium length. Users will type three to eight words ("a man with glasses"). By the i1 pattern this mismatch would hurt, unless short captions appear in training.
- Suggested mix (my judgement, not a tested ratio for faces): about 40-50% full caption, 30-40% short version, 10% tag-style list, 10% empty. The i1 table shows mixes near 60% long keep long-prompt quality while roughly doubling the short-prompt score.
- Short versions can be made for free by dropping whole phrases or clauses from the existing caption. Drop complete attribute phrases, not random words, so the remaining text stays true. Dropped attributes also teach the model that unmentioned attributes are free to vary.
- Brack et al. found no benefit from between-epoch variation, while Somepalli et al. found it strongly reduces copying. These are compatible: it may not improve quality, but it reduces memorization, which matters more with real faces.
- Prompt expansion at inference needs no training. A fixed template ("a photo of a {prompt}, facing the camera") approximates it. An LLM rewrite is stronger but adds invented attributes (including gender, age or ethnicity) that the user did not ask for.
- Horizontal flips are safe only if captions never mention left or right.

| Candidate | Evidence | Difficulty | Cost | What could go wrong |
|---|---|---|---|---|
| Phrase dropping for short variants | Strong for mixed lengths; phrase dropping itself is my suggestion | Low | About 5.5 GB cache per variant | Bad splitting creates wrong captions |
| 2-5 new captions per image from a VLM | Strong for copying, moderate for quality | Medium | GPU or API time for 70k images | Hallucinated attributes; captioner bias |
| 10% empty captions | Strong, including at 64x64 | None | None | None significant |
| Prompt expansion | Strong at large scale | Low | None (template) | Adds unrequested attributes |

### Gaps
- No test of caption-length mixing below 1B parameters or on faces was found, apart from MiniDog's two-length comparison.
- No study of phrase dropping as such was found.
- The i1 result is measured on object prompts, not attributes of faces.

---

## 7. Evaluating a small text-to-face model cheaply

### Takeaway
Use attribute accuracy as the main text metric, KID (or CMMD) as the quality metric at small sample sizes, and CLIP score only for relative comparisons between checkpoints. FID needs tens of thousands of samples, which is slow on a CPU, so generate evaluation samples on the rented GPU before it is destroyed.

### Cited Findings

**Sample size**
- FID is a biased estimator and no unbiased estimator exists; KID is unbiased and gives usable estimates at small n (at n=2,000 KID was near its true value while FID was still far off; at n=10,000 FID bias persisted) ‡. — [Demystifying MMD GANs, 2018](https://arxiv.org/pdf/1801.01401)
- FID needs more than 20,000 images to be reliable, by the CMMD paper's estimate; CMMD (CLIP features with MMD) is consistent on small sets †. — [arXiv 2401.09603](https://ar5iv.labs.arxiv.org/html/2401.09603)
- A 10K subset of *real* ImageNet images still scored FID 4.13 against the full training set (1.37 at 30K, 0.85 at 50K), showing the size of the bias. — [Chamfer paper, Nov 2026](https://arxiv.org/pdf/2611.40442)

**Which features to trust on faces**
- Stein et al. (NeurIPS 2023) †: on FFHQ, Inception's most important regions are typically *not* part of the face, while CLIP looks at lips and eyes; the authors recommend DINOv2 ViT-L/14 features. DINOv2 with 20k samples has about the same relative error as Inception with 50k. CLIP-B/32 features tracked human judgement much worse than larger CLIP models. Resizing filter alone changed FFHQ FID by about 1.0. — [arXiv 2306.04675](https://ar5iv.labs.arxiv.org/html/2306.04675)
- The Chamfer paper (NeurIPS 2026) argues that FID and FD-DINOv2 mix realism and coverage in one score, and proposes one-sided nearest-neighbour distances reported separately. — [arXiv 2611.40442](https://arxiv.org/pdf/2611.40442)

**CLIP at 64x64**
- LR0.FM (ICLR 2025): zero-shot performance starts to fall at about 64x64 and drops sharply below 32x32. Robustness scores at 64 px (100 = full resolution; two averaging methods): CLIP ViT-B/32 82.7 / 77.7; ViT-L/14 87.1 / 80.4. SigLIP was less robust than expected for its training size. General object datasets, not faces. — [arXiv 2502.03950](https://arxiv.org/pdf/2502.03950)

**Attribute classifiers**
- Classifiers trained on FFHQ labels reached 99.9% (gender) and 95% (age group) on 300 held-out images, using public labels from the ffhq-features-dataset. — [arXiv 2305.06402](https://arxiv.org/pdf/2305.06402); [label dataset](https://github.com/DCGM/ffhq-features-dataset)

### Inferences

**Recommended set, cheapest first**
1. *Fixed prompt grid.* 20-30 prompts (short, medium, contradictory, rare) x 4 fixed seeds at every checkpoint. Catches most failures at once.
2. *Attribute accuracy.* 10-15 coarse attributes, 100-200 images each. Classify with a model that is not the conditioning encoder. First measure the classifier on real FFHQ images shrunk to 64x64: that accuracy is the ceiling.
3. *Shuffled-caption test.* Compare CLIP score, or validation loss, with the right caption against a random one. The gap directly measures whether text is used at all, and cancels most of the low-resolution bias.
4. *KID with 5,000-10,000 samples*, plus FD-DINOv2 if 20k samples are affordable. Always use the same sample count, resize filter and reference set, and report them.
5. *Diversity.* Run the same prompt over 50 seeds and check the spread, because stronger guidance raises CLIP score while reducing variety.

| Metric | Reliability here | Main weakness |
|---|---|---|
| Attribute accuracy | Highest for prompt following | Limited to attributes with a classifier; classifier bias |
| CLIP score (L/14, bicubic upscaling) | Moderate, relative only | 64 px degrades it; scoring with B/32 is partly circular, as it is the conditioning encoder |
| KID | Good with 5-10k samples | Inception features largely ignore faces |
| FD-DINOv2 | Better features for faces | Wants about 20k samples; Gaussian assumption |
| FID | Poor below about 20k samples | Biased; not comparable with papers |

- The project trained on all 70,000 images, so there is no clean held-out image set. At minimum, hold out 2,000-5,000 image-caption pairs from the *text* stage. They measure text generalization, though the images were already seen in pretraining.
- Score the raw 64x64 output, not the GFPGAN output.

### Gaps
- No study of CLIP score reliability specifically on 64x64 faces was found.
- No published minimum sample size for KID on faces was found; 5-10k is my judgement.
- FFHQ-specific FD-DINOv2 values from Stein et al. could not be extracted.

---

## 8. Privacy, memorization and bias when training on 70,000 real faces

### Takeaway
At 70,000 images and this training length, wholesale memorization is unlikely, but adding a unique caption to each photo raises the risk: it is the text stage, not the pretraining, that needs checking. Nearest-neighbour checks are cheap. FFHQ is licensed for non-commercial use and must not be used to improve facial recognition, and the model will reproduce and slightly amplify its demographic skew.

### Cited Findings

**Dataset size and training length**
- Gu et al. (TMLR 2025; FFHQ at 64x64, EDM-style U-Net, up to 40k epochs): the largest dataset that an unconditional model almost entirely memorizes (at least 90% of samples) is between 500 and 1,000 images. — [arXiv 2310.02664](https://arxiv.org/pdf/2310.02664)
- Bonnaire et al. (NeurIPS 2025 oral; CelebA greyscale 32x32, U-Nets of 0.26-16M parameters): the training time at which memorization starts grows linearly with dataset size (around 300 SGD steps per training image at batch 512, 4M-parameter model) and arrives sooner for wider models; good samples appear at a fixed, much earlier time. — [arXiv 2505.17638](https://arxiv.org/pdf/2505.17638)
- "How far can we go with ImageNet" (1.2M images): latent models with long captions began overfitting at about 200k steps, while the pixel-space model did not degrade over the same budget. — [arXiv 2502.21318](https://arxiv.org/pdf/2502.21318)

**Captions raise the risk**
- Gu et al.: giving every training image its own unique label raised memorization sharply. CIFAR-10 with all 50k images: over 65% within 12k epochs, against zero for the unconditional model. FFHQ 64x64 with 5k images: still above 90% with unique labels, while the unconditional model was already below 90% at 1k. — [arXiv 2310.02664](https://arxiv.org/pdf/2310.02664)
- Somepalli et al. (2023; Stable Diffusion fine-tuning): "Highly specific captions act like keys into the memory of the diffusion model". Training the text encoder as well increased copying; a frozen one copied less. — [arXiv 2305.20086](https://arxiv.org/pdf/2305.20086)

**Licence and privacy**
- FFHQ †: the dataset is CC BY-NC-SA 4.0; individual photos carry various licences, some requiring attribution; it is "not intended for, and should not be used for, development or improvement of facial recognition technologies". People can request removal. Official split: 60,000 training, 10,000 validation. The in-the-wild version can include several faces from the same source photo. — [NVlabs/ffhq-dataset](https://github.com/NVlabs/ffhq-dataset)

**Bias**
- Perera & Patel (2023): FFHQ is 55.3% female and 44.7% male by automatic labels; a diffusion model trained on all of FFHQ generated 58% / 42%, and was biased toward younger faces. The paper's text prints identical age percentages for data and samples, which looks like an error, so only its qualitative age claim is usable. — [arXiv 2305.06402](https://arxiv.org/pdf/2305.06402)
- Captions change bias too: Brack et al. † found that synthetic captions shifted the gender balance of generated occupations, with output bias arising from images, captions and pretrained parts together. — [arXiv 2506.16679](https://arxiv.org/html/2506.16679v1)

### Inferences
- Exposure so far: 500k x 64 / 70,000 = about 457 epochs. The text stage adds about 183. That is far below the 12,000 epochs in Gu et al.'s unique-label test. Extrapolating Bonnaire et al. to 70,000 images gives about 21M steps at batch 512, also far beyond this project. Both comparisons are rough: the optimizer, colour, resolution and model size differ, and this model is larger than theirs, which brings memorization forward.
- Low overall risk does not mean zero for each photo. Near-duplicate photos, unusual images and very specific captions are the likely leaks.
- The caption variety recommended in Section 6 is also the best-supported privacy mitigation. Keep the CLIP encoder frozen.
- Captions must describe visible appearance only: no names, no guessed identity, and care with ethnicity, health or attractiveness terms.

**Recommended checks (a few minutes to an hour each)**
1. Generate 5,000-10,000 samples, half of them from exact *training captions* (the worst case). For each, find the nearest training image in pixel space and in a DINOv2 or copy-detection (SSCD) embedding.
2. Apply the Gu et al. rule: flag a sample if its distance to the nearest training image is under one third of the distance to the second nearest.
3. Look at the 50 closest pairs by eye. Pixel distance alone misses shifted, recoloured or flipped copies.
4. Compare with the same statistic from the original unconditional model. A rise shows what the text stage added.
5. Remove near-duplicates from the training set before the text stage.
6. Count perceived gender and age group in 1,000 samples from neutral prompts ("a photo of a person"), and compare with FFHQ. Check attribute accuracy per group, so failures for one group are not hidden by the average.
7. State in the model card: non-commercial licence, not for facial recognition or identification, FFHQ's known skew, and that GFPGAN output is invented detail, not recovered identity.

### Gaps
- No memorization study was found for text-conditioned models trained on the full 70,000 FFHQ images at 64x64.
- FFHQ has no official ethnicity labels, so bias there can only be estimated with imperfect classifiers.
- Whether publishing model weights trained on FFHQ counts as sharing a derivative under CC BY-NC-SA is a legal question these sources do not answer.
