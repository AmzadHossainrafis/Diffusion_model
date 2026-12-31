# Fix captions first, then add text

In the controlled studies I read, the biggest training gains of 2025 and 2026 came from better captions, not from new network designs. Captions are also the cheapest thing for you to improve. The other main advances were velocity-based training targets, pixel-space models that work without a compressor network, faster sampling, and reward training after the main training. Most of these were proven on models 10 to 1,000 times larger than yours, so only a few should enter your first run. **For the first text run, keep your U-Net, your noise schedule and your training target. Add text layers (cross-attention) that start at zero, so they change nothing at first, and spend your effort on varied, clean captions.** After training, replace the 100-step sampler with a faster one, because this needs no training and helps most on a laptop CPU. I found no published case of adding text to a small, unconditional, noise-predicting U-Net. Your run is therefore a real experiment, and you should start with short test runs.

*Research date: 31 December 2026. Most 2026 papers are preprints with results reported by their own authors.*

## Nine advances, and which ones reach a 64×64 face model

Three scores appear often in this report. **FID** measures how far generated images are from real ones (lower is better). **GenEval** is an automatic test of prompt following (higher is better, reported as 0 to 1 or 0 to 100). **Elo** is a rating built from human votes (higher is better). FID and GenEval values can only be compared inside one paper.

| Advance | Key result | Where it was shown | Use for you |
|---|---|---|---|
| Detailed captions of mixed length | Short-only captions doubled FID, 18.20 to 36.84 ([PRX](https://huggingface.co/blog/Photoroom/prx-part2)) | Text-to-image, 1.2B parameters, 256 px | **First run** |
| Faster solvers | FID 18.31 to 3.82 at 10 model calls ([ENCORE](https://arxiv.org/abs/2612.47778)) | Pixel-space U-Net on FFHQ 64×64, no text | **After the first run, free** |
| Velocity prediction | FID 4.45, against 14.54 for clean-image prediction ([study](https://arxiv.org/html/2603.06454v1)) | Pixel-space U-Net on CelebA 64×64, no text | Later |
| Pixel space without a compressor | GenEval 0.873 with 258M parameters ([MiniT2I](https://peppaking8.github.io/minit2i/)) | Text-to-image, 512 px transformer | Supports your design |
| New text encoders | Studies disagree on the best one | Text-to-image, 260M parameters and larger | Later |
| Feature alignment (REPA) | FID 18.20 to 14.64 ([PRX](https://huggingface.co/blog/Photoroom/prx-part2)) | Text-to-image, 1.2B, compressed images | Later, uncertain |
| Few-step distillation | 4 model calls match 25 ([DMA2](https://arxiv.org/abs/2609.38156)) | Text-to-image, 1.1B, pixel space | Later |
| Reward training | GenEval 0.63 to 0.95 ([Flow-GRPO](https://arxiv.org/abs/2505.05470)) | SD3.5-Medium, trained on this same score | Skip |
| Prompt rewriting | GenEval 0.70 to 0.79 ([study](https://arxiv.org/abs/2510.12041)) | FLUX.1-dev | Skip; use a template |

### Captions gave the largest gains

The i1 study (June 2026) ran more than 300 controlled experiments on large models. One of them changed only the share of long captions in training. **With 100% long captions, short prompts scored 0.17 on GenEval. With 0% or 20% long captions, they scored 0.47** ([i1, Table 5](https://arxiv.org/html/2606.11289v1)). When a language model rewrote the prompts to be long, the 100% model reached 0.73. The lesson is that training captions and user prompts should have similar lengths.

One result comes from a model of your size. MiniDog has 22M parameters and learned from 26,000 dog photos. Longer captions helped it only a little: FID 8.32 against 8.54, measured against its own training images ([MiniDog](https://arxiv.org/html/2610.18870)). Expect a smaller effect than the large models show.

### Velocity prediction is now standard, but the best target depends on the network

Your model predicts the noise that was added (**epsilon prediction**). Most new models predict a **velocity**, which is a mix of the noise and the clean image. In a pixel-space U-Net on CelebA 64×64, velocity prediction gave FID 3.97 to 4.45 with the two best loss weightings ([study, Table 4](https://arxiv.org/html/2603.06454v1)). That test had no text. The same table shows 659 for noise prediction, but this used a flow-matching loss that divides by very small numbers. It does not mean that your DDPM training is broken.

You may read that predicting the clean image is essential in pixel space. This is true for transformers with large patches. At 512 px, MiniT2I got FID 13.7 with clean-image prediction and 230.1 with velocity prediction ([MiniT2I](https://peppaking8.github.io/minit2i/)). U-Nets behave the opposite way, so do not copy that advice.

### Sampling became much cheaper

A **solver** is the rule that moves the image from one noise level to the next. On FFHQ 64×64 with 10 model calls, the simple Euler solver gave FID 18.31, DPM-Solver++ gave 5.53 and UniPC gave 3.82 ([ENCORE, Table 11](https://arxiv.org/html/2612.47778)). This is the closest match to your setting in the whole report. It used an EDM model without text or guidance, so your exact numbers will differ.

**Distillation** trains a student model to copy a slow teacher in 1 to 4 steps. It now works in pixel space. A 1.1B teacher scored GenEval 0.8216 with 25 model calls, and its student scored 0.8232 with 4 ([DMA2](https://arxiv.org/abs/2609.38156)). The usual hidden cost is variety. One 4-step FLUX student had a diversity score of 0.158, against 0.242 for its teacher ([ReSeed](https://arxiv.org/abs/2610.37110)).

### ImageNet results often do not carry over

Many "10 times faster" claims come from ImageNet, where the model gets a class label and not a sentence. One study trained 21 models of about 615M parameters on both tasks. ImageNet FID was only a weak-to-moderate guide to text-to-image quality, with correlations from -0.377 to -0.580, where -1 would be perfect agreement ([DiffusionBench](https://arxiv.org/html/2606.24888)). Treat every ImageNet speed claim as a best case.

## Your plan: one simple run, then one change at a time

I use three evidence labels. **Strong** means several independent studies agree, or the test was very close to your model. **Medium** means a good test, but on larger or different models. **Weak** means one study, or my own inference.

### What your own files show

I checked your 70,000 caption files, your checkpoint and your code, without changing them. Five facts affect the plan.

| What I found | Why it matters |
|---|---|
| The median caption has 23 words, and no caption has 10 words or fewer | Users will probably type 3 to 8 words, which the model will never have seen |
| 98% of captions start with "Close-up portrait of a" | A prompt like "man with glasses" will look unusual to the model |
| About 56% name an ethnicity or race (simple word search) | A captioning model guessed these labels from photos of real people |
| 1.8% contain quoted text, and at least one shows a person's name from a name tag | This is private, and text is unreadable at 64×64 anyway |
| 3.3% contain "left" or "right", and your config flips half the images | A flipped image makes such a caption wrong |

Two parts of the common advice are already in your code. `colour_offset.py` removes the colour tint, and `ddim.py` clips the clean-image estimate at every step. Your FFHQ checkpoint has 23.3M parameters. The five planned text layers add about 1.2M, which gives the 24.5M total.

### Include in the first run

| Order | Do this | Why | Evidence |
|---|---|---|---|
| 1 | Use several caption lengths, and pick one at random each time an image is used | Matches short prompts and reduces copying | **Medium.** Clear at large scale ([i1](https://arxiv.org/html/2606.11289v1)); not tested on faces |
| 2 | Clean the captions: remove ethnicity guesses, quoted text, and left/right phrases | Privacy, bias and correct labels | **Weak** as a quality gain (my inference); still the right thing to do |
| 3 | Set only the last linear layer (output projection) of each new text layer to zero; keep noise prediction and the linear schedule | The model starts exactly as good as it is now | **Medium.** Shown on much larger models ([ControlNet](https://arxiv.org/pdf/2302.05543), [PixArt-α](https://ar5iv.labs.arxiv.org/html/2310.00426)) |
| 4 | Replace the caption with an empty one 10% of the time | Needed for guidance (explained below) | **Strong.** Standard, also used in [MiniDog](https://arxiv.org/html/2610.18870) |
| 5 | Keep CLIP frozen and save its token outputs before training | Saves GPU time; a trained text encoder copied more | **Medium.** [MiniDog](https://arxiv.org/html/2610.18870), [copying study](https://arxiv.org/pdf/2305.20086) |
| 6 | Use a high learning rate for new layers and a low one for old layers | Protects the faces it already knows | **Weak.** No direct test found |
| 7 | Run the tests below on the rented GPU, before you destroy it | Thousands of samples are too slow on a CPU | Practical advice |

**Captions.** A good starting mix is 45% full captions, 35% short versions, 10% simple tag lists and 10% empty. This mix is my judgement, not a published ratio. You can make short versions for free by deleting whole phrases, for example "man with a beard, smiling". Often delete the fixed opening words too. Delete complete phrases and not random words, so that each caption stays true. Removing ethnicity words has a cost: users cannot choose it, and the results will follow the mix of people in FFHQ.

**Copying.** 69,497 of your 70,000 captions are unique, so almost every photo has its own label. This matters. In one study, a model trained on 50,000 small images copied none of them without labels. With a unique label per image, over 65% of its outputs were copies within 12,000 epochs ([Gu et al.](https://arxiv.org/pdf/2310.02664)). Your 200,000 steps equal about 183 epochs, so your risk is much lower, but it is not zero. In another study, 20 captions per image lowered the similarity to training images from 0.638 to 0.420 ([Somepalli et al., Table 1](https://arxiv.org/pdf/2305.20086)). That test fine-tuned Stable Diffusion on 10,000 images.

**Learning rates.** Start both the model and its averaged copy (EMA) from your FFHQ EMA weights. I suggest 2e-4 for the new layers and 2e-5 for the old ones. The closest study is a 350M-parameter pixel-space U-Net at 32 to 64 px. It found that training only the attention layers and the text projection worked as well as training everything ([Chang et al., Appendix D.2](https://arxiv.org/pdf/2403.16394)). However, that model already had text layers before the fine-tuning started, so it supports your case only partly.

**Length and cost.** Your last run did 500,000 steps in 13 hours for about $2.50. At that speed, 200,000 steps take about 5 hours. Text layers will slow this down, but even at half the speed the run should cost about $2 at your last rental price. First run two tests of 20,000 steps each: one trains only the new layers, and one trains all layers with the two learning rates. Keep the better one.

**What to expect.** The text may seem to do nothing at first. ControlNet learned its control signal suddenly, usually in under 10,000 steps ([ControlNet](https://arxiv.org/pdf/2302.05543)). That was for image controls on Stable Diffusion, so your number is unknown. If captions still have no effect after 20,000 steps, look for a bug first. Check that the new layers are in the optimizer and that the text reaches them.

### Test these four things

1. **Is the text used?** Compare the loss with the correct caption and with a random caption. A clear gap means yes. Hold back 2,000 to 5,000 image-caption pairs for this.
2. **Does it follow prompts?** Generate 100 to 200 images for each of 10 to 15 simple attributes, such as glasses, smile, hat, beard and hair colour. Count correct images with a classifier that is not CLIP B/32, because CLIP B/32 is already part of your model.
3. **Did quality drop?** Compare with your current model using 5,000 to 10,000 images and KID, a score like FID that works better with fewer images. Score the raw 64×64 images, not the GFPGAN output.
4. **Does it copy?** Generate images from exact training captions and find the nearest training photo for each. Look at the 50 closest pairs yourself.

The sample counts are my judgement. Also update `remove_colour_offset` after you add text, because it now calls the model without a caption. Measure the colour offset with an empty caption and with real captions. Guidance multiplies any difference between the two.

### Then improve sampling, with no training

**Classifier-free guidance** runs the model twice per step, once with the caption and once without. It then pushes the image toward the caption. This doubles the work on your CPU. Your README reports about 73 seconds per image for 100 calls, so the table below is simple arithmetic from that number. It ignores the small extra cost of the text layers.

| Setting | Model calls | Estimated time per image |
|---|---|---|
| 100 DDIM steps with guidance | 200 | about 146 s |
| 20 solver steps with guidance | 40 | about 29 s |
| 20 solver steps, guidance on half of them | 30 | about 22 s |

Try these changes in this order.

1. **Change the solver.** Test DPM-Solver++ and UniPC at 15 to 25 steps. Evidence is **strong** for this image size, but only without text or guidance. There is one risk: your code notes say that sampling without fresh noise left visible noise in the images. These solvers normally add no fresh noise, so compare the images by eye.
2. **Tune the guidance strength.** Test about five values between 1 and 7. Do this before you try a newer guidance method. One 2026 study found that most of their gains equal the effect of simply using stronger guidance ([Guidance Matters](https://arxiv.org/html/2602.22570)). Another found no method that always beats the standard one ([Revisiting CFG](https://arxiv.org/html/2608.16786)). Neither study used a pixel-space model.
3. **Use your original FFHQ model for the "no caption" call.** Fine-tuning can weaken this branch, and you already own a full model for it. In one study this improved FID from 17.12 to 14.51 on one dataset and gave no gain on another (24.05 to 24.15) ([Unconditional Priors Matter](https://arxiv.org/html/2503.20240v3)). Evidence is **medium**: the models were much larger.
4. **Use guidance only at middle noise levels.** This always saves time. The quality gain, FID 1.81 to 1.40, was shown **only on ImageNet 512 px** ([paper](https://arxiv.org/abs/2404.07724)). Later text-to-image tests were less positive.

### Try later, one change at a time

| Order | Idea | Why wait | Evidence |
|---|---|---|---|
| 1 | Write 2 to 5 new captions per image with a vision-language model | Costs money, and the free short versions may be enough | **Medium** |
| 2 | Velocity prediction, with a schedule that ends in pure noise | It fixes the cause of the colour tint, but changes target, schedule and sampler together | **Medium.** Stable Diffusion 2.1 reached FID 21.66 with all the fixes and 22.96 without them ([Lin et al.](https://arxiv.org/pdf/2305.08891)), using about 8 times your planned training samples |
| 3 | T5-small or T5-base in place of CLIP, or one small trainable block after the text encoder | Needs new text layers and a new cache | **Medium.** T5-small beat CLIP B/16 in a 350M pixel U-Net, but on object positions, not faces ([Chang et al., Appendix E](https://arxiv.org/pdf/2403.16394)) |
| 4 | Min-SNR loss weighting (gives less weight to easy steps) | Speeds up training from scratch; it does not directly fix the tint | **Medium.** Also shown at 64×64 pixels, as curves only ([paper](https://arxiv.org/pdf/2303.09556)) |
| 5 | REPA at the 8×8 middle block, stopped early. REPA teaches the inner features to match a pretrained vision model | It made one pixel-space transformer worse on ImageNet, FID 4.37 to 5.14 ([PixelREPA](https://arxiv.org/html/2603.14366v1)) | **Weak.** The U-Net gains were ImageNet-only, on compressed images ([U-REPA](https://arxiv.org/html/2503.18414v3)) |
| 6 | Distillation to 4 steps | Needs a good text model as teacher first | **Weak** for you. Shown on models above 1B |

### Skip

| Idea | Reason |
|---|---|
| Replacing the U-Net with a transformer | You lose your trained weights. U-Nets were also strongest at small size: FID 15.3 against 24.4 at equal compute, **ImageNet only** ([U-REPA](https://arxiv.org/html/2503.18414v3)) |
| Adding an image compressor (VAE) | At 64×64 there is little to compress. This is my inference |
| Dropping image tokens during training | Made FID worse at 256 px, 18.20 to 21.61 ([PRX](https://huggingface.co/blog/Photoroom/prx-part2)) |
| Reward training | Flow-GRPO used 24 GPUs. It mostly sharpens what a model can already do ([study](https://arxiv.org/abs/2611.33316)) |
| One-step training with plain MeanFlow | On FLUX.1-lite, GenEval fell from 53.58 to 0.78 out of 100 at one step ([guide](https://arxiv.org/abs/2512.13006)) |
| Large language models as text encoder | MiniT2I, 10 times your size, found that they raised cost far more than quality ([MiniT2I](https://peppaking8.github.io/minit2i/)) |
| The Muon optimizer | Good results on large transformers, but I found no test on a U-Net |
| Prompt rewriting by a language model | It can add gender, age or ethnicity that the user did not ask for. Use a fixed template instead |

## The leading products improved control, text and price

You cannot use these models directly, but they show where the field is going. I separate independent tests, company claims and press reports.

**Independent results.** Artificial Analysis asks people to vote blind between images. These rows are from 31 December 2026 ([leaderboard](https://artificialanalysis.ai/image/leaderboard/text-to-image)).

| Model | Elo | Released | Price per 1,000 images |
|---|---|---|---|
| GPT Image 2.6 Sunburst (max) | 1265 | Nov 2026 | $210.72 |
| Nano Banana 3 | 1214 | Dec 2026 | $33.60 |
| MAI-Image-2.7 | 1206 | Nov 2026 | $34.82 |
| Qwen-Image-3.5 | 1190 | Dec 2026 | $12.00 |
| Ming-Image-0.2-Design ([best open model](https://artificialanalysis.ai/image/leaderboard/text-to-image/open-weights)) | 1094 | Nov 2026 | not checked |
| FLUX.1 [dev] (for reference) | 812 | Aug 2024 | $25.00 |

The other large voting site, Arena, puts GPT-Image-2.5 Sunburst first and tests different quality settings ([Arena](https://arena.ai/leaderboard/text-to-image)). Its scores use another scale, so do not mix the two.

Three independent findings stand out.

- **Readable text in images is close to solved on the standard test.** Several models score 96 to 99 on LongText-Bench English ([comparison](https://arxiv.org/html/2611.31358)).
- **Hard prompts are not solved.** In a test built to defeat top models, the best image model got only 17.1% of counting tasks fully right ([GenOlympiad](https://arxiv.org/html/2610.26850)).
- **Small open models caught up with older large ones.** Qwen-Image-2.1, with about 7B parameters, scores 1046. FLUX.2 [dev], with 32B, scores 1000 ([open-weights board](https://artificialanalysis.ai/image/leaderboard/text-to-image/open-weights)).

**Company claims, not independently tested.** Google says Nano Banana 3 can split an image into editable layers ([Google](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/)). OpenAI says GPT-Image-2.5 Flare has 50% lower delay than GPT-Image-2 ([OpenAI](https://openai.com/index/introducing-chatgpt-images-2-5/)). Black Forest Labs says its 5.6B FLUX 3 Image Klein produces native 4K images ([BFL](https://bfl.ai/blog/flux-3-image-klein)).

**Press reports only, not confirmed here.** Alibaba reportedly claims that Qwen-Image-3.5 can make more than 100 edits in a row without drift ([MarkTechPost](https://www.marktechpost.com/2026/12/30/alibaba-qwen-image-3-5-image-editing-model/)). FLUX 3.1 reportedly needs about 3 seconds for a one-megapixel image ([The Decoder](https://the-decoder.com/black-forest-labs-launches-flux-3-1-image-with-three-second-1-megapixel-edits-starting-at-0-015/)).

## What I could not find tested

**Your exact plan is unpublished, as far as I could find.** The nearest examples each differ in an important way.

| Example | Similar to you | Different from you |
|---|---|---|
| [MiniDog](https://arxiv.org/html/2610.18870) | 22M parameters, 26,000 images, one RTX 3090 for about 3 hours | Transformer, compressed images, trained with text from the start |
| [Pixel DiT](https://huggingface.co/trkmnu/pixel-dit) (self-reported; details not checked) | 64×64 pixels, frozen CLIP B/32, one GPU | About 58M parameters, pixel art, no quality scores published |
| [Chang et al.](https://arxiv.org/pdf/2403.16394) | Pixel-space U-Net at 32 to 64 px | 350M parameters, had text from the start |

Starting from a model trained without text does have support at larger scale. One model that was first trained on ImageNet classes reached FID 7.27 after 100,000 text steps. The same model trained from scratch reached 7.54 after 600,000 steps ([Berrada et al.](https://arxiv.org/pdf/2411.03177)). Those models had roughly 600M to 800M parameters.

These questions are still open:

- **Steps needed.** I found no report of how many steps a 24.5M model needs to learn text. Save checkpoints often, and stop when your tests stop improving.
- **Face scores.** I found no FID or CLIP score for text-only generation on FFHQ, at any size. Compare your model only with your own earlier versions.
- **CLIP score at 64×64.** General object tests show that CLIP becomes less reliable from about this size down ([LR0.FM](https://arxiv.org/pdf/2502.03950)). Use it only to compare your own checkpoints.
- **New papers.** Results from September to December 2026, including ENCORE's own correction method and DMA2, have no independent repeat that I could find. The basic solver scores in the ENCORE paper do not depend on its new method.

FFHQ also has rules. It is for non-commercial use, and it must not be used to develop or improve facial recognition ([FFHQ](https://github.com/NVlabs/ffhq-dataset)). Say this wherever you publish the model.

## Conclusion

For a large lab, one full training run can cost hundreds of thousands of dollars. Z-Image, with 6B parameters, cost about $630,000 ([Z-Image](https://arxiv.org/abs/2511.22699)). Yours cost about $2.50 and one night. Your old checkpoint is therefore a useful shortcut, not something you must protect at any price. If the first run shows that the captions work, the most informative second experiment may be a new model that has text and velocity prediction from step one. It would cost only a little more than the FFHQ run, and it would test whether fine-tuning helped at all.

The captions you prepare now will also outlast every model choice. The same cleaned, mixed-length captions work with CLIP or T5, with noise or velocity prediction, and with a U-Net or a transformer. That makes them the safest place to spend your time first.
