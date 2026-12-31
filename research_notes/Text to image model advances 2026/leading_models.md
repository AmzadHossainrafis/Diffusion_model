# Leading text-to-image models, January 2025 to December 2026

Research date: 2026-12-31. Evidence tags used on each finding:
- **[V]** = vendor's own page, opened and read (a claim by an interested party)
- **[I]** = independent or third-party measurement, opened and read
- **[S]** = secondary coverage, or seen only as a search-result summary; the page itself was not opened. Treat as weaker.

Coverage reaches the last week of December 2026 (Arena board dated 29 Dec 2026; Qwen-Image-3.5 coverage dated 30 Dec 2026).

## Which closed models lead at the end of 2026, and what did each release from 2025 to December 2026 improve?

### Takeaway
OpenAI's GPT Image 2.5/2.6 family is first on both major human-preference boards for text-to-image, but the boards disagree on which version is best. Microsoft (MAI-Image-2.7), Google (Nano Banana 3), Alibaba (Qwen-Image-3.5), Meta (Muse Image 2) and Black Forest Labs (FLUX 3.1) follow closely, several of them at a small fraction of OpenAI's top-quality price. Image editing is even closer: Microsoft, OpenAI, Alibaba and Google are nearly tied on Artificial Analysis.

### Cited Findings

**Text-to-image leaderboards (independent)**

Artificial Analysis AA-Image-T2I v2.1, read 2026-12-31 (page shows no snapshot date). Selected rows of 88. Elo, 95% CI; price is per 1,000 images at the listed setting. **[I]** — [Artificial Analysis T2I](https://artificialanalysis.ai/image/leaderboard/text-to-image)

| Rank | Model | Elo | Released | $/1k images |
|---|---|---|---|---|
| 1 | GPT Image 2.6 Sunburst (max) | 1265 ±13 | Nov 2026 | 210.72 |
| 2 | GPT Image 2.6 Flare (max) | 1229 ±11 | Nov 2026 | 210.72 |
| 3 | GPT Image 2.5 Sunburst (max) | 1229 ±10 | Sep 2026 | 210.72 |
| 4 | GPT Image 2.5 Flare (max) | 1214 ±10 | Sep 2026 | 210.72 |
| 5 | Nano Banana 3 | 1214 ±13 | Dec 2026 | 33.60 |
| 6 | MAI-Image-2.7 | 1206 ±12 | Nov 2026 | 34.82 |
| 7 | GPT Image 2 (high) | 1200 ±11 | Apr 2026 | 211.00 |
| 8 | Qwen-Image-3.5 | 1190 ±12 | Dec 2026 | 12.00 |
| 9 | Muse Image 2 (Meta) | 1186 ±15 | Dec 2026 | 10.00 |
| 10 | FLUX 3.1 Image (Fast) | 1185 ±12 | Dec 2026 | 15.00 |
| 11 | FLUX 3.1 Image (Quality) | 1183 ±12 | Dec 2026 | 30.00 |
| 12 | Kling Image 4.0 | 1178 ±11 | Nov 2026 | 63.00 |
| 13 | Nano Banana 2.1 | 1169 ±11 | Oct 2026 | 33.60 |
| 15 | Grok Imagine Image 2.0 | 1166 ±11 | Aug 2026 | 60.00 |
| 18 | Nano Banana 2 | 1146 ±10 | Feb 2026 | 67.00 |
| 19 | Seedream 5.5 | 1134 ±11 | Nov 2026 | 20.00 |
| 23 | Nano Banana Pro | 1118 ±10 | Nov 2025 | 134.00 |
| 25 | FLUX 3 Image | 1115 ±11 | Oct 2026 | 48.00 |
| 27 | Seedream 5.0 Pro | 1105 ±10 | Jul 2026 | 90.00 |
| 29 | Qwen-Image-3.0-Pro | 1093 ±11 | Jul 2026 | 40.00 |
| 38 | Krea 2 Large | 1035 ±9 | May 2026 | 60.00 |
| 40 | Seedream 4.5 | 1030 ±11 | Dec 2025 | 40.00 |
| 44 | Recraft V4.1 Utility | 1025 ±10 | May 2026 | 35.00 |
| 50 | FLUX.2 [max] | 1020 ±10 | Dec 2025 | 70.00 |
| 52 | Ideogram 4.5 (High) | 1018 ±13 | Sep 2026 | 100.00 |
| 67 | Nano Banana (Gemini 2.5 Flash Image) | 987 ±11 | Aug 2025 | 39.00 |
| 69 | Ideogram 4.6 (High) | 985 ±12 | Nov 2026 | 100.00 |
| 87 | FLUX.1 [dev] (reference point) | 812 ±24 | Aug 2024 | 25.00 |

Text-to-Image Arena (formerly LMArena), updated 29 Dec 2026, 91 models, 7,551,626 votes. **[I]** — [Arena T2I](https://arena.ai/leaderboard/text-to-image)
- 1 GPT-Image-2.5 Sunburst 1429; 2 GPT-Image-2.6 Sunburst (Medium) 1416; 3 GPT-Image-2.5 Flare 1399; 4 GPT-Image-2 (Medium) 1380; 5 GPT-Image-2.6 Flare (Medium) 1376; 6 MAI-Image-2.7 1374; 7 Muse Image 2 1365; 8 Qwen-Image-3.5 1338; 9 Nano Banana 3 1338; 10 MAI-Image-2.6 1329; 11 Grok Imagine Image 2.0 1317; 12 Nano Banana 2.1 1302; 13 Reve 2.1 1301; 14 Seedream 5.5 1293.
- Per-model vote counts and confidence intervals were not visible in the page text retrieved.

**Editing leaderboards (independent)**
- Artificial Analysis AA-Image-Editing v2.1: 1 MAI-Image-2.7 1219 (CI 1207–1231); 2 GPT Image 2.6 Sunburst (max) 1215; 3 GPT Image 2.5 Sunburst (max) 1207; 4 GPT Image 2.6 Flare (max) 1207; 5 Qwen-Image-3.5 1196; 6 GPT Image 2.5 Flare 1191; 7 Nano Banana 3 1190; 8 MAI-Image-2.7-Flash 1181; 9 Kling Image 4.0 1180; 10 FLUX 3.1 (Quality) 1167; 13 Krea 3 (Ultra) 1158; 15 Seedream 5.5 1153. **[I]** — [Artificial Analysis Editing](https://artificialanalysis.ai/image/leaderboard/editing)
- Arena Single-Image Edit (29 Dec 2026, 33,639,791 votes): 1 GPT-Image-2.5 Sunburst 1517; 2 GPT-Image-2.5 Flare 1485; 3 GPT-Image-2.6 Sunburst (Medium) 1481; 4 Qwen-Image-3.5 1481; 5 MAI-Image-2.7 1476; 6 Nano Banana 3 1470; 9 Muse Image 2 1451; 12 Seedream 5.5 1419; 15 Krea 3 Ultra 1411. **[I]** — [Arena Image Edit](https://arena.ai/leaderboard/image-edit)

**OpenAI: GPT Image**
- GPT Image 1: shown 25 Mar 2025 as "4o image generation", API 23 Apr 2025. GPT Image 1 Mini: 6 Oct 2025, 80% cheaper. GPT Image 1.5: 16 Dec 2025, claimed up to 4x faster, 20% cheaper image tokens, more precise edits. **[S]** — [Wikipedia: GPT Image](https://en.wikipedia.org/wiki/GPT_Image)
- GPT Image 2 / ChatGPT Images 2.0: 21 Apr 2026. Added a reasoning step before drawing ("thinking"), output up to 2K, aspect ratios 3:1 to 1:3, and dense text in more than a dozen scripts. Thinking was limited to paid plans at launch. **[S]** — [The New Stack](https://thenewstack.io/chatgpt-images-20-openai/), [Neurohive](https://neurohive.io/en/news/chatgpt-images-2-0-openai-launches-image-generation-model-with-reasoning-2k-resolution-and-multilingual-text/)
- GPT Image 2.5: OpenAI's page is dated 8 Sep 2026. Two API models: Flare (default, 50% lower latency than GPT-Image-2) and Sunburst (slower, tighter edit control). Claims: sharper detail, more natural lighting, better subject preservation, edits that change only what was asked, more stable multi-turn edits, better transparent backgrounds. No benchmark numbers published. **[V]** — [OpenAI](https://openai.com/index/introducing-chatgpt-images-2-5/)
- GPT Image 2.6: 4 Nov 2026. Adds animated GIFs, saved reference images, image markup and SVG export; Flare "in as little as six seconds". **[S]** — [OpenAI on X](https://x.com/OpenAI/status/2118124944928432327?lang=en), [OpenAI developer community](https://community.openai.com/t/images-upgraded-introducing-chatgpt-images-2-6/1412901). OpenAI's API guide confirms SVG, GIF, markup-guided edits and a low/medium/high complexity setting. **[V]** — [OpenAI image guide](https://developers.openai.com/api/docs/guides/image-generation)
- Size limits in the API guide: each edge a multiple of 16 and at most 3840 px, aspect ratio 1:3 to 3:1, total 655,360 to 8,294,400 pixels (4K). For GPT-Image-2.5, sizes above 2560x1440 are labelled experimental. **[V]** — [OpenAI image guide](https://developers.openai.com/api/docs/guides/image-generation)
- Price: $30 per million output tokens. A 1024x1024 image with GPT-Image-2.6 costs about $0.025 (low), $0.053 (high), $0.211 (max). Complex prompts "may take up to 2 minutes". **[V]** — [OpenAI image guide](https://developers.openai.com/api/docs/guides/image-generation)

**Google: Nano Banana (Gemini image) and Imagen**
- Nano Banana Pro (Gemini 3 Pro Image): 20 Nov 2025. Up to 4K, legible multilingual text, up to 14 input images with resemblance kept for up to 5 people; $0.139 per 1080p/2K image and $0.24 per 4K image. **[S]** — [Google blog](https://blog.google/technology/ai/nano-banana-pro/?hl=ar), [TechCrunch](https://techcrunch.com/2025/11/20/google-releases-nano-banana-pro-its-latest-image-generation-model/?rand=8808)
- Nano Banana 2 (Gemini 3.1 Flash Image): 26 Feb 2026. Brought Pro-style world knowledge and web-image-search grounding to Flash speed; outputs 512, 1K, 2K, 4K. **[S]** — [Google blog](https://blog.google/innovation-and-ai/technology/ai/nano-banana-2/), [Gemini API docs](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-image)
- Nano Banana 2.1: 6 Oct 2026. Mask-based editing, better multi-edit subject consistency, up to 14 references (4 characters, 10 objects), selectable thinking levels, output-token price cut from $60 to $30 per million. **[S]** — [TechRepublic](https://www.techrepublic.com/article/news-google-nano-banana-2-1-image-editing-pricing/), [Decrypt](https://decrypt.co/380257/google-launches-nano-banana-2-1)
- Nano Banana 3: 8 Dec 2026. Object isolation, splitting an image into background/object/text layers with hidden areas filled in, recolour by hex code, restyle text by font name, transparent backgrounds, editable SVG, better multi-turn and subject consistency. Native output is 1K and 2K; 4K and 8K are upscaled. No benchmarks given. **[V]** — [Google blog](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/)
- Nano Banana 3 price: $0.0336 at 1K, $0.0504 at 2K, $0.113 at 4K, $0.3402 at 8K. **[S]** — [i10x](https://i10x.ai/news/nano-banana-3-launch-gemini-api-pricing-8k-layers-availability). The 1K price matches the $33.60 per 1,000 listed by [Artificial Analysis](https://artificialanalysis.ai/image/leaderboard/text-to-image). **[I]**
- Imagen has been retired: Google's API page says it is shut down, and the Firebase guide gives 17 Aug 2026 and points users to Nano Banana models. **[S]** — [Gemini API Imagen page](https://ai.google.dev/gemini-api/docs/imagen.md.txt), [Firebase migration guide](https://firebase.google.com/docs/ai-logic/imagen-models-migration)

**Microsoft: MAI-Image**
- MAI-Image-2.7 and 2.7 Flash: launched 17 Nov 2026 for generation and editing (an editing-only preview came in late October); about $35 and $10 per 1,000 images. Microsoft claimed first place on Artificial Analysis editing at launch. **[S]** — [Lapaas Voice](https://lapaasvoice.com/microsoft-launches-mai-image-2-7-ai-model-claims-top-image-editing-performance-at-one-fifth-the-cost/), [Magica](https://magica.com/news/microsoft-mai-image-2-7-preview-rankings). It still holds that spot, but its interval overlaps with GPT Image 2.6 Sunburst. **[I]** — [Artificial Analysis Editing](https://artificialanalysis.ai/image/leaderboard/editing)

**Black Forest Labs: FLUX (closed tiers)**
- FLUX.1 Kontext (in-context editing) was announced 29 May 2025. **[S]** — [Wikipedia: Flux](https://en.wikipedia.org/wiki/Flux_(text-to-image_model))
- FLUX.2 [pro]/[flex]: 25 Nov 2025. Up to 4 MP, up to 10 reference images, better typography, infographics and photorealism. **[V]** — [BFL FLUX.2](https://bfl.ai/blog/flux-2)
- FLUX 3: announced 23 Jul 2026 as a proprietary model trained jointly on images, video and audio. **[S]** — [Wikipedia: Flux](https://en.wikipedia.org/wiki/Flux_(text-to-image_model))
- FLUX 3.1 Image: 3 Dec 2026. BFL claims about 3 s for a 1 MP image or edit, up to 16 MP in under 15 s, masking, exact colour codes and bounding boxes; $0.015 (fast) or $0.03 (quality) per 1 MP image; 14 places above FLUX 3 Image in outside rankings and ahead of Nano Banana 2.1. The article found no independent speed test. **[S]** — [The Decoder](https://the-decoder.com/black-forest-labs-launches-flux-3-1-image-with-three-second-1-megapixel-edits-starting-at-0-015/)

**Alibaba: Qwen-Image (closed since 2.0, except 2.1)**
- Qwen-Image-2.0: 10 Feb 2026. Native 2K, 1,000-token prompts, one model for generation and editing. **[V]** — [Qwen-Image GitHub](https://github.com/QwenLM/Qwen-Image)
- Qwen-Image-3.0: 21 Jul 2026. Prompts up to 4,500 tokens, claimed legible 10-pixel text, LaTeX, 12 languages. Shipped without weights, benchmarks or a technical report. **[S]** — [The Decoder](https://the-decoder.com/alibabas-qwen-image-3-0-renders-full-infographic-grids-and-readable-ten-pixel-text-in-a-single-pass/), [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/qwen-image-3-0-4-5k-token-prompts-no-benchmarks-no-weights/)
- Qwen-Image-3.5: 30 Dec 2026 (already on Arena on 29 Dec). Claims more than 100 consecutive edits without drift, 10 references, native transparency; $0.012 per 1K and $0.024 per 2K image. No weights or parameter count. **[S]** — [MarkTechPost](https://www.marktechpost.com/2026/12/30/alibaba-qwen-image-3-5-image-editing-model/), [The Decoder](https://the-decoder.com/alibaba-says-qwen-image-3-5-can-preserve-image-details-through-hundreds-of-edits/)

**ByteDance: Seedream**
- Seedream 4.0: 9 Sep 2025. Maximum output raised from 2K to 4K; generation and editing merged; claimed over 10x faster inference than 3.0; about a dozen references. Seedream 4.5 is described in the same technical report as a scaled-up version. **[S]** — [ByteDance Seed](https://seed.bytedance.com/en/blog/seedream-4-0-officially-released-beyond-drawing-into-imagination), [arXiv 2509.20427](https://arxiv.org/html/2509.20427v2)
- Seedream 5.5: announced 9 Nov 2026. 100-round editing demonstration, native transparency, cleaner small text, claimed 40% faster and 60% cheaper. No official resolution ceiling found. **[S]** — [Lapaas Voice](https://lapaasvoice.com/bytedances-seedream-5-5-image-model-debuts-generation-40-faster-api-costs-fall-by-60/), [CometAPI](https://www.cometapi.com/models/doubao/seedream-5-5/)

**Midjourney, Meta, Ideogram, Recraft**
- Midjourney: V7 alpha 4 Apr 2025; V8 alpha 17 Mar 2026; V8.1 alpha 14 Apr 2026; V8.2 24 Jul 2026; V9 9 Dec 2026, with live previews, a 4K upscaler, a new edit model, better typography and a thinking mode. **[S]** — [Wikipedia: Midjourney](https://en.wikipedia.org/wiki/Midjourney). V9's 4K is an upscale to 4096 px, not native generation. **[S]** — [AlphaSignal](https://alphasignal.ai/news/midjourney-v9-ships-4k-upscaling-live-previews-and-thinking-mode)
- Meta Muse Image: 7 Jul 2026; Muse Image 2: 16 Dec 2026, median $0.01 per image; Meta published no benchmarks for it. **[S]** — [Meta](https://ai.meta.com/blog/introducing-muse-image-muse-video-msl/), [Crypto Briefing](https://cryptobriefing.com/meta-muse-image-2-arena-rankings-cost/)
- Ideogram 4.5 targets multi-turn editing without accumulated artifacts, native 2K, $0.008 to $0.22 per image. **[S]** — [Recraft blog on Ideogram 4.5](https://www.recraft.ai/blog/ideogram-4-5-is-coming-to-recraft-studio). On Artificial Analysis the later Ideogram 4.6 (High) scores 985, below 4.5 (High) at 1018. **[I]** — [Artificial Analysis T2I](https://artificialanalysis.ai/image/leaderboard/text-to-image)
- Recraft V4 (Feb 2026) and V4.1 (14 May 2026) produce editable vector (SVG) output; V4.1 improved people, backgrounds, gradients and typography. **[S]** — [Recraft docs](https://www.recraft.ai/docs/recraft-models/recraft-V4-1), [invideo](https://invideo.io/blog/recraft-ai-image-generator/)

### Inferences
- "Best model" depends on the board and the quality setting. Artificial Analysis tests GPT Image 2.6 at **max** and ranks it first; Arena tests it at **Medium** and ranks it below 2.5 Sunburst. This does not show that 2.6 is a regression.
- Price-performance changed more than the top score in late 2026: Muse Image 2, Qwen-Image-3.5 and FLUX 3.1 Fast sit within about 80 Elo of the leader at roughly 1/14 to 1/21 of its listed price.
- If the Artificial Analysis scale uses the usual 400-point Elo formula (its page says only "Elo scale"), 1265 versus FLUX.1 [dev] at 812 means the leader would be preferred about 93% of the time.
- The direction of late-2026 releases is editing control (layers, masks, transparency, SVG, 100-round stability) more than raw image quality.

### Gaps
- Midjourney does not appear in the Artificial Analysis table or in the visible Arena top 15, so I have no independent ranking for V8 or V9.
- No vendor in this group publishes parameter counts for its closed flagship; none were found.
- Arena exposed only its top 15 rows, without vote counts per model.
- The exact Seedream 4.5, 5.0 and 5.0 Pro release days were not confirmed from ByteDance pages (Artificial Analysis lists Dec 2025, Feb 2026 for 5.0 Lite, and Jul 2026).

## Which open-weight models lead, with architecture type, parameter count, text encoder and licence?

### Takeaway
Ming-Image-0.2-Design (6B, MIT) leads open-weight text-to-image on Artificial Analysis, ahead of MiniMax H3-Image (33.1B). The strongest open models of late 2026 are often small (about 5B to 9B) and use a vision-language model as text encoder, but most have licences that restrict commercial use. The best open model is still below the closed leader of November 2025.

### Cited Findings

**Open-weight ranking** (Artificial Analysis v2.1, read 2026-12-31): Ming-Image-0.2-Design 1094 ±12; H3-Image 1064 ±13; Qwen-Image-2.1 1046 ±11; FLUX 3 Image Klein 1037 ±11; Fibo 2.0 1036 ±11; Ideogram 4.0 (Quality) 1024 ±9; Ming-Image-0.1-Design 1003; FLUX.2 [dev] 1000 (anchor); Cosmos3-Super-Text2Image 986 (997 in agentic mode); HiDream-O1-Image 979; Z-Image Turbo 935; FLUX.2 [klein] 9B 929; Qwen-Image (Aug 2025) 910; FLUX.2 [klein] 4B 835; FLUX.1 [dev] 812. Ranks 3 to 5 are a statistical tie. **[I]** — [Artificial Analysis open weights](https://artificialanalysis.ai/image/leaderboard/text-to-image/open-weights)
- Arena names a different top open model, Qwen-Image-2.1. **[I]** — [Arena T2I](https://arena.ai/leaderboard/text-to-image)
- For editing, H3-Image (1131, rank 22) is the only open-weight model in the Artificial Analysis top 30. **[I]** — [Artificial Analysis Editing](https://artificialanalysis.ai/image/leaderboard/editing)

**Specifications**

| Model | Released | Generator size and type | Text encoder | Max native size | Licence | Source |
|---|---|---|---|---|---|---|
| Ming-Image-0.2-Design (inclusionAI / Ant) | Nov 2026 | 6B DiT, 12 steps, CFG 1.0 | Not stated on card (one review says a 17B Ming VLM **[S]**) | 2048x2048 default | MIT | [HF card](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) **[V]**, [review](https://aireiter.com/blog/ming-image-0-2-design-review) **[S]** |
| MiniMax H3-Image | 10 Nov 2026 | 33.1B dense single-stream transformer, 50 layers | Qwen3-VL (66.7 GB, from MiniMax-H3) | About 16 MP (range 4 to 20 MP); 16 references | Community licence; see below | [GitHub](https://github.com/MiniMax-AI/MiniMax-H3-Image), [LICENSE](https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3-Image/main/LICENSE) **[V]** |
| Qwen-Image-2.1 (Turbo: 9 Oct 2026, 8 steps) | 20 Sep 2026 | About 7B single-stream DiT, 32 layers, flow matching | Qwen3-VL 8B | Native 2K; RGBA; 10 references | Qwen Research License | [GitHub](https://github.com/QwenLM/Qwen-Image-2.1) **[V]** |
| FLUX 3 Image Klein | 15 Oct 2026 | 5.6B; base and step-distilled | Not stated | Native 4K; 10 references | FLUX Kommunity: free commercial use under $5M annual revenue | [BFL](https://bfl.ai/blog/flux-3-image-klein) **[V]** |
| Fibo 2.0 (Bria) | Oct 2026 (18 to 20 Oct, sources differ) | 8B | Not found | Not found | CC BY-NC 4.0; trained only on licensed images, per Bria | [AlphaSignal](https://alphasignal.ai/news/bria-s-fibo-2-0-beats-33-closed-models-with-one-8b-open-checkpoint), [Digital Applied](https://www.digitalapplied.com/blog/bria-fibo-2-image-control-commercial-licence) **[S]** |
| MOSS-Image | 16 Oct 2026 | 5B DiT | Qwen3.5 9B, FLUX.2 VAE **[S]** | Not found | Apache 2.0 | [HF card](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) **[S]** |
| Krea 2 (Raw, Turbo) | 22 to 23 Jun 2026 | About 12B DiT | Qwen3-VL (4B, one source) | Not found | Krea 2 Community License; reported commercial limits conflict | [ComfyUI wiki](https://comfyui-wiki.com/en/news/2026-06-22-krea-2-open-source-text-to-image), [howmuchtorunai](https://howmuchtorunai.com/models/krea-2) **[S]** |
| Ideogram 4.0 | 3 Jun 2026 | 9.3B single-stream DiT, 34 layers, trained from scratch on JSON captions | Qwen3-VL-8B-Instruct (13 layers' hidden states) | 256 to 2048 px per side | Ideogram 4 Non-Commercial | [Ideogram](https://ideogram.ai/blog/ideogram-4.0/), [HF card](https://huggingface.co/ideogram-ai/ideogram-4-fp8) **[V]** |
| HiDream-O1-Image | 8 May 2026 | 8B pixel-space unified transformer; no VAE, no separate text encoder (a 200B+ Pro version is not released) | None (shared token space) | 2048x2048 | MIT | [HF card](https://huggingface.co/HiDream-ai/HiDream-O1-Image) **[V]** |
| ERNIE-Image (Baidu) | May 2026 (report) | 8B single-stream DiT | Not found | Not found | Apache 2.0 per one guide, unconfirmed | [arXiv 2605.25347](https://arxiv.org/html/2605.25347v1) **[S]** |
| SenseNova-U1.5-8B-MoT | Sep 2026 | About 8B generation path, about 18B in total | Unified model | Not found | Apache 2.0 | [HF card](https://huggingface.co/sensenova/SenseNova-U1.5-8B-MoT) **[S]** |
| Boogu-Image-0.1 | Jul 2026 (paper) | 10B | Not found | Not found | Apache 2.0 | [arXiv 2607.13125](https://arxiv.org/pdf/2607.13125) **[S]** |
| i1 | Jun 2026 | 3B diffusion model; public training data; model, code and data released | Not found | Not found | Not found | [arXiv 2606.11289](https://arxiv.org/html/2606.11289v1) **[S]** |
| FLUX.2 [dev] | 25 Nov 2025 | 32B rectified-flow transformer | Mistral-3 24B VLM | 4 MP; 10 references | Commercial use needs a separate licence | [BFL](https://bfl.ai/blog/flux-2) **[V]** |
| FLUX.2 [klein] 4B / 9B | Jan 2026 | 4B / 9B distilled | Not checked | Not checked | 4B Apache 2.0; 9B non-commercial | [Wikipedia: Flux](https://en.wikipedia.org/wiki/Flux_(text-to-image_model)) **[S]** |
| Z-Image / Turbo (Alibaba) | 27 Nov 2025 (paper) | 6B single-stream DiT; trained for about $630K | Not on abstract page | Not on abstract page | Not on abstract page | [arXiv 2511.22699](https://arxiv.org/abs/2511.22699) **[V]** |
| HunyuanImage 3.0 (Tencent) | 28 Sep 2025 | 80B+ mixture-of-experts, about 13B active; autoregressive multimodal framework on Hunyuan-A13B | Native (LLM backbone) | Not checked | Tencent Hunyuan Community | [arXiv 2509.23951](https://arxiv.org/html/2509.23951v1), [HF card](https://huggingface.co/tencent/HunyuanImage-3.0) **[S]** |
| Qwen-Image / 2512 | 4 Aug 2025 / 31 Dec 2025 | 20B MMDiT | README points to Qwen2.5-VL | About 1.3K to 1.7K px examples | Apache 2.0 | [GitHub](https://github.com/QwenLM/Qwen-Image) **[V]** |
| SANA 1.5 (NVIDIA) | Jan 2025 (paper) | 1.6B and 4.8B linear DiT | Gemma2-2B-IT | 1024 px checkpoint | NVIDIA licence for weights; Apache 2.0 code | [arXiv 2501.18427](https://arxiv.org/html/2501.18427v4), [HF card](https://huggingface.co/Efficient-Large-Model/SANA1.5_1.6B_1024px) **[S]** |
| Lumina-Image 2.0 | Mar 2025 (paper) | 2.6B unified DiT | Gemma | Not checked | Not found | [arXiv 2503.21758](https://arxiv.org/html/2503.21758v1) **[S]** |

- H3-Image's licence excludes the EU, UK, South Korea and the United States. It needs written authorisation above $1M annual revenue or for any hosted service, and products must show the model name. **[V]** — [LICENSE](https://raw.githubusercontent.com/MiniMax-AI/MiniMax-H3-Image/main/LICENSE)
- H3-Image does not support mask inpainting, transparency, user seeds or negative prompts, and needs about 135 GB of files. **[V]** — [GitHub](https://github.com/MiniMax-AI/MiniMax-H3-Image)
- FLUX 3 Image Klein: BFL claims +91 Elo over FLUX.2 [klein] 9B with 38% fewer parameters, and first place among open-weight models in its **internal** tests. **[V]** — [BFL](https://bfl.ai/blog/flux-3-image-klein). Artificial Analysis supports the first claim (1037 vs 929, +108) but not the second: it places Klein behind Ming-Image-0.2 and H3-Image. **[I]** — [Artificial Analysis open weights](https://artificialanalysis.ai/image/leaderboard/text-to-image/open-weights)
- FLUX 3 Image Klein speed: 0.55 s on a GB300 and 8.9 s on an RTX 4070 (distilled, 1 MP); the INT8 build runs on GPUs with 8 GB of VRAM. **[V]** — [BFL](https://bfl.ai/blog/flux-3-image-klein)
- HunyuanImage 3.5 Preview (22 Sep 2026) is hosted only; no weights, parameter count or report were found. **[S]** — [CellCog](https://cellcog.ai/blog/hy-image-3-5-preview/). It scores 971 on Artificial Analysis. **[I]** — [Artificial Analysis T2I](https://artificialanalysis.ai/image/leaderboard/text-to-image)
- Stability AI: Stable Diffusion 3.5 still appears to be its flagship. Blog posts claiming an April 2026 "Stable Diffusion 4" conflict with a source saying no SD4 weights had shipped as of October 2026. **[S]** — [innFactory](https://innfactory.ai/en/ai-models/stability-stablelm/), [CGAI blog (the conflicting claim)](https://blog.thecgaigroup.com/stable-diffusion-4-flux-2-open-weight-image-ai-enterprise)

### Inferences
- Open models trail closed ones by more than a year on this board: the best open model (1094, CI 1082–1106) is below Nano Banana Pro from November 2025 (1118, CI 1108–1128). On a 400-point Elo scale the current leader (1265) would beat it about 73% of the time.
- Smaller generators caught up with much larger ones: 5.6B to 7B models from late 2026 outscore the 32B FLUX.2 [dev] and 20B Qwen-Image. The saving is partly moved elsewhere, because these pipelines also load a large text encoder (8B for Qwen-Image-2.1).
- Licence matters as much as rank. Of the top six, only Ming-Image-0.2-Design has a standard permissive licence. Other permissive options are HiDream-O1-Image (MIT), and MOSS-Image, Qwen-Image/2512, SenseNova-U1.5, Boogu-Image and FLUX.2 [klein] 4B (all Apache 2.0).
- Alibaba moved from Apache 2.0 (2025) to closed or research-only releases (2026).

### Gaps
- OmniGen2 and BAGEL: my searches returned no primary page, so parameters and licences are not given. I found no newer 2026 release from those families, or from SANA and Lumina, but did not search each one exhaustively.
- Whether Qwen-Image-2.0's weights were ever released: sources conflict.
- H3-Image's exact text-encoder parameter count was not found (only its 66.7 GB size).

## What are the main capability improvements, and what evidence supports each one?

### Takeaway
Text rendering, editing consistency and preference-rated quality have the strongest independent support. World knowledge and reasoning improved clearly, mostly through built-in "thinking", search and better text encoders. Many "4K/8K" claims are upscaling, and "100 edits without drift" rests on vendor statements.

### Cited Findings

**Overall visual quality and photorealism**
- On one independent board, scores rose from FLUX.1 [dev] 812 (Aug 2024) to Nano Banana 987 (Aug 2025), Nano Banana Pro 1118 (Nov 2025), GPT Image 2 1200 (Apr 2026) and GPT Image 2.6 Sunburst 1265 (Nov 2026). **[I]** — [Artificial Analysis T2I](https://artificialanalysis.ai/image/leaderboard/text-to-image)

**Prompt following**
- Human-judged GenEval 2 skill scores show the generational change from SDXL to Qwen-Image to Gemini 2.5 Flash Image: attributes 42.4 / 85.6 / 91.4; count 28.7 / 70.3 / 70.1; position 16.0 / 60.2 / 70.2; verbs 28.9 / 71.1 / 86.7. **[I]** — [GenEval 2](https://arxiv.org/html/2512.16853)
- On the much harder GenOlympiad prompts, strict scores rose from GPT-Image-1 5.2 to GPT-Image-1.5 6.0, GPT-Image-2 10.2 and GPT-Image-2.5 14.9. **[I]** — [GenOlympiad](https://arxiv.org/html/2610.26850)

**Text rendering**
- LongText-Bench English scores are close to the ceiling: Seedream 4.5 98.9, Qwen-Image 3.0 98.2, Nano Banana 2 98.0, HiDream-O1-Image 97.9, GPT Image 2 96.0, Qwen-Image 94.3 (collected in an NVIDIA paper). **[I]** — [arXiv 2611.31358](https://arxiv.org/html/2611.31358)
- Chinese text improved sharply: GPT Image 1 [High] scored 0.619 on LongText-Bench Chinese **[S]** — [ERNIE-Image report](https://arxiv.org/html/2605.25347v1); GPT Image 2 scores 0.961 **[V, HiDream table]** — [HiDream-O1 card](https://huggingface.co/HiDream-ai/HiDream-O1-Image)
- On adversarially hard text prompts it is not solved: Nano Banana Pro 41.5 strict, GPT-Image-2.5 30.4. **[I]** — [GenOlympiad](https://arxiv.org/html/2610.26850)

**Editing and multi-image references**
- Reference limits: 10 images for FLUX.2, FLUX 3 Klein and Qwen-Image-2.1; 14 for Nano Banana Pro and 2.1; 16 for H3-Image. — [BFL FLUX.2](https://bfl.ai/blog/flux-2) **[V]**, [BFL Klein](https://bfl.ai/blog/flux-3-image-klein) **[V]**, [Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1) **[V]**, [TechRepublic](https://www.techrepublic.com/article/news-google-nano-banana-2-1-image-editing-pricing/) **[S]**, [H3-Image](https://github.com/MiniMax-AI/MiniMax-H3-Image) **[V]**
- Independent editing scores rose from Nano Banana Pro 1114 (Nov 2025) to GPT Image 2 1150 (Apr 2026) and MAI-Image-2.7 1219 (Nov 2026). **[I]** — [Artificial Analysis Editing](https://artificialanalysis.ai/image/leaderboard/editing)
- "100-round" editing (Qwen-Image-3.5, Seedream 5.5) is a vendor demonstration; one reviewer notes it is not a guaranteed limit. **[S]** — [MarkTechPost](https://www.marktechpost.com/2026/12/30/alibaba-qwen-image-3-5-image-editing-model/), [CometAPI](https://www.cometapi.com/models/doubao/seedream-5-5/)
- Native transparency, layers and SVG arrived in 2026: Qwen-Image-2.1 (RGBA VAE), GPT Image 2.6 (SVG), Nano Banana 3 (layers, SVG). **[V]** — [Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1), [OpenAI guide](https://developers.openai.com/api/docs/guides/image-generation), [Google](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/)

**Native 2K and 4K**
- Vendors claiming native high resolution: H3-Image about 16 MP, FLUX 3 Image Klein 4K, Qwen-Image-2.1 2K. **[V]** — [H3-Image](https://github.com/MiniMax-AI/MiniMax-H3-Image), [BFL](https://bfl.ai/blog/flux-3-image-klein), [Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1)
- Upscaled, not native: Nano Banana 3 at 4K and 8K. **[V]** — [Google](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/). Midjourney V9 at 4K. **[S]** — [AlphaSignal](https://alphasignal.ai/news/midjourney-v9-ships-4k-upscaling-live-previews-and-thinking-mode)
- Research on very large outputs still reports structural artifacts, repeated content and lost fine detail. **[S]** — [PixVerve, arXiv 2605.20147](https://arxiv.org/html/2605.20147)

**World knowledge and reasoning**
- WISE Verified: Nano Banana Pro 87.6, Qwen-Image 2.0 79.5, FLUX.2 [dev] 56.5, Qwen-Image 51.0, Z-Image 45.3. The same paper lifts its own image model from 46.3 to 88.6 by adding an agentic language model. **[I for others, V for its own model]** — [arXiv 2611.31358](https://arxiv.org/html/2611.31358)
- Rewriting prompts with a strong language model raised GPT-Image-2.5 from 14.9 to 33.0 strict on GenOlympiad; a weaker rewriter gave almost nothing (15.1). **[I]** — [GenOlympiad](https://arxiv.org/html/2610.26850)

**Speed and cost**
- Vendor speed claims: GPT-Image-2.5 Flare 50% lower latency than GPT-Image-2 **[V]** — [OpenAI](https://openai.com/index/introducing-chatgpt-images-2-5/); FLUX 3.1 about 3 s per 1 MP **[S]** — [The Decoder](https://the-decoder.com/black-forest-labs-launches-flux-3-1-image-with-three-second-1-megapixel-edits-starting-at-0-015/); Z-Image-Turbo under 1 s on an H800 and under 16 GB VRAM **[V]** — [arXiv 2511.22699](https://arxiv.org/abs/2511.22699)
- Google's list price per 1,000 images fell from $134.00 (Nano Banana Pro, Nov 2025) to $33.60 (Nano Banana 3, Dec 2026) while Elo rose from 1118 to 1214. Like for like within the Flash line, Nano Banana 2 (Feb 2026) was $67.00. **[I]** — [Artificial Analysis T2I](https://artificialanalysis.ai/image/leaderboard/text-to-image)

### Inferences
- Reasoning gains come largely from the language model around the image generator, not only from the generator. The prompt-rewriting and agentic results above are the clearest evidence.
- LongText-Bench no longer separates leading models, so text-rendering claims now need harder tests.
- For open models, "with prompt enhancer" and "without" scores should not be mixed.

### Gaps
- No independent latency comparison of the December 2026 models was found.
- No independent test of the 100-round editing claims was found.
- No independent benchmark comparing native-4K output across commercial models was found.

## How are the models compared today, and what are the known weaknesses of these benchmarks?

### Takeaway
Blind human voting (Arena, Artificial Analysis) is the main yardstick; automated benchmarks fill in specific skills. Older automated benchmarks such as GenEval and DPG-Bench are saturated and no longer agree with human preference, and the arenas have their own biases.

### Cited Findings

**How the arenas work**
- Artificial Analysis v2.1: about 2,000 prompts over ten use cases and nine capabilities, refreshed monthly; a paid panel votes blind; one image per prompt, 1:1, viewed at 1024x1024; Bradley-Terry fit; FLUX.2 [dev] fixed at 1000; public votes excluded. **[I]** — [AA methodology](https://artificialanalysis.ai/image/methodology)
- Arena changed its method during the year: since 26 Oct 2026, image battles in Agent Mode also count towards its image leaderboards. **[I]** — [Arena changelog](https://arena.ai/company/leaderboard-changelog?date=2026-12-14)

**Weaknesses of the arenas**
- Raters score attractive faces higher, and simulated Elo rankings show this can lift synthetic attractive faces above real, unattractive ones; attractiveness was the strongest correlate of score in four of five preference models. The abstract page gives no effect size. **[I]** — [arXiv 2610.28195](https://arxiv.org/abs/2610.28195)
- Anonymity is weak: models can be identified from their images far more easily than in text arenas, which opens the door to vote manipulation. **[S]** — [CVPR 2026 paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Naseh_When_Anonymity_Breaks_Identifying_Models_Behind_Text-to-Image_Leaderboards_CVPR_2026_paper.pdf), [arXiv 2601.09647](https://arxiv.org/pdf/2601.09647)
- Artificial Analysis notes that its intervals treat votes as independent. Its 1024x1024 viewing size cannot reveal 4K differences (the second sentence is my reading of the method). **[I]** — [AA methodology](https://artificialanalysis.ai/image/methodology)

**Automated benchmark scores**

Same-paper comparison from the WeLM-Image report (all models run by one team; the authors are a competitor). **[I]** — [arXiv 2611.07392](https://arxiv.org/html/2611.07392)

| Model | GenEval | DPG | OneIG | LongText | Qwen-Image-Bench |
|---|---|---|---|---|---|
| GPT-Image-2 | 0.886 | 0.8709 | 0.515 | 0.972 | 63.2 |
| Nano Banana Pro | 0.781 | 0.8684 | 0.568 | 0.914 | 59.8 |
| Qwen-Image-3.0 | 0.857 | 0.8656 | 0.549 | 0.980 | 61.7 |
| Seedream 5.0 Pro | 0.864 | 0.8732 | 0.532 | 0.947 | 59.6 |
| FLUX.2 [dev] | 0.853 | 0.8750 | 0.531 | 0.851 | 53.0 |
| Qwen-Image (2025) | 0.871 | 0.8881 | 0.530 | 0.934 | 46.3 |
| Qwen-Image-2512 | 0.747 | 0.8705 | 0.521 | 0.954 | 49.4 |
| HiDream-O1-Image | 0.881 | 0.8827 | 0.504 | 0.965 | 44.8 |

- **GenEval:** its automatic score differs from human judgment by up to 17.7 points (Gemini 2.5 Flash Image: 75.4 automatic vs 93.1 human). With prompt rewriting, leading 2024–25 models already reach at least 94.8% by human judgment, so it is saturated. **[I]** — [GenEval 2](https://arxiv.org/html/2512.16853)
- **GenEval 2** (Meta FAIR, Dec 2025): 800 prompts with 3 to 10 elements each. The best model gets every element right in only 35.8% of prompts (Qwen-Image with rewriting). Its Soft-TIFA scorer reaches 94.5% AUROC against humans. Limits: templated prompts, one annotator per image, and future drift is reduced but not removed. **[I]** — [GenEval 2](https://arxiv.org/html/2512.16853)
- **OneIG-EN** (NVIDIA paper): Nano Banana Pro 58.3, Nano Banana 2 57.8, Seedream 4.5 57.6, Qwen-Image 3.0 56.3, Seedream 5.0 Pro 55.3, Z-Image 54.6, Qwen-Image 53.9, GPT Image 2 51.6. **[I]** — [arXiv 2611.31358](https://arxiv.org/html/2611.31358)
- **WISE:** 1,000 knowledge prompts in 25 subdomains. A "Verified" version now exists with a different judge model, so old and new WISE scores should not be mixed. **[S]** — [WISE](https://arxiv.org/html/2503.07265v3), [RS-Gen](https://arxiv.org/pdf/2606.23221)
- **Qwen-Image-Bench** (May 2026, published under Alibaba's Qwen name): 1,000 prompts, 18 models, rank correlation with humans about 0.9. GPT Image 2 leads (64.7 on Chinese prompts), then Nano Banana 2 (59.8), GPT Image 1.5 (59.7), Nano Banana Pro (59.5), Qwen Image 2.0 Pro (57.8). It criticises older suites for saturation, short prompts and reliance on one judge model. **[V for Qwen's own models]** — [arXiv 2605.28091](https://arxiv.org/html/2605.28091)
- **GenOlympiad** (Oct 2026): 801 deliberately hard tasks, 25 systems, 95.3% agreement with human majority. Strict overall: Nano Banana Pro 23.9, Seedream 5.0 Pro 15.1, GPT-Image-2.5 14.9, Nano Banana 2 12.4, GPT-Image-2 10.2, FLUX.2 [dev] 3.5. Because prompts were chosen to defeat frontier models, scores say little about ordinary prompts. **[I]** — [GenOlympiad](https://arxiv.org/html/2610.26850)

### Inferences
- Automated scores and human preference have come apart. GPT-Image-2 scores below the 2025 Qwen-Image on DPG-Bench and OneIG in the same paper, yet leads it by 290 Elo on Artificial Analysis (1200 vs 910, about an 84% expected win rate).
- GenEval ranks Qwen-Image-2512 (0.747) far below the older Qwen-Image (0.871), although Qwen-Image-Bench ranks the newer model higher. GenEval should not be used to rank 2026 models.
- Differences under about 20 Elo between neighbours are usually inside the confidence intervals.
- Arena and Artificial Analysis scores use different scales and must not be compared directly.

### Gaps
- No GenEval 2 results for the late-2026 closed models were found.
- No paper tests GPT Image 2.6, Nano Banana 3, MAI-Image-2.7 or Qwen-Image-3.5 on automated benchmarks yet; most are under two months old.
- Vote totals per model on Arena were not available.

## What still does not work well?

### Takeaway
Counting, spatial layout, physical logic and anatomy remain weak even in leading models once prompts get complex. Bias and memorisation persist, evidence on the newest closed models is thin, and copyright and labelling rules moved forward in 2026 without settling the main training question.

### Cited Findings

**Counting, spatial relations, layout**
- GenOlympiad strict scores for the best T2I model, Nano Banana Pro: quantity 17.1, spatial/3D 11.2, world knowledge 10.5, physical consistency 13.1. GPT-Image-2.5: 13.2, 18.4, 6.8, 8.1. **[I]** — [GenOlympiad](https://arxiv.org/html/2610.26850)
- Even on simpler GenEval 2 prompts, the best 2025 models reach only about 70% on both count and position. **[I]** — [GenEval 2](https://arxiv.org/html/2512.16853)
- In a small independent study of 48 hard prompts, miscounting was the most common missed request for Nano Banana Pro (9) and FLUX.2 (8), and garbled text was the most common active error for all four models tested. **[I]** — [arXiv 2608.14976](https://arxiv.org/html/2608.14976v1)
- OpenAI's own guide says its models can still struggle with precise text placement, with recurring characters or brand elements, and with layout-sensitive compositions. **[V]** — [OpenAI image guide](https://developers.openai.com/api/docs/guides/image-generation)

**Hands, anatomy, physics**
- In Qwen-Image-Bench the best model scores below 44 out of 100 on physical logic, anatomical fidelity, animals, objects and contact interaction. **[I]** — [arXiv 2605.28091](https://arxiv.org/html/2605.28091)
- HAF-Bench (500 prompts) finds an anatomical error in 41.7% of FLUX.1-dev images and 87.3% of SDXL images; a targeted training method cuts these to 28.9% and 76.4%. These are older base models. **[I]** — [arXiv 2605.25759](https://arxiv.org/html/2605.25759)

**Bias**
- An audit of everyday objects found that adding a demographic term changes the object itself. GPT Image-1 and FLUX.2 Pro shifted most often, and an anti-stereotype prompt suffix cut the disparity score by about 31% on average. **[S]** — [arXiv 2508.03483](https://arxiv.org/html/2508.03483v3)
- In portrait editing, stereotype-consistent edits appeared in 84% (FLUX.2-dev) and 86% (Qwen-Image-Edit) of gender-occupation cases. **[S]** — [arXiv 2602.16149](https://arxiv.org/html/2602.16149v1)

**Memorisation**
- A FLUX study reports that outputs often resemble training data and that the problem grows with model size. **[S]** — [arXiv 2512.09687](https://arxiv.org/pdf/2512.09687)
- Existing concept-unlearning methods fail to detect and prevent replication of training images, and pruning-based fixes are weaker than the authors' alternative, according to work revised in May 2026. **[S]** — [arXiv 2507.16880](https://arxiv.org/html/2507.16880v3)

**Copyright**
- UK: on 10 Dec 2026 the Court of Appeal unanimously dismissed Getty's appeal against Stability AI ([2026] EWCA Civ 1599). An "article" must be a tangible object, so downloaded model weights are not infringing copies. Whether training itself infringes was not decided, because Getty dropped that claim. **[S, several law firms agree]** — [Finnegan](https://www.finnegan.com/en/insights/blogs/european-ip-blog/getty-images-v-stability-ai-uk-court-of-appeal-dismisses-secondary-copyright-infringement-appeal.html), [Pinsent Masons](https://www.pinsentmasons.com/out-law/news/getty-loses-appeal-over-ai-copyright-claims)
- US: Disney and Universal sued Midjourney on 11 Jun 2025 and Warner Bros. Discovery on 4 Sep 2025; the cases were consolidated in Nov 2025. No merits ruling was found. **[S]** — [Wikipedia: Midjourney](https://en.wikipedia.org/wiki/Midjourney)

**Provenance and watermarking**
- EU AI Act Article 50 transparency duties apply from 2 Aug 2026. About 190 organisations had signed the voluntary Code of Practice by the end of July 2026. **[official page]** — [European Commission](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content)
- Systems already on the market before August 2026 had until 2 Dec 2026 to add machine-readable marking. The Commission page I read does not mention this grace period. **[S]** — [Usercentrics](https://usercentrics.com/knowledge-hub/eu-ai-act-high-risk-delay-article-50-transparency-consent/), [Gibson Dunn](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/)
- OpenAI adopted C2PA metadata plus Google's SynthID on 19 May 2026. **[S]** — [The Next Web](https://thenextweb.com/news/openai-c2pa-synthid-ai-image-detection-watermark). Every Nano Banana 3 image carries both. **[V]** — [Google](https://blog.google/innovation-and-ai/models-and-research/gemini-models/nano-banana-3/)

### Inferences
- The remaining failures share a cause: many constraints must hold at once. GenEval 2 shows it directly, with 85.3% of single elements correct but only 35.8% of whole prompts for its best model.
- Watermark rules bind hosted services more easily than open weights, since users can run and modify those models themselves.

### Gaps
- No peer-reviewed hand or anatomy comparison covering the 2026 closed models was found; blog figures of 5 to 9% hand failures had no method and were left out.
- No 2026 bias audit covering the Nano Banana family, and no memorisation study of Qwen-Image or the closed models, was found.
- No news on enforcement of the EU marking duty after 2 Dec 2026 was found.
- No independent, peer-reviewed test of SynthID on OpenAI images was found. A search summary mentioned a removal attack ("MarkNull", USENIX Security 2026) tested on 20 Imagen-3 images, but I could not locate the paper itself, so it is not used as a finding.
