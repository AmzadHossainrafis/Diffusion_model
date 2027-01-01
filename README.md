![Diffusion Model: a dandelion emerging from noise in six steps](static/banner.png)

# Diffusion Model

A PyTorch implementation of [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (DDPM) that generates 64×64 images of faces, anime characters, flowers and butterflies. It includes training code, pre-trained weights and a web app for generating images and checking models. A face model can also be trained to [draw what you describe](#text-to-image).

The banner is real output: the flower model turning random noise (t=999) into a dandelion (t=0).

[Results](#results) · [Quick start](#quick-start) · [Web app](#web-app) · [Train on your own images](#train-on-your-own-images) · [Text to image](#text-to-image) · [How it works](#how-it-works) · [Papers](#papers)

## Features

- **Fast sampling.** DPM-Solver++ generates an image in 20 model calls instead of 999. DDIM and the original DDPM sampler are still available.
- **Memory-efficient training.** Attention uses PyTorch's optimized implementation, so training needs about a fifth of the memory per image.
- **Text to image.** Five small extra layers teach a finished face model to follow a description, in a few hours of training.
- **Modern training loop.** Mixed precision, `torch.compile`, learning rate warmup, averaged (EMA) weights, dropout and exact resume.
- **Web app.** Generate images, compare settings, and check that each model works.
- **Runs without a GPU.** The web app falls back to the CPU, and a [Docker image](#docker) is ready to use.

## Results

| Model | Generated images |
|---|---|
| Realistic faces (FFHQ) | ![Generated realistic faces](static/result_ffhq.png) |
| Anime faces | ![Generated anime faces](static/result_1.jpeg) |
| Human faces | ![Generated human faces](static/result_6.jpg) |
| Flowers | ![Generated flowers](static/result_10.jpg) |

## Quick start

You need Python 3.10 or newer.

1. **Get the code and create an environment.**

   ```bash
   git clone https://github.com/AmzadHossainrafis/Diffusion_model.git
   cd Diffusion_model
   conda create --name diffusion python=3.12 -y
   conda activate diffusion
   ```

2. **Install the requirements.** For GPU training, first install the PyTorch build for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/) (2.4 or newer).

   ```bash
   pip install -r requirements.txt
   ```

   Without a GPU, run this before the command above to get the much smaller CPU version:

   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ```

3. **Download the pre-trained weights** from [Google Drive](https://drive.google.com/drive/folders/11Ej5R4HSvo1naScvmAoTaf80FgpEl36d?usp=sharing) and put the `.pt` files in `artifacts/model_ckpt/`.

4. **Start the web app** and open http://127.0.0.1:5000.

   ```bash
   python app.py
   ```

### Docker

This runs the web app on the CPU, without installing Python or downloading the code. The ready-made image is on [Docker Hub](https://hub.docker.com/r/amzad880/diffusion-model), for Intel and AMD processors.

1. Put the weights (step 3 above) in a folder named `artifacts/model_ckpt/`.
2. Run this in the folder that contains `artifacts`:

   ```bash
   docker run --rm -p 5000:5000 -v "$(pwd)/artifacts:/diffusion/artifacts" amzad880/diffusion-model
   ```

3. Open http://127.0.0.1:5000. Press Ctrl+C to stop the app.

The weights are not part of the image. The container uses your `artifacts` folder, so new models and recent images appear there without a new image. If the app can't read or save files in it on Linux, add `--user "$(id -u):$(id -g)"` after `--rm`.

To build the image yourself, for example after changing the code, run this in the project folder. Then use `diffusion-model` as the image name in the command above.

```bash
docker build -t diffusion-model .
```

## Web app

<img src="static/web_app.png" alt="The web app, showing four faces from the FFHQ model enhanced with GFPGAN, each with a download button, and the 64×64 originals below them" width="800">

- **Generate images:** choose the image type, number of images, steps and seed. The same seed and settings give the same images again. 20 steps is the fast default; the other choices use older, slower methods. A countdown shows the time left.
- **Enhance them:** tick **Enhance** to get a larger, sharper copy of each image, shown above the originals. **Download** saves it as a full-size PNG. Photos of faces go through [GFPGAN](https://github.com/TencentARC/GFPGAN) (512×512) and everything else through [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (256×256). The weights (349 MB and 67 MB) download the first time you use each one.
- **Check your models:** loads each model and generates two test images. Every checkpoint in `artifacts/model_ckpt/` is listed, including ones you train yourself.
- **Recently generated:** the last 6 images stay on the page, also after a restart. They are kept in `artifacts/recent/`.
- **Any screen:** the page adapts to phones and follows your light or dark mode setting.

Enhanced images contain detail invented by the second model, so judge your own model by the originals.

Three readings flag broken output:

| Reading | What it finds | Limit |
|---|---|---|
| Noise | Grainy images | Above 8 |
| Contrast | Blank or nearly blank images | Below 10 |
| Variety | Near-identical images | Below 10 |

They can't tell whether a face or flower looks right, so judge that by eye. To compare two models properly, use [FID](https://arxiv.org/abs/1706.08500) on thousands of images.

## Generate images from Python

Run this from inside the project folder:

```python
import torch
from Diffusion.components.colour_offset import remove_colour_offset
from Diffusion.components.models import UNet
from Diffusion.pipeline.prediction_pipline import PredictionPipeline
from Diffusion.utils.utils import save_images

device = "cuda" if torch.cuda.is_available() else "cpu"
model = UNet(device=device).to(device)
model.load_state_dict(torch.load("artifacts/model_ckpt/flower.pt", map_location=device))

pipeline = PredictionPipeline(device=device)
remove_colour_offset(model, pipeline.alpha_hat)          # stops some models tinting images
images = pipeline.result(model, 4, sampler="dpm")        # DPM-Solver++, 20 steps
# images = pipeline.result(model, 4, sampler="ddim")     # DDIM, 100 steps
# images = pipeline.result(model, 4, sampler="ddpm")     # original method, 999 steps
save_images(images, "flowers.png")
```

## Train on your own images

1. **Add your images** in a subfolder of `dataset/images/`. The subfolder is required, but its name doesn't matter.

   ```
   dataset/images/flowers/0001.jpg
   dataset/images/flowers/0002.jpg
   ```

2. **Edit [config/config.yaml](config/config.yaml).** Give each new model its own `train_name`.

   | Setting | Default | Notes |
   |---|---|---|
   | `train_name` | `ffhq` | Used in the checkpoint file names |
   | `batch_size` | 64 | Lower it if the GPU runs out of memory |
   | `train_steps` | 500000 | Number of batches, whatever the dataset size |
   | `dropout` | 0.05 | About 0.05 for large datasets, 0.25 for small ones |
   | `flip` | 0.5 | Set to 0 if your images contain text |
   | `compile` | True | The first step is slow. Turn it off if it doesn't speed up your GPU |
   | `resume` | True | Continues the last run with the same `train_name` |

3. **Start training.** This needs an NVIDIA GPU.

   ```bash
   python src/Diffusion/pipeline/train_pipeline.py
   ```

All images are resized and loaded into memory first, which takes about 1.2 GB per 100,000 images. The model is then saved to `artifacts/model_ckpt/` every 2,000 steps and appears in the web app. Run the same command again to continue after an interruption.

### Example: the FFHQ face model

The default settings are the ones used to train the realistic face model above on 70,000 photos from [FFHQ](https://github.com/NVlabs/ffhq-dataset) (non-commercial use only). To train it yourself, download a [64×64 copy](https://huggingface.co/datasets/Dmini/FFHQ-64x64) and start training:

```bash
mkdir -p dataset/images
wget https://huggingface.co/datasets/Dmini/FFHQ-64x64/resolve/main/ffhq-64x64.zip
unzip -q ffhq-64x64.zip -d dataset/images/ffhq
python src/Diffusion/pipeline/train_pipeline.py
```

| | |
|---|---|
| Training length | 500,000 steps (457 epochs) |
| GPU | One RTX 4080 Super, using about 3.6 GB of its memory |
| Speed | 10.8 steps per second (about 690 images per second) |
| Time | 13 hours |

### Small datasets

With fewer than about 5,000 images, a diffusion model can start [copying its training images](https://arxiv.org/abs/2310.02664), so compare your results with the originals.

## Text to image

A text model draws the face you describe. These faces are from the finished model, after 116,000 training steps. They use the 8 test descriptions in the settings and are not a selection of the best ones:

<img src="static/text_to_image.png" alt="Eight generated faces, each above its description, such as a man with a beard and glasses, a young woman with red hair, and a woman wearing sunglasses" width="640">

It starts as the FFHQ face model above, which already draws good faces but can't be told what to draw. Training adds the missing part: listening to text.

The web app can't use a text model yet: it lists the file, but shows an error for it. Until then, [generate from Python](#generate-from-a-description).

### How text gets into the model

1. **Words become numbers.** The text half of [CLIP](https://github.com/openai/CLIP), a ready-made model that isn't trained here, splits the description into at most 77 word pieces and turns each one into 512 numbers.
2. **The image looks at the words.** The U-Net gets five new layers, `ca1` to `ca5`. In each one, every spot of the image decides which words matter to it and takes information from them. This is called cross-attention.
3. **The U-Net predicts the noise, as before.** It now uses the words as a hint, so the face that appears matches them.

![Diagram in two parts. First, the description goes through CLIP and into the five yellow text layers of the U-Net. Second, inside one text layer, each spot of the image is matched with the words, and the result is added to the image features](static/text_layer_3d.png)

The output of each new layer starts at zero, so the model draws exactly the same faces as before until the layers have learned something useful. This is why training can continue from a finished model instead of starting over.

The new layers keep the shape of the data, so nothing else in the U-Net had to change. They add 1.2 million weights to the existing 23.3 million (4.9% of the total):

<img src="static/unet_layer_shapes.png" alt="Table of all 22 layers of the U-Net with the shape of the data going in and coming out and the number of weights. The five text layers are marked in yellow" width="760">

**Guidance makes the model listen more closely.** At each step, the model predicts the noise twice, with and without the description. The difference is what the description asks for, and it is multiplied by the guidance value. 1 means no extra push and 3 is the default. Higher values follow the text more strictly but give less varied faces. To make this possible, 10% of the training photos are shown without a caption.

### What you need

No new Python packages are needed for training: [requirements.txt](requirements.txt) is unchanged, and CLIP runs on plain PyTorch. You do need:

| | Needed | Details |
|---|---|---|
| GPU | NVIDIA, 6 GB of memory or more | Training uses about 4.5 GB with the default batch size of 64 |
| Memory | 8 GB | The 70,000 photos are kept in memory |
| Disk | 28 GB | 1.1 GB is enough once the photos are prepared and the original download is deleted |
| Face model | `artifacts/model_ckpt/ffhq_ema_ckpt_.pt` | It isn't in the Google Drive folder, so [train it first](#example-the-ffhq-face-model). To start from another model trained with this code, change `start_from` |
| Captioned photos | [ffhq_captioned_1024](https://huggingface.co/datasets/data-archetype/ffhq_captioned_1024), 26 GB | FFHQ photos are for non-commercial use only |
| CLIP | Nothing to do | The first run downloads it (605 MB) and keeps the text half (254 MB) |

### Train it

1. **Download the captioned photos.** The download tool is only needed for this step.

   ```bash
   pip install huggingface_hub
   hf download data-archetype/ffhq_captioned_1024 --repo-type dataset --local-dir dataset/ffhq_captioned_1024
   ```

2. **Prepare them.** This makes the 64×64 photos, and cleans and shortens the captions. It took 27 minutes on a laptop, and continues where it stopped if you interrupt it.

   ```bash
   python src/Diffusion/pipeline/prepare_dataset.py
   ```

   The captions were written by AI models. Cleaning removes their guesses about race, ethnicity and health, and names on name tags, so the model doesn't learn those words.

3. **Start training.** Run the same command again to continue after an interruption.

   ```bash
   python src/Diffusion/pipeline/train_text_pipeline.py
   ```

   The model is saved as `artifacts/model_ckpt/ffhq_text_ema_ckpt_.pt`. These options replace a setting for one run:

   | Option | Example | What it does |
   |---|---|---|
   | `--name` | `--name my_test` | The name of the saved files |
   | `--steps` | `--steps 20000` | When to stop. The default is 200,000, but 20,000 already gives faces that follow the text |
   | `--face-lr` | `--face-lr 0` | How fast the existing layers learn. 0 trains only the new text layers |

4. **Check that it listens.** Every 2,000 steps, the log shows a line like this, and 8 test faces are saved in `fig/`:

   ```
   step 20000: the error is +6.00% with somebody else's caption and +2.53% without a caption
   ```

   The first number shows how much worse the model predicts when it gets the wrong caption. It should rise during training. If it stays around 0%, the model ignores the text. In the full training it reached +8.4% at step 116,000.

Training runs at about 8.5 steps per second on an RTX 5070 Ti and 9.5 on an RTX 4080 Super. With the tests after each save, 100,000 steps take about 3.6 hours on the RTX 5070 Ti.

The other settings are in `Text_config` in [config/config.yaml](config/config.yaml):

| Setting | Default | Notes |
|---|---|---|
| `lr` | 0.0002 | Learning rate of the new text layers |
| `face_lr` | 0.00002 | Learning rate of the existing layers. Keep it low, so that the model doesn't forget how to draw faces |
| `caption_mix` | 40% full, 20% medium, 20% short, 10% tags, 10% empty | Different lengths, so that both short and long descriptions work |
| `held_back` | 2000 | Photos that are only used for the check in step 4 |
| `guidance` | 3.0 | Used for the test faces |
| `previews` | 8 descriptions | The test faces to draw |

**Why all layers are trained.** Two tests of 20,000 steps on an RTX 4080 Super compared the options:

| | Only the new text layers | All layers (default) |
|---|---|---|
| Error with somebody else's caption (higher is better) | +5.2% | **+6.0%** |
| Time | 29 minutes | 38 minutes |

Training all layers made the faces too dark at first. Each saved text model therefore contains its average colour error, measured on held-back photos, which is subtracted from every prediction.

**Learning text didn't make the faces worse.** This compares 5,000 generated faces with 20,000 real photos. A lower distance means that the faces are closer to real photos:

| Faces from | Distance to real photos |
|---|---|
| Face model, before it learned text | 21.2 |
| Text model, no description | 19.4 |
| Text model, guidance 1 | 16.0 |
| Text model, guidance 2 | **13.2** |
| Other real photos, the best possible result | 3.4 |

Guidance 3, the default, wasn't measured. The distance is calculated like the well-known FID score, but with a different version of the Inception network, so don't compare these numbers with FID scores from papers.

### Generate from a description

Run this from inside the project folder:

```python
import torch
from Diffusion.components.models import UNet
from Diffusion.components.text import TEXT_DIM, GuidedModel, Tokenizer, load_text_encoder
from Diffusion.pipeline.prediction_pipline import PredictionPipeline
from Diffusion.utils.utils import save_images

device = "cuda" if torch.cuda.is_available() else "cpu"
model = UNet(device=device, text_dim=TEXT_DIM).to(device)
weights = torch.load("artifacts/model_ckpt/ffhq_text_ema_ckpt_.pt", map_location=device)
model.load_state_dict(weights)

prompts = ["a man with a beard and glasses", "a young woman with red hair"]
numbers, mask = Tokenizer()(prompts)
with torch.no_grad():
    words = load_text_encoder(device)(numbers.to(device))

guided = GuidedModel(model, words, mask.to(device), guidance=3.0)
images = PredictionPipeline(device=device).result(guided, len(prompts), sampler="dpm")
save_images(images, "faces.png")
```

Write descriptions like the captions it learned from: the person, their hair, glasses or a hat, and their expression. Keep these limits in mind:

- It only draws faces, at 64×64 pixels.
- Small details, such as earrings or objects in the hands, are often missing.
- It can copy mistakes from the AI-written captions.

## Performance

The current code compared with the first version of this project, using the same weights:

| | First version | Now |
|---|---|---|
| Model calls per image | 999 | 20 |
| Time per image | about 828 s | about 15 s |
| Training memory per image | 361 MB | 77 MB |

Measured on a CPU with 4 threads. Times per image are calculated from the time of one model call. A GPU is much faster.

## How it works

1. **Adding noise.** During training, each image is mixed with random noise at a random timestep from 1 to 999. The higher the timestep, the less of the image is left.
2. **Learning to remove it.** A U-Net with 23 million parameters sees the noisy image and the timestep, and learns to predict the noise that was added.
3. **Generating.** Starting from pure noise, the model removes a little of the predicted noise at each step until an image remains.

A text model also reads a description at every step, see [How text gets into the model](#how-text-gets-into-the-model).

| File | Purpose |
|---|---|
| [models.py](src/Diffusion/components/models.py), [custom.py](src/Diffusion/components/custom.py) | U-Net, attention blocks and weight averaging |
| [noise_sheduler.py](src/Diffusion/components/noise_sheduler.py) | Noise schedule and DDPM sampling |
| [dpm_solver.py](src/Diffusion/components/dpm_solver.py) | DPM-Solver++ sampling, the fastest method |
| [ddim.py](src/Diffusion/components/ddim.py) | DDIM sampling |
| [colour_offset.py](src/Diffusion/components/colour_offset.py) | Stops a model from tinting its images or making them too dark |
| [enhance.py](src/Diffusion/components/enhance.py) | Enlarges images with GFPGAN or Real-ESRGAN |
| [trainer.py](src/Diffusion/components/trainer.py) | Training loop, checkpoints and resume |
| [captions.py](src/Diffusion/components/captions.py) | Cleans and shortens the captions |
| [text.py](src/Diffusion/components/text.py) | Turns captions into numbers with CLIP, and guides the sampling |
| [text_trainer.py](src/Diffusion/components/text_trainer.py), [train_text_pipeline.py](src/Diffusion/pipeline/train_text_pipeline.py) | Training with captions |
| [prepare_dataset.py](src/Diffusion/pipeline/prepare_dataset.py) | Makes the 64×64 photos and captions for it |
| [quality.py](src/Diffusion/utils/quality.py) | Noise, contrast and variety readings |
| [app.py](app.py) | Web app |

## Papers

### Used in this project

| Paper | What it is used for |
|---|---|
| [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), Ho et al., 2020 | Training objective, linear noise schedule, original sampler, learning rate and EMA decay |
| [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), Song et al., 2020 | Fast sampling |
| [DPM-Solver++](https://arxiv.org/abs/2211.01095), Lu et al., 2022 | Faster sampling, the default in the web app |
| [U-Net](https://arxiv.org/abs/1505.04597), Ronneberger et al., 2015 | Network structure |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., 2017 | Self-attention and timestep encoding |
| [Group Normalization](https://arxiv.org/abs/1803.08494), Wu and He, 2018 | Normalization layers |
| [Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415), Hendrycks and Gimpel, 2016 | Activation function |
| [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101), Loshchilov and Hutter, 2017 | AdamW optimizer |
| [Mixed Precision Training](https://arxiv.org/abs/1710.03740), Micikevicius et al., 2017 | Faster training with less memory |
| [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364), Karras et al., 2022 | Dropout values and gradual EMA start |
| [Efficient Diffusion Training via Min-SNR Weighting Strategy](https://arxiv.org/abs/2303.09556), Hang et al., 2023 | Length of the learning rate warmup |
| [Fast Noise Variance Estimation](https://doi.org/10.1006/cviu.1996.0060), Immerkær, 1996 | Noise reading in the web app |
| [Real-ESRGAN](https://arxiv.org/abs/2107.10833), Wang et al., 2021 | Enhancing images in the web app |
| [Towards Real-World Blind Face Restoration with Generative Facial Prior](https://arxiv.org/abs/2101.04061), Wang et al., 2021 | Enhancing faces in the web app |
| [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (CLIP), Radford et al., 2021 | Reading captions |
| [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598), Ho and Salimans, 2022 | Following captions more strictly |
| [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752), Rombach et al., 2022 | Text layers in the U-Net (cross-attention) |
| [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543) (ControlNet), Zhang et al., 2023 | Text layers that start at zero |

### Ideas to try next

| Paper | Idea |
|---|---|
| [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672), Nichol and Dhariwal, 2021 | Cosine noise schedule |
| [Efficient Diffusion Training via Min-SNR Weighting Strategy](https://arxiv.org/abs/2303.09556), Hang et al., 2023 | Loss weighting for faster early progress |
| [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), Lipman et al., 2022 | A different training target that needs fewer sampling steps |
| [Patch Diffusion](https://arxiv.org/abs/2304.12526), Wang et al., 2023 | Faster training on small datasets |

## Acknowledgements

The original U-Net and training code closely follow [dome272/Diffusion-Models-pytorch](https://github.com/dome272/Diffusion-Models-pytorch) (Apache 2.0).

The web app can enhance images with the pre-trained weights of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (BSD 3-Clause) and [GFPGAN](https://github.com/TencentARC/GFPGAN) (Apache 2.0, but some parts allow non-commercial use only), loaded with [spandrel](https://github.com/chaiNNer-org/spandrel) (MIT).

## Contributing

Bug reports and improvements are welcome. Open an issue or a pull request.

## License

[Apache License 2.0](LICENSE)
