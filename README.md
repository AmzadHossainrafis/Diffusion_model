![Diffusion Model: a dandelion emerging from noise in six steps](static/banner.png)

# Diffusion Model

A PyTorch implementation of [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (DDPM) that generates 64×64 images of faces, anime characters, flowers and butterflies. It includes training code, pre-trained weights and a web app for generating images and checking models.

The banner is real output: the flower model turning random noise (t=999) into a dandelion (t=0).

[Results](#results) · [Quick start](#quick-start) · [Web app](#web-app) · [Train on your own images](#train-on-your-own-images) · [How it works](#how-it-works) · [Papers](#papers)

## Features

- **Fast sampling.** DPM-Solver++ generates an image in 20 model calls instead of 999. DDIM and the original DDPM sampler are still available.
- **Memory-efficient training.** Attention uses PyTorch's optimized implementation, so training needs about a fifth of the memory per image.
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

### Teach the face model to follow text

This continues from a finished face model and trains it on photos with captions, so that it can draw "a man with a beard and glasses". The code is ready, but there is no trained text model yet, and the web app can't use one yet.

1. Download [ffhq_captioned_1024](https://huggingface.co/datasets/data-archetype/ffhq_captioned_1024) (26 GB) to `dataset/ffhq_captioned_1024/`.
2. Make the 64×64 photos and clean the captions. This removes guesses about race and health, and names on name tags:

   ```bash
   python src/Diffusion/pipeline/prepare_dataset.py
   ```

3. Start training. The settings are in `Text_config` in [config/config.yaml](config/config.yaml). The first run downloads the text half of [CLIP](https://github.com/openai/CLIP) (605 MB).

   ```bash
   python src/Diffusion/pipeline/train_text_pipeline.py
   ```

After every checkpoint, the log shows how much the error grows when the model gets somebody else's caption. Around 0% means that it ignores the captions; the number should rise during training. Example images are saved in `fig/`.

Each saved model also contains its average colour error at 21 timesteps, measured on held-back photos. It is taken off every prediction. Without this, a 20,000-step test made faces that were clearly too dark.

### Small datasets

With fewer than about 5,000 images, a diffusion model can start [copying its training images](https://arxiv.org/abs/2310.02664), so compare your results with the originals.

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
| [text_trainer.py](src/Diffusion/components/text_trainer.py) | Training with captions |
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
