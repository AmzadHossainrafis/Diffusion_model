import base64
import io
import os
import random
import re
import threading
import time
from functools import lru_cache, partial
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from Diffusion.pipeline.prediction_pipline import PredictionPipeline
from Diffusion.utils.logger import logger
from Diffusion.utils.paths import CONFIG_PATH, resolve_path
from Diffusion.utils.quality import MAX_NOISE, MIN_CONTRAST, MIN_VARIETY, assess
from Diffusion.utils.utils import read_config, save_images
from Diffusion.components.colour_offset import remove_colour_offset
from Diffusion.components.enhance import choose_enhancer, download_enhancer, enhance
from Diffusion.components.models import *
from Diffusion.components.text import (
    TEXT_DIM,
    GuidedModel,
    Tokenizer,
    download_text_encoder,
    load_text_encoder,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
pipeline = PredictionPipeline(img_size=64, device=DEVICE)

# Every checkpoint in this folder is listed on the page, including newly trained ones.
MODEL_DIR = Path(resolve_path(read_config(CONFIG_PATH)["Train_config"]["model_ckpt"]))
# File name without .pt -> label. These are listed first, even if the file is missing.
MODEL_LABELS = {
    "humanface": "Human face",
    "anime_face_ckpt": "Anime face",
    "flower": "Flowers",
}
# The same, but only listed if the file exists
OPTIONAL_LABELS = {"ffhq_text_ema_ckpt_": "Face from a description"}
# Used if there is no model that follows a description
DEFAULT_MODEL = "anime_face_ckpt"

# The newest generated images are kept in this folder, so they survive a restart.
RECENT_DIR = Path(resolve_path("artifacts/recent"))
MAX_RECENT = 6

# Form value -> (label, arguments for pipeline.result)
STEP_CHOICES = {
    "20": ("20 (fast)", {"sampler": "dpm", "sample_steps": 20}),
    "50": ("50 (DDIM)", {"sample_steps": 50}),
    "100": ("100 (DDIM)", {"sample_steps": 100}),
    "250": ("250 (DDIM)", {"sample_steps": 250}),
    "ddpm": ("999 (original method, slowest)", {"sampler": "ddpm"}),
}
DEFAULT_STEPS = "20"
CHECK_STEPS = "20"
# How strictly a text model follows the description. Form value -> label
GUIDANCE_CHOICES = {
    "1": "1 (loose, twice as fast)",
    "2": "2",
    "3": "3 (default)",
    "6": "6 (strict)",
}
DEFAULT_GUIDANCE = "3"
CHECK_DESCRIPTION = "a man with a beard and glasses"
MAX_DESCRIPTION = 300  # characters, which is about as much as the model can read
MAX_IMAGES = 10
MAX_SEED = 2**32 - 1

app = Flask(__name__)
# One generation at a time: the random seed is shared by the whole process.
generate_lock = threading.Lock()
download_lock = threading.Lock()
# Model name -> result of its last check
last_checks = {}
# Id sent by the page -> the Job it is waiting for
jobs = {}
# Seconds to enhance one image: a guess until this computer has done it once
enhance_seconds = {"GFPGAN": 8.0, "Real-ESRGAN": 3.0} if DEVICE == "cpu" else {}


class TextReaderError(Exception):
    """CLIP, which reads the descriptions, could not be downloaded."""


class Job:
    """Times the parts of one request, so that the page can show the time remaining."""

    def __init__(self, loads, steps, images=0, enhancer=None):
        """`images` is the number of images to enhance afterwards."""
        self.left = {"load": loads, "step": steps, "enhance": images}
        self.done = {"load": 0, "step": 0, "enhance": 0}
        self.average = {  # seconds
            "load": 0.0,
            "step": 0.0,
            "enhance": enhance_seconds.get(enhancer, 0.0),
        }
        self.download = ""
        self.download_left = 0.0  # seconds
        self.begin("load")

    def begin(self, part):
        self.part = part
        self.since = time.perf_counter()

    def finish(self, part):
        """Records that one model was loaded or one step was calculated."""
        now = time.perf_counter()
        seconds = now - self.since
        # The first step is slower than the rest, so the second one replaces it. After that,
        # recent steps count most, because the computer may become busier or less busy.
        weight = 1 if self.done[part] < 2 else 0.2
        self.average[part] += weight * (seconds - self.average[part])
        self.since = now
        self.done[part] += 1
        self.left[part] -= 1

    def remaining(self):
        """Returns the estimated seconds remaining, or None before two steps are done."""
        if self.done["step"] < 2:
            return None
        total = sum(self.average[part] * self.left[part] for part in self.left)
        # Part of what is being worked on now has already passed.
        passed = time.perf_counter() - self.since
        return self.download_left + max(
            0.0, total - min(passed, self.average[self.part])
        )

    def detail(self):
        """Describes what is being worked on, or "" before two steps are done."""
        if self.download:
            return self.download
        if self.part == "enhance":
            total = self.done["enhance"] + self.left["enhance"]
            return f"Enhancing image {min(self.done['enhance'] + 1, total)} of {total}"
        if self.done["step"] < 2:
            return ""
        return f"Step {self.done['step']} of {self.done['step'] + self.left['step']}"


def model_label(name):
    labels = {**MODEL_LABELS, **OPTIONAL_LABELS}
    return labels.get(name, name.replace("_", " ").strip().capitalize())


@lru_cache(maxsize=64)
def has_text_layers(path, modified):
    """Tells whether a checkpoint follows a description, without reading its weights."""
    try:
        weights = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        return any(name.split(".")[0] in TEXT_LAYERS for name in weights)
    except Exception:
        return False  # load_model explains what is wrong with the file


def find_models():
    """
    Returns the available models as {name: {"label", "path", "modified", "text"}}. The ones
    that follow a description come first.
    """
    found = {p.stem: p for p in sorted(MODEL_DIR.glob("*.pt"))}
    names = [*MODEL_LABELS, *(name for name in found if name not in MODEL_LABELS)]
    models = {}
    for name in names:
        if name.endswith("_state"):  # saved training progress, not a model
            continue
        path = MODEL_DIR / f"{name}.pt"
        # None if the file is missing
        modified = found[name].stat().st_mtime if name in found else None
        models[name] = {
            "label": model_label(name),
            "path": path,
            "modified": modified,
            "text": modified is not None and has_text_layers(path, modified),
        }
    return dict(sorted(models.items(), key=lambda item: not item[1]["text"]))


@lru_cache(maxsize=8)
def load_model(path, modified):
    """Loads a model once. `modified` makes a retrained file load again."""
    text_dim = TEXT_DIM if has_text_layers(path, modified) else None
    model = UNet(device=DEVICE, text_dim=text_dim).to(DEVICE)
    try:
        weights = torch.load(path, map_location=DEVICE)
    except Exception as e:
        raise ValueError("the file is damaged or is not a checkpoint") from e
    try:
        model.load_state_dict(weights)
    except Exception as e:
        raise ValueError("the file does not match this project's U-Net") from e
    if not all(p.isfinite().all() for p in model.parameters()):
        raise ValueError("the weights contain invalid numbers")
    offset = remove_colour_offset(model, pipeline.alpha_hat, pipeline.img_size)
    if offset.any():
        logger.info(f"Removed a colour offset of {offset.tolist()} from {path}")
    return model


@lru_cache(maxsize=1)
def load_text_reader():
    return Tokenizer(), load_text_encoder(DEVICE)


def read_description(description, n, job):
    """Returns the word vectors and the mask for n images, and whether the end was cut off."""
    try:
        download_once("CLIP, which reads the description", download_text_encoder, job)
    except Exception as e:
        logger.exception("Could not download CLIP")
        raise TextReaderError(
            "CLIP, which reads the description, could not be downloaded. Check the internet "
            "connection and try again. The server log has the details."
        ) from e
    tokenizer, encoder = load_text_reader()
    numbers, mask = tokenizer([description])
    words = encoder(numbers.to(DEVICE))
    return words.expand(n, -1, -1), mask.to(DEVICE).expand(n, -1), bool(mask.all())


def to_data_url(image):
    buffer = io.BytesIO()
    save_images(image[None], buffer, format="PNG", padding=0)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )


def count_steps(steps):
    """Returns how many times the model runs for a choice in the Steps menu."""
    return STEP_CHOICES[steps][1].get("sample_steps", pipeline.noise_steps - 1)


def generate(
    model, n, steps, seed, job=None, description="", guidance=DEFAULT_GUIDANCE
):
    """
    Generates images and returns everything the page shows about them. The description and
    the guidance are only used by models that follow a description.
    """
    job = job or Job(loads=1, steps=count_steps(steps))
    job.begin("load")
    network = load_model(model["path"], model["modified"])
    about = {"title": model["label"]}
    if model["text"]:
        words, mask, cut = read_description(description, n, job)
        network = GuidedModel(network, words, mask, float(guidance))
        about = {
            "title": description,
            "description": description,
            "guidance": guidance,
            "cut": cut,
        }
    job.finish("load")
    with generate_lock:
        job.begin("step")
        hook = network.register_forward_hook(lambda *_: job.finish("step"))
        try:
            start = time.perf_counter()
            torch.manual_seed(seed)
            images = pipeline.result(network, n, **STEP_CHOICES[steps][1]).cpu()
            seconds = time.perf_counter() - start
        finally:
            hook.remove()
    return {
        **about,
        # For the names of downloaded images
        "file_name": re.sub("[^a-z0-9]+", "-", about["title"].lower())[:60].strip("-")
        or "image",
        "pixels": images,
        "images": [to_data_url(image) for image in images],
        "quality": assess(images),
        "steps": STEP_CHOICES[steps][0],
        "seed": seed,
        "seconds": seconds,
    }


def download_once(name, download, job):
    """Runs a download that does nothing if the files exist, and shows its progress."""

    start = time.perf_counter()

    def report(done, total):
        job.download = (
            f"Downloading {name}, only this once: {done >> 20} of {total >> 20} MB"
        )
        job.download_left = (time.perf_counter() - start) * max(0, total - done) / done

    with download_lock:
        try:
            download(report)
        finally:
            job.download, job.download_left = "", 0.0


def enhance_images(images, name, job):
    """Enhances the images and returns everything the page shows about them."""
    enhanced = []
    with generate_lock:
        start = time.perf_counter()
        job.begin("enhance")
        for image in images:
            enhanced.append(enhance(image, name, DEVICE))
            job.finish("enhance")
        seconds = time.perf_counter() - start
    enhance_seconds[name] = job.average["enhance"]
    return {
        "name": name,
        "pixels": enhanced,
        "images": [to_data_url(image) for image in enhanced],
        "size": enhanced[0].shape[-1],
        "seconds": seconds,
    }


def recent_files():
    """Returns the files written by save_recent, newest first."""
    return sorted(RECENT_DIR.glob("[0-9]*-*-*-[01]-*.png"), reverse=True)


def save_recent(images, model_name, seed, enhanced, description=""):
    """Saves the newest images for the page and deletes the ones they push out."""
    info = PngInfo()
    if description:
        info.add_itxt("Description", description)
    RECENT_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time_ns()
    for i, image in enumerate(images[:MAX_RECENT]):
        # The names sort by age. Counting down keeps the images of one batch in order.
        name = f"{now}-{MAX_RECENT - i}-{seed}-{enhanced:d}-{model_name}.png"
        save_images(image[None], RECENT_DIR / name, pnginfo=info, padding=0)
    for old in recent_files()[MAX_RECENT:]:
        old.unlink(missing_ok=True)


def saved_description(path):
    """Returns the description that save_recent stored in an image, or ""."""
    try:
        with Image.open(path) as image:
            return image.info.get("Description", "")
    except OSError:
        return ""


def find_recent():
    """Returns the newest images, newest first."""
    recent = []
    for path in recent_files()[:MAX_RECENT]:
        _, _, seed, enhanced, model_name = path.stem.split("-", 4)
        recent.append(
            {
                "file": path.name,
                "label": saved_description(path) or model_label(model_name),
                "seed": seed,
                "enhanced": enhanced == "1",
            }
        )
    return recent


def check_model(model, job=None):
    """Loads a model and generates two quick images to see whether it works."""
    if model["modified"] is None:
        return {"ok": False, "message": "File is missing"}
    try:
        result = generate(
            model,
            n=2,
            steps=CHECK_STEPS,
            seed=0,
            job=job,
            description=CHECK_DESCRIPTION,
        )
    except Exception as e:
        logger.exception(f"Check failed for {model['path']}")
        reason = (
            str(e).strip().splitlines()[0][:150] if str(e).strip() else type(e).__name__
        )
        return {"ok": False, "message": f"Could not run: {reason}"}
    faults = [f"{c['name']}: {c['note']}" for c in result["quality"] if not c["ok"]]
    return {
        "ok": not faults,
        "message": ", ".join(faults) or "Working",
        **result,
    }


def render_page(**context):
    models = find_models()
    checks = {
        name: check
        for name, check in last_checks.items()
        if name in models and check["modified"] == models[name]["modified"]
    }
    first = next(iter(models))
    form = {
        "model": first if models[first]["text"] else DEFAULT_MODEL,
        "description": "",
        "guidance": DEFAULT_GUIDANCE,
        "number": 4,
        "steps": DEFAULT_STEPS,
        "seed": "",
        "enhance": "",
    }
    form.update({k: v for k, v in request.form.items() if k in form})
    return render_template(
        "index.html",
        models=models,
        checks=checks,
        recent=find_recent(),
        max_recent=MAX_RECENT,
        form=form,
        step_choices={value: label for value, (label, _) in STEP_CHOICES.items()},
        guidance_choices=GUIDANCE_CHOICES,
        max_description=MAX_DESCRIPTION,
        max_images=MAX_IMAGES,
        max_seed=MAX_SEED,
        limits={"noise": MAX_NOISE, "contrast": MIN_CONTRAST, "variety": MIN_VARIETY},
        device="GPU" if DEVICE == "cuda" else "CPU",
        **context,
    )


@app.route("/")
def hello_world():
    return render_page()


@app.route("/predict", methods=["POST"])
def predict():
    name = request.form.get("model")
    model = find_models().get(name)
    if model is None:
        return render_page(error="Select an image type."), 400

    # Only models that follow a description use these two.
    description = guidance = ""
    if model["text"]:
        description = " ".join(request.form.get("description", "").split())
        if not description:
            return render_page(error="Describe the face you want."), 400
        if len(description) > MAX_DESCRIPTION:
            error = f"Shorten the description to {MAX_DESCRIPTION} characters."
            return render_page(error=error), 400
        guidance = request.form.get("guidance", DEFAULT_GUIDANCE)
        if guidance not in GUIDANCE_CHOICES:
            return render_page(error="Select the guidance."), 400

    n = request.form.get("number", type=int)
    if n is None or not 1 <= n <= MAX_IMAGES:
        return render_page(error=f"Enter a number from 1 to {MAX_IMAGES}."), 400

    steps = request.form.get("steps", DEFAULT_STEPS)
    if steps not in STEP_CHOICES:
        return render_page(error="Select the number of steps."), 400

    seed = random.randint(0, MAX_SEED)
    if request.form.get("seed", "").strip():
        seed = request.form.get("seed", type=int)
        if seed is None or not 0 <= seed <= MAX_SEED:
            error = f"Enter a seed from 0 to {MAX_SEED}, or leave it empty."
            return render_page(error=error), 400

    if model["modified"] is None:
        error = f"The {model['label']} model is not installed: {model['path'].name} is missing."
        return render_page(error=error), 503

    enhancer = choose_enhancer(name) if request.form.get("enhance") else None
    job_id = request.form.get("job")
    jobs[job_id] = job = Job(1, count_steps(steps), n if enhancer else 0, enhancer)
    try:
        result = generate(model, n, steps, seed, job, description, guidance)
        if enhancer:
            # The original images are still worth showing if this fails.
            try:
                download_once(enhancer, partial(download_enhancer, enhancer), job)
                result["enhanced"] = enhance_images(result["pixels"], enhancer, job)
            except Exception as e:
                logger.exception(f"Could not enhance images with {enhancer}")
                reason = (
                    "Install it with: pip install spandrel"
                    if isinstance(e, ImportError)
                    else "See the server log."
                )
                result["enhance_error"] = (
                    f"{enhancer} could not enhance the images. {reason}"
                )
        try:
            best = result.get("enhanced", result)["pixels"]
            save_recent(best, name, seed, "enhanced" in result, description)
        except OSError:
            logger.exception(f"Could not save the images in {RECENT_DIR}")
    except TextReaderError as e:
        return render_page(error=str(e)), 503
    except Exception:
        logger.exception(f"Could not generate images with {model['path']}")
        error = (
            f"The {model['label']} model could not generate images. See the server log."
        )
        return render_page(error=error), 500
    finally:
        jobs.pop(job_id, None)
    return render_page(result=result)


@app.route("/check", methods=["POST"])
def check():
    models = find_models()
    wanted = request.form.get("check")
    if wanted != "all" and wanted not in models:
        return render_page(check_error="Select a model to check."), 400
    names = list(models) if wanted == "all" else [wanted]
    job_id = request.form.get("job")
    jobs[job_id] = job = Job(loads=0, steps=0)
    try:
        for i, name in enumerate(names):
            # Counted again for each model, because a missing or broken one is skipped.
            left = sum(models[other]["modified"] is not None for other in names[i:])
            job.left = {"load": left, "step": left * count_steps(CHECK_STEPS)}
            last_checks[name] = {
                **check_model(models[name], job),
                "modified": models[name]["modified"],
            }
    finally:
        jobs.pop(job_id, None)
    return render_page()


@app.route("/recent/<path:name>")
def recent_image(name):
    return send_from_directory(RECENT_DIR, name)


@app.route("/progress/<job_id>")
def progress(job_id):
    """Tells the page how far its request is. Empty if it hasn't started or is finished."""
    job = jobs.get(job_id)
    if job is None:
        return jsonify({})
    return jsonify(detail=job.detail(), remaining=job.remaining())


if __name__ == "__main__":
    # For local debugging only: FLASK_DEBUG=1 python app.py
    app.run()
