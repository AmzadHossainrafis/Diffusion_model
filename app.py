import base64
import io
import os
import random
import threading
import time
from functools import lru_cache
from pathlib import Path

from flask import Flask, render_template, request
from Diffusion.pipeline.prediction_pipline import PredictionPipeline
from Diffusion.utils.logger import logger
from Diffusion.utils.paths import CONFIG_PATH, resolve_path
from Diffusion.utils.quality import MAX_NOISE, MIN_CONTRAST, MIN_VARIETY, assess
from Diffusion.utils.utils import read_config, save_images
from Diffusion.components.models import *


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
DEFAULT_MODEL = "anime_face_ckpt"

# Form value -> (label, arguments for pipeline.result)
STEP_CHOICES = {
    "25": ("25 (quick preview)", {"sample_steps": 25}),
    "50": ("50", {"sample_steps": 50}),
    "100": ("100 (standard)", {"sample_steps": 100}),
    "250": ("250", {"sample_steps": 250}),
    "ddpm": ("999 (original method, slowest)", {"sampler": "ddpm"}),
}
DEFAULT_STEPS = "100"
MAX_IMAGES = 10
MAX_SEED = 2**32 - 1

app = Flask(__name__)
# One generation at a time: the random seed is shared by the whole process.
generate_lock = threading.Lock()
# Model name -> result of its last check
last_checks = {}


def find_models():
    """Returns the available models as {name: {"label", "path", "modified"}}."""
    found = {p.stem: p for p in sorted(MODEL_DIR.glob("*.pt"))}
    names = [*MODEL_LABELS, *(name for name in found if name not in MODEL_LABELS)]
    return {
        name: {
            "label": MODEL_LABELS.get(name, name.replace("_", " ").strip().capitalize()),
            "path": MODEL_DIR / f"{name}.pt",
            # None if the file is missing
            "modified": found[name].stat().st_mtime if name in found else None,
        }
        for name in names
        if not name.endswith("_state")  # saved training progress, not a model
    }


@lru_cache(maxsize=5)
def load_model(path, modified):
    """Loads a model once. `modified` makes a retrained file load again."""
    model = UNet(device=DEVICE).to(DEVICE)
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
    return model


def to_data_url(image):
    buffer = io.BytesIO()
    save_images(image[None], buffer, format="PNG", padding=0)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def generate(model, n, steps, seed):
    """Generates images and returns everything the page shows about them."""
    network = load_model(model["path"], model["modified"])
    with generate_lock:
        start = time.perf_counter()
        torch.manual_seed(seed)
        images = pipeline.result(network, n, **STEP_CHOICES[steps][1]).cpu()
        seconds = time.perf_counter() - start
    return {
        "label": model["label"],
        "images": [to_data_url(image) for image in images],
        "quality": assess(images),
        "steps": STEP_CHOICES[steps][0],
        "seed": seed,
        "seconds": seconds,
    }


def check_model(model):
    """Loads a model and generates two quick images to see whether it works."""
    if model["modified"] is None:
        return {"ok": False, "message": "File is missing"}
    try:
        result = generate(model, n=2, steps="25", seed=0)
    except Exception as e:
        logger.exception(f"Check failed for {model['path']}")
        reason = str(e).strip().splitlines()[0][:150] if str(e).strip() else type(e).__name__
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
    form = {"model": DEFAULT_MODEL, "number": 4, "steps": DEFAULT_STEPS, "seed": ""}
    form.update({k: v for k, v in request.form.items() if k in form})
    return render_template(
        "index.html",
        models=models,
        checks=checks,
        form=form,
        step_choices={value: label for value, (label, _) in STEP_CHOICES.items()},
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
    model = find_models().get(request.form.get("model"))
    if model is None:
        return render_page(error="Select an image type."), 400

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

    try:
        result = generate(model, n, steps, seed)
    except Exception:
        logger.exception(f"Could not generate images with {model['path']}")
        error = f"The {model['label']} model could not generate images. See the server log."
        return render_page(error=error), 500
    return render_page(result=result)


@app.route("/check", methods=["POST"])
def check():
    models = find_models()
    wanted = request.form.get("check")
    if wanted != "all" and wanted not in models:
        return render_page(check_error="Select a model to check."), 400
    for name in models if wanted == "all" else [wanted]:
        last_checks[name] = {
            **check_model(models[name]),
            "modified": models[name]["modified"],
        }
    return render_page()


if __name__ == "__main__":
    # For local debugging only: FLASK_DEBUG=1 python app.py
    app.run()
