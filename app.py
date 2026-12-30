import base64
import io
import os
from functools import lru_cache

from flask import Flask, render_template, request
from Diffusion.pipeline.prediction_pipline import PredictionPipeline
from Diffusion.utils.paths import resolve_path
from Diffusion.utils.utils import save_images, plot_images
from Diffusion.components.models import *


pipeline = PredictionPipeline(img_size=64)

# Menu options: form value -> (label, checkpoint)
MODELS = {
    "celeba": ("Human face", resolve_path("artifacts/model_ckpt/celeba_ckpt.pt")),
    "anime_face": ("Anime face", resolve_path("artifacts/model_ckpt/anime_face_ckpt.pt")),
    "flower": ("Flowers", resolve_path("artifacts/model_ckpt/flower_ckpt.pt")),
}
DEFAULT_MODEL = "anime_face"
MAX_IMAGES = 10

app = Flask(__name__)


@lru_cache(maxsize=None)
def load_model(name):
    """Loads a model the first time it is requested, then keeps it in memory."""
    model = UNet().to("cuda")
    model.load_state_dict(torch.load(MODELS[name][1]))
    return model


def render_page(selected=DEFAULT_MODEL, **context):
    return render_template(
        "index.html",
        models={name: label for name, (label, _) in MODELS.items()},
        selected=selected,
        max_images=MAX_IMAGES,
        **context,
    )


@app.route("/")
def hello_world():
    return render_page()


@app.route("/predict", methods=["POST"])
def predict():
    name = request.form.get("model")
    if name not in MODELS:
        return render_page(error="Select an image type."), 400

    n = request.form.get("number", type=int)
    if n is None or not 1 <= n <= MAX_IMAGES:
        return render_page(name, error=f"Enter a number from 1 to {MAX_IMAGES}."), 400

    label, ckpt_path = MODELS[name]
    if not os.path.isfile(ckpt_path):
        error = f"The {label} model is not installed: {os.path.basename(ckpt_path)} is missing."
        return render_page(name, number=n, error=error), 503

    # Embed the image in the page, so simultaneous requests can't overwrite each other.
    buffer = io.BytesIO()
    save_images(pipeline.result(load_model(name), n), buffer, format="PNG", nrow=5)
    image = base64.b64encode(buffer.getvalue()).decode("ascii")
    return render_page(name, number=n, image=image)


if __name__ == "__main__":
    app.run(debug=True)
