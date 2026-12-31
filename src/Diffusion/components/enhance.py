import hashlib
import os
import urllib.request
from functools import lru_cache

import torch
import torch.nn.functional as F
from Diffusion.utils.paths import resolve_path

ENHANCER_DIR = resolve_path("artifacts/enhancers")
# Downloaded once, from the authors' own releases. The checksums make sure that the files
# are complete and unchanged.
ENHANCERS = {
    "GFPGAN": {
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "sha256": "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
        "input_size": 512,  # the only size it accepts
    },
    "Real-ESRGAN": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "input_size": None,  # any size; the result is 4 times larger
    },
}
# GFPGAN only works on photos of human faces, so it is used for models whose file name
# starts with one of these. Real-ESRGAN handles everything else, but distorts real faces.
FACE_MODELS = ("humanface", "ffhq", "celeba")


def choose_enhancer(model_name):
    """Returns the name of the enhancer that suits the images of a model."""
    return "GFPGAN" if model_name.lower().startswith(FACE_MODELS) else "Real-ESRGAN"


def enhancer_path(name):
    return os.path.join(ENHANCER_DIR, os.path.basename(ENHANCERS[name]["url"]))


def download_enhancer(name, report=lambda done, total: None):
    """Downloads the weights if they are missing. `report` gets the size in bytes so far."""
    path = enhancer_path(name)
    if os.path.isfile(path):
        return
    os.makedirs(ENHANCER_DIR, exist_ok=True)
    part = f"{path}.part"
    checksum = hashlib.sha256()
    try:
        with urllib.request.urlopen(ENHANCERS[name]["url"], timeout=30) as response:
            total = int(response.headers.get("Content-Length", 0))
            with open(part, "wb") as file:
                while chunk := response.read(1 << 20):
                    file.write(chunk)
                    checksum.update(chunk)
                    report(file.tell(), total)
        if checksum.hexdigest() != ENHANCERS[name]["sha256"]:
            raise ValueError(f"the downloaded {name} file is incomplete or was changed")
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


@lru_cache(maxsize=len(ENHANCERS))
def load_enhancer(name, device):
    # Imported here, so that the rest of the app works without this package.
    from spandrel import ModelLoader

    return ModelLoader(device=device).load_from_file(enhancer_path(name)).eval()


@torch.no_grad()
def enhance(image, name, device):
    """
    Makes one image larger and sharper. The added detail is invented by the enhancer.

    Parameters:
        image (torch.Tensor): A uint8 image of shape (3, H, W).
        name (str): "GFPGAN" or "Real-ESRGAN".
        device (str): Where to run the enhancer.

    Returns:
        torch.Tensor: The enhanced uint8 image on the CPU.
    """
    model = load_enhancer(name, device)
    x = image[None].to(device).float() / 255
    size = ENHANCERS[name]["input_size"]
    if size:
        x = F.interpolate(x, size=size, mode="bicubic", antialias=True).clamp(0, 1)
    return (model(x)[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu()
