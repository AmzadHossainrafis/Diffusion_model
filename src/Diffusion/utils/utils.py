import hashlib
import os
import urllib.request

import torch
import torchvision
from PIL import Image
import matplotlib.pyplot as plt
import yaml


def plot_images(images):
    """
    Plots a grid of images in a single matplotlib figure.

    This function takes a batch of images, concatenates them into a single large image,
    and then plots this image. It is assumed that the images are PyTorch tensors.

    Parameters:
        images (torch.Tensor): A batch of images as a PyTorch tensor. The tensor shape
                               is expected to be (N, C, H, W), where N is the number of images,
                               C is the number of channels, H is the height, and W is the width.
    """
    plt.figure(figsize=(32, 32))
    plt.imshow(
        torch.cat(
            [
                torch.cat([i for i in images.cpu()], dim=-1),
            ],
            dim=-2,
        )
        .permute(1, 2, 0)
        .cpu()
    )
    plt.show()


def save_images(images, path, format=None, pnginfo=None, **kwargs):
    """
    Saves a grid of images as a single image file.

    This function takes a batch of images, arranges them into a grid using torchvision's
    make_grid function, and then saves the grid to a specified path. The images are
    expected to be PyTorch tensors.

    Parameters:
        images (torch.Tensor): A batch of images as a PyTorch tensor. The tensor shape
                               is expected to be (N, C, H, W), where N is the number of images,
                               C is the number of channels, H is the height, and W is the width.
        path (str or file object): Where the image will be saved.
        format (str, optional): The image format. Required when path is a file object.
        pnginfo (PIL.PngImagePlugin.PngInfo, optional): Text to store in a PNG file.
        **kwargs: Additional keyword arguments passed to torchvision.utils.make_grid function.
    """
    grid = torchvision.utils.make_grid(images, **kwargs)
    ndarr = grid.permute(1, 2, 0).to("cpu").numpy()
    im = Image.fromarray(ndarr)
    extra = {} if pnginfo is None else {"pnginfo": pnginfo}
    im.save(path, format=format, **extra)


def read_config(config_path):
    """
    arg :
    config_path : path to the config file

    return :
    config : config file in the form of dictionary


    """
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config


def download_file(url, path, sha256, report=lambda done, total: None):
    """
    Downloads a file and checks it. An incomplete or changed file is never kept.

    Parameters:
        url (str): The address of the file.
        path (str): Where to save it.
        sha256 (str): The checksum the file must have.
        report (callable): Called with the size in bytes so far and the total size.
    """
    part = f"{path}.part"
    checksum = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            total = int(response.headers.get("Content-Length", 0))
            with open(part, "wb") as file:
                while chunk := response.read(1 << 20):
                    file.write(chunk)
                    checksum.update(chunk)
                    report(file.tell(), total)
        if checksum.hexdigest() != sha256:
            name = os.path.basename(path)
            raise ValueError(f"the downloaded file {name} is incomplete or was changed")
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)
