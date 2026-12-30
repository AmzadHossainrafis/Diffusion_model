import torch
import torchvision
from Diffusion.utils.paths import CONFIG_PATH
from Diffusion.utils.utils import read_config


transform_config = read_config(CONFIG_PATH)[
    "Transform_config"
]

# Slow, and the same every time: applied once to each file, when training starts.
load_transforms = torchvision.transforms.Compose(
    [
        torchvision.transforms.Resize(transform_config["resize"]),
        torchvision.transforms.CenterCrop(transform_config["crop"]),
        torchvision.transforms.PILToTensor(),
    ]
)


def batch_transforms(images, flip=transform_config["flip"]):
    """
    Prepares a batch for training: random horizontal flips, then normalization.

    Handling the whole batch at once is much faster than one image at a time.

    Parameters:
        images (torch.Tensor): Images of shape (N, C, H, W) and type uint8.
        flip (float): The chance of flipping each image.

    Returns:
        torch.Tensor: Images of type float32, normalized with the configured mean and std.
    """
    flipped = torch.rand(len(images), 1, 1, 1) < flip
    images = torch.where(flipped, images.flip(-1), images).float() / 255
    mean = torch.tensor(transform_config["mean"]).view(-1, 1, 1)
    std = torch.tensor(transform_config["std"]).view(-1, 1, 1)
    return (images - mean) / std
