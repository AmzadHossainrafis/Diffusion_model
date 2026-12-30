import torchvision
from Diffusion.utils.paths import CONFIG_PATH
from Diffusion.utils.utils import read_config


transform_config = read_config(CONFIG_PATH)[
    "Transform_config"
]


transforms = torchvision.transforms.Compose(
    [
        torchvision.transforms.Resize(transform_config["resize"]),
        torchvision.transforms.CenterCrop(transform_config["crop"]),
        torchvision.transforms.RandomHorizontalFlip(transform_config["flip"]),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            transform_config["mean"], transform_config["std"]
        ),
    ]
)
