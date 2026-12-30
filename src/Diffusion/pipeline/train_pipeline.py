from Diffusion.components.models import *
from Diffusion.components.data_loader import get_data
from Diffusion.components.noise_sheduler import Diffusion
from Diffusion.components.trainer import Trainer, train_config
from Diffusion.utils.paths import resolve_path


def main():
    data = get_data(resolve_path(train_config["dataset"]))
    model = UNet()
    diffusion = Diffusion()
    trainer = Trainer(model, data, diffusion)
    trainer.train()


if __name__ == "__main__":
    main()
