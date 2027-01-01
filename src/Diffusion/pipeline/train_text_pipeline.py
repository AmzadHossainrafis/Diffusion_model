"""
Teaches a model that was trained without captions to follow text:

    python src/Diffusion/pipeline/train_text_pipeline.py

The settings are in Text_config in config/config.yaml. The options below replace some of
them for one run, for example a short test that only trains the new text layers:

    python src/Diffusion/pipeline/train_text_pipeline.py --name test_a --steps 20000 --face-lr 0
"""

import argparse

import torch
from Diffusion.components.data_loader import get_captioned_data
from Diffusion.components.models import UNet
from Diffusion.components.noise_sheduler import Diffusion
from Diffusion.components.text import TEXT_DIM, Tokenizer, load_text_encoder
from Diffusion.components.text_trainer import TextTrainer
from Diffusion.utils.paths import CONFIG_PATH, resolve_path
from Diffusion.utils.utils import read_config


def read_settings():
    """Returns the training settings from config.yaml and the command line."""
    config = read_config(CONFIG_PATH)
    settings = {**config["Train_config"], **config["Text_config"]}
    parser = argparse.ArgumentParser(
        description="Train a face model to follow captions."
    )
    parser.add_argument("--name", default=settings["train_name"])
    parser.add_argument("--steps", type=int, default=settings["train_steps"])
    parser.add_argument("--face-lr", type=float, default=settings["face_lr"])
    options = parser.parse_args()
    return {
        **settings,
        "train_name": options.name,
        "train_steps": options.steps,
        "face_lr": options.face_lr,
    }


def main():
    settings = read_settings()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(device=device, text_dim=TEXT_DIM)
    weights = torch.load(
        resolve_path(settings["start_from"]), map_location="cpu", weights_only=True
    )
    model.load_weights_without_text(weights)

    encoder = load_text_encoder(device)
    tokenizer = Tokenizer()
    data, held_back = get_captioned_data(
        resolve_path(settings["dataset"]), tokenizer, settings
    )
    trainer = TextTrainer(
        model,
        data,
        Diffusion(device=device),
        tokenizer,
        encoder,
        held_back,
        settings,
        device,
    )
    trainer.train()


if __name__ == "__main__":
    main()
