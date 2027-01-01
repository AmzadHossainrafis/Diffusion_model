import copy
import os

import torch
from Diffusion.components.colour_offset import measure_colour_offset
from Diffusion.components.models import TEXT_LAYERS
from Diffusion.components.text import GuidedModel
from Diffusion.components.trainer import Trainer
from Diffusion.utils.logger import logger
from Diffusion.utils.paths import resolve_path
from Diffusion.utils.utils import save_images


class TextTrainer(Trainer):
    """
    Teaches a U-Net that can already draw to follow captions.

    The new text layers learn fast. The other layers learn slowly or not at all, so that
    the model doesn't forget what it knows. After every checkpoint it tests whether the
    captions are used, and draws some examples.

    Parameters:
        model (UNet): A U-Net with text layers.
        dataloader (DataLoader): Gives images and captions, see get_captioned_data.
        diffusion (Diffusion): The noise schedule.
        tokenizer (Tokenizer): Turns captions into numbers.
        encoder (TextEncoder): Turns those numbers into word vectors. It isn't trained.
        held_back (tuple): Images and captions that are never trained on.
        config (dict): The training settings.
        device (str, optional): Defaults to CUDA if available, else CPU.
    """

    def __init__(
        self,
        model,
        dataloader,
        diffusion,
        tokenizer,
        encoder,
        held_back,
        config,
        device=None,
    ):
        super().__init__(
            model,
            dataloader,
            diffusion,
            config["ema_enable"],
            device=device,
            config=config,
        )
        self.tokenizer = tokenizer
        self.encoder = encoder.to(self.device)
        self.held_back = held_back

    def parameter_groups(self):
        text, face = [], []
        for name, weight in self.model.named_parameters():
            (text if name.split(".")[0] in TEXT_LAYERS else face).append(weight)
        groups = [{"params": text, "lr": self.config["lr"]}]
        if self.config["face_lr"] > 0:
            groups.append({"params": face, "lr": self.config["face_lr"]})
        else:
            for weight in face:
                weight.requires_grad_(False)
        return groups

    def read_captions(self, labels):
        """Returns the word vectors and the mask for a batch of numbered captions."""
        numbers, mask = (part.to(self.device, non_blocking=True) for part in labels)
        return self.encoder(numbers), mask

    def predict_noise(self, x_t, t, labels):
        return self.model(x_t, t, *self.read_captions(labels))

    def finished_model(self):
        """Returns a copy of the model that doesn't make images too dark or too bright."""
        model = copy.deepcopy(super().finished_model()).eval()
        model.colour_offset = measure_colour_offset(
            model, self.diffusion.alpha_hat, self.held_back[0][:512]
        )
        return model

    def after_save(self, step):
        wrong, none = self.test_captions(self.saved_model)
        logger.info(
            f"step {step}: the error is {wrong:+.2%} with somebody else's caption "
            f"and {none:+.2%} without a caption"
        )
        if self.config["previews"]:
            self.draw_previews(self.saved_model, step)

    @torch.no_grad()
    def test_captions(self, model, count=512):
        """
        Measures on held-back images how much the error grows when the caption is wrong or
        missing. About 0% means that the model ignores captions.

        Every call uses the same noise, so the results of different steps can be compared.

        Returns:
            tuple: The growth with the caption of another image, and without a caption.
        """
        images, (numbers, mask) = self.held_back
        count = min(count, len(images))
        generator = torch.Generator().manual_seed(0)
        # At low timesteps the image itself shows what is in it, so captions hardly matter.
        timesteps = torch.randint(300, 900, (count,), generator=generator)
        errors = []
        for i in torch.arange(count).split(self.config["batch_size"]):
            x = images[i].to(self.device)
            t = timesteps[i].to(self.device)
            noise = torch.randn(x.shape, generator=generator).to(self.device)
            alpha_hat = self.diffusion.alpha_hat.to(self.device)[t][:, None, None, None]
            x_t = alpha_hat.sqrt() * x + (1 - alpha_hat).sqrt() * noise
            other = (i + 1) % count
            captions = (
                self.read_captions((numbers[i], mask[i])),
                self.read_captions((numbers[other], mask[other])),
                (None, None),
            )
            errors.append(
                torch.stack(
                    [
                        (model(x_t, t, *caption) - noise).square().mean((1, 2, 3))
                        for caption in captions
                    ]
                )
            )
        right, wrong, none = torch.cat(errors, dim=1)
        return (wrong / right).mean().item() - 1, (none / right).mean().item() - 1

    def draw_previews(self, model, step):
        """Draws one image per preview caption, always from the same starting noise."""
        captions = self.config["previews"]
        text, mask = self.read_captions(self.tokenizer(captions))
        guided = GuidedModel(model, text, mask, self.config["guidance"])
        with torch.random.fork_rng():  # the training itself stays repeatable
            torch.manual_seed(0)
            images = self.diffusion.sample(guided, len(captions), sampler="dpm")
        folder = resolve_path(self.config["figs"])
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{self.config['train_name']}_{step:06d}.png")
        save_images(images, path, nrow=4)
        logger.info(f"preview saved: {path}")
