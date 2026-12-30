import os
import sys
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from Diffusion.utils.paths import CONFIG_PATH, resolve_path
from Diffusion.utils.utils import read_config
from Diffusion.utils.logger import logger
from Diffusion.utils.exception import CustomException
from Diffusion.components.noise_sheduler import Diffusion
from Diffusion.components.custom import EMA


train_config =read_config(CONFIG_PATH)[
    "Train_config"
]


class Trainer:
    """
    A class to encapsulate the training process of a diffusion model.

    Attributes:
        device (str): The device (CPU or CUDA) on which the training will run.
        dataloader (DataLoader): The DataLoader object providing the dataset.
        model (torch.nn.Module): The neural network model to be trained.
        optimizer (torch.optim.Optimizer): The optimizer for training the model.
        mse (torch.nn.MSELoss): Mean Squared Error loss function.
        diffusion (Diffusion): The diffusion process object.
        logger (SummaryWriter): TensorBoard logger for tracking training progress.
        l (int): The length of the DataLoader (number of batches).

    Methods:
        setup_logging(name): Sets up logging with a specified name.
        train(train_steps, save_every): Trains the model for a specified number of steps.
        save_images(images, path): Saves images to a specified path. Placeholder for
        implementation.
    """

    def __init__(
        self, model, dataloader, diffusion, ema=train_config["ema_enable"], device=None
    ):
        """
        Initializes the Trainer class with model, dataloader, diffusion process, and device.

        Parameters:
            model (torch.nn.Module): The model to be trained.
            dataloader (DataLoader): The DataLoader for the dataset.
            diffusion (Diffusion): The diffusion process object.
            device (str, optional): The device to run the training on. Defaults to CUDA if available, else CPU.
        """

        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dataloader = dataloader
        self.model = model.to(self.device)
        self.device_type = torch.device(self.device).type
        self.optimizer = optim.AdamW(self.model.parameters(), lr=train_config["lr"])
        warmup_steps = max(1, train_config["warmup_steps"])
        self.scheduler = optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda step: min(1.0, (step + 1) / warmup_steps)
        )

        # bfloat16 is the most stable, but older GPUs only support float16, which needs
        # gradient scaling.
        self.amp_dtype = None
        if train_config["amp"] and self.device_type == "cuda":
            bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            self.amp_dtype = torch.bfloat16 if bf16 else torch.float16
        self.scaler = torch.amp.GradScaler(
            self.device_type, enabled=self.amp_dtype == torch.float16
        )

        self.mse = nn.MSELoss()
        self.diffusion = diffusion
        self.l = len(dataloader)
        self.ema = ema
        if self.ema:
            self.Ema = EMA(train_config["ema"])
            self.Ema_model = copy.deepcopy(self.model).eval().requires_grad_(False)
        if train_config["compile"]:
            # Compiles in place. torch.compile(model) would rename the checkpoint weights.
            self.model.compile()

    def save_checkpoint(self, ckpt_dir):
        """Saves the averaged (EMA) weights if enabled, otherwise the raw weights."""
        model, suffix = (self.Ema_model, "_ema") if self.ema else (self.model, "")
        name = f"{train_config['train_name']}{suffix}_ckpt_.pt"
        self.save_file(model.state_dict(), os.path.join(ckpt_dir, name))

    @staticmethod
    def save_file(data, path):
        """Saves to a temporary file first, so an interrupted save can't damage the old file."""
        torch.save(data, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)

    def save_state(self, path, step):
        """Saves everything needed to resume training."""
        state = {
            "step": step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
        }
        if self.ema:
            state["ema_model"] = self.Ema_model.state_dict()
            state["ema_step"] = self.Ema.step
        self.save_file(state, path)

    def load_state(self, path):
        """Restores the state written by save_state and returns the step it was saved at."""
        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if state["scaler"]:
            self.scaler.load_state_dict(state["scaler"])
        if self.ema:
            # Without saved EMA weights, start averaging from the restored model.
            self.Ema_model.load_state_dict(state.get("ema_model", state["model"]))
            self.Ema.step = state.get("ema_step", 0)
        return state["step"]

    def train_step(self, images):
        """Runs one optimizer step on a batch of images and returns the loss."""
        images = images.to(self.device, non_blocking=True)
        t = self.diffusion.sample_timesteps(images.shape[0]).to(self.device)
        x_t, noise = self.diffusion.noise_images(images, t)
        with torch.autocast(
            self.device_type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
        ):
            predicted_noise = self.model(x_t, t)
        loss = self.mse(predicted_noise.float(), noise)

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        if self.ema:
            self.Ema.step_ema(self.Ema_model, self.model)
        return loss.item()

    def train(
        self,
        train_steps=train_config["train_steps"],
        save_every=train_config["save_every"],
        resume=train_config["resume"],
    ):
        """
        Trains the model for a fixed number of steps, repeating the dataset as needed.

        Parameters:
            train_steps (int, optional): The total number of batches to train on, including
                those from a resumed run.
            save_every (int, optional): The number of steps between checkpoints.
            resume (bool, optional): Whether to continue from the last saved state, if any.
        """

        ckpt_dir = resolve_path(train_config["model_ckpt"])
        os.makedirs(ckpt_dir, exist_ok=True)
        state_path = os.path.join(ckpt_dir, f"{train_config['train_name']}_state.pt")

        try:
            logger.info("Initializing Trainer")
            logger.info(f"train_config {train_config}")
            logger.info(f"mixed precision: {self.amp_dtype}")

            step = 0
            if resume and os.path.isfile(state_path):
                step = self.load_state(state_path)
                logger.info(f"Resuming {state_path} from step {step} of {train_steps}")
            with tqdm(total=train_steps, initial=step) as pbar:
                while step < train_steps:
                    for images, _ in self.dataloader:
                        loss = self.train_step(images)
                        step += 1
                        pbar.update()
                        pbar.set_postfix(MSE=loss)
                        if step % save_every == 0 or step == train_steps:
                            self.save_checkpoint(ckpt_dir)
                            self.save_state(state_path, step)
                            # sampled_images = self.diffusion.sample(
                            #     self.model, n=train_config["num_sample"]
                            # )
                            # save_images(
                            #     sampled_images,
                            #     os.path.join(
                            #         train_config["figs"], f"prediction_on_{step}.jpg"
                            #     ),
                            # )
                        if step == train_steps:
                            break
        except Exception as e:
            logger.info(f"Error  occared {e}")
            raise CustomException(e, sys)
