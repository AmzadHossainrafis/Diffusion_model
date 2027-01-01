import torch
import torch.nn as nn
from Diffusion.components.custom import (
    CrossAttention,
    SelfAttention,
    DoubleConv,
    Down,
    Up,
)
from Diffusion.utils.paths import CONFIG_PATH
from Diffusion.utils.utils import read_config

model_config = read_config(CONFIG_PATH)["model_config"]


TEXT_LAYERS = ("ca1", "ca2", "ca3", "ca4", "ca5")


class UNet(nn.Module):
    """
    Predicts the noise in an image, and can be guided by a caption.

    Parameters:
        c_in (int): The number of channels of the noisy image.
        c_out (int): The number of channels of the predicted noise.
        time_dim (int): The length of the timestep encoding.
        device (str): The device the model runs on.
        dropout (float): The dropout probability in the convolution blocks.
        text_dim (int, optional): The length of each word vector, 512 for CLIP ViT-B/32. By
            default the model has no text layers, like all models trained without captions.
    """

    def __init__(
        self,
        c_in=model_config["cha_in"],
        c_out=model_config["cha_out"],
        time_dim=model_config["time_dim"],
        device=model_config["device"],
        dropout=model_config["dropout"],
        text_dim=None,
    ):
        super().__init__()
        self.device = device
        self.time_dim = time_dim
        self.inc = DoubleConv(c_in, 64, dropout=dropout)
        self.down1 = Down(64, 128, dropout=dropout)
        self.sa1 = SelfAttention(128, 32)
        self.down2 = Down(128, 256, dropout=dropout)
        self.sa2 = SelfAttention(256, 16)
        self.down3 = Down(256, 256, dropout=dropout)
        self.sa3 = SelfAttention(256, 8)

        self.bot1 = DoubleConv(256, 512, dropout=dropout)
        self.bot2 = DoubleConv(512, 512, dropout=dropout)
        self.bot3 = DoubleConv(512, 256, dropout=dropout)

        self.up1 = Up(512, 128, dropout=dropout)
        self.sa4 = SelfAttention(128, 16)
        self.up2 = Up(256, 64, dropout=dropout)
        self.sa5 = SelfAttention(64, 32)
        self.up3 = Up(128, 64, dropout=dropout)
        self.sa6 = SelfAttention(64, 64)
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)
        # The average error of each colour channel at every timestep, which is taken off the
        # prediction. None if it wasn't measured, see measure_colour_offset.
        self.register_buffer("colour_offset", None)

        # One text layer after each self-attention layer, except the last: at 64x64 it would
        # cost the most and matter the least.
        self.text_dim = text_dim
        if text_dim is not None:
            self.ca1 = CrossAttention(128, text_dim)
            self.ca2 = CrossAttention(256, text_dim)
            self.ca3 = CrossAttention(256, text_dim)
            self.ca4 = CrossAttention(128, text_dim)
            self.ca5 = CrossAttention(64, text_dim)

    def load_state_dict(self, weights, *args, **kwargs):
        """Loads a checkpoint, with its colour offset if it has one."""
        offset = weights.get("colour_offset")
        if offset is not None:
            offset = torch.zeros_like(offset, device=self.outc.bias.device)
        self.colour_offset = offset
        return super().load_state_dict(weights, *args, **kwargs)

    def load_weights_without_text(self, weights):
        """
        Loads a model that was trained without captions. The text layers keep their starting
        values, so the model gives the same results as the one that is loaded.

        Parameters:
            weights (dict): The contents of a checkpoint file.
        """
        text_weights = {
            name: value
            for name, value in self.state_dict().items()
            if name.split(".")[0] in TEXT_LAYERS
        }
        if text_weights.keys() & weights.keys():
            raise ValueError(
                "These weights have text layers. Use load_state_dict instead."
            )
        self.load_state_dict({**text_weights, **weights})

    def pos_encoding(self, t, channels):
        inv_freq = 1.0 / (
            10000
            ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )
        pos_enc_a = torch.sin(t.repeat(1, channels // 2) * inv_freq)
        pos_enc_b = torch.cos(t.repeat(1, channels // 2) * inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        return pos_enc

    def forward(self, x, t, text=None, text_mask=None):
        """
        Parameters:
            x (torch.Tensor): The noisy images, of shape (N, C, 64, 64).
            t (torch.Tensor): The timestep of each image, of shape (N,).
            text (torch.Tensor, optional): The word vectors of the captions, of shape
                (N, words, text_dim). Without them the text layers are skipped.
            text_mask (torch.Tensor, optional): True for real words and False for filler, of
                shape (N, words). All False means an empty caption, which gives the same
                result as no text.

        Returns:
            torch.Tensor: The predicted noise, of the same shape as x.
        """
        if text is not None and self.text_dim is None:
            raise ValueError("This model has no text layers. Create it with text_dim.")

        def read_text(layer, x):
            return x if text is None else getattr(self, layer)(x, text, text_mask)

        timesteps = t
        t = t.unsqueeze(-1).type(torch.float)
        t = self.pos_encoding(t, self.time_dim)

        x1 = self.inc(x)
        x2 = self.down1(x1, t)
        x2 = self.sa1(x2)
        x2 = read_text("ca1", x2)
        x3 = self.down2(x2, t)
        x3 = self.sa2(x3)
        x3 = read_text("ca2", x3)
        x4 = self.down3(x3, t)
        x4 = self.sa3(x4)
        x4 = read_text("ca3", x4)

        x4 = self.bot1(x4)
        x4 = self.bot2(x4)
        x4 = self.bot3(x4)

        x = self.up1(x4, x3, t)
        x = self.sa4(x)
        x = read_text("ca4", x)
        x = self.up2(x, x2, t)
        x = self.sa5(x)
        x = read_text("ca5", x)
        x = self.up3(x, x1, t)
        x = self.sa6(x)
        output = self.outc(x)
        if self.colour_offset is not None:
            output = output - self.colour_offset[timesteps][:, :, None, None]
        return output
