"""
Turns captions into numbers the U-Net can use, with the text half of CLIP ViT-B/32
(https://arxiv.org/abs/2103.00020). CLIP is never trained here.
"""

import json
import os
import re
from functools import lru_cache

import torch
import torch.nn as nn
from Diffusion.utils.paths import resolve_path
from Diffusion.utils.utils import download_file

TEXT_DIR = resolve_path("artifacts/text_encoder")
WEIGHTS_PATH = os.path.join(TEXT_DIR, "clip_vit_b32_text.pt")
# Downloaded once, from OpenAI's own page. The checksums make sure that the files are
# complete and unchanged.
SOURCE = (
    "https://huggingface.co/openai/clip-vit-base-patch32/resolve/"
    "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/"
)
CHECKSUMS = {
    "vocab.json": "5047b556ce86ccaf6aa22b3ffccfc52d391ea4accdab9c2f2407da5b742d4363",
    "merges.txt": "f526393189112391ce6f9795d4695f704121ce452c3aad1f5335cc41337eba85",
    "pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
}
TEXT_DIM = 512  # the length of each word vector
MAX_WORDS = 77  # CLIP's limit, including the start and end marks


def download_text_encoder(report=lambda done, total: None):
    """Downloads CLIP (605 MB) if it is missing and keeps only the text half (254 MB)."""
    os.makedirs(TEXT_DIR, exist_ok=True)
    for name in ("vocab.json", "merges.txt"):
        path = os.path.join(TEXT_DIR, name)
        if not os.path.isfile(path):
            download_file(SOURCE + name, path, CHECKSUMS[name])
    if os.path.isfile(WEIGHTS_PATH):
        return
    name = "pytorch_model.bin"
    path = os.path.join(TEXT_DIR, name)
    download_file(SOURCE + name, path, CHECKSUMS[name], report)
    weights = rename_weights(torch.load(path, map_location="cpu", weights_only=True))
    torch.save(weights, WEIGHTS_PATH + ".part")
    os.replace(WEIGHTS_PATH + ".part", WEIGHTS_PATH)
    os.remove(path)


def rename_weights(clip):
    """Picks the text weights out of a CLIP checkpoint and gives them TextEncoder's names."""
    names = {
        "self_attn.out_proj": "self_attn.out_proj",
        "layer_norm1": "norm1",
        "layer_norm2": "norm2",
        "mlp.fc1": "linear1",
        "mlp.fc2": "linear2",
    }
    weights = {
        "words.weight": clip["text_model.embeddings.token_embedding.weight"],
        "positions": clip["text_model.embeddings.position_embedding.weight"],
    }
    for kind in ("weight", "bias"):
        weights[f"layers.norm.{kind}"] = clip[f"text_model.final_layer_norm.{kind}"]
        for i in range(12):
            old, new = f"text_model.encoder.layers.{i}", f"layers.layers.{i}"
            for theirs, ours in names.items():
                weights[f"{new}.{ours}.{kind}"] = clip[f"{old}.{theirs}.{kind}"]
            # PyTorch keeps query, key and value in one matrix
            weights[f"{new}.self_attn.in_proj_{kind}"] = torch.cat(
                [clip[f"{old}.self_attn.{part}_proj.{kind}"] for part in "qkv"]
            )
    # clone() leaves out the rest of the file that the tensors were a part of
    return {name: value.clone() for name, value in weights.items()}


class Tokenizer:
    """
    Splits captions into the word pieces that CLIP knows, and returns their numbers.

    CLIP starts with single letters and joins the most common pairs, in the order of
    merges.txt, until no known pair is left.
    """

    def __init__(self):
        with open(os.path.join(TEXT_DIR, "vocab.json"), encoding="utf-8") as file:
            self.numbers = json.load(file)
        with open(os.path.join(TEXT_DIR, "merges.txt"), encoding="utf-8") as file:
            pairs = file.read().splitlines()[1:]  # the first line is a version number
        self.order = {tuple(pair.split()): i for i, pair in enumerate(pairs)}
        self.start = self.numbers["<|startoftext|>"]
        self.end = self.numbers["<|endoftext|>"]
        self.pattern = re.compile(
            r"'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|(?:[^\s\w]|_)+"
        )
        # merges.txt writes every byte as a visible character. The ones that aren't
        # visible themselves are numbered from 256.
        visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
        hidden = [byte for byte in range(256) if byte not in visible]
        self.letters = {byte: chr(byte) for byte in visible}
        self.letters.update({byte: chr(256 + i) for i, byte in enumerate(hidden)})
        self.split_word = lru_cache(maxsize=100_000)(self.split_word)

    def split_word(self, word):
        """Returns the numbers of the pieces of one word."""
        pieces = [self.letters[byte] for byte in word.encode("utf-8")]
        pieces[-1] += "</w>"  # marks the end of a word
        while len(pieces) > 1:
            pairs = list(zip(pieces, pieces[1:]))
            first = min(pairs, key=lambda pair: self.order.get(pair, float("inf")))
            if first not in self.order:
                break
            joined, i = [], 0
            while i < len(pieces):
                if i < len(pairs) and pairs[i] == first:
                    joined.append(pieces[i] + pieces[i + 1])
                    i += 2
                else:
                    joined.append(pieces[i])
                    i += 1
            pieces = joined
        return [self.numbers[piece] for piece in pieces]

    def __call__(self, captions):
        """
        Parameters:
            captions (list): The captions, as strings.

        Returns:
            tuple: The numbers, of shape (captions, 77), and a mask of the same shape that is
                True for real words and False for filler. An empty caption has no real words.
        """
        numbers = torch.full((len(captions), MAX_WORDS), self.end, dtype=torch.int32)
        mask = torch.zeros(len(captions), MAX_WORDS, dtype=torch.bool)
        for row, caption in enumerate(captions):
            words = self.pattern.findall(caption.lower())
            if not words:
                continue
            pieces = [piece for word in words for piece in self.split_word(word)]
            pieces = [self.start, *pieces[: MAX_WORDS - 2], self.end]
            numbers[row, : len(pieces)] = torch.tensor(pieces, dtype=torch.int32)
            mask[row, : len(pieces)] = True
        return numbers, mask


def quick_gelu(x):
    """The approximation of GELU that CLIP was trained with."""
    return x * torch.sigmoid(1.702 * x)


class TextEncoder(nn.Module):
    """The text half of CLIP ViT-B/32: a transformer that returns one vector per word."""

    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(49408, TEXT_DIM)
        self.positions = nn.Parameter(torch.zeros(MAX_WORDS, TEXT_DIM))
        layer = nn.TransformerEncoderLayer(
            TEXT_DIM,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.0,
            activation=quick_gelu,
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(
            layer, 12, norm=nn.LayerNorm(TEXT_DIM), enable_nested_tensor=False
        )
        # Each word only looks at the words before it, so filler at the end has no effect.
        later = torch.ones(MAX_WORDS, MAX_WORDS, dtype=torch.bool).triu(1)
        self.register_buffer("later", later, persistent=False)

    @torch.no_grad()
    def forward(self, numbers):
        length = numbers.shape[1]
        x = self.words(numbers) + self.positions[:length]
        return self.layers(x, mask=self.later[:length, :length], is_causal=True)


def load_text_encoder(device):
    """Returns the frozen text encoder, and downloads it the first time."""
    download_text_encoder()
    encoder = TextEncoder()
    encoder.load_state_dict(
        torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    )
    return encoder.to(device).eval().requires_grad_(False)


class GuidedModel(nn.Module):
    """
    Makes a U-Net follow captions while it generates, so that every sampler can be used.

    The U-Net predicts the noise with and without the caption. The difference is what the
    caption asks for, and it is made larger (https://arxiv.org/abs/2207.12598).

    Parameters:
        model (UNet): A U-Net with text layers.
        text (torch.Tensor): The word vectors of one caption per image.
        text_mask (torch.Tensor): True for real words and False for filler.
        guidance (float): 1 only follows the caption. Higher values follow it more strictly,
            but give less varied images.
    """

    def __init__(self, model, text, text_mask, guidance=3.0):
        super().__init__()
        self.model = model
        self.text = text
        self.text_mask = text_mask
        self.guidance = guidance

    def forward(self, x, t):
        if self.guidance == 1:
            return self.model(x, t, self.text, self.text_mask)
        if x.device.type == "cpu":
            # One after the other, which needs half the memory and is no slower on a CPU.
            with_text = self.model(x, t, self.text, self.text_mask)
            without_text = self.model(x, t)
            return without_text + self.guidance * (with_text - without_text)
        both = self.model(
            torch.cat([x, x]),
            torch.cat([t, t]),
            torch.cat([self.text, self.text]),
            torch.cat([self.text_mask, torch.zeros_like(self.text_mask)]),
        )
        with_text, without_text = both.chunk(2)
        return without_text + self.guidance * (with_text - without_text)
