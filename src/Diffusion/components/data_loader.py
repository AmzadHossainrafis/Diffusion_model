import json
import os
import torch
import torchvision
from torch.utils.data import BatchSampler, DataLoader, Dataset
from torch.utils.data import RandomSampler, SequentialSampler
from tqdm import tqdm
from Diffusion.components.data_transformation import batch_transforms, load_transforms
from Diffusion.utils.logger import logger
from Diffusion.utils.paths import CONFIG_PATH
from Diffusion.utils.utils import read_config

data_config = read_config(CONFIG_PATH)["Train_config"]


class ImagesInMemory(Dataset):
    """
    Holds every image of a dataset in memory, already resized.

    Reading and resizing image files is far slower than training on them, so it is done
    only once, using several processes. A 64x64 image takes 12 KB, so 100,000 images need
    about 1.2 GB.

    Parameters:
        dataset_dir (str): The path to the dataset directory.
        num_workers (int): The number of processes that read the files.
    """

    def __init__(self, dataset_dir, num_workers):
        files = torchvision.datasets.ImageFolder(dataset_dir, transform=load_transforms)
        batches = DataLoader(files, batch_size=64, num_workers=num_workers)
        self.images = None
        self.labels = torch.tensor(files.targets)
        self.paths = [path for path, _ in files.samples]
        start = 0
        for images, _ in tqdm(batches, desc="Loading images"):
            if self.images is None:
                self.images = torch.empty(
                    len(files), *images.shape[1:], dtype=torch.uint8
                )
            self.images[start : start + len(images)] = images
            start += len(images)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, indices):
        """Returns a whole batch, given a list of indices."""
        return batch_transforms(self.images[indices]), self.labels[indices]


CAPTION_VERSIONS = ("full", "medium", "short", "tags")


class CaptionedImages(ImagesInMemory):
    """
    Holds images and their captions in memory. Made for the folder that
    pipeline/prepare_dataset.py writes.

    Every time an image is used, one version of its caption is chosen at random. Some
    captions are left out completely, which guidance needs (see GuidedModel).

    Parameters:
        dataset_dir (str): The folder with captions.jsonl and images/.
        num_workers (int): The number of processes that read the files.
        tokenizer (Tokenizer): Turns the captions into numbers.
        mix (dict): The chance of each caption version, and of "empty".
    """

    def __init__(self, dataset_dir, num_workers, tokenizer, mix):
        super().__init__(dataset_dir, num_workers)
        with open(
            os.path.join(dataset_dir, "captions.jsonl"), encoding="utf-8"
        ) as file:
            lines = [json.loads(line) for line in file]
        found = [os.path.relpath(path, dataset_dir) for path in self.paths]
        if found != [os.path.normpath(line["file"]) for line in lines]:
            raise ValueError(f"The images in {dataset_dir} don't match captions.jsonl")

        shape = (len(CAPTION_VERSIONS), len(lines), -1)
        numbers, mask = tokenizer(
            [line[version] for version in CAPTION_VERSIONS for line in lines]
        )
        self.numbers, self.mask = numbers.view(shape), mask.view(shape)
        self.chances = torch.tensor(
            [float(mix[v]) for v in (*CAPTION_VERSIONS, "empty")]
        )

    def __getitem__(self, indices):
        """Returns a whole batch, given a list of indices: images, (numbers, mask)."""
        indices = torch.as_tensor(indices)
        images = batch_transforms(self.images[indices])
        version = torch.multinomial(self.chances, len(indices), replacement=True)
        empty = version == len(CAPTION_VERSIONS)
        version[empty] = 0
        mask = self.mask[version, indices] & ~empty[:, None]
        return images, (self.numbers[version, indices], mask)

    def last_images(self, count):
        """Returns the last images, not mirrored, with their full captions."""
        images = batch_transforms(self.images[-count:], flip=0)
        return images, (self.numbers[0, -count:], self.mask[0, -count:])


def get_captioned_data(dataset_dir, tokenizer, config):
    """
    Returns the data for training with captions.

    Parameters:
        dataset_dir (str): The folder with captions.jsonl and images/.
        tokenizer (Tokenizer): Turns the captions into numbers.
        config (dict): The training settings.

    Returns:
        tuple: A DataLoader, and the images and captions that are held back for testing.
    """
    workers = min(config["num_workers"], os.cpu_count() or 1)
    dataset = CaptionedImages(dataset_dir, workers, tokenizer, config["caption_mix"])
    held_back = config["held_back"]
    if not 2 <= held_back <= len(dataset) - config["batch_size"]:
        raise ValueError(
            f"held_back is {held_back}, but there are {len(dataset)} images"
        )
    order = RandomSampler(range(len(dataset) - held_back))
    dataloader = DataLoader(
        dataset,
        sampler=BatchSampler(order, config["batch_size"], drop_last=True),
        batch_size=None,  # the sampler already makes the batches
        pin_memory=torch.cuda.is_available(),
    )
    logger.info(
        f"data loading done: {len(order)} images, {held_back} held back for testing"
    )
    return dataloader, dataset.last_images(held_back)


def get_data(
    dataset_dir,
    batch_size=data_config["batch_size"],
    shuffle=True,
    num_workers=data_config["num_workers"],
):
    """
    Returns a DataLoader object for the dataset at the specified directory.

    All images are read and resized first, then kept in memory. See ImagesInMemory.

    Parameters:
        dataset_dir (str): The path to the dataset directory.
        batch_size (int): The number of images per batch.
        shuffle (bool): Whether to shuffle the images every epoch.
        num_workers (int): The number of processes that read the image files.

    Returns:
        DataLoader: A DataLoader object for the dataset.
    """
    logger.info(f"...dataloader....")
    logger.info(f"current transforms {load_transforms}")

    dataset = ImagesInMemory(dataset_dir, min(num_workers, os.cpu_count() or 1))
    order = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    # A smaller last batch would make torch.compile recompile the model.
    batches = BatchSampler(order, batch_size, drop_last=len(dataset) >= batch_size)
    dataloader = DataLoader(
        dataset,
        sampler=batches,
        batch_size=None,  # the sampler already makes the batches
        pin_memory=torch.cuda.is_available(),
    )

    logger.info(f"data loading done: {len(dataset)} images")

    return dataloader
