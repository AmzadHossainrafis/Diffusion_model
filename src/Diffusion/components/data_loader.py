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

data_config = read_config(CONFIG_PATH)[
    "Train_config"
]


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
        start = 0
        for images, _ in tqdm(batches, desc="Loading images"):
            if self.images is None:
                self.images = torch.empty(len(files), *images.shape[1:], dtype=torch.uint8)
            self.images[start : start + len(images)] = images
            start += len(images)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, indices):
        """Returns a whole batch, given a list of indices."""
        return batch_transforms(self.images[indices]), self.labels[indices]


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
