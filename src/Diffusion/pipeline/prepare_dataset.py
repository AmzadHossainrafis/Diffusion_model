"""
Prepares the downloaded FFHQ photos and captions for text-to-image training:

    python src/Diffusion/pipeline/prepare_dataset.py

Reads dataset/ffhq_captioned_1024 and writes dataset/ffhq_captioned_64, which holds
images/00000.png to images/69999.png and captions.jsonl. The download is not changed.
"""

import io
import json
import os
import random
import tarfile
from multiprocessing import Pool
from PIL import Image
from tqdm import tqdm
from Diffusion.components.captions import clean_caption, shorten_caption
from Diffusion.utils.paths import PROJECT_ROOT

SOURCE = os.path.join(PROJECT_ROOT, "dataset", "ffhq_captioned_1024")
TARGET = os.path.join(PROJECT_ROOT, "dataset", "ffhq_captioned_64")
SIZE = 64


def find_shards(source=SOURCE):
    """Returns the paths of the .tar files of the downloaded dataset."""
    folder = os.path.join(source, "buckets", "p1024x1024")
    return sorted(
        os.path.join(folder, name)
        for name in os.listdir(folder)
        if name.endswith(".tar")
    )


def convert_shard(shard, target=TARGET):
    """
    Saves the photos of one .tar file as small PNGs and returns their captions.

    Lanczos resizing gives the same images as the FFHQ 64x64 set the face model was first
    trained on. Photos that are already there are skipped, so a stopped run can continue.

    Parameters:
        shard (str): The path to the .tar file.
        target (str): The folder to save in.

    Returns:
        dict: The caption of each photo, by FFHQ number, such as "00095".
    """
    captions = {}
    with tarfile.open(shard) as tar:
        for member in tar.getmembers():
            key, extension = os.path.splitext(member.name)
            if extension != ".json":
                continue
            number = json.load(tar.extractfile(member))["source_member_stem"]
            if not number.isdigit():
                raise ValueError(f"Unexpected photo number in {shard}: {number!r}")
            captions[number] = tar.extractfile(key + ".txt").read().decode().strip()

            path = os.path.join(target, "images", number + ".png")
            if not os.path.exists(path):
                photo = Image.open(io.BytesIO(tar.extractfile(key + ".jpg").read()))
                photo = photo.convert("RGB").resize(
                    (SIZE, SIZE), Image.Resampling.LANCZOS
                )
                photo.save(path + ".part", format="PNG")
                os.replace(path + ".part", path)
    return captions


def convert_photos(workers):
    """Converts every photo and returns all captions, by FFHQ number."""
    os.makedirs(os.path.join(TARGET, "images"), exist_ok=True)
    shards = find_shards()
    captions = {}
    with Pool(workers) as pool:
        for part in tqdm(
            pool.imap_unordered(convert_shard, shards), total=len(shards), desc="Photos"
        ):
            captions.update(part)
    return dict(sorted(captions.items()))


def prepare_caption(item):
    """Returns the line of captions.jsonl for one photo."""
    number, original = item
    full = clean_caption(original)
    # The photo number as the seed gives the same short versions every time.
    short, medium, tags = shorten_caption(full, random.Random(int(number)))
    return json.dumps(
        {
            "file": f"images/{number}.png",
            "full": full,
            "medium": medium,
            "short": short,
            "tags": tags,
        },
        ensure_ascii=False,
    )


def convert_captions(captions, workers):
    """Cleans all captions and saves them in captions.jsonl, one photo per line."""
    path = os.path.join(TARGET, "captions.jsonl")
    with Pool(workers) as pool, open(path + ".part", "w", encoding="utf-8") as file:
        lines = pool.imap(prepare_caption, captions.items(), chunksize=500)
        for line in tqdm(lines, total=len(captions), desc="Captions"):
            file.write(line + "\n")
    os.replace(path + ".part", path)


def main():
    workers = max(1, (os.cpu_count() or 1) - 2)
    captions = convert_photos(workers)
    convert_captions(captions, workers)


if __name__ == "__main__":
    main()
