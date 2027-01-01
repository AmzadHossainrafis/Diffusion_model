import torch
import torch.nn.functional as F

# Limits set from this project's models: clean images measured below 4 for noise, and
# images from a faulty sampler measured 28 or more.
MAX_NOISE = 8
MIN_CONTRAST = 10
MIN_VARIETY = 10


def noise_level(images):
    """
    Estimates the grain in each image, on the 0-255 pixel scale.

    Uses a filter that ignores smooth areas and straight edges, and the median so that
    fine detail in part of an image doesn't count as noise.
    """
    kernel = torch.tensor([[1.0, -2, 1], [-2, 4, -2], [1, -2, 1]], device=images.device)
    gray = images.float().mean(1, keepdim=True)
    response = F.conv2d(gray, kernel[None, None]).abs().flatten(1)
    return response.median(1).values / 0.6745 / 6


def contrast(images):
    """Returns the spread of pixel values in each image. Near 0 means a blank image."""
    return images.float().std((1, 2, 3))


def variety(images):
    """Returns the difference between the two most similar images. Near 0 means copies."""
    return F.pdist(images.float().flatten(1)).min() / images[0].numel() ** 0.5


def assess(images):
    """
    Checks generated images for technical faults, using the worst image for each check.

    These checks catch broken output. They can't tell whether a face or flower looks right.

    Parameters:
        images (torch.Tensor): Images of shape (N, C, H, W) and type uint8.

    Returns:
        list: One dictionary per check, with the keys name, value, ok and note.
    """
    noise = noise_level(images).max().item()
    spread = contrast(images).min().item()
    checks = [
        ("Noise", noise, noise <= MAX_NOISE, "clean", "grainy"),
        ("Contrast", spread, spread >= MIN_CONTRAST, "normal", "blank or nearly blank"),
    ]
    if len(images) > 1:
        gap = variety(images).item()
        checks.append(
            ("Variety", gap, gap >= MIN_VARIETY, "all different", "near copies")
        )
    return [
        {"name": name, "value": value, "ok": ok, "note": good if ok else bad}
        for name, value, ok, good, bad in checks
    ]
