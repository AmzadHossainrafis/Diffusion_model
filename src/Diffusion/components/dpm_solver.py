import math
import torch
from tqdm import tqdm


def choose_steps(alpha_hat, sample_steps):
    """
    Returns the timesteps to call the model at, from the noisiest down to 1.

    They are evenly spaced in the logarithm of the noise-to-image ratio. The solver needs
    this: with timesteps that are evenly spaced themselves, it is worse than DDIM.
    """
    last_step = len(alpha_hat) - 1
    log_ratio = ((1 - alpha_hat) / alpha_hat).log() / 2
    targets = torch.linspace(
        log_ratio[last_step], log_ratio[1], sample_steps, dtype=log_ratio.dtype
    )
    nearest = (log_ratio[1:, None] - targets).abs().argmin(0) + 1
    # With many steps, neighbours can round to the same timestep. Each is used once.
    return sorted(set(nearest.tolist()), reverse=True)


@torch.no_grad()
def dpm_solver_sample(model, x, alpha_hat, sample_steps=None):
    """
    SDE-DPM-Solver++(2M) sampling (https://arxiv.org/abs/2211.01095).

    Works with the same models as DDIM, but needs fewer model calls, because each step also
    uses the image predicted by the step before it.

    Fresh noise is added at every step. The versions without it (DPM-Solver++ and UniPC)
    carry the starting noise into the finished images of this project's FFHQ model.

    Parameters:
        model (torch.nn.Module): The noise prediction model.
        x (torch.Tensor): The starting noise, of shape (N, C, H, W).
        alpha_hat (torch.Tensor): The cumulative product of alpha used in training.
        sample_steps (int, optional): The number of model calls, 20 by default. Above about
            55 steps, slightly fewer calls are made, see choose_steps.

    Returns:
        torch.Tensor: The generated images, in the normalised range used for training.
    """
    last_step = len(alpha_hat) - 1
    if sample_steps is None:
        sample_steps = min(20, last_step)
    if not 2 <= sample_steps <= last_step:
        raise ValueError(
            f"sample_steps must be between 2 and {last_step}, got {sample_steps}"
        )

    alpha_hat = alpha_hat.double().cpu()
    steps = choose_steps(alpha_hat, sample_steps)
    signal = alpha_hat.sqrt().tolist()
    noise = (1 - alpha_hat).sqrt().tolist()

    previous_x0 = previous_h = None
    for i, next_i in zip(tqdm(steps, position=0), steps[1:] + [None]):
        t = torch.full((x.shape[0],), i, device=x.device, dtype=torch.long)
        x0 = ((x - noise[i] * model(x, t)) / signal[i]).clamp(-1, 1)
        if next_i is None:
            return x0

        # The size of this step, in the logarithm of the image-to-noise ratio
        h = math.log(signal[next_i] / noise[next_i]) - math.log(signal[i] / noise[i])
        estimate = x0
        if previous_x0 is not None:
            estimate = x0 + (x0 - previous_x0) * (h / previous_h / 2)
        x = (
            noise[next_i] / noise[i] * math.exp(-h) * x
            + signal[next_i] * -math.expm1(-2 * h) * estimate
            + noise[next_i] * math.sqrt(-math.expm1(-2 * h)) * torch.randn_like(x)
        )
        previous_x0, previous_h = x0, h
