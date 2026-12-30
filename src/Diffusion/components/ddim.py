import torch
from tqdm import tqdm


@torch.no_grad()
def ddim_sample(model, x, alpha_hat, sample_steps=100):
    """
    Deterministic DDIM sampling (https://arxiv.org/abs/2010.02502, eta = 0).

    Works with any model trained to predict noise with the DDPM objective, but calls it
    only `sample_steps` times instead of once per training step.

    Parameters:
        model (torch.nn.Module): The noise prediction model.
        x (torch.Tensor): The starting noise, of shape (N, C, H, W).
        alpha_hat (torch.Tensor): The cumulative product of alpha used in training.
        sample_steps (int): The number of model calls. Fewer is faster but less accurate.

    Returns:
        torch.Tensor: The generated images, in the normalised range used for training.
    """
    last_step = len(alpha_hat) - 1
    if not 1 <= sample_steps <= last_step:
        raise ValueError(
            f"sample_steps must be between 1 and {last_step}, got {sample_steps}"
        )

    # Timestep 0 is never sampled in training, so the last model call is at t = 1.
    steps = torch.linspace(last_step, 1, sample_steps).round().long().tolist()
    for i, next_i in zip(tqdm(steps, position=0), steps[1:] + [None]):
        t = torch.full((x.shape[0],), i, device=x.device, dtype=torch.long)
        predicted_noise = model(x, t)
        a = alpha_hat[i]
        a_next = torch.ones_like(a) if next_i is None else alpha_hat[next_i]
        x0 = (x - torch.sqrt(1 - a) * predicted_noise) / torch.sqrt(a)
        x = torch.sqrt(a_next) * x0 + torch.sqrt(1 - a_next) * predicted_noise
    return x
