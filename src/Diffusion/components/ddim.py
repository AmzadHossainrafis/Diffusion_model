import torch
from tqdm import tqdm


@torch.no_grad()
def ddim_sample(model, x, alpha_hat, sample_steps=None, eta=1.0):
    """
    DDIM sampling (https://arxiv.org/abs/2010.02502).

    Works with any model trained to predict noise with the DDPM objective, but calls it
    only `sample_steps` times instead of once per training step.

    Predicted images are clipped to [-1, 1]. With eta = 0, small errors in the predicted
    noise add up and leave visible noise in the images, so fresh noise is used by default.

    Parameters:
        model (torch.nn.Module): The noise prediction model.
        x (torch.Tensor): The starting noise, of shape (N, C, H, W).
        alpha_hat (torch.Tensor): The cumulative product of alpha used in training.
        sample_steps (int, optional): The number of model calls. Fewer is faster but less
            accurate. Defaults to 100, or fewer if the noise schedule is shorter.
        eta (float): The amount of fresh noise per step, from 0 (deterministic) to 1.

    Returns:
        torch.Tensor: The generated images, in the normalised range used for training.
    """
    last_step = len(alpha_hat) - 1
    if sample_steps is None:
        sample_steps = min(100, last_step)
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
        x0 = x0.clamp(-1, 1)
        predicted_noise = (x - torch.sqrt(a) * x0) / torch.sqrt(1 - a)
        sigma = eta * torch.sqrt((1 - a_next) / (1 - a) * (1 - a / a_next))
        x = (
            torch.sqrt(a_next) * x0
            + torch.sqrt(1 - a_next - sigma**2) * predicted_noise
            + sigma * torch.randn_like(x)
        )
    return x
