import torch


@torch.no_grad()
def remove_colour_offset(model, alpha_hat, img_size=64, pairs=8):
    """
    Removes a constant error in the predicted noise that tints the generated images.

    A trained model can add the same small amount to a colour channel in every prediction.
    The training loss barely notices it, but sampling divides it by sqrt(alpha_hat), which
    multiplies it by more than 100 at the noisiest timesteps.

    At the last timestep the input is almost pure noise, so the model should return its
    input. The average difference is the error. The image itself can explain a difference
    of at most sqrt(alpha_hat), so a model below that limit is left unchanged.

    Changes only the bias of the model's output layer, in memory. The checkpoint file and
    the global random state are not touched.

    Parameters:
        model (UNet): The noise prediction model, with its weights loaded.
        alpha_hat (torch.Tensor): The cumulative product of alpha used in training.
        img_size (int): The size of the images the model generates.
        pairs (int): The number of noise images to measure with. Each one is used twice,
            as x and -x, so that chance differences cancel out.

    Returns:
        torch.Tensor: The offset of each colour channel that was removed (0 if unchanged).
    """
    bias = model.outc.bias
    last_step = len(alpha_hat) - 1
    generator = torch.Generator().manual_seed(0)
    x = torch.randn((pairs, len(bias), img_size, img_size), generator=generator)
    x = torch.cat([x, -x]).to(bias.device)
    t = torch.full((len(x),), last_step, device=bias.device, dtype=torch.long)

    was_training = model.training
    model.eval()
    offset = (model(x, t) - x).mean((0, 2, 3))
    model.train(was_training)

    if offset.abs().max() <= alpha_hat[last_step].sqrt():
        return torch.zeros_like(offset)
    bias -= offset
    return offset
