import torch


@torch.no_grad()
def remove_colour_offset(model, alpha_hat, img_size=64, pairs=8, batch_size=4):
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

    Measures one timestep only. A model that was saved with a measurement of all timesteps,
    see measure_colour_offset, is left unchanged.

    Parameters:
        model (UNet): The noise prediction model, with its weights loaded.
        alpha_hat (torch.Tensor): The cumulative product of alpha used in training.
        img_size (int): The size of the images the model generates.
        pairs (int): The number of noise images to measure with. Each one is used twice,
            as x and -x, so that chance differences cancel out.
        batch_size (int): The number of images per model call. All 16 at once would need
            more than 4 GB of memory on a CPU.

    Returns:
        torch.Tensor: The offset of each colour channel that was removed (0 if unchanged).
    """
    bias = model.outc.bias
    if model.colour_offset is not None:
        return torch.zeros_like(bias)
    last_step = len(alpha_hat) - 1
    generator = torch.Generator().manual_seed(0)
    x = torch.randn((pairs, len(bias), img_size, img_size), generator=generator)
    x = torch.cat([x, -x]).to(bias.device)
    t = torch.full((batch_size,), last_step, device=bias.device, dtype=torch.long)

    was_training = model.training
    model.eval()
    predicted = torch.cat([model(part, t[: len(part)]) for part in x.split(batch_size)])
    offset = (predicted - x).mean((0, 2, 3))
    model.train(was_training)

    if offset.abs().max() <= alpha_hat[last_step].sqrt():
        return torch.zeros_like(offset)
    bias -= offset
    return offset


@torch.no_grad()
def measure_colour_offset(model, alpha_hat, images, points=21, batch_size=64):
    """
    Measures the average error in the predicted noise at every timestep.

    The error can change with the timestep, and then removing the error of the last timestep
    everywhere makes the generated images too dark or too bright. This needs real images,
    because at most timesteps the noise can't be told from the image otherwise.

    To use the result, set it as `model.colour_offset`. It is then saved with the weights.

    Parameters:
        model (UNet): The noise prediction model. Its own colour_offset is ignored.
        alpha_hat (torch.Tensor): The cumulative product of alpha used in training.
        images (torch.Tensor): Real images in the normalised range used for training, of
            shape (N, C, H, W). A few hundred that look like the training images on average.
        points (int): The number of timesteps to measure. The others are interpolated.
        batch_size (int): The number of images per model call.

    Returns:
        torch.Tensor: The error of each colour channel, of shape (timesteps, C).
    """
    device = model.outc.bias.device
    alpha_hat = alpha_hat.to(device)
    generator = torch.Generator().manual_seed(0)
    half = torch.randn((len(images) + 1) // 2, *images.shape[1:], generator=generator)
    noise = torch.cat([half, -half])[: len(images)]  # chance differences cancel out
    steps = torch.linspace(1, len(alpha_hat) - 1, points).round().long()

    was_training, own_offset = model.training, model.colour_offset
    model.eval()
    model.colour_offset = None
    errors = []
    for step in steps.tolist():
        signal, blur = alpha_hat[step].sqrt(), (1 - alpha_hat[step]).sqrt()
        total = 0
        for x, n in zip(images.split(batch_size), noise.split(batch_size)):
            x, n = x.to(device), n.to(device)
            t = torch.full((len(x),), step, device=device)
            total = total + (model(signal * x + blur * n, t) - n).mean((2, 3)).sum(0)
        errors.append(total / len(images))
    model.colour_offset = own_offset
    model.train(was_training)

    errors = torch.stack(errors).float()
    every_step = torch.arange(len(alpha_hat)).clamp(min=1)
    right = torch.searchsorted(steps, every_step).clamp(min=1)
    left = right - 1
    share = ((every_step - steps[left]) / (steps[right] - steps[left]))[:, None].to(
        device
    )
    return errors[left].lerp(errors[right], share)
