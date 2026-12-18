"""ComfyUI sampling shared by the private Flash backend and the native adapter."""


def midpoint(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """Explicit midpoint for flow models. Comfy returns denoised states, not velocities."""
    kwargs = extra_args or {}
    batch = x.new_ones(x.shape[0])
    times = sigmas.tolist()
    for i, (start, end) in enumerate(zip(times, times[1:])):
        if start == end:
            continue
        clean = model(x, batch * start, **kwargs)
        if callback is not None:
            callback(dict(x=x, i=i, sigma=sigmas[i], sigma_hat=sigmas[i], denoised=clean))
        mid = (start + end) / 2
        half = x + (mid - start) * ((x - clean) / start)
        velocity = (half - model(half, batch * mid, **kwargs)) / mid
        x = x + (end - start) * velocity
    return x


def sample_custom(model, cond, neg, latent, seed, steps, cfg, sampler, scheduler):
    import comfy.model_management
    import comfy.sample
    import comfy.samplers
    import comfy.utils

    x = latent["samples"]
    noise = comfy.sample.prepare_noise(x, seed)
    flow = model.get_model_object("model_sampling")
    if sampler is midpoint and scheduler == "simple":
        import torch

        sigmas = flow.sigma(torch.linspace(1.0, 0.0, steps + 1) * flow.multiplier)
    else:
        sigmas = comfy.samplers.calculate_sigmas(flow, scheduler, steps)
    if isinstance(sampler, str):
        sampler = comfy.samplers.sampler_object(sampler)
    else:
        sampler = comfy.samplers.KSAMPLER(sampler)
    bar = comfy.utils.ProgressBar(len(sigmas) - 1)

    def progress(step, denoised, current, total):
        comfy.model_management.throw_exception_if_processing_interrupted()
        bar.update_absolute(step + 1, total)

    y = comfy.sample.sample_custom(model, noise, cfg, sampler, sigmas, cond, neg, x,
                                   seed=seed, callback=progress, noise_mask=latent.get("noise_mask"))
    return dict(latent, samples=y)
