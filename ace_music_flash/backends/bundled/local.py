"""Adapted from ComfyUI 7ab6aa1 on 2026-12-12. GPL-3.0. See NOTICE.md."""

import torch, logging
from tqdm.auto import trange
from comfy.k_diffusion.sampling import to_d, linear_multistep_coeff
from comfy import model_management, supported_models_base, model_detection
from comfy.model_base import BaseModel, ModelType
from comfy.latent_formats import LatentFormat
from comfy.sd import CLIP
import comfy.sd, comfy.conds, comfy.sample
from . import music_flash,music_flash_decoder,ace_music_flash

def sample_ab3(model, x, sigmas, extra_args=None, callback=None, disable=None):
    """Third-order Adams–Bashforth in sigma space with an explicit midpoint first step."""
    extra_args = {} if extra_args is None else extra_args
    times = sigmas.tolist()
    batch = x.new_ones(x.shape[0])
    history = []
    nodes = []
    for i in trange(len(times) - 1, desc="AB3 sampling", unit="step", disable=disable):
        t, end = times[i:i + 2]
        if t == end:
            continue
        denoised = model(x, batch * sigmas[i], **extra_args)
        d = to_d(x, sigmas[i], denoised)
        if callback is not None:
            callback(dict(x=x, i=i, sigma=sigmas[i], sigma_hat=sigmas[i], denoised=denoised))
        history = [d, *history[:2]]
        nodes = [*nodes[-2:], t]
        if len(nodes) == 1:
            mid = (t + end) / 2
            x_mid = x + (mid - t) * d
            d_mid = (x_mid - model(x_mid, batch * mid, **extra_args)) / mid
            x = x + (end - t) * d_mid
        else:
            order = len(nodes)
            grid = nodes + [end]
            coeffs = [linear_multistep_coeff(order, grid, order - 1, j) for j in range(order)]
            x = x + sum(weight * d for weight, d in zip(coeffs, history))
    return x

class FlashLatent(LatentFormat):
    latent_channels = 128
    latent_dimensions = 1
    temporal_downscale_ratio = 1920


class FlashModel(BaseModel):
    def __init__(self, model_config, device=None):
        super().__init__(model_config, ModelType.FLOW, device=device, unet_model=music_flash.AceMusicFlashDiT)

    def get_dynamic_vram__units(self):
        return list(self.diffusion_model.layers), []

    def extra_conds(self, **kwargs):
        out = super().extra_conds(**kwargs)
        device, dtype = kwargs["device"], self.get_dtype_inference()
        text, fixed, music = self.diffusion_model.prepare(
            kwargs["cross_attn"].to(device=device, dtype=dtype), kwargs["lyrics"].to(device=device, dtype=dtype),
            kwargs["audio_codes"].to(device=device), kwargs["noise"].shape[-1])
        out["c_crossattn"] = comfy.conds.CONDRegular(text)
        out["fixed"] = comfy.conds.CONDRegular(fixed)
        out["music"] = comfy.conds.CONDRegular(music)
        return out

class AceMusicFlash(supported_models_base.BASE):
    unet_config = {"audio_model": "ace_music_flash"}
    unet_extra_config = {}
    latent_format = FlashLatent
    supported_inference_dtypes = [torch.bfloat16, torch.float32]
    sampling_settings = {"multiplier": 1.0}
    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    def get_model(self, state_dict, prefix="", device=None):
        return FlashModel(self, device=device)

    def clip_target(self, state_dict={}):
        return supported_models_base.ClipTarget(ace_music_flash.AceMusicFlashTokenizer,
                                                ace_music_flash.AceMusicFlashTextEncoder)


class VAE(comfy.sd.VAE):
    def __init__(self, sd=None, device=None, config=None, dtype=None, metadata=None, no_init=False):
        if no_init:
            return
        fast_disk = comfy.storage.state_dict_fast_disk(sd)
        self.disable_offload = False
        self.not_video = False
        self.size = None

        self.downscale_index_formula = None
        self.upscale_index_formula = None
        self.extra_1d_channel = None
        self.crop_input = True
        self.handles_tiling = False
        self.format_encoded = None

        self.pad_channel_value = 0
        self.first_stage_model = music_flash_decoder.AceMusicFlashDecoder(comfy.ops.disable_weight_init)
        self.latent_channels = 128
        self.output_channels = 2
        self.upscale_ratio = self.downscale_ratio = 1920
        self.audio_sample_rate = 48000
        self.latent_dim = 1
        self.process_input = self.process_output = lambda audio: audio
        self.working_dtypes = [torch.float16, torch.float32]
        self.memory_used_decode = lambda shape, dtype: min(128, shape[-1]) * 4 * 2048 * 512 * model_management.dtype_size(dtype)
        def _no_encode(*args, **kwargs):
            raise RuntimeError("ACE Music Flash provides a decode-only audio model")
        self.memory_used_encode = _no_encode
        self.first_stage_model = self.first_stage_model.eval()

        if device is None:
            device = model_management.vae_device()
        self.device = device
        offload_device = model_management.vae_offload_device()
        if dtype is None:
            dtype = model_management.vae_dtype(self.device, self.working_dtypes)
        self.vae_dtype = dtype
        self.first_stage_model.to(self.vae_dtype)
        model_management.archive_model_dtypes(self.first_stage_model)
        self.output_device = model_management.intermediate_device()

        mp = comfy.model_patcher.CoreModelPatcher
        if self.disable_offload:
            mp = comfy.model_patcher.ModelPatcher
        self.patcher = mp(self.first_stage_model, load_device=self.device, offload_device=offload_device, fast_disk=fast_disk)
        self.first_stage_model.current_patcher = self.patcher

        m, u = self.first_stage_model.load_state_dict(sd, strict=False, assign=self.patcher.is_dynamic())
        if not self.patcher.is_dynamic():
            # Lazy parameters only exist after loading the state dict.
            self.first_stage_model.to(self.vae_dtype)
        if len(m) > 0:
            raise ValueError("Missing VAE keys {}".format(m))

        if len(u) > 0:
            logging.debug("Leftover VAE keys {}".format(u))

        logging.info("VAE load device: {}, offload device: {}, dtype: {}".format(self.device, offload_device, self.vae_dtype))
        self.model_size()


def load(path):
    """Load one self-contained Flash model without registering a core model type."""
    sd, metadata = comfy.utils.load_torch_file(str(path), safe_load=True, return_metadata=True)
    sd = comfy.checkpoint_convert.convert_checkpoint(sd)
    prefix = model_detection.unet_prefix_from_state_dict(sd)
    params = comfy.utils.calculate_parameters(sd, prefix)
    weight_dtype = comfy.utils.weight_dtype(sd, prefix)
    sd, metadata = comfy.utils.convert_old_quants(sd, prefix, metadata=metadata)
    config = AceMusicFlash({"audio_model": "ace_music_flash"})
    quant = comfy.utils.detect_layer_quantization(sd, prefix)
    if quant:
        config.quant_config = quant
        weight_dtype = None
    dtypes = config.supported_inference_dtypes
    device = model_management.get_torch_device()
    dtype = model_management.unet_dtype(model_params=params, supported_dtypes=dtypes, weight_dtype=weight_dtype)
    cast = model_management.unet_manual_cast(None if quant else dtype, device, dtypes)
    config.set_inference_dtype(dtype, cast, device=device)
    initial = model_management.unet_inital_load_device(params, dtype)
    model = config.get_model(sd, prefix, device=initial)
    patcher = comfy.model_patcher.CoreModelPatcher(
        model, load_device=device, offload_device=model_management.unet_offload_device(),
        fast_disk=comfy.storage.state_dict_fast_disk(sd))
    model.load_model_weights(sd, prefix, assign=patcher.is_dynamic())
    vae_sd = comfy.utils.state_dict_prefix_replace(sd, {"vae.": ""}, filter_keys=True)
    vae = VAE(sd=config.process_vae_state_dict(vae_sd), metadata=metadata)
    target = config.clip_target(state_dict=sd)
    clip_sd = config.process_clip_state_dict(sd)
    tokenizer = {**clip_sd, **{k: v for k, v in (metadata or {}).items() if k.endswith("_tokenizer_json")}}
    clip = CLIP(target, tokenizer_data=tokenizer, parameters=comfy.utils.calculate_parameters(clip_sd),
                state_dict=clip_sd)
    if initial != torch.device("cpu"):
        model_management.load_models_gpu([patcher], force_full_load=True)
    return patcher, clip, vae


def sample(model, cond, neg, latent, seed, steps, cfg, sampler="ab3", scheduler="simple"):
    x = latent["samples"]
    noise = comfy.sample.prepare_noise(x, seed)
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, steps)
    sampler = comfy.samplers.KSAMPLER(sample_ab3) if sampler == "ab3" else comfy.samplers.sampler_object(sampler)
    bar = comfy.utils.ProgressBar(len(sigmas) - 1)
    def progress(step, denoised, current, total):
        model_management.throw_exception_if_processing_interrupted()
        bar.update_absolute(step + 1, total)
    y = comfy.sample.sample_custom(model, noise, cfg, sampler, sigmas, cond, neg, x,
                                     seed=seed, callback=progress, noise_mask=latent.get("noise_mask"))
    return dict(latent, samples=y)
