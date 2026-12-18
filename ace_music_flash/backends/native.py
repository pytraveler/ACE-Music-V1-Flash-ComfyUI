"""Adapter for a complete native Flash installation."""

import inspect

from .kv import needs_local_cache


def operations():
    import nodes
    from comfy import samplers, supported_models, sd, model_detection, model_management
    from comfy_extras import nodes_ace
    from comfy.text_encoders import ace_music_flash
    from comfy.ldm.ace import music_flash_decoder

    if needs_local_cache(model_management.text_encoder_device()):
        raise RuntimeError("Native Flash needs KV prefetch with Dynamic VRAM. Set backend to auto or bundled.")
    if "ab3" not in samplers.KSampler.SAMPLERS or supported_models.AceMusicFlash not in supported_models.models:
        raise RuntimeError("Missing native AB3 or Flash model registration")
    if not (sd.VAE and music_flash_decoder.AceMusicFlashDecoder and ace_music_flash.AceMusicFlashTextEncoder):
        raise RuntimeError("Missing native Flash components")
    probe = {"embeddings.hk_music_token_pair_proj.weight": None, "layers.23.refiner_key": None}
    if model_detection.detect_unet_config(probe, "") != {"audio_model": "ace_music_flash"}:
        raise RuntimeError("Missing native Flash detector")
    common = {"clip", "caption", "lyrics", "duration", "seed", "plan_mode", "loop_depth"}
    for name, keys in (
        ("AceMusicFlashGenerateABC", common | {"max_abc_tokens"}),
        ("TextEncodeAceMusicFlash", common | {"abc", "use_abc"}),
        ("EmptyAceMusicFlashLatentAudio", {"seconds", "batch_size"}),
    ):
        cls = getattr(nodes_ace, name)
        if nodes.NODE_CLASS_MAPPINGS.get(name) is not cls or not keys.issubset(inspect.signature(cls.execute).parameters):
            raise RuntimeError(f"Missing or incompatible native node {name}")
        if not keys.issubset({field.id for field in cls.define_schema().inputs}):
            raise RuntimeError(f"Incompatible schema for {name}")
    return nodes_ace


def load(path, name):
    import nodes
    import folder_paths

    if not path.samefile(folder_paths.get_full_path_or_raise("checkpoints", name)):
        raise ValueError(f"Ambiguous checkpoint {name}")
    return nodes.CheckpointLoaderSimple().load_checkpoint(name)


def sample(model, cond, negative, latent, seed, steps, cfg, sampler="ab3", scheduler="simple"):
    import nodes

    if sampler == "midpoint":
        from .sampling import midpoint, sample_custom

        return sample_custom(model, cond, negative, latent, seed, steps, cfg, midpoint, scheduler)
    return nodes.KSampler().sample(model, seed, steps, cfg, sampler, scheduler, cond, negative, latent)[0]
