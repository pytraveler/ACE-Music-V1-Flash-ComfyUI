"""Support ComfyUI device-local and managed KV storage."""


def cache_state():
    """ComfyUI before the managed KV API allocates each cache directly on the device."""
    from comfy.text_encoders import llama

    if not hasattr(llama, "KVCacheModel"):
        return None
    from comfy.model_state import ModelState

    return ModelState()


def needs_local_cache(device):
    """Match make_prefetch_queue's opt-outs for dynamic ModelState storage."""
    from comfy import memory_management, model_management as mm

    return (memory_management.aimdo_enabled and not mm.is_device_cpu(device)
            and (mm.NUM_STREAMS == 0 or not mm.device_supports_non_blocking(device)))


def stage_caches(caches, state, device):
    """Keep ComfyUI's managed storage unless writable weights cannot be prefetched."""
    if not needs_local_cache(device):
        from comfy.text_encoders.llama import KVCacheModel

        return KVCacheModel(caches).load(state, device).caches

    for cache in caches:
        for owner, name in cache.state_tensors().values():
            tensor = getattr(owner, name)
            if tensor.is_meta:
                setattr(owner, name, tensor.new_zeros(tensor.shape, device=device))
    return caches
