"""Experimental ACE Flash LoRA stacks using isolated ComfyUI patcher clones."""

from pathlib import Path

from .constants import ADVANCED_CATEGORY, DEFAULTS, OPTIONS_TYPE

FOLDER = "ace_music_flash"


def paths():
    try:
        import folder_paths
    except ImportError:
        return {}
    files = {}
    for parent in folder_paths.get_folder_paths("loras"):
        home = Path(parent) / FOLDER
        if home.is_dir():
            for path in sorted(home.glob("*.safetensors")):
                if path.is_file() and path.resolve().parent == home.resolve():
                    files.setdefault(path.name, path)
    return files


def resolve(name):
    if not isinstance(name, str) or name not in (files := paths()):
        raise ValueError(f"Choose an ACE Flash adapter in models/loras/{FOLDER}.")
    return files[name]


class LoRA:
    CATEGORY = ADVANCED_CATEGORY
    RETURN_TYPES = (OPTIONS_TYPE,)
    RETURN_NAMES = ("options",)
    FUNCTION = "stack"
    DESCRIPTION = ("Experimental. Chain up to four ACE Flash linear adapters in order. "
                   "Use models/loras/ace_music_flash. Zero bypasses an adapter.")

    @classmethod
    def INPUT_TYPES(cls):
        strength = ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05})
        return {"required": {"adapter": (["off", *paths()],), "dit": strength, "lm": strength},
                "optional": {"options": (OPTIONS_TYPE,)}}

    @classmethod
    def IS_CHANGED(cls, adapter, **kwargs):
        if adapter == "off":
            return "off"
        stat = resolve(adapter).stat()
        return f"{stat.st_size}-{stat.st_mtime_ns}"

    def stack(self, adapter, dit, lm, options=None):
        opts = {**DEFAULTS, **(options or {})}
        if adapter != "off" and (dit or lm):
            resolve(adapter)
            layers = opts.get("loras", [])
            if len(layers) >= 4:
                raise ValueError("Chain at most four ACE Flash adapters.")
            opts["loras"] = [*layers, dict(name=adapter, dit=dit, lm=lm)]
        return (opts,)


def targets(state, weights):
    """Match exact linear module paths. Reject partial adapters and unrelated tensors."""
    import torch

    found = {"dit": {}, "lm": {}}
    remaining = set(state)
    for name in sorted(state):
        if name.endswith(".lora_A.weight"):
            prefix = name.removesuffix(".lora_A.weight")
            up = prefix + ".lora_B.weight"
        elif name.endswith(".lora_down.weight"):
            prefix = name.removesuffix(".lora_down.weight")
            up = prefix + ".lora_up.weight"
        else:
            continue
        key = prefix.removeprefix("model.").removeprefix("text_encoders.") + ".weight"
        kind = "dit" if key.startswith("diffusion_model.") else "lm"
        shape = weights[kind].get(key)
        down, top = state[name], state.get(up)
        if (not key.startswith(("diffusion_model.", "lm.")) or shape is None or top is None
                or top.ndim != 2 or down.ndim != 2 or not 1 <= down.shape[0] == top.shape[1] <= 1024
                or tuple(shape) != (top.shape[0], down.shape[1]) or key in found[kind].values()):
            raise ValueError(f"Unsupported ACE Flash LoRA pair {prefix}. Check target and rank.")
        alpha = prefix + ".alpha"
        if alpha in state and (state[alpha].numel() != 1 or not torch.isfinite(state[alpha]).all()):
            raise ValueError("Invalid LoRA alpha.")
        if not all(t.is_floating_point() and torch.isfinite(t).all() for t in (down, top)):
            raise ValueError("Expected finite floating point LoRA weights.")
        remaining.difference_update((name, up, alpha))
        found[kind][prefix] = key
    if remaining or not state:
        raise ValueError("Use a complete ACE Flash LoRA with A/B or down/up pairs only.")
    return found


def apply(model, clip, layers):
    import comfy.lora
    from safetensors.torch import load_file

    if len(layers) > 4:
        raise ValueError("Chain at most four ACE Flash adapters.")
    weights = {kind: {k: v.shape for k, v in obj.state_dict().items() if v.ndim == 2}
               for kind, obj in (("dit", model.model), ("lm", clip.cond_stage_model))}
    objects = dict(dit=model, lm=clip)
    cloned = set()
    reports = []
    for layer in layers:
        state = load_file(str(resolve(layer["name"])), device="cpu")
        mapping = targets(state, weights)
        report = dict(name=layer["name"], dit=0, lm=0)
        for kind, names in mapping.items():
            strength = layer[kind]
            if type(strength) not in (int, float) or not -2 <= strength <= 2:
                raise ValueError("Choose a LoRA strength from -2 to 2.")
            if not names or not strength:
                continue
            if kind not in cloned:
                objects[kind] = objects[kind].clone()
                cloned.add(kind)
            patches = comfy.lora.load_lora(state, names, log_missing=False)
            accepted = objects[kind].add_patches(patches, strength)
            if set(accepted) != set(names.values()):
                raise ValueError("ComfyUI could not apply all ACE Flash LoRA targets.")
            report[kind] = len(accepted)
        reports.append(report)
    return objects["dit"], objects["lm"], reports
