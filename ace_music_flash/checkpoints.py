"""Resolve only complete Flash checkpoints from ComfyUI's model roots."""

import json
import tempfile
import threading
from functools import lru_cache
from pathlib import Path, PureWindowsPath

from . import download
from .progress import TransferReporter

NAME = "ace_music_v1_flash_int8_convrot.safetensors"
SIZE = 6916029163
SHA = "488199ccb20e60b094a89b4f0a1e3a1d490a474e82eafe81ccb7c8baaa7fa71f"
REPO = "Comfy-Org/ACE-Music-V1-Flash"
KEYS = {
    "model.diffusion_model.embeddings.hk_music_token_pair_proj.weight",
    "model.diffusion_model.layers.23.refiner_key",
    "text_encoders.lm.initial_state.weight",
    "vae.bottleneck_block.act.inverse_beta",
    "vae.pre_split_block.transposed_conv.weight",
}
_LOCK = threading.Lock()


def roots():
    try:
        import folder_paths
    except ImportError:
        return []
    return [Path(p) for p in folder_paths.get_folder_paths("checkpoints")]


def fingerprint(path):
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns, (stat.st_dev, stat.st_ino)


@lru_cache(maxsize=1024)
def compatible(path, size, mtime, file_id):
    """Check a bounded header and the end of the data without loading tensors."""
    try:
        with open(path, "rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 2 <= length <= min(size - 8, 32 << 20):
                return False
            data = json.loads(stream.read(length))
        meta = data.pop("__metadata__", {})
        if not KEYS.issubset(data):
            return False
        for key in ("ace_lm_tokenizer_json", "ace_dit_tokenizer_json"):
            if key not in meta and "text_encoders." + key not in data:
                return False
        return 8 + length + max(v["data_offsets"][1] for v in data.values()) == size
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError):
        return False


def locate(name):
    """Validate the workflow name before following user-installed links for reads."""
    if (not isinstance(name, str) or not name or "\0" in name or PureWindowsPath(name).anchor or ":" in name or
            ".." in PureWindowsPath(name).parts or not name.lower().endswith(".safetensors")):
        raise ValueError(f"Expected a relative Flash checkpoint name, got {name!r}")
    for directory in roots():
        path = directory / name
        if path.is_file():
            if not compatible(*fingerprint(path)):
                raise ValueError(f"Invalid or incomplete ACE Music V1 Flash checkpoint: {name}")
            return path
    return None


def choices():
    if not roots():
        return []
    import folder_paths

    matches = []
    for name in folder_paths.get_filename_list("checkpoints"):
        if not name.lower().endswith(".safetensors"):
            continue
        try:
            if locate(name):
                matches.append(name)
        except (ValueError, OSError):
            continue
    return matches


def resolve(name="auto", policy="auto", progress=None):
    """A pinned plan or manual selection must never silently change files."""
    with _LOCK:
        if name != "auto":
            path = locate(name)
            if path:
                return name, path
            raise FileNotFoundError(f"Missing selected checkpoint {name} in {roots()}")
        if path := locate(NAME):
            return NAME, path
        for candidate in choices():
            if path := locate(candidate):
                return candidate, path
        directories = roots()
        if not directories:
            raise RuntimeError("No checkpoints directory configured in ComfyUI")
        if policy != "auto":
            raise FileNotFoundError(
                f"Download disabled. Place {NAME} in {directories[0]}\n"
                f"{download.endpoint()}/{REPO}/resolve/main/checkpoints/{NAME}")
        for directory in directories:
            try:
                directory.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryFile(dir=directory):
                    pass
            except OSError:
                continue
            path = directory / NAME
            part = path.with_suffix(".safetensors.part")
            if part.is_symlink() or path.is_symlink():
                raise ValueError("Refusing to download through a symbolic link")
            existing = part.stat().st_size if part.is_file() else 0
            download.check_space(str(directory), SIZE - (existing if existing <= SIZE else 0))
            item = download.Item("checkpoints/" + NAME, str(path), SIZE, SHA)
            report = TransferReporter(progress, SIZE, "ACE Flash") if progress else download._silent
            download.fetch_item(REPO, item, "main", download.access_token(), 0, report)
            import folder_paths

            folder_paths.get_filename_list("checkpoints")
            return NAME, locate(NAME)
        raise PermissionError(f"No writable checkpoint folder among {directories}")
