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
INT8 = "INT8 (Comfy-Org, 6.92 GB)"
BF16 = "BF16 (supermind, 10.65 GB)"
BF16_NAME = "ace_music_v1_flash_bf16.safetensors"
BF16_REPO = "supermind/ACE-Music-V1-Flash-BF16-comfyui"
BF16_REVISION = "bac6d539d2adf88d6659a4649b078525dc561bb6"
BF16_SIZE = 10645170395
BF16_SHA = "07fb85b6fd122c5de4b8f897548b9d2ecef677ae83eb0d4e3d3b4a33406995dd"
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
def compatible(path, size, mtime, file_id, dtype=None):
    """Check a bounded header and the end of the data without loading tensors."""
    try:
        with open(path, "rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 2 <= length <= min(size - 8, 32 << 20):
                return False
            data = json.loads(stream.read(length))
        meta = data.pop("__metadata__", {})
        if dtype:
            for prefix in ("model.diffusion_model", "text_encoders.lm"):
                if data[prefix + ".layers.0.mlp.down_proj.weight"]["dtype"] != dtype:
                    return False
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
        if name not in ("auto", INT8, BF16):
            path = locate(name)
            if path:
                return name, path
            raise FileNotFoundError(f"Missing selected checkpoint {name} in {roots()}")
        if name == BF16:
            filename, repo, revision = BF16_NAME, BF16_REPO, BF16_REVISION
            remote, size, sha, dtype = filename, BF16_SIZE, BF16_SHA, "BF16"
        else:
            filename, repo, revision = NAME, REPO, "main"
            remote, size, sha = "checkpoints/" + NAME, SIZE, SHA
            dtype = "I8" if name == INT8 else None
        if path := locate(filename):
            if dtype and not compatible(*fingerprint(path), dtype):
                raise ValueError(f"{filename} does not match {name}. Select a local file by name.")
            return filename, path
        candidates = []
        for candidate in choices():
            path = locate(candidate)
            if path and (not dtype or compatible(*fingerprint(path), dtype)):
                if not dtype:
                    return candidate, path
                candidates.append((candidate, path))
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            raise ValueError(f"Multiple local {name} checkpoints. Select a file by name in ACE Flash Options.")
        directories = roots()
        if not directories:
            raise RuntimeError("No checkpoints directory configured in ComfyUI")
        if policy != "auto":
            raise FileNotFoundError(
                f"Download disabled. Place {filename} in {directories[0]}\n"
                f"{download.endpoint()}/{repo}/resolve/{revision}/{remote}")
        for directory in directories:
            try:
                directory.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryFile(dir=directory):
                    pass
            except OSError:
                continue
            path = directory / filename
            part = path.with_suffix(".safetensors.part")
            if part.is_symlink() or path.is_symlink():
                raise ValueError("Refusing to download through a symbolic link")
            existing = part.stat().st_size if part.is_file() else 0
            download.check_space(str(directory), size - (existing if existing <= size else 0))
            item = download.Item(remote, str(path), size, sha)
            report = TransferReporter(progress, size, "ACE Flash") if progress else download._silent
            download.fetch_item(repo, item, revision, download.access_token(), 0, report)
            import folder_paths

            folder_paths.get_filename_list("checkpoints")
            return filename, locate(filename)
        raise PermissionError(f"No writable checkpoint folder among {directories}")
