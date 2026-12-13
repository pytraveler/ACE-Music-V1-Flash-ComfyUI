"""Recognize local auxiliary weights without importing torch."""

import json
import logging
import os
import struct
from functools import lru_cache

from . import paths
from .constants import (
    ALIGNER_BYTES, ALIGNER_DIRNAME, ALIGNER_FILES, ALIGNER_KIND, ALIGNER_REPO,
    ASR_BYTES, ASR_DIRNAME, ASR_FILES, ASR_MARKER, ASR_MARKER_SHAPE, ASR_REPO, ASR_TOKENIZER_NAME,
    AUX_REVISIONS, CONFIG_NAME, REPACK_REPO, SHEETSAGE_BYTES, SHEETSAGE_MARKERS, SHEETSAGE_NAME, SHEETSAGE_PATH,
    VOCALS_BYTES, VOCALS_MARKERS, VOCALS_NAME, VOCALS_REPO, VOCALS_REVISION, WEIGHTS_NAME,
    WHISPER_BYTES, WHISPER_DIRNAME, WHISPER_FILES, WHISPER_GENERATION_NAME, WHISPER_REPO, WHISPER_TOKENIZER_NAME,
)

log = logging.getLogger(__name__)
HEADER_LIMIT = 4 << 20


def read_header(path: str) -> dict:
    """The tensor table of a safetensors file, without mapping the tensors.

    Eight bytes of little-endian length, then that many bytes of JSON. Around a
    hundred kilobytes of reading tells us the tensor names, dtypes and shapes,
    which is enough to recognise a checkpoint without touching seven gigabytes.
    """
    with open(path, "rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ValueError("Not a safetensors file: shorter than its own header")
        length = struct.unpack("<Q", raw)[0]
        if not 0 < length <= HEADER_LIMIT:
            raise ValueError("Not a safetensors file: implausible header length")
        body = handle.read(length)
    if len(body) != length:
        raise ValueError("Truncated safetensors header")
    header = json.loads(body.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Malformed safetensors header")
    return header



def identify(path):
    try:
        stat = os.stat(path)
        return _identified(path, stat.st_mtime_ns, stat.st_size)
    except OSError:
        return ""


@lru_cache(maxsize=512)
def _identified(path, modified, size):
    try:
        header = read_header(path)
        end = max(entry["data_offsets"][1] for key, entry in header.items() if key != "__metadata__")
        with open(path, "rb") as handle:
            if end + 8 + int.from_bytes(handle.read(8), "little") != size:
                return ""
        if end > 0 and all(marker in header for marker in SHEETSAGE_MARKERS):
            return "sheetsage"
        for name, key, shape, marker in (
            ("SheetSage2", "adapter.layers.0.attn.query_proj.lora_A.weight", [64, 1024], "token_embedding.weight"),
            ("MERT2", "layers.23.attn.key_proj.weight", [1024, 1024], "feature_extractor.mel_mean"),
        ):
            entry = header.get(key)
            if isinstance(entry, dict) and entry.get("shape") == shape and entry.get("dtype") == "F32" and marker in header:
                return name
        if all(marker in header for marker in VOCALS_MARKERS):
            return "vocals"
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        pass
    return ""


def _homes(root: str) -> list:
    """A root and its immediate subdirectories, which is as deep as this goes.

    Depth two covers every layout anyone actually has: the published folders
    under models/ace_music_flash, a Hugging Face snapshot whose files sit at its own top
    level, and a loose file dropped straight into models/vae. Deeper than that
    and a sweep of a large model tree starts costing real time for nothing.
    """
    found = [root]
    try:
        for entry in sorted(os.listdir(root)):
            path = os.path.join(root, entry)
            if os.path.isdir(path):
                found.append(path)
    except OSError:
        pass
    return found


def _expected_root() -> str:
    """Where the files are supposed to go, for a message that can be acted on."""
    override = os.environ.get(paths.ENV_ROOT)
    if override:
        return override
    try:
        return paths.models_root()
    except Exception:
        return os.path.join("ComfyUI", "models", "ace_music_flash")


def _link(repo: str, repo_path: str, revision: str = "main") -> str:
    return "https://huggingface.co/" + repo + "/resolve/" + AUX_REVISIONS.get(repo, revision) + "/" + repo_path


def find_sheetsage(roots=None) -> str:
    """SheetSage2's file, by its published name first and by its tensors second, or ""."""
    roots = paths.sheetsage_roots() if roots is None else roots
    for root in roots:
        for home in _homes(root):
            candidate = os.path.join(home, SHEETSAGE_NAME)
            if os.path.isfile(candidate) and identify(candidate) == "sheetsage":
                return candidate
    for root in roots:
        for home in _homes(root):
            try:
                entries = sorted(os.listdir(home))
            except OSError:
                continue
            for entry in entries:
                if entry.lower().endswith(".safetensors"):
                    candidate = os.path.join(home, entry)
                    if identify(candidate) == "sheetsage":
                        return candidate
    return ""


def _audio_encoders_root() -> str:
    override = os.environ.get(paths.ENV_ROOT)
    if override:
        return os.path.join(override, "audio_encoders")
    try:
        return paths.audio_encoders_root()
    except Exception:
        return os.path.join("ComfyUI", "models", "audio_encoders")


def sheetsage_missing_message(roots: list) -> str:
    """Where SheetSage2 goes and the link to it, for somebody who turned downloading off."""
    lines = [
        "SheetSage2, the model that reads a recording into a score, is not on this machine yet.",
        "",
        "It is one file ({:.2f} GB), the same one ComfyUI's own audio encoder loader reads:"
        .format(SHEETSAGE_BYTES / 1024 ** 3),
        "",
        "  " + _link(REPACK_REPO, SHEETSAGE_PATH),
        "  -> " + os.path.join(_audio_encoders_root(), SHEETSAGE_NAME),
        "",
    ]
    if roots:
        where = "1 place" if len(roots) == 1 else str(len(roots)) + " places"
        lines += ["Looked in " + where + ", including:", ""]
        lines += ["  " + path for path in roots[:6]]
    else:
        lines += ["There was nowhere to look: no ComfyUI model folders were found."]
    lines += ["", "Its weights are licensed CC BY-NC 4.0."]
    return "\n".join(lines)


def is_asr_folder(folder: str) -> bool:
    """A folder holding Qwen3-ASR-1.7B's weights and tokenizer: known by the projector's shape."""
    weights = os.path.join(folder, WEIGHTS_NAME)
    if not (os.path.isfile(weights) and os.path.isfile(os.path.join(folder, ASR_TOKENIZER_NAME))):
        return False
    try:
        entry = read_header(weights).get(ASR_MARKER)
    except Exception:
        log.debug("[ace_music_flash.discovery] cannot read %s", weights, exc_info=True)
        return False
    return isinstance(entry, dict) and entry.get("shape") == ASR_MARKER_SHAPE


def find_asr(roots=None) -> str:
    """The folder of Qwen3-ASR-1.7B's weights, or ""."""
    roots = paths.asr_roots() if roots is None else roots
    for root in roots:
        for home in _homes(root):
            if is_asr_folder(home):
                return home
    return ""


def asr_missing_message(roots: list) -> str:
    """Where the speech model goes and the links to it, for somebody who turned downloading off."""
    lines = [
        "Qwen3-ASR-1.7B, the speech model that recognises the sung words, is not on this machine yet.",
        "",
        "It is three files from Qwen's own release, the weights {:.2f} GB of them, kept together in one folder:"
        .format(ASR_BYTES / 1024 ** 3),
        "",
    ]
    lines += ["  " + _link(ASR_REPO, name) for name in ASR_FILES]
    lines += ["  -> " + os.path.join(_expected_root(), ASR_DIRNAME), ""]
    if roots:
        where = "1 place" if len(roots) == 1 else str(len(roots)) + " places"
        lines += ["Looked in " + where + ", including:", ""]
        lines += ["  " + path for path in roots[:6]]
    else:
        lines += ["There was nowhere to look: no ComfyUI model folders were found."]
    lines += ["", "Its weights are licensed Apache-2.0."]
    return "\n".join(lines)


def is_whisper_folder(folder: str) -> bool:
    """A folder holding Whisper large-v3 turbo's weights, its tokenizer and its generation config.

    The weights are known by their size alone (see ``WHISPER_BYTES``): a
    fine-tune of the same shape would hear differently.
    """
    weights = os.path.join(folder, WEIGHTS_NAME)
    if not all(os.path.isfile(os.path.join(folder, name)) for name in (WHISPER_TOKENIZER_NAME,
                                                                       WHISPER_GENERATION_NAME)):
        return False
    try:
        return os.path.isfile(weights) and os.path.getsize(weights) == WHISPER_BYTES
    except OSError:
        return False


def find_whisper(roots=None) -> str:
    """The folder of Whisper large-v3 turbo, or "": looked for where the speech model is."""
    roots = paths.asr_roots() if roots is None else roots
    for root in roots:
        for home in _homes(root):
            if is_whisper_folder(home):
                return home
    return ""


def whisper_missing_message(roots: list) -> str:
    """Where Whisper goes and the links to it, for somebody who turned downloading off."""
    lines = [
        "Whisper large-v3 turbo, which hears the words a second time, is not on this machine yet.",
        "",
        "It is three files from OpenAI's own release, the weights {:.2f} GB of them, kept together in one "
        "folder:".format(WHISPER_BYTES / 1024 ** 3),
        "",
    ]
    lines += ["  " + _link(WHISPER_REPO, name) for name in WHISPER_FILES]
    lines += ["  -> " + os.path.join(_expected_root(), WHISPER_DIRNAME), ""]
    if roots:
        where = "1 place" if len(roots) == 1 else str(len(roots)) + " places"
        lines += ["Looked in " + where + ", including:", ""]
        lines += ["  " + path for path in roots[:6]]
    else:
        lines += ["There was nowhere to look: no ComfyUI model folders were found."]
    lines += ["", "Its weights are licensed MIT."]
    return "\n".join(lines)


def is_aligner_folder(folder: str) -> bool:
    """A folder holding Qwen3-ForcedAligner's weights, known by what its config calls itself.

    The speech model and the aligner are the same files under the same names,
    and the aligner is the smaller of the two, so a size is no marker on its
    own; the config is six kilobytes and says which of them it is.
    """
    weights = os.path.join(folder, WEIGHTS_NAME)
    config = os.path.join(folder, CONFIG_NAME)
    if not (os.path.isfile(weights) and os.path.isfile(config)):
        return False
    try:
        with open(config, "r", encoding="utf-8") as handle:
            inner = json.load(handle).get("thinker_config") or {}
    except Exception:
        log.debug("[ace_music_flash.discovery] cannot read %s", config, exc_info=True)
        return False
    return isinstance(inner, dict) and inner.get("model_type") == ALIGNER_KIND


def find_aligner(roots=None) -> str:
    """The folder of the forced aligner's weights, or "".

    It is looked for where the speech model is looked for: whoever has one
    tends to have the other, downloaded as a collection.
    """
    roots = paths.asr_roots() if roots is None else roots
    for root in roots:
        for home in _homes(root):
            if is_aligner_folder(home):
                return home
    return ""


def aligner_missing_message(roots: list) -> str:
    """Where the aligner goes and the links to it, for somebody who turned downloading off."""
    lines = [
        "Qwen3-ForcedAligner-0.6B, which says when each word of a song is sung, is not on this "
        "machine yet.",
        "",
        "It is two files from Qwen's own release, {:.2f} GB of them, kept in one folder:".format(
            ALIGNER_BYTES / 1024 ** 3),
        "",
    ]
    lines += ["  " + _link(ALIGNER_REPO, name) for name in ALIGNER_FILES]
    lines += ["  -> " + os.path.join(_expected_root(), ALIGNER_DIRNAME), ""]
    if roots:
        where = "1 place" if len(roots) == 1 else str(len(roots)) + " places"
        lines += ["Looked in " + where + ", including:", ""]
        lines += ["  " + path for path in roots[:6]]
    else:
        lines += ["There was nowhere to look: no ComfyUI model folders were found."]
    lines += ["", "Its weights are licensed Apache-2.0.",
              "Only a line of words needs it: select the bars to sing instead, and nothing is."]
    return "\n".join(lines)


def aligner_tokenizer_message(dest: str) -> str:
    """Where the tokenizer the aligner reads words with comes from, and where it goes."""
    return "\n".join([
        "The words are read with the speech model's own tokenizer, and it is not on this machine:",
        "",
        "  " + _link(ASR_REPO, ASR_TOKENIZER_NAME),
        "  -> " + dest,
    ])


def find_vocals(roots=None) -> str:
    """The voice separator's weights: the released file by name and size, then a conversion by its tensors, or "".

    The released file is preferred when both are on the machine: it is the one
    the pack was checked against, in full precision.
    """
    roots = paths.search_roots() if roots is None else roots
    for root in roots:
        for home in _homes(root):
            candidate = os.path.join(home, VOCALS_NAME)
            try:
                if os.path.getsize(candidate) == VOCALS_BYTES:
                    return candidate
            except OSError:
                continue
    for root in roots:
        for home in _homes(root):
            try:
                entries = sorted(os.listdir(home))
            except OSError:
                continue
            for entry in entries:
                candidate = os.path.join(home, entry)
                lowered = entry.lower()
                if lowered.endswith(".ckpt") and _size(candidate) == VOCALS_BYTES:
                    return candidate
                if lowered.endswith(".safetensors") and identify(candidate) == "vocals":
                    return candidate
    return ""


def _size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return -1


def vocals_missing_message(roots: list) -> str:
    """Where the voice separator goes and the link to it, for somebody who turned downloading off."""
    lines = [
        "Mel-Band RoFormer, the model that separates the voice from a song, is not on this machine yet.",
        "",
        "It is one file ({:.2f} GB):".format(VOCALS_BYTES / 1024 ** 3),
        "",
        "  " + _link(VOCALS_REPO, VOCALS_NAME, VOCALS_REVISION),
        "  -> " + os.path.join(_expected_root(), VOCALS_NAME),
        "",
    ]
    if roots:
        where = "1 place" if len(roots) == 1 else str(len(roots)) + " places"
        lines += ["Looked in " + where + ", including:", ""]
        lines += ["  " + path for path in roots[:6]]
    else:
        lines += ["There was nowhere to look: no ComfyUI model folders were found."]
    lines += ["", "Its weights are licensed MIT."]
    return "\n".join(lines)
