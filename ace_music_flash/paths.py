"""Locate local GGUFs, caches and persistent writer configuration."""
from __future__ import annotations
import logging
import os
import re

from .constants import AUDIO_ENCODERS_SUBDIR, MODELS_SUBDIR, WRITER_SUBDIR

log = logging.getLogger(__name__)

SCAN_FOLDERS = (MODELS_SUBDIR, "YuE2", AUDIO_ENCODERS_SUBDIR, "diffusion_models", "vae", "LLM", "checkpoints")

GGUF_SUBDIR = WRITER_SUBDIR
GGUF_FOLDERS = (WRITER_SUBDIR, "llm", "text_encoders", "clip", "transformers",
                "diffusion_models", "unet", "unet_gguf", "checkpoints")
GGUF_DEPTH = 2

ENV_ROOT = "ACE_FLASH_MODELS_ROOT"

USER_SUBDIR = "ace_music_flash"
_EXTENDED_LOCAL = re.compile(r"^\\\\[?.]\\[A-Za-z]:")


def is_network_path(value: str) -> bool:
    """Recognize UNC paths in portable catalogs and workflows on every host."""
    text = (value or "").strip().replace("/", "\\")
    return text.startswith("\\\\") and not _EXTENDED_LOCAL.match(text)


def refuse_network_path(value: str, field: str, advice: str) -> None:
    """Refuse a network location that arrived from outside this machine.

    Merely looking at a UNC path is an authentication attempt against whatever
    host it names, and it happens on the isfile call, long before anything
    judges the file. A workflow downloaded from a stranger, or a request to the
    ComfyUI API -- which has no CSRF token and is routinely served on --listen
    -- must not be able to make this machine reach out and introduce itself.

    Nothing legitimate is lost: a share holding your models is reachable
    through a drive letter or a mount point like any other folder.
    """
    if not is_network_path(value):
        return
    raise RuntimeError(
        "'" + value + "' is a network path, and " + field + " will not follow one."
        "\n\n" + advice
    )


def _folder_paths():
    try:
        import folder_paths
    except ImportError:
        return None
    return folder_paths


def shown(path) -> str:
    """A path as a browser on another machine may be told it: from ComfyUI's folder down, or the name alone.

    The routes answer whoever reaches ComfyUI's port, and a whole path says
    whose machine it is and how it is laid out. Inside ComfyUI's folder the
    part a person needs is the part below it ("models/LLM/x.gguf"); anywhere
    else only the file's name is given, and the machine's own console has the
    rest.
    """
    text = str(path or "").strip()
    if not text:
        return ""
    name = text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    if is_network_path(text):
        return name
    folder_paths = _folder_paths()
    base = getattr(folder_paths, "base_path", "") if folder_paths is not None else ""
    if not base:
        return name
    try:
        inner = os.path.relpath(os.path.abspath(text), os.path.abspath(base))
    except ValueError:
        return name
    if inner in (os.curdir, os.pardir) or inner.startswith(os.pardir + os.sep) or os.path.isabs(inner):
        return name
    return inner.replace(os.sep, "/")


def _override_root() -> str:
    """ACE_FLASH_MODELS_ROOT when ``search_roots`` would search it, otherwise "".

    The folders the pack writes to have to be the folder it then looks in, and
    until 2026-09-18 they were not: inside ComfyUI the override narrowed the
    search to itself while the downloads still went to ComfyUI/models, so a
    fetch succeeded and the next look found nothing, on every run. It surfaced
    when a test harness with the override set wrote stand-in weights into a
    production ComfyUI's models folder.
    """
    override = os.environ.get(ENV_ROOT)
    if not override or is_network_path(override) or not os.path.isdir(override):
        return ""
    return override


def models_root() -> str:
    """ComfyUI/models/ace_music_flash, registered and created on first use.

    This is the one directory the pack writes to, so it is also the only one it
    creates. Registering it with folder_paths is what lets a user redirect it
    later from extra_model_paths.yaml and have us follow without being told.
    ACE_FLASH_MODELS_ROOT, when it names a directory, wins over both: it is where
    the search looks, so it is where the downloads go.
    """
    folder_paths = _folder_paths()
    override = _override_root()
    if override:
        return override
    if folder_paths is None:
        root = os.environ.get(ENV_ROOT) or os.path.join(os.path.expanduser("~"), MODELS_SUBDIR)
        os.makedirs(root, exist_ok=True)
        return root

    try:
        registered = list(folder_paths.get_folder_paths(MODELS_SUBDIR))
    except KeyError:
        registered = []
    if registered:
        os.makedirs(registered[0], exist_ok=True)
        return registered[0]

    root = os.path.join(folder_paths.models_dir, MODELS_SUBDIR)
    try:
        folder_paths.add_model_folder_path(MODELS_SUBDIR, root)
    except Exception:
        log.debug("[ace_music_flash.paths] could not register %s", MODELS_SUBDIR, exc_info=True)
    os.makedirs(root, exist_ok=True)
    return root


def user_dir() -> str:
    """ComfyUI/user/ace_music_flash: what the pack keeps that is not a model.

    Not the pack's own folder, and that is the whole point of it being separate.
    ComfyUI Manager replaces a custom node directory wholesale when it updates
    one, which would throw away a runtime that took a download to get; the user
    directory survives that, and it is also what gets backed up when somebody
    moves an install.
    """
    folder_paths = _folder_paths()
    base = ""
    if folder_paths is not None:
        try:
            base = folder_paths.get_user_directory()
        except Exception:
            log.debug("[ace_music_flash.paths] no user directory from ComfyUI", exc_info=True)
    if not base:
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_user")
    return os.path.join(base, USER_SUBDIR)


def _add(roots: list, path: str) -> None:
    if not path:
        return
    if is_network_path(path):
        log.debug("[ace_music_flash.paths] skipping network root %s", path)
        return
    try:
        if not os.path.isdir(path):
            return
    except OSError:
        return
    key = os.path.normcase(os.path.abspath(path))
    if key not in {os.path.normcase(os.path.abspath(known)) for known in roots}:
        roots.append(path)


def gguf_roots() -> list:
    """Where a GGUF plausibly lives, which is not everywhere models live.

    Most of these names ComfyUI does not register: a stock install knows
    twenty-seven folders and ``LLM`` is not one of them, nor ``llm``, ``clip``
    or ``unet_gguf``. That is why every name is also tried under ``models_dir``
    directly -- on a real install that fallback, not the registry, is what finds
    the language models. The registered spellings are still asked for first, so
    a folder redirected in extra_model_paths.yaml is followed.

    The list is wider than it looks reasonable because people put GGUFs
    wherever their last node pack told them to. Breadth is cheap here: the
    search is bounded to GGUF_DEPTH levels, only ``.gguf`` names go any
    further, and a header is read at most once per file.

    The Hugging Face cache is swept too, which is where ``huggingface-cli
    download`` leaves a GGUF. It was left out at first on the assumption that
    reaching it meant walking every cached repository; measured, it does not --
    ``snapshot_dirs`` already narrows to ``models--*/snapshots/*``, and on a
    machine with nineteen of them the whole sweep cost four milliseconds.
    """
    roots: list = []
    folder_paths = _folder_paths()
    if folder_paths is None:
        _add(roots, os.path.join(models_root(), GGUF_SUBDIR))
    else:
        for name in GGUF_FOLDERS:
            try:
                registered = list(folder_paths.get_folder_paths(name))
            except KeyError:
                registered = []
            for path in registered:
                _add(roots, path)
            try:
                _add(roots, os.path.join(folder_paths.models_dir, name))
            except Exception:
                log.debug("[ace_music_flash.paths] no models_dir", exc_info=True)
    if override := _override_root():
        _add(roots, os.path.join(override, GGUF_SUBDIR))
    for cache_root in hf_cache_roots():
        for snapshot in snapshot_dirs(cache_root):
            _add(roots, snapshot)
    return roots


def hf_cache_roots() -> list:
    """Hugging Face cache roots, so a copy pulled by any other tool is found."""
    candidates = []
    hub = os.environ.get("HF_HUB_CACHE")
    if hub:
        candidates.append(hub)
    home = os.environ.get("HF_HOME")
    if home:
        candidates.append(os.path.join(home, "hub"))
    else:
        candidates.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
    roots: list = []
    for path in candidates:
        _add(roots, path)
    return roots


def snapshot_dirs(cache_root: str) -> list:
    """The snapshot directories inside one Hugging Face cache root."""
    found: list = []
    try:
        entries = sorted(os.listdir(cache_root))
    except OSError:
        return found
    for entry in entries:
        if not entry.startswith("models--"):
            continue
        snapshots = os.path.join(cache_root, entry, "snapshots")
        try:
            revisions = sorted(os.listdir(snapshots))
        except OSError:
            continue
        for revision in revisions:
            path = os.path.join(snapshots, revision)
            if os.path.isdir(path):
                found.append(path)
    return found


def repo_label(snapshot: str) -> str:
    """'HF cache: m-a-p/ACE Flash-3B@1a2b3c4d' for a snapshot directory."""
    repo = os.path.basename(os.path.dirname(os.path.dirname(snapshot)))
    pretty = repo.replace("models--", "", 1).replace("--", "/")
    return "HF cache: " + pretty + "@" + os.path.basename(snapshot)[:8]


def hf_repo_for(path: str) -> str:
    """'Qwen/Qwen3-VL-8B-Instruct-GGUF' for a file inside the HF cache, else "".

    A cache snapshot is named by its commit hash, so using the parent directory
    to tell two files of the same name apart would offer somebody a choice
    between their model and 'f982a07559d4a2f6c8744d840bf6fccab30eea96'.
    """
    walk = os.path.dirname(os.path.abspath(path))
    for _ in range(GGUF_DEPTH + 2):
        parent = os.path.dirname(walk)
        if os.path.basename(parent) == "snapshots":
            repo = os.path.basename(os.path.dirname(parent))
            if repo.startswith("models--"):
                return repo.replace("models--", "", 1).replace("--", "/")
            return ""
        if parent == walk:
            return ""
        walk = parent
    return ""


def audio_encoders_root() -> str:
    """ComfyUI/models/audio_encoders, where Comfy-Org's SheetSage2 file belongs.

    The same reasoning as for the checkpoint: it is where their repository puts
    it and where ComfyUI's own audio encoder loader looks, so one copy serves
    both. An existing registered path wins, and without ComfyUI the pack's own
    root stands in. With ACE_FLASH_MODELS_ROOT set it is the audio_encoders folder
    inside that root, where the search and the refusal message look.
    """
    folder_paths = _folder_paths()
    override = _override_root()
    if override:
        root = os.path.join(override, AUDIO_ENCODERS_SUBDIR)
        os.makedirs(root, exist_ok=True)
        return root
    if folder_paths is None:
        return os.path.join(models_root(), AUDIO_ENCODERS_SUBDIR)
    try:
        registered = [path for path in folder_paths.get_folder_paths(AUDIO_ENCODERS_SUBDIR)]
    except KeyError:
        registered = []
    for path in registered:
        try:
            if os.path.isdir(path):
                return path
        except OSError:
            continue
    if registered:
        os.makedirs(registered[0], exist_ok=True)
        return registered[0]
    root = os.path.join(folder_paths.models_dir, AUDIO_ENCODERS_SUBDIR)
    os.makedirs(root, exist_ok=True)
    return root


def comfy_roots() -> list:
    """Every ComfyUI model folder worth sweeping, in the order to sweep it."""
    roots: list = []
    folder_paths = _folder_paths()
    if folder_paths is None:
        return roots
    for name in SCAN_FOLDERS:
        try:
            registered = list(folder_paths.get_folder_paths(name))
        except KeyError:
            registered = []
        for path in registered:
            _add(roots, path)
        try:
            _add(roots, os.path.join(folder_paths.models_dir, name))
        except Exception:
            log.debug("[ace_music_flash.paths] no models_dir", exc_info=True)
    return roots



def checkout_sibling_root():
    """Optional model collection next to this checkout."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))), "models")


def search_roots():
    """Bounded, local-only search for auxiliary models."""
    roots = []
    override = os.environ.get(ENV_ROOT)
    if override:
        refuse_network_path(override, ENV_ROOT, "Use a local folder.")
        _add(roots, override)
        if roots:
            return roots
    for folder in comfy_roots():
        _add(roots, folder)
    for cache in hf_cache_roots():
        for snapshot in snapshot_dirs(cache):
            _add(roots, snapshot)
    _add(roots, checkout_sibling_root())
    return roots


def sheet_folders(repo, name):
    """The download folder first, then other local copies of the same upstream model."""
    override = os.environ.get(ENV_ROOT)
    upstream = repo.split("/")[-1]
    if override:
        refuse_network_path(override, ENV_ROOT, "Use a local folder.")
        return [os.path.join(override, name), os.path.join(override, upstream)]
    fp = _folder_paths()
    if fp is None:
        return [os.path.join(models_root(), name)]
    try:
        registered = list(fp.get_folder_paths(name))
    except KeyError:
        registered = []
    folders = [path for path in registered if path and not is_network_path(path)]
    folders.append(os.path.join(fp.models_dir, name))
    for root in comfy_roots():
        if os.path.basename(root) == AUDIO_ENCODERS_SUBDIR:
            _add(folders, os.path.join(os.path.dirname(root), name))
    _add(folders, os.path.join(fp.models_dir, upstream))
    for cache in hf_cache_roots():
        snapshots = os.path.join(cache, "models--" + repo.replace("/", "--"), "snapshots")
        if os.path.isdir(snapshots):
            for revision in sorted(os.listdir(snapshots)):
                _add(folders, os.path.join(snapshots, revision))
    return folders


def sheetsage_roots():
    roots = []
    local = search_roots()
    for path in local:
        _add(roots, os.path.join(path, AUDIO_ENCODERS_SUBDIR))
        if os.path.basename(path) == AUDIO_ENCODERS_SUBDIR:
            _add(roots, path)
    if not os.environ.get(ENV_ROOT):
        _add(roots, os.path.join(checkout_sibling_root(), "ComfyOrg-YuE2", AUDIO_ENCODERS_SUBDIR))
    return list(dict.fromkeys(roots + local))


def asr_roots():
    roots = search_roots()
    collections = list(roots)
    fp = _folder_paths()
    if fp and not os.environ.get(ENV_ROOT):
        try:
            custom = fp.get_folder_paths("custom_nodes")
        except KeyError:
            custom = []
        for path in custom:
            if is_network_path(path):
                continue
            pack = os.path.join(path, "YuE2-ComfyUI")
            if os.path.isdir(pack):
                _add(collections, os.path.join(os.path.dirname(os.path.realpath(pack)), "models"))
    for parent in collections:
        for folder in ("Qwen-ASR-collection", "whisper"):
            _add(roots, os.path.join(parent, folder))
    return roots
