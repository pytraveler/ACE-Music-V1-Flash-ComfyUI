"""Fetching the weights, resumably, with the bytes reported to the node.

Ported from the MiniMax-H3 Prompt Rewriter pack, where the same four details
were load-bearing and are here too:

- The token never reaches the CDN. A Hub URL answers 302 with a pre-signed
  link, and an Authorization header on that hop is a 400 rather than an ignored
  header. requests strips the header itself when a redirect crosses hosts,
  which is exactly the behaviour wanted.
- A signed link expires, so every retry re-requests the original Hub URL
  instead of a resolved one; resuming an hour later would otherwise write an
  error page into the middle of a checkpoint.
- Accept-Encoding: identity. A transparently gzipped response makes the bytes
  written disagree with both the Range offsets and the expected size.
- Space is checked before the first byte, because failing seven gigabytes into
  an eight gigabyte download costs the whole transfer.

Completion is tested by size. Bytes land in <name>.part and are renamed into
place only once whole, so a half-written checkpoint is never mistaken for a
model -- by this pack or by ComfyUI's own nodes, which read the same folder.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import time
from typing import NamedTuple

from . import paths
from .constants import (PACK, WRITER_AUTO, WRITER_NAME, WRITER_PATH, WRITER_BYTES,
                        WRITER_SUBDIR, WRITER_REPO, install_command)

log = logging.getLogger(__name__)

DEFAULT_ENDPOINT = "https://huggingface.co"
CHUNK_SIZE = 1 << 22
CONNECT_TIMEOUT = 15
READ_TIMEOUT = 60
MAX_ATTEMPTS = 5
BACKOFF_CAP = 30.0
RETRY_STATUS = (408, 425, 429, 500, 502, 503, 504)
SPACE_MARGIN = 1.02


class DownloadError(RuntimeError):
    """The transfer cannot proceed; retrying the same call will not help."""


class _Retryable(Exception):
    """A transient failure that another attempt may clear."""


class Item(NamedTuple):
    """One file to fetch: where it lives on the Hub and where it goes here."""

    repo_path: str
    dest: str
    size: int = 0
    sha256: str = ""


def _requests():
    """The HTTP library, named in the error when this Python has not got it.

    ComfyUI installs requests as a matter of course, so this is a message for
    the unusual environment rather than the usual one, and it names this
    interpreter because in a portable build a bare pip install goes somewhere
    the node will never look.
    """
    try:
        import requests
    except ImportError as error:
        raise DownloadError(
            "Downloading needs the requests package, and it is not installed in "
            "this Python.\n\nInstall it with:\n\n" + install_command("requests")
        ) from error
    return requests


_SESSIONS = {}
_OS_TRUST = {"on": False}


def _os_trust_adapter():
    """A requests adapter that trusts what Windows and the distribution trust.

    requests verifies against the certifi bundle, which knows nothing about a
    root installed locally. Plenty of machines have one: an antivirus or a
    company proxy that opens TLS to inspect it installs its own certificate
    authority in the system store, and from certifi's point of view every
    huggingface.co connection is then signed by a stranger.

    ssl.create_default_context loads that store, which is why a browser on the
    same machine is perfectly happy. Nothing is being skipped here -- the
    certificate is still verified, against the same authorities the rest of the
    operating system uses.
    """
    import ssl

    from requests.adapters import HTTPAdapter

    class _SystemTrust(HTTPAdapter):
        def init_poolmanager(self, *args, **kwargs):
            kwargs["ssl_context"] = ssl.create_default_context()
            return super().init_poolmanager(*args, **kwargs)

    return _SystemTrust()


def _session(os_trust: bool):
    requests = _requests()
    key = "os" if os_trust else "certifi"
    if key not in _SESSIONS:
        session = requests.Session()
        if os_trust:
            session.mount("https://", _os_trust_adapter())
        _SESSIONS[key] = session
    return _SESSIONS[key]


def _request(method: str, url: str, headers: dict, stream: bool = False):
    """One request, retried against the system trust store if certifi refuses.

    The switch is remembered, so a machine behind an inspecting proxy pays the
    failed handshake once rather than once per file.
    """
    requests = _requests()
    try:
        return _session(_OS_TRUST["on"]).request(
            method, url, headers=headers, stream=stream, allow_redirects=True,
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
    except requests.exceptions.SSLError:
        if _OS_TRUST["on"]:
            raise
        _OS_TRUST["on"] = True
        log.warning("[ace_music_flash.download] the certificate chain was not one certifi "
                    "knows, retrying against this machine's own trust store")
        return _session(True).request(
            method, url, headers=headers, stream=stream, allow_redirects=True,
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))


def _get(url: str, headers: dict, stream: bool = False):
    return _request("GET", url, headers, stream)


def content_length(url: str) -> int:
    """How big one file is, asked of the host that serves it, or 0 if it will not say.

    A HEAD rather than a releases API call. GitHub's API allows sixty anonymous
    requests an hour per address and answers 403 with no sizes at all once that
    is spent, which would leave a progress bar without a denominator exactly
    when a half-gigabyte download makes one worth having. This follows the
    redirect to wherever the bytes come from and carries no such limit.
    """
    try:
        response = _request("HEAD", url, _headers(None))
        if response.status_code >= 400:
            return 0
        return int(response.headers.get("Content-Length") or 0)
    except Exception:
        log.debug("[ace_music_flash.download] HEAD %s failed", url, exc_info=True)
        return 0


def _ssl_advice(error) -> str:
    return (
        "The connection to " + endpoint() + " could not be verified (" + type(error).__name__ + ")"
        + "\n\nThis is usually an antivirus or a company proxy opening TLS to "
        "inspect it. Point requests at the same certificates the rest of this "
        "machine uses by setting REQUESTS_CA_BUNDLE, or download the files by "
        "hand -- 'download' set to 'off' prints the links and the folders."
    )


def endpoint() -> str:
    from urllib.parse import urlsplit

    value = (os.environ.get("HF_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/")
    parts = urlsplit(value)
    if parts.username or parts.password or parts.query or parts.fragment:
        raise DownloadError("Use a plain HF_ENDPOINT and put credentials in HF_TOKEN")
    return value


def access_token():
    """A Hub token from the environment, or the one huggingface_hub has saved."""
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        value = os.environ.get(name)
        if value:
            return value.strip()
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def human_size(size: float) -> str:
    for unit, scale in (("GB", 1024 ** 3), ("MB", 1024 ** 2), ("KB", 1024)):
        if size >= scale:
            return "{:.2f} {}".format(size / scale, unit)
    return "{} B".format(int(size))


def _headers(token) -> dict:
    headers = {"User-Agent": PACK, "Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = "Bearer " + token
    return headers


def _interrupted() -> None:
    """Let a cancelled queue stop the transfer between chunks."""
    try:
        import comfy.model_management

        comfy.model_management.throw_exception_if_processing_interrupted()
    except ImportError:
        pass


def _safe_name(repo_path: str) -> str:
    """The leaf of a repository path, refusing anything that escapes a folder."""
    parts = [part for part in re.split(r"[/\\]", repo_path) if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts) or ":" in repo_path:
        raise DownloadError("refusing unsafe repository path " + repr(repo_path))
    return parts[-1]


def free_space(directory: str) -> int:
    probe = os.path.abspath(directory)
    while not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return shutil.disk_usage(probe).free


def check_space(directory: str, needed: int) -> None:
    """Refuse up front rather than filling the volume and failing at 99 percent."""
    if needed <= 0:
        return
    available = free_space(directory)
    if available < needed * SPACE_MARGIN:
        raise DownloadError(
            human_size(needed) + " is needed in " + directory + ", only "
            + human_size(available) + " is free."
        )


def _explain(status: int, what: str) -> str:
    if status in (401, 403):
        return (
            "HTTP {} for {} -- the repository is private or gated. Accept its "
            "licence on huggingface.co and set HF_TOKEN in the environment "
            "ComfyUI runs in.".format(status, what)
        )
    if status == 404:
        return "HTTP 404 for {} -- no such repository, revision, or file.".format(what)
    return "HTTP {} for {}".format(status, what)


def _pause(attempt: int) -> float:
    return min(2.0 ** attempt, BACKOFF_CAP)


def list_repo_files(repo_id: str, revision: str = "main", token=None) -> dict:
    """Every file in a repository and its size, as one request."""
    requests = _requests()
    url = "{}/api/models/{}/tree/{}?recursive=1".format(endpoint(), repo_id, revision)
    try:
        response = _get(url, _headers(token))
    except requests.exceptions.SSLError as error:
        raise DownloadError(_ssl_advice(error)) from error
    except requests.RequestException as error:
        raise DownloadError("Could not reach " + endpoint() + ": " + str(error)) from error
    if response.status_code >= 400:
        raise DownloadError(_explain(response.status_code,
                                     "'" + repo_id + "' (" + revision + ")"))
    sizes = {}
    for entry in response.json():
        if entry.get("type") != "file":
            continue
        lfs = entry.get("lfs") or {}
        sizes[entry["path"]] = int(lfs.get("size") or entry.get("size") or 0)
    return sizes


def plan(repo_id: str, wanted: dict, revision: str = "main", token=None) -> list:
    """Turn 'this repository path goes to that local file' into sized items.

    The sizes come from the Hub rather than from a table in this pack, so the
    space check and the progress bar are right on the day rather than right on
    the day this was written. A path that has disappeared from the repository
    is said out loud here instead of becoming a 404 mid-transfer.
    """
    from .constants import AUX_DIGESTS, AUX_REVISIONS

    sizes = list_repo_files(repo_id, revision, token)
    items = []
    for repo_path, dest in wanted.items():
        if repo_path not in sizes:
            raise DownloadError(
                "'" + repo_id + "' no longer has " + repo_path
                + ". The repository has been rearranged; update this pack.")
        _safe_name(repo_path)
        digest = AUX_DIGESTS.get((repo_id, repo_path), "") if revision == AUX_REVISIONS.get(repo_id) else ""
        items.append(Item(repo_path, dest, sizes[repo_path], digest))
    return items


def _finalize(part: str, item: Item) -> int:
    import hashlib

    dest = item.dest
    if item.sha256:
        digest = hashlib.sha256()
        with open(part, "rb") as stream:
            for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
                _interrupted()
                digest.update(chunk)
        if digest.hexdigest() != item.sha256:
            os.remove(part)
            raise DownloadError(f"SHA-256 mismatch for {item.repo_path}. Please retry.")
        if os.path.lexists(dest):
            raise DownloadError(f"File appeared during download: {dest}")
    final = os.path.getsize(part)
    os.replace(part, dest)
    return final


def _stream_to_part(item: Item, url: str, token, base: int, on_progress) -> int:
    """Fetch one file, resuming its .part remainder when the server allows it.

    'base' is the absolute byte count of every other item, so the reported
    position stays right whether Range is honoured or the transfer restarts
    from zero.
    """
    requests = _requests()
    part = item.dest + ".part"
    name = os.path.basename(item.dest)
    os.makedirs(os.path.dirname(item.dest) or ".", exist_ok=True)

    offset = os.path.getsize(part) if os.path.isfile(part) else 0
    if item.size and offset >= item.size:
        if offset == item.size:
            return _finalize(part, item)
        os.remove(part)
        offset = 0

    headers = _headers(token)
    if offset:
        headers["Range"] = "bytes={}-".format(offset)

    try:
        response = _get(url, headers, stream=True)
    except requests.exceptions.SSLError as error:
        raise DownloadError(_ssl_advice(error)) from error
    except requests.RequestException as error:
        raise _Retryable(type(error).__name__) from None

    with response:
        if response.status_code in RETRY_STATUS:
            raise _Retryable("HTTP {}".format(response.status_code))
        if response.status_code >= 400:
            raise DownloadError(_explain(response.status_code, item.repo_path))

        mode = "ab"
        if offset and response.status_code != 206:
            log.warning("[ace_music_flash.download] %s: range ignored, restarting",
                        item.repo_path)
            offset = 0
            mode = "wb"

        written = offset
        on_progress(base + written, name)
        try:
            with open(part, mode) as handle:
                for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                    if not chunk:
                        continue
                    _interrupted()
                    handle.write(chunk)
                    written += len(chunk)
                    on_progress(base + written, name)
        except requests.RequestException as error:
            raise _Retryable(type(error).__name__) from None

    if item.size and os.path.getsize(part) != item.size:
        raise _Retryable("{}: {} bytes written, expected {}".format(
            item.repo_path, os.path.getsize(part), item.size))
    return _finalize(part, item)


def fetch_item(repo_id: str, item: Item, revision: str, token, base: int,
               on_progress) -> int:
    """One file, retried on the failures that another attempt can clear."""
    url = "{}/{}/resolve/{}/{}".format(endpoint(), repo_id, revision, item.repo_path)
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return _stream_to_part(item, url, token, base, on_progress)
        except _Retryable as error:
            last_error = error
            log.warning("[ace_music_flash.download] %s failed on attempt %d/%d: %s",
                        item.repo_path, attempt, MAX_ATTEMPTS, error)
            if attempt < MAX_ATTEMPTS:
                time.sleep(_pause(attempt))
        except OSError as error:
            raise DownloadError(
                "Could not write '" + item.dest + "': " + str(error)) from error
    raise DownloadError(
        "Gave up on '" + item.repo_path + "' after {} attempts: {}".format(
            MAX_ATTEMPTS, last_error))


def fetch_url(url: str, dest: str, size: int = 0, base: int = 0,
              on_progress=None, label: str = "") -> int:
    """One file from a plain URL, with the same resume and retries as a Hub file.

    The llama.cpp runtime does not come from the Hub, and that is the only
    difference: it wants the resumed .part file, the backoff, the system trust
    store and the cancellable chunk loop just as much as a model does. No token
    is sent -- a Hub credential has no business travelling to another host.
    """
    item = Item(label or os.path.basename(dest), dest, int(size or 0))
    report = on_progress if on_progress is not None else _silent
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return _stream_to_part(item, url, None, base, report)
        except _Retryable as error:
            last_error = error
            log.warning("[ace_music_flash.download] %s failed on attempt %d/%d: %s",
                        item.repo_path, attempt, MAX_ATTEMPTS, error)
            if attempt < MAX_ATTEMPTS:
                time.sleep(_pause(attempt))
        except OSError as error:
            raise DownloadError(
                "Could not write '" + dest + "': " + str(error)) from error
    raise DownloadError(
        "Gave up on '" + url + "' after {} attempts: {}".format(MAX_ATTEMPTS, last_error))


def fetch(repo_id: str, wanted: dict, title: str, progress=None,
          revision: str = "main", sizes=None) -> int:
    """Mirror the named files of one repository, skipping what is already whole.

    Leave conflicting local files alone. Pin revisions for the auxiliary models.
    """
    from .constants import AUX_REVISIONS
    from .progress import TransferReporter

    if revision == "main":
        revision = AUX_REVISIONS.get(repo_id, revision)
    token = access_token()
    if sizes is None:
        if progress is not None:
            progress.text("Listing " + repo_id)
        items = plan(repo_id, wanted, revision, token)
    else:
        items = []
        for name, dest in wanted.items():
            _safe_name(name)
            items.append(Item(name, dest, sizes[name]))

    total = sum(item.size for item in items)
    pending = []
    transferred = 0
    for item in items:
        if os.path.isfile(item.dest):
            local = os.path.getsize(item.dest)
            if item.size and local == item.size:
                transferred += local
                continue
            raise DownloadError(f"Existing file has a different size: {item.dest}. Move it or select another file.")
        part = item.dest + ".part"
        if os.path.isfile(part):
            already = os.path.getsize(part)
            if item.size and already < item.size:
                transferred += already
        pending.append(item)

    if not pending:
        return total

    directory = os.path.dirname(items[0].dest) or "."
    os.makedirs(directory, exist_ok=True)
    check_space(directory, total - transferred)
    log.info("[ace_music_flash.download] %s: %d file(s), %s to fetch",
             repo_id, len(pending), human_size(total - transferred))

    report = TransferReporter(progress, total, title) if progress is not None \
        else _silent
    report(transferred, "")
    for item in pending:
        _interrupted()
        base = transferred
        transferred = base + fetch_item(repo_id, item, revision, token, base, report)
    report(total, "")
    return total


def _silent(transferred, name) -> None:
    """The progress sink for a call that has no node to report to."""


def writer_wanted() -> dict:
    """The default writer model, and where a GGUF belongs on this machine."""
    return {WRITER_PATH: os.path.join(writer_root(), WRITER_NAME)}


def writer_root() -> str:
    """ComfyUI/models/LLM, or where ComfyUI has that folder registered: where a writer is downloaded to."""
    root = None
    folder_paths = paths._folder_paths()
    if folder_paths is not None:
        try:
            registered = [path for path in folder_paths.get_folder_paths(WRITER_SUBDIR)
                          if os.path.isdir(path)]
        except KeyError:
            registered = []
        if registered:
            root = registered[0]
        else:
            root = os.path.join(folder_paths.models_dir, WRITER_SUBDIR)
    return root or os.path.join(paths.models_root(), WRITER_SUBDIR)


def fetch_listed(name: str, repo: str, file: str, settings: dict, progress=None) -> str:
    """A writer from the model list, fetched into ``writer_root()`` under its own file name.

    The repository is asked first whether it has the file at all, because an
    entry somebody typed can be misspelt, and "no such file, correct the
    entry" is a better answer than the pack's own "the repository has been
    rearranged". With downloading off the refusal gives the link and the
    folder, as the default writer's does.

    The first file of a split model brings its other parts along: llama.cpp
    opens the set through the first one and stops on a missing part.
    """
    from . import gguf_meta

    parts = gguf_meta.split_names(file)
    targets = {part: os.path.join(writer_root(), part.replace("\\", "/").split("/")[-1]) for part in parts}
    destination = targets[file]
    if settings.get("download", "auto") == "off":
        links = "\n".join(endpoint() + "/" + repo + "/resolve/main/" + part + "\n  -> " + targets[part]
                          for part in parts)
        raise FileNotFoundError(
            "'" + name + "' is in the model list but not on this machine, and 'download' in "
            "ACE Flash Options is 'off'.\n\nFetch it by hand:\n\n" + links
            + "\n\nor pick a model that is already here.")
    sizes = list_repo_files(repo, token=access_token())
    missing = [part for part in parts if part not in sizes]
    if missing:
        raise DownloadError(
            "'" + repo + "' has no file '" + missing[0] + "'. Correct the entry '" + name
            + "' in the model list, or pick another model.")
    fetch(repo, targets,
          "Downloading " + name + " ({})".format(human_size(sum(sizes[part] for part in parts))), progress)
    return destination


def fetch_writer(settings: dict, progress=None) -> str:
    """The writer's language model, when the machine has no GGUF of its own.

    Refused outright when downloading is off, and the refusal names the file
    rather than the repository: someone who keeps their models by hand wants a
    link and a folder, not an apology.
    """
    if settings.get("download", "auto") == "off":
        wanted = writer_wanted()
        destination = list(wanted.values())[0]
        raise FileNotFoundError(
            "The writer found no language model on this machine, and 'download' in ACE Flash "
            "Options is 'off'.\n\n"
            "Put any instruction-following GGUF into your ComfyUI models folder, or fetch "
            "this one:\n\n"
            + endpoint() + "/" + WRITER_REPO + "/resolve/main/" + WRITER_PATH
            + "\n  -> " + destination
            + "\n\nThen pick it in the model widget, or leave that widget on '"
            + WRITER_AUTO + "'.")

    wanted = writer_wanted()
    fetch(WRITER_REPO, wanted,
          "Downloading the writer model ({})".format(human_size(WRITER_BYTES)), progress)
    return list(wanted.values())[0]


def sheetsage_wanted() -> dict:
    """SheetSage2's one file, and where ComfyUI expects audio encoders."""
    from .constants import SHEETSAGE_NAME, SHEETSAGE_PATH

    return {SHEETSAGE_PATH: os.path.join(paths.audio_encoders_root(), SHEETSAGE_NAME)}


def fetch_sheetsage(progress=None) -> str:
    """Fetch the default merged BF16 file."""
    from .constants import SHEETSAGE_BYTES

    from .constants import REPACK_REPO

    wanted = sheetsage_wanted()
    fetch(REPACK_REPO, wanted, "Downloading SheetSage2 ({})".format(human_size(SHEETSAGE_BYTES)), progress)
    return list(wanted.values())[0]


def full_sheetsage(settings, progress=None):
    """Resolve both FP32 files independently, preserving existing local weights."""
    from .constants import AUX_REVISIONS, SHEET_PARTS, WEIGHTS_NAME
    from .discovery import identify

    result, missing = [], []
    for repo, name in SHEET_PARTS:
        files = [os.path.join(folder, WEIGHTS_NAME) for folder in paths.sheet_folders(repo, name)]
        existing = next((path for path in files if identify(path) == name), None)
        if existing is None:
            if os.path.exists(files[0]):
                raise ValueError(f"Invalid {name} FP32 weights at {files[0]}. Check the model.safetensors file.")
            missing.append((repo, files[0]))
        result.append(existing or files[0])
    if missing and settings.get("download") == "off":
        links = [f"{endpoint()}/{repo}/resolve/{AUX_REVISIONS[repo]}/{WEIGHTS_NAME} -> {path}"
                 for repo, path in missing]
        raise FileNotFoundError("Missing SheetSage2 + MERT2 FP32 weights. Set download to auto or install:\n"
                                + "\n".join(links))
    for repo, target in missing:
        fetch(repo, {WEIGHTS_NAME: target}, f"Downloading {repo} (FP32)", progress)
    return tuple(result)


def ensure_sheetsage(settings: dict, progress=None):
    """SheetSage2's weights, fetched first when the machine has not got them and downloading is on."""
    from . import discovery

    from .constants import SCORE_MODELS

    if settings.get("score_model") == SCORE_MODELS[1]:
        return full_sheetsage(settings, progress)
    found = discovery.find_sheetsage()
    if found:
        return found
    if settings.get("download", "auto") == "off":
        raise FileNotFoundError(
            discovery.sheetsage_missing_message(paths.sheetsage_roots())
            + "\n\nOr set 'download' in ACE Flash Options to 'auto', and the node will fetch it itself.")
    path = fetch_sheetsage(progress)
    if progress is not None:
        progress.text("Download finished")
    return path


def asr_wanted() -> dict:
    """Qwen3-ASR-1.7B's three files, into their own folder under models/ace_music_flash."""
    from .constants import ASR_DIRNAME, ASR_FILES

    folder = os.path.join(paths.models_root(), ASR_DIRNAME)
    return {name: os.path.join(folder, name) for name in ASR_FILES}


def fetch_asr(progress=None) -> str:
    """Qwen's release of the speech model, whatever 'download' names; the folder it landed in."""
    from .constants import ASR_BYTES, ASR_REPO

    wanted = asr_wanted()
    fetch(ASR_REPO, wanted, "Downloading Qwen3-ASR-1.7B ({})".format(human_size(ASR_BYTES)), progress)
    return os.path.dirname(list(wanted.values())[0])


def ensure_asr(settings: dict, progress=None) -> str:
    """The speech model's folder, fetched first when the machine has not got it and downloading is on."""
    from . import discovery

    found = discovery.find_asr()
    if found:
        return found
    if settings.get("download", "auto") == "off":
        raise FileNotFoundError(
            discovery.asr_missing_message(paths.asr_roots())
            + "\n\nOr set 'download' in ACE Flash Options to 'auto', and the node will fetch it itself.")
    folder = fetch_asr(progress)
    if progress is not None:
        progress.text("Download finished")
    return folder


def whisper_wanted() -> dict:
    """Whisper large-v3 turbo's three files, into their own folder under models/ace_music_flash."""
    from .constants import WHISPER_DIRNAME, WHISPER_FILES

    folder = os.path.join(paths.models_root(), WHISPER_DIRNAME)
    return {name: os.path.join(folder, name) for name in WHISPER_FILES}


def fetch_whisper(progress=None) -> str:
    """OpenAI's release of Whisper large-v3 turbo, whatever 'download' names; the folder it landed in."""
    from .constants import WHISPER_BYTES, WHISPER_REPO

    wanted = whisper_wanted()
    fetch(WHISPER_REPO, wanted, "Downloading Whisper large-v3 turbo ({})".format(human_size(WHISPER_BYTES)), progress)
    return os.path.dirname(list(wanted.values())[0])


def ensure_whisper(settings: dict, progress=None) -> str:
    """Whisper's folder, fetched first when the machine has not got it and downloading is on."""
    from . import discovery

    found = discovery.find_whisper()
    if found:
        return found
    if settings.get("download", "auto") == "off":
        raise FileNotFoundError(
            discovery.whisper_missing_message(paths.asr_roots())
            + "\n\nOr set 'download' in ACE Flash Options to 'auto', and the node will fetch it itself.")
    folder = fetch_whisper(progress)
    if progress is not None:
        progress.text("Download finished")
    return folder


def aligner_wanted() -> dict:
    """The forced aligner's two files, into their own folder under models/ace_music_flash."""
    from .constants import ALIGNER_DIRNAME, ALIGNER_FILES

    folder = os.path.join(paths.models_root(), ALIGNER_DIRNAME)
    return {name: os.path.join(folder, name) for name in ALIGNER_FILES}


def fetch_aligner(progress=None) -> str:
    """Qwen's release of the forced aligner, whatever 'download' names; the folder it landed in."""
    from .constants import ALIGNER_BYTES, ALIGNER_REPO

    wanted = aligner_wanted()
    fetch(ALIGNER_REPO, wanted, "Downloading Qwen3-ForcedAligner-0.6B ({})".format(
        human_size(ALIGNER_BYTES)), progress)
    return os.path.dirname(list(wanted.values())[0])


def ensure_aligner(settings: dict, progress=None) -> str:
    """The aligner's folder, fetched first when the machine has not got it and downloading is on."""
    from . import discovery

    found = discovery.find_aligner()
    if found:
        return found
    if settings.get("download", "auto") == "off":
        raise FileNotFoundError(
            discovery.aligner_missing_message(paths.asr_roots())
            + "\n\nOr set 'download' in ACE Flash Options to 'auto', and the node will fetch it itself.")
    folder = fetch_aligner(progress)
    if progress is not None:
        progress.text("Download finished")
    return folder


def aligner_tokenizer(folder: str, settings: dict, progress=None) -> str:
    """The file the aligner reads words with: its own, the speech model's, or a copy fetched beside it.

    Qwen ships the aligner with a vocabulary and a merge list instead of the
    one file the ``tokenizers`` library reads here. The speech model's file is
    the same tokenizer -- the same entries and the same merges, compared --
    and whoever edits the words of a song may well have it already.
    """
    from . import discovery
    from .constants import ASR_REPO, ASR_TOKENIZER_NAME

    here = os.path.join(folder, ASR_TOKENIZER_NAME)
    if os.path.isfile(here):
        return here
    speech = discovery.find_asr()
    if speech:
        beside = os.path.join(speech, ASR_TOKENIZER_NAME)
        if os.path.isfile(beside):
            return beside
    if settings.get("download", "auto") == "off":
        raise FileNotFoundError(
            discovery.aligner_tokenizer_message(here)
            + "\n\nOr set 'download' in ACE Flash Options to 'auto', and the node will fetch it itself.")
    fetch(ASR_REPO, {ASR_TOKENIZER_NAME: here},
          "Downloading the tokenizer the words are read with", progress)
    return here


def vocals_wanted() -> dict:
    """The voice separator's one file, into models/ace_music_flash."""
    from .constants import VOCALS_NAME

    return {VOCALS_NAME: os.path.join(paths.models_root(), VOCALS_NAME)}


def fetch_vocals(progress=None) -> str:
    """Kimberley Jensen's released weights at the pinned revision, whatever 'download' names; the file's path.

    Pinned because the repository is one person's and a later upload under the
    same name would be a different model from the one this pack was checked
    against.
    """
    from .constants import VOCALS_BYTES, VOCALS_REPO, VOCALS_REVISION

    wanted = vocals_wanted()
    fetch(VOCALS_REPO, wanted, "Downloading Mel-Band RoFormer ({})".format(human_size(VOCALS_BYTES)), progress,
          revision=VOCALS_REVISION)
    return list(wanted.values())[0]


def ensure_vocals(settings: dict, progress=None) -> str:
    """The voice separator's weights, fetched first when the machine has not got them and downloading is on."""
    from . import discovery

    found = discovery.find_vocals()
    if found:
        return found
    if settings.get("download", "auto") == "off":
        raise FileNotFoundError(
            discovery.vocals_missing_message(paths.search_roots())
            + "\n\nOr set 'download' in ACE Flash Options to 'auto', and the node will fetch it itself.")
    path = fetch_vocals(progress)
    if progress is not None:
        progress.text("Download finished")
    return path
