"""Save a Flash mix and its optional companion files under one output number."""

import json
import logging
import os
from pathlib import Path
from threading import Lock

from .constants import CATEGORY
from .generation import check_version
from .progress import announce

AUDIO_FORMATS = ("flac", "mp3")
EXTENSIONS = AUDIO_FORMATS + ("abc", "mid", "txt", "json")
LOG = logging.getLogger(__name__)
TAKE_LOCK = Lock()


def companions(generation_info, score_abc, lyrics, save_abc, save_midi, save_lyrics, save_json):
    """Prefer wired text over the corresponding fields in the render record."""
    info = {}
    if generation_info.strip():
        info = json.loads(generation_info)
        check_version(info, "info")
    score = info.get("score_abc") if score_abc is None else score_abc
    words = info.get("lyrics") if lyrics is None else lyrics
    parts, warnings = {}, []
    if score and score.strip():
        if save_abc:
            parts["abc"] = score.encode("utf8")
        if save_midi:
            from . import edits, notation
            from .midi.export import midi_of

            try:
                clean = edits.read(score).score
                partial = notation.whole_groups(clean)
                parts["mid"] = midi_of(partial or clean)
                if partial:
                    warnings.append("MIDI contains only complete groups from the unfinished score.")
            except (ValueError, KeyError, IndexError) as error:
                warnings.append("Skipped MIDI. " + str(error))
    elif save_abc or save_midi:
        warnings.append("No score available for ABC or MIDI. Connect score_abc or generation_info.")
    if save_lyrics:
        if words and words.strip():
            parts["txt"] = words.encode("utf8")
        elif words is None:
            warnings.append("Connect lyrics or generation_info to save lyrics.")
    if save_json:
        if info:
            parts["json"] = generation_info.encode("utf8")
        else:
            warnings.append("Connect generation_info to save the render settings.")
    return parts, warnings


def protected_wave(wave):
    """Lower only over-range takes, with a single gain for every channel."""
    import math

    peak = float(wave.abs().amax())
    if not math.isfinite(peak):
        raise ValueError("Cannot export non-finite audio.")
    if peak <= 1.0:
        return wave
    gain = 0.99 / peak
    LOG.info("ACE Flash Save Song reduced this take by %.2f dB before encoding.", -20 * math.log10(gain))
    return wave * gain


def write_audio(file, wave, rate, metadata, audio_format, protect_peaks=True):
    """Keep the original sample rate for FLAC and use an MPEG-1 rate for 320 kbps MP3."""
    import av

    wave = wave.detach().cpu().float()
    if protect_peaks:
        wave = protected_wave(wave)
    layout = "mono" if wave.shape[0] == 1 else "stereo"
    with av.open(file, mode="w", format=audio_format) as container:
        container.metadata.update(metadata)
        if audio_format == "mp3":
            target = rate if rate in (32000, 44100, 48000) else 48000
            stream = container.add_stream("libmp3lame", rate=target, layout=layout)
            stream.bit_rate = 320000
        else:
            stream = container.add_stream("flac", rate=rate, layout=layout)
        frame = av.AudioFrame.from_ndarray(wave.movedim(0, 1).reshape(1, -1).numpy(),
                                           format="flt", layout=layout)
        frame.sample_rate = rate
        frame.pts = 0
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))


def write_take(folder, prefix, counter, wave, rate, metadata, parts, audio_format="flac", protect_peaks=True):
    """Reserve a number across formats before releasing the lock for encoding.

    Keep exclusive creates and the second format check for external writers.
    Windows can deny access to a file being deleted after a competing claim.
    """
    if audio_format not in AUDIO_FORMATS:
        raise ValueError("Choose flac or mp3 for the audio format.")
    while True:
        stem = f"{prefix}_{counter:05}"
        counter += 1
        paths = {ext: folder / (stem + "." + ext) for ext in EXTENSIONS}
        created = []
        try:
            with TAKE_LOCK:
                if any(os.path.lexists(path) for path in paths.values()):
                    continue
                handle = paths[audio_format].open("xb")
            with handle as file:
                created.append(paths[audio_format])
                if any(os.path.lexists(paths[ext]) for ext in AUDIO_FORMATS if ext != audio_format):
                    raise FileExistsError(stem)
                write_audio(file, wave, rate, metadata, audio_format, protect_peaks)
            for ext, data in parts.items():
                with paths[ext].open("xb") as file:
                    created.append(paths[ext])
                    file.write(data)
        except BaseException as error:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            if isinstance(error, FileExistsError):
                continue
            raise
        return paths[audio_format].name, counter


class SaveSong:
    CATEGORY = CATEGORY
    FUNCTION = "save"
    OUTPUT_NODE = True
    RETURN_TYPES = ()
    DESCRIPTION = (
        "Connect audio and generation_info from Generate Song to save a numbered FLAC or MP3, score, MIDI, "
        "lyrics and generation settings together. Optional score_abc and lyrics override the exported text."
    )

    @classmethod
    def INPUT_TYPES(cls):
        text = ("STRING", {"forceInput": True})
        return {
            "required": {
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {"default": "ACE-Flash/Song"}),
                "save_abc": ("BOOLEAN", {"default": True}),
                "save_midi": ("BOOLEAN", {"default": True}),
                "save_lyrics": ("BOOLEAN", {"default": True}),
                "save_json": ("BOOLEAN", {"default": True}),
            },
            "optional": {"generation_info": text, "score_abc": text, "lyrics": text,
                         "audio_format": (list(AUDIO_FORMATS), {"default": "flac", "tooltip":
                             "Save lossless FLAC or MP3 at 320 kbps. Companion files use the same number."}),
                         "protect_peaks": ("BOOLEAN", {"default": True, "tooltip":
                             "If a sample exceeds full scale, turn the whole take down to a peak of 0.99 before encoding."})},
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    def save(self, audio, filename_prefix, save_abc=True, save_midi=True, save_lyrics=True, save_json=True,
             generation_info="", score_abc=None, lyrics=None, prompt=None, extra_pnginfo=None, unique_id=None,
             audio_format="flac", protect_peaks=True):
        import folder_paths
        from comfy.cli_args import args

        wave = audio["waveform"]
        if wave.ndim != 3 or not wave.shape[0] or wave.shape[1] not in (1, 2) or not wave.shape[2]:
            raise ValueError("Save Song expects nonempty mono or stereo audio.")
        parts, warnings = companions(generation_info, score_abc, lyrics, save_abc, save_midi, save_lyrics, save_json)
        root = Path(folder_paths.get_output_directory()).resolve()
        name = Path(filename_prefix)
        if not name.name or name.name == ".." or name.anchor or not (root / name).resolve().is_relative_to(root):
            raise ValueError("Choose a filename prefix inside the ComfyUI output directory.")
        folder, prefix, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, str(root))
        folder = Path(folder).resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Choose a folder inside the ComfyUI output directory.")
        metadata = {}
        if not args.disable_metadata:
            if prompt is not None:
                metadata["prompt"] = json.dumps(prompt)
            metadata.update({key: json.dumps(value) for key, value in (extra_pnginfo or {}).items()})
        results = []
        for index, item in enumerate(wave):
            stem = prefix.replace("%batch_num%", str(index))
            filename, counter = write_take(folder, stem, counter, item, audio["sample_rate"], metadata, parts,
                                           audio_format, protect_peaks)
            results.append(dict(filename=filename, subfolder=subfolder, type="output"))
        for warning in warnings:
            LOG.warning("ACE Flash Save Song: %s", warning)
        announce(unique_id, [("warn", message) for message in warnings])
        return {"ui": {"audio": results}}
