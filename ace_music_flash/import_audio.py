"""Prepare recorded audio for the bundled Flash editor without running the music generator."""

from . import checkpoints, devices, edits, languages, notation, planning, songs
from .constants import CATEGORY, DEFAULTS, OPTIONS_TYPE, WORD_TOKENIZER
from .progress import Band, NodeProgress, announce, translate_interrupt
from .retakes import FRAME, RATE

WINDOW = 750
OVERLAP = 150


def recording(audio):
    """Make one stereo copy on the 25 Hz Flash clock, padding only the last frame."""
    import torch

    data, rate = songs.samples(audio)
    wave = torch.from_numpy(data)
    if wave.shape[-1] < rate:
        raise ValueError("Import Audio needs at least one second of audio.")
    if rate != RATE:
        from torchaudio.functional import resample

        wave = resample(wave, rate, RATE)
    if not wave.abs().max() or not torch.isfinite(wave).all():
        raise ValueError("Import Audio needs a non-silent, finite recording.")
    wave = torch.nn.functional.pad(wave, (0, -wave.shape[-1] % FRAME))
    return wave.expand(2, -1).contiguous()


def windows(count):
    """Split at the middle of overlaps, including the last window aligned to the song end."""
    last = max(0, count - WINDOW)
    starts = list(range(0, last, WINDOW - OVERLAP)) + [last]
    left = 0
    for i, start in enumerate(starts):
        right = (start + WINDOW + starts[i + 1]) // 2 if start != last else count
        yield start, left, right
        left = right


def music_codes(wave, opts, progress, previous=None, changed=None):
    """Reuse complete unaffected windows after a local word replacement."""
    from safetensors.torch import load_file
    import torch
    from .word_edit import weights, check
    from .word_tokens import encode_window

    device = torch.device("cpu") if opts["low_vram"] else devices.resolve(devices.validate(opts["device"]))
    path = weights(WORD_TOKENIZER, opts, Band(progress, 0, 0.3))
    state = load_file(str(path))
    count = wave.shape[-1] // FRAME
    codes = []
    for start, left, right in windows(count):
        check()
        if previous is not None and (start * FRAME >= changed[1] or (start + WINDOW) * FRAME <= changed[0]):
            codes.extend(previous[left:right])
            continue
        chunk = wave[:, start * FRAME:(start + WINDOW) * FRAME]
        if chunk.size(-1) < WINDOW * FRAME:
            chunk = torch.nn.functional.pad(chunk, (0, WINDOW * FRAME - chunk.size(-1)))
        progress.ratio(0.3 + 0.7 * left / count, f"Encoding music {left / 25:.1f} / {count / 25:.1f} s")
        ids = encode_window(chunk, state, device, check, allow_silence=True)
        codes.extend(ids[left - start:right - start])
    if len(codes) != count or any(not 0 <= code < 32768 for code in codes):
        raise ValueError("Invalid Flash audio codes for this recording.")
    check()
    return codes


def prepare(opts, style, lyrics, score_abc, seconds, progress):
    import yaml

    score = edits.read(score_abc).score
    if score:
        notation.read(score)
    caption = style.strip() or "Studio recording"
    lyrics = lyrics.strip()
    planning.validate(caption, lyrics, seconds)
    plan = dict(caption=caption, duration=seconds)
    language = languages.whisper_code(languages.known(caption.split()[0].rstrip(",")))
    if language:
        plan["language"] = language
    text = yaml.safe_dump(plan, allow_unicode=True)
    if score:
        text = planning.score_plan(score, text, caption, seconds)
    name, file = checkpoints.resolve(opts["checkpoint"], opts["download"], progress)
    settings = dict(opts, checkpoint=name, backend="bundled", transpose=0, vocals_only=False,
                    score_mode="provided" if score else "none", save_song=False)
    identity = {k: v for k, v in settings.items() if k not in ("download", "device", "low_vram", "keep_model_loaded")}
    return dict(caption=caption, lyrics=lyrics, score_abc=score, plan_yaml=text, model_name=name,
                weight_stamp=list(checkpoints.fingerprint(file)[1:3]), seconds=seconds, sample_rate=RATE,
                decoder="flash-48k-v1", vocals_only=False, sampler_seed=settings["sampler_seed"],
                render_options=settings, import_settings=identity)


class ImportAudio:
    CATEGORY = CATEGORY
    FUNCTION = "import_audio"
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    DESCRIPTION = ("Save one 1-600 s recording for Edit Track. Returns the original performance in 48 kHz stereo. "
                   "Connect a Transcribe score for bar and note edits. May download the Flash tokenizer and checkpoint.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"audio": ("AUDIO", {"tooltip": "One mono or stereo recording from Load Audio."})},
            "optional": {
                "options": (OPTIONS_TYPE, {"tooltip": "Flash checkpoint, sampling and download settings for edits."}),
                "score_abc": ("STRING", {"forceInput": True, "tooltip": "Score from ACE Flash Transcribe."}),
                "style": ("STRING", {"multiline": True, "default": "", "placeholder": "Style (optional)",
                                     "tooltip": "Describe the recording, e.g. Russian ska rock."}),
                "lyrics": ("STRING", {"multiline": True, "default": "", "placeholder": "Lyrics (optional)",
                                      "tooltip": "Original sung lines or lyrics from Transcribe."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        """Check the library again if an import was deleted without changing the graph."""
        return float("nan")

    def import_audio(self, audio, options=None, score_abc="", style="", lyrics="", unique_id=None):
        import torch

        progress = NodeProgress(unique_id, title=songs.IMPORT)
        opts = {**DEFAULTS, **(options or {})}
        try:
            with torch.inference_mode():
                wave = recording(audio)
                data = wave.numpy()
                key = songs.digest(data, RATE)
                info = prepare(opts, style, lyrics, score_abc, wave.size(-1) / RATE, Band(progress, 0, 0.2))
                from .transcribe import RecordingScore, track_of

                automatic = False
                if isinstance(score_abc, RecordingScore) and score_abc.recording == track_of(audio)["mark"]:
                    info.update(source_beats=score_abc.beats, source_language=languages.known(score_abc.language))
                    automatic = score_abc.auto_lyrics == lyrics
                existing = songs.existing_import(key, info, automatic)
                if existing and any(existing[k] != info[k] for k in ("score_abc", "lyrics")):
                    announce(unique_id, [("warn", "Transcription changed. Keeping the original saved score and lyrics.")])
                if not existing:
                    codes = music_codes(wave, opts, Band(progress, 0.2, 0.98))
                    info.update(audio_codes=codes, code_count=len(codes), code_seconds=len(codes) / 25)
                    songs.save(data, RATE, info, songs.IMPORT)
        except InterruptedError:
            translate_interrupt()
            raise
        progress.finish("Recording ready for Edit Track")
        return ({"waveform": wave.unsqueeze(0), "sample_rate": RATE},)
