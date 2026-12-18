"""Deterministic edits in source coordinates. Each rendered take starts from its original."""

import json

from . import songs, retakes
from .constants import CATEGORY, DEFAULTS, OPTIONS_TYPE

UNJOINED = object()
OPS = ("mute", "cut", "fade_in", "fade_out", "gain", "normalize_peak")


def parse(raw, key, rate, frames):
    items, _ = edit_plan(raw, key)
    return operations_for(items, rate, frames)


def edit_plan(raw, key):
    """Read the edit list and optional saved take chosen in the track window."""
    if raw == "":
        return [], None
    if not isinstance(raw, str) or len(raw) > 65536:
        raise ValueError("Invalid edit list.")
    plan = json.loads(raw)
    if not isinstance(plan, dict) or plan.get("song") != key:
        raise ValueError("These edits belong to a different song. Open that song or clear the edits.")
    items = plan.get("items")
    if not isinstance(items, list) or len(items) > 128:
        raise ValueError("Use a list of up to 128 edits.")
    return items, songs.valid(plan["take"]) if "take" in plan else None


def operations_for(items, rate, frames):
    result = []
    for item in items:
        if not isinstance(item, dict) or item.get("op") not in OPS + retakes.OPS:
            raise ValueError("Unknown audio operation.")
        op = item["op"]
        if op == "words" and "start" not in item and "end" not in item and not result:
            result.append(dict(op=op, **retakes.parameters(item)))
            continue
        start, end, db = item.get("start"), item.get("end"), item.get("db", 0)
        if not all(type(v) in (float, int) and -600 <= v <= 600 for v in (start, end, db)):
            raise ValueError("Use finite times and levels.")
        if not 0 <= round(start * rate) < round(end * rate) <= frames:
            raise ValueError("Select a non-empty region inside the song.")
        if not -60 <= db <= (0 if op == "normalize_peak" else 24):
            raise ValueError("Level out of range. Peak normalization must target 0 dB or less.")
        if op == "words" and end - start < 0.8:
            raise ValueError("Select the whole sung line (at least 0.8 s), or clear the selection and click a lyric line.")
        if op in retakes.OPS:
            if result:
                raise ValueError("Start with one model or section edit. Open its take for another.")
            result.append(dict(op=op, start=start, end=end, **retakes.parameters(item)))
        else:
            result.append(dict(op=op, start=start, end=end, db=db))
    return result


def apply(data, rate, operations, bars, words):
    """Apply levels in list order and remove disjoint cuts last. Output length is sample exact."""
    import numpy as np

    result = data.copy()
    cuts = []
    for item in operations:
        a, b = [round(item[k] * rate) for k in ("start", "end")]
        op = item["op"]
        if op == "cut":
            cuts.append((a, b))
            continue
        region = result[:, a:b]
        if op == "mute":
            region.fill(0)
        elif op.startswith("fade"):
            ramp = np.linspace(0, 1, b - a, dtype=np.float32)
            region *= ramp if op == "fade_in" else ramp[::-1]
        else:
            factor = 10 ** (item["db"] / 20)
            if op == "normalize_peak":
                peak = float(np.abs(region).max())
                if not peak:
                    continue
                factor /= peak
            region *= factor
        if not np.isfinite(region).all():
            raise ValueError("Audio level overflow. Reduce the gain.")
    if not cuts:
        return result, (bars, words)
    cuts.sort()
    pieces = []
    last = 0
    for a, b in cuts:
        if a < last:
            raise ValueError("Cuts overlap. Combine them in one selection.")
        pieces.append(result[:, last:a])
        last = b
    pieces.append(result[:, last:])
    result = np.concatenate(pieces, axis=1)
    if not result.shape[1]:
        raise ValueError("A cut must leave some audio.")

    def shift(t):
        pos = round(t * rate)
        return (pos - sum(max(0, min(pos, b) - a) for a, b in cuts)) / rate

    def kept(t):
        return not any(a <= round(t * rate) < b for a, b in cuts)

    grid = []
    for t, label, pickup, number, *extra in bars:
        if kept(t):
            if len(extra) > 1:
                extra[1] = [shift(x) for x in extra[1] if kept(x)]
            grid.append([shift(t), label, shift(pickup), number, *extra])
    text = [[shift(a), shift(b), word] for a, b, word in words if shift(b) > shift(a)]
    return result, (grid, text)


def aligned(meta, samples, options, unique_id, edit=None):
    """Measure the sung words of the original once, before shifting them with cuts."""
    from . import devices, download
    from .asr import runtime
    from .progress import NodeProgress, interrupted, announce
    from .transcribe import lyric_lines

    text = "\n".join(lyric_lines(meta["info"].get("lyrics", "")))
    if not text:
        raise ValueError("No lyrics saved for this song. Turn off align_lyrics.")
    settings = {**DEFAULTS, **(options or {})}
    progress = NodeProgress(unique_id, title="Aligning words")
    try:
        folder = download.ensure_aligner(settings, progress)
        tokenizer = download.aligner_tokenizer(folder, settings, progress)
        times = runtime.song_times(folder, tokenizer, devices.resolve(devices.validate(settings["device"])),
                                   samples, meta["rate"], text, meta["id"], progress, interrupted, settings,
                                   meta["seconds"], meta["info"].get("source_language", ""),
                                   songs.vocal_spans(meta["info"], meta["seconds"]))
        cues = word_cues(times, meta["seconds"])
        if edit is not None:
            try:
                start, end = phrase_span(meta["info"]["lyrics"], edit["lyrics"], times, meta["seconds"])
            except ValueError:
                from . import pickup

                bounds = edit.get("reuse") and pickup.recovery_span(meta, edit, times, cues)
                if not bounds:
                    raise
                start, end = bounds
                meta["verify_line"] = True
            edit.update(start=start, end=end)
        if any(getattr(times, "lost", ())) or any(not 0 <= a < b <= meta["seconds"] for _, a, b in times):
            announce(unique_id, [("warn", "Some word times are uncertain. Check them against the recording.")])
        return cues
    finally:
        if not settings["keep_model_loaded"]:
            runtime.unload_aligner()


def word_cues(times, seconds):
    """Keep the original word indices when the aligner collapses short syllables."""
    count = len(times)
    if not count or not any(a < b for _, a, b in times):
        return []
    minimum = min(0.04, seconds / (2 * count))
    cues = []
    for i, (word, a, b) in enumerate(times):
        last = seconds - (count - i - 1) * minimum
        start = min(last - minimum, max(cues[-1][1] if cues else 0, a))
        end = min(last, max(start + minimum, b))
        cues.append([start, end, word])
    return cues


def changed_lines(original, replacement):
    from .transcribe import lyric_lines

    old, new = lyric_lines(original), lyric_lines(replacement)
    if len(old) != len(new) or old == new:
        raise ValueError("Change the words while keeping the same number of sung lines.")
    first, stop, _ = retakes.changed_span(old, new)
    return old, new, slice(first, stop)


def phrase_span(original, replacement, times, seconds):
    """Count even zero-duration tokens so omissions never shift subsequent lines."""
    from .asr.align import words_of

    old, _, span = changed_lines(original, replacement)
    first = sum(len(words_of(line)) for line in old[:span.start])
    stop = sum(len(words_of(line)) for line in old[:span.stop])
    if stop > len(times):
        raise ValueError("Incomplete word timing. Select the whole phrase on the waveform.")
    a, b = times[first][1], times[stop - 1][2]
    lost = getattr(times, "lost", ())[first:stop]
    if not 0 <= a < b <= seconds or b - a < 0.3 or sum(lost) >= stop - first:
        raise ValueError("Uncertain line timing. Select the whole sung phrase on the waveform.")
    left = times[first - 1][2] if first else 0
    right = times[stop][1] if stop < len(times) else seconds
    start = max(0, a - 0.5, min(a, (a + left) / 2))
    end = min(seconds, b + 0.6, max(b, (b + right) / 2))
    if end - start < 0.8:
        raise ValueError("Line too short. Include a neighbouring line or select a longer phrase.")
    return round(start, 4), round(end, 4)


def replacement_cues(words, original, edit):
    """Keep measured word times on both sides. Spread the new phrase over the original vocal span."""
    from .asr.align import words_of
    from .transcribe import lyric_lines

    start, end = edit["start"], edit["end"]
    inside = [(a, b) for a, b, _ in words if start <= a < b <= end]
    a, b = (inside[0][0], inside[-1][1]) if inside else (start, end)
    before, after = lyric_lines(original), lyric_lines(edit["lyrics"])
    first, _, stop = retakes.changed_span(before, after)
    tokens = words_of(" ".join(after[first:stop]))
    step = (b - a) / max(1, len(tokens))
    return ([w for w in words if w[1] <= start]
            + [[a + i * step, a + (i + 1) * step, token] for i, token in enumerate(tokens)]
            + [w for w in words if w[0] >= end])


def import_timing(meta):
    """Use installed weights once on first opening a vocal import, without fetching files."""
    from . import discovery, download
    from .transcribe import lyric_lines

    if meta["origin"] != songs.IMPORT or meta.get("word_clock") or not lyric_lines(meta["info"].get("lyrics", "")):
        return False
    folder = discovery.find_aligner()
    if not folder:
        return False
    try:
        download.aligner_tokenizer(folder, {"download": "off"})
    except FileNotFoundError:
        return False
    return True


class EditTrack:
    CATEGORY = CATEGORY
    FUNCTION = "edit"
    OUTPUT_NODE = True
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    DESCRIPTION = ("Save one recording in the local ACE library and edit it without resampling. "
                   "Open Saved songs to bypass upstream generation. Compare local model takes or edit audio directly.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"takes": ("INT", {"default": 1, "min": 1, "max": 4,
                                           "tooltip": "Compare up to four local Flash takes. PCM edits run once."})},
            "optional": {
                "audio": ("AUDIO", {"lazy": True}),
                "edits": ("STRING", {"multiline": True, "default": ""}),
                "options": (OPTIONS_TYPE,),
                "song_key": ("STRING", {"default": ""}),
                "use_audio": ("BOOLEAN", {"default": True, "tooltip": "Off bypasses the connected generator."}),
                "align_lyrics": ("BOOLEAN", {"default": False, "tooltip":
                    "Time the saved lyrics with Qwen3-ForcedAligner. May download 1.71 GiB."}),
                "evaluate": ("BOOLEAN", {"default": False, "tooltip":
                    "Estimate notes and words with installed SheetSage2 and ASR. No downloads."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def check_lazy_status(self, audio=UNJOINED, use_audio=True, **kwargs):
        return ["audio"] if use_audio and audio is None else []

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def edit(self, takes=1, audio=None, edits="", options=None, song_key="", use_audio=True,
             align_lyrics=False, unique_id=None, evaluate=False):
        import torch

        if type(takes) is not int or not 1 <= takes <= 4:
            raise ValueError("Choose one to four takes.")
        if use_audio and audio is not None:
            data, rate = songs.samples(audio)
            key = songs.find(data, rate)
            if not key:
                if edits:
                    parse(edits, songs.digest(data, rate), rate, data.shape[1])
                key = songs.save(data, rate, {}, "Imported audio")
        else:
            key = song_key
        if not key:
            raise ValueError("Connect audio or choose a saved song.")
        items, chosen = edit_plan(edits, key)
        if chosen:
            meta = songs.read(key, audio=False)
        else:
            meta, data = songs.read(key)
        rate = meta["rate"]
        operations = operations_for(items, rate, meta["frames"])
        if chosen:
            take, data = songs.read(chosen)
            if (not operations or take["parent"] != key or take["rate"] != rate
                    or take["operations"] != operations):
                raise ValueError("This take does not match the song and edits. Press Render and choose a take again.")
            return self.result(key, chosen, [], data, rate)
        words = meta["words"]
        auto = operations[0] if operations and "start" not in operations[0] else None
        if align_lyrics or auto or import_timing(meta):
            settings = options if align_lyrics or auto else dict(options or {}, download="off")
            words = aligned(meta, torch.from_numpy(data.copy()), settings, unique_id, auto)
            if words and (align_lyrics or meta["origin"] == songs.IMPORT):
                songs.set_words(key, words)
            meta["words"] = words
            if auto and auto.get("reuse"):
                meta["automatic_line"] = True
        output = key
        candidates = []
        if operations and operations[0]["op"] in retakes.OPS:
            if operations[0]["op"] in ("move", "continue", "break") and len(operations) > 1:
                raise ValueError("Use the rendered take as source before editing its new timeline.")
            for sound, info, timeline, report in retakes.render(
                    meta, data, operations[0], takes, options, unique_id, evaluate):
                item = operations[0]
                if auto and "reused_from" in report:
                    item["start"] = report["selection_start"]
                if item["op"] == "words" and "word_start" not in report and (auto or info.get("import_settings")):
                    timeline = (meta["bars"], replacement_cues(words, meta["info"]["lyrics"], item))
                if operations[1:]:
                    sound, timeline = apply(sound, rate, operations[1:], *timeline)
                if sound.shape[1] != info.get("code_count", 0) * 1920:
                    info.pop("audio_codes", None)
                info.update(seconds=sound.shape[1] / rate, assessment=report)
                result = songs.save(sound, rate, info, "Edit Track", key, timeline, operations)
                candidates.append(dict(report, id=result))
            output = retakes.best(candidates)["id"]
            if all(t.get("confirmed") is False for t in candidates):
                from .progress import announce

                reason = ("ASR heard the original words in every take." if all(t.get("old_words") == 1 for t in candidates)
                          else "ASR could not confirm the new words in any take.")
                announce(unique_id, [("warn", reason + " Listen before using the edit.")])
            _, data = songs.read(output)
        elif operations:
            data, timeline = apply(data, rate, operations, meta["bars"], words)
            info = dict(meta["info"], seconds=data.shape[1] / rate)
            if len(data[0]) != meta["frames"]:
                info.pop("audio_codes", None)
                info.pop("source_beats", None)
            output = songs.save(data, rate, info, "Edit Track", key, timeline, operations)
        return self.result(key, output, candidates, data, rate)

    @staticmethod
    def result(key, output, candidates, data, rate):
        import torch

        wave = torch.from_numpy(data.copy() if not data.flags.writeable else data).unsqueeze(0)
        return {"ui": {"ace_track": [{"source": key, "output": output, "takes": candidates}]},
                "result": ({"waveform": wave, "sample_rate": rate},)}
