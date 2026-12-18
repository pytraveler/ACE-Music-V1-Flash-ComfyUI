"""Local Flash edits. LM sees the left codes, DiT sees both sides, PCM outside the edit is copied."""

import math
import re
from difflib import SequenceMatcher

from . import notation, songs, phrasing
from .planning import plan_data, validate
from .constants import DEFAULTS, MAX_SEED

OPS = ("retake", "words", "notes", "style", "continue", "break", "move", "replace_word")
RATE = 48000
FRAME = 1920
WORD_CONTEXT = 30
"""1.2 seconds of fresh LM context before the edit. Only the requested span is kept."""


def changed_span(left, right):
    """Return the common prefix length and both stops before the common suffix."""
    start = 0
    while start < min(len(left), len(right)) and left[start] == right[start]:
        start += 1
    old, new = len(left), len(right)
    while min(old, new) > start and left[old - 1] == right[new - 1]:
        old -= 1
        new -= 1
    return start, old, new


def parameters(item):
    op = item["op"]
    out = {}
    if op != "move":
        seed = item.get("seed", 7)
        if type(seed) is not int or not 0 <= seed <= MAX_SEED:
            raise ValueError("Invalid take seed.")
        out["seed"] = seed
    if op == "replace_word":
        from .word_edit import parameters as word_parameters

        return dict(out, **word_parameters(item))
    if op == "words" and "reuse" in item:
        if type(item["reuse"]) is not bool:
            raise ValueError("Choose whether to reuse a sung word.")
        out["reuse"] = item["reuse"]
    for field in {"words": ("lyrics",), "notes": ("abc",), "style": ("caption",),
                  "continue": ("lyrics",)}.get(op, ()):
        value = item.get(field, "")
        if not isinstance(value, str) or (field != "abc" and len(value) > 4096):
            raise ValueError("Invalid edit text.")
        if op != "continue" and not value.strip():
            raise ValueError("Enter the new " + field + ".")
        out[field] = value
    if op == "style":
        voice = item.get("voice", "caption")
        octave = item.get("octave", 0)
        if voice not in ("caption", "female", "male"):
            raise ValueError("Choose vocals from the caption, female or male.")
        if type(octave) is not int or octave not in (-1, 0, 1):
            raise ValueError("Choose a vocal octave of -1, 0 or 1.")
        if "voice" in item:
            out["voice"] = voice
        if "octave" in item:
            out["octave"] = octave
        out["melody"] = item.get("melody", "same")
        if item.get("repeat") is True:
            out["repeat"] = True
        out["adapters"] = item.get("adapters", "inherit")
        if out["melody"] not in ("same", "new") or out["adapters"] not in ("inherit", "options", "off"):
            raise ValueError("Invalid style settings.")
    if op in ("break", "move", "continue"):
        field, maximum = {"break": ("bars", 16), "move": ("before", 4096), "continue": ("seconds", 120)}[op]
        value = item.get(field)
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"Choose {field} from 1 to {maximum}.")
        out[field] = value
    return out


def available(meta):
    info = meta["info"]
    return bool(info.get("audio_codes") and info.get("plan_yaml") and not info.get("vocals_only")
                and info.get("decoder") == "flash-48k-v1" and meta["rate"] == RATE and meta["channels"] == 2)


def boundaries(meta, item):
    times = [round(b[0] * RATE) for b in meta["bars"]] + [meta["frames"]]
    try:
        first, stop = (times.index(round(item[k] * RATE)) for k in ("start", "end"))
    except ValueError:
        raise ValueError("Snap to whole bars. Turn off Include pickup and Snap to lyrics.") from None
    if not meta["bars"] or not meta["info"].get("score_abc"):
        raise ValueError("This operation needs a saved ABC score.")
    return first, stop


def move(meta, data, item):
    """Reorder complete sections, including their tagged lyrics, without duplicating samples."""
    import numpy as np

    info = dict(meta["info"])
    abc = info["score_abc"]
    sheet = notation.read(abc)
    first, stop = boundaries(meta, item)
    to = item["before"] - 1
    count = len(sheet["bars"])
    if len(meta["bars"]) != count or abs(sheet["seconds"] - meta["frames"] / RATE) > 0.04:
        raise ValueError("The score extends past the recording. Move requires a complete score.")
    spans = notation.order(first, stop, to, count)
    sections = sheet["sections"]
    marks = [s["bar"] for s in sections] + [count]
    if any(i not in marks for i in (first, stop, to)):
        raise ValueError("Select complete sections and move them to a section boundary.")
    if info["lyrics"].strip():
        lines = {}
        for block in re.split(r"(?m)(?=^\s*\[[^\]\n]+\]\s*$)", info["lyrics"].strip()):
            if not block.strip():
                continue
            tag = re.match(r"\s*\[(.+?)\]", block)
            if not tag:
                raise ValueError("Move needs tagged lyrics.")
            name = phrasing.label_of(tag[1])
            lines.setdefault(name, []).append(block.strip())
        assigned = {}
        for s in sections:
            values = lines.get(phrasing.label_of(s["name"]))
            if values:
                assigned[s["bar"]] = values.pop(0)
        if any(lines.values()):
            raise ValueError("Lyrics and score section labels differ. Match them before moving.")
        info["lyrics"] = "\n\n".join(assigned[i] for a, b in spans for i in range(a, b) if i in assigned)
    info["score_abc"] = notation.moved(abc, first, stop, to)
    info.pop("source_beats", None)
    points = [round(v[0] * RATE) for v in meta["bars"]] + [meta["frames"]]
    points[0] = 0
    result = np.concatenate([data[:, points[a]:points[b]] for a, b in spans], axis=1)
    seams = [sum(points[b] - points[a] for a, b in spans[:i]) for i in range(1, len(spans))]
    for p in seams:
        n = min(p, result.shape[1] - p, RATE // 200)
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        result[:, p-n:p] *= ramp[::-1]
        result[:, p:p+n] *= ramp
    info["audio_codes"] = [c for a, b in spans for c in info["audio_codes"][round(points[a]/FRAME):round(points[b]/FRAME)]]
    bars, words = [], []
    cursor = 0
    for a, b in spans:
        left, right = points[a] / RATE, points[b] / RATE
        delta = cursor / RATE - left
        for t, label, pickup, _, *extra in meta["bars"][a:b]:
            if len(extra) > 1:
                extra[1] = [x + delta for x in extra[1]]
            bars.append([t + delta, label, max(left, pickup) + delta, len(bars) + 1, *extra])
        words.extend([x + delta, min(y, right) + delta, word] for x, y, word in meta["words"] if left <= x < right)
        cursor += points[b] - points[a]
    return result, info, (bars, words), {}


def extend_score(abc, duration, extra, lyrics):
    """Repeat the last complete phrase on a matching downbeat, or continue freely off the grid."""
    if not abc:
        return ""
    sheet = notation.read(abc)
    if abs(sheet["seconds"] - duration) > 0.04:
        return ""
    last = sheet["bars"][-1]
    bars = max(1, round(extra * sheet["bpm"] * sheet["per_quarter"] / (60 * last["length"])))
    count = len(sheet["bars"])
    grown = notation.lengthened(abc, count + bars)
    new = notation.read(grown)
    segment = min(count, bars)
    for i in range(bars):
        dst = new["bars"][count + i]
        src = sheet["bars"][count - segment + i % segment]
        if src["length"] != dst["length"]:
            return ""
        for part in ("Vocal", "Ins", "chords"):
            if part == "Vocal" and not lyrics.strip():
                continue
            source, target = ((sheet["chords"], new["chords"]) if part == "chords" else
                              (sheet["notes"][part], new["notes"][part]))
            for note in source:
                offset = note["start"] - src["start"]
                if 0 <= offset < src["length"]:
                    copy = dict(note, start=dst["start"] + offset)
                    if "length" in copy:
                        copy["length"] = min(copy["length"], new["total"] - copy["start"])
                    target.append(copy)
    new["sections"][-1]["bars"] -= bars
    new["sections"].append(dict(name="verse" if lyrics.strip() else "outro", bar=count, bars=bars))
    return notation.write(grown, new)["abc"]


def vocal_caption(caption, voice):
    """Keep the original wording unless the edit explicitly requests a lead voice."""
    if voice == "caption":
        return caption
    caption, english = re.subn(
        r"\b(?:female|male)\b(?=[ -]+(?:(?:lead|solo|rap|singing|jazz|pop|rock)[ -]+)?"
        r"(?:vocals?|vocalists?|vocalizations?|voices?|singers?|singing)\b)", voice, caption, flags=re.I)
    gender = "\u0436\u0435\u043d\u0441\u043a\u0438\u0439" if voice == "female" else "\u043c\u0443\u0436\u0441\u043a\u043e\u0439"
    caption = re.sub(
        r"\b(?:\u0436\u0435\u043d\u0441\u043a\u0438\u0439|\u043c\u0443\u0436\u0441\u043a\u043e\u0439)"
        r"(?=\s+(?:\u0432\u043e\u043a\u0430\u043b|\u0433\u043e\u043b\u043e\u0441)\b)", gender, caption, flags=re.I)
    return caption if english else f"{voice} lead vocals, {caption}"


def melody(abc, donor, first, stop, octave=0):
    """Move only vocal pitches, keeping the rhythm, chords and accompaniment."""
    sheet = notation.read(abc)
    low = sheet["bars"][first]["start"]
    high = sheet["bars"][stop - 1]["start"] + sheet["bars"][stop - 1]["length"]
    notes = [n for n in sheet["notes"]["Vocal"] if low <= n["start"] < high]
    if not notes:
        raise ValueError("Select bars with vocal notes to change the melody or octave.")
    if donor is not None:
        pitches = [n["pitch"] for n in notation.read(donor)["notes"]["Vocal"]]
        if not pitches:
            raise ValueError("New melody needs donor vocal notes. Try another seed.")
        offset = round((sum(n["pitch"] for n in notes) / len(notes) - sum(pitches) / len(pitches)) / 12)
        for i, note in enumerate(notes):
            note["pitch"] = pitches[i * len(pitches) // len(notes)] + 12 * offset
    for note in notes:
        note["pitch"] += 12 * octave
    result = notation.write(abc, sheet)["abc"]
    changed = notation.changed(abc, result)
    if not changed or min(changed) < first or max(changed) >= stop:
        raise ValueError("Select a complete vocal phrase or try a different seed.")
    return result


def sections(meta, item):
    """Match complete named sections of equal length in the original score, in recording order."""
    first, stop = boundaries(meta, item)
    if not item.get("repeat"):
        return [(first, stop)]
    sheet = notation.read(meta["info"]["score_abc"])
    sections = sheet["sections"]
    name = next((s["name"] for s in sections if s["bar"] == first and s["bars"] == stop - first), "")
    spans = [(s["bar"], s["bar"] + s["bars"]) for s in sections
             if name and s["name"] == name and s["bars"] == stop - first]
    if len(spans) < 2 or spans[-1][1] > len(meta["bars"]):
        raise ValueError("Select one complete repeated section with equal bar counts, or disable repeats.")
    return spans


def recipe(meta, item, seed, session):
    import yaml

    info = meta["info"]
    op = item["op"]
    codes = info["audio_codes"]
    cap, lyrics, abc = info["caption"], info["lyrics"], info["score_abc"]
    plan = plan_data(info["plan_yaml"])
    a, b = [round(item[k] * RATE) for k in ("start", "end")]
    i, j = a // FRAME, math.ceil(b / FRAME)
    length = j - i
    if op == "words":
        if lyrics.strip() == item["lyrics"].strip():
            raise ValueError("Change the lyrics in the selected phrase.")
        lyrics = item["lyrics"]
        i = max(0, i - WORD_CONTEXT)
        length = j - i
    if op == "notes":
        first, stop = boundaries(meta, item)
        changed = notation.changed(abc, item["abc"])
        if not changed or min(changed) < first or max(changed) >= stop:
            raise ValueError("Change notes inside the selection only. Include both ends of a tied note.")
        abc = item["abc"]
    if op == "style":
        spans = sections(meta, item)
        cap = plan["caption"] = vocal_caption(item["caption"], item.get("voice", "caption"))
        octave = item.get("octave", 0)
        donor = None
        if item["melody"] == "new":
            validate(cap, lyrics, info["seconds"])
            donor = session.plan(cap, lyrics, info["seconds"], seed, "", yaml.safe_dump(plan), force=True)["score_abc"]
        if donor is not None or octave:
            for first, stop in spans:
                abc = melody(abc, donor, first, stop, octave)
        i, j, length = 0, len(codes), len(codes)
    if op == "break":
        first, _ = boundaries(meta, item)
        sheet = notation.read(abc)
        bars = item["bars"]
        abc = notation.interluded(abc, notation.lengthened(abc, len(sheet["bars"]) + bars),
                                  first, bars, sheet["bars"][first]["start"])
        length = round((notation.read(abc)["total"] - sheet["total"]) * 1500 / sheet["bpm"] / sheet["per_quarter"])
        b, j = a, i
    if op == "continue":
        a = b = meta["frames"]
        i = j = len(codes)
        length = item["seconds"] * 25
        abc = extend_score(abc, meta["seconds"], item["seconds"], item["lyrics"])
        lyrics = "\n\n".join(v.strip() for v in (lyrics, item["lyrics"]) if v.strip())
    if length < 2 or (b > a and b - a < 2 * FRAME):
        raise ValueError("Select at least 80 ms for a model edit.")
    seconds = (len(codes) + length - (j - i)) / 25
    validate(cap, lyrics, seconds)
    plan["duration"] = seconds
    request = dict(format="ace-flash-plan/1", caption=cap, lyrics=lyrics, lm_seed=seed,
                   duration=seconds, duration_source="edit", score_abc=abc, score_source="edited" if abc else "none",
                   plan_yaml=yaml.safe_dump(plan, sort_keys=False, allow_unicode=True), options=session.opts)
    return request, (codes[:i], length, codes[j:]), a, b


def join(source, donor, a, b, rate=RATE):
    """Blend inside the replacement only. Measure level mismatch at the unblended joins in dB."""
    import numpy as np

    end = b + donor.shape[1] - source.shape[1]
    if not 0 <= a < end <= donor.shape[1]:
        raise ValueError("The donor does not cover this selection.")
    out = np.empty_like(donor)
    out[:, :a] = source[:, :a]
    out[:, a:end] = donor[:, a:end]
    out[:, end:] = source[:, b:]
    n = min(rate // 25, (end - a) // 2)
    if a == b:
        n = min(n, a, source.shape[1] - b if b < source.shape[1] else n)
    fade = np.sin(np.linspace(0, math.pi / 2, n, dtype=np.float32)) ** 2
    gaps = []

    def level(x):
        return 10 * math.log10(1e-10 + float(np.mean(x.astype(np.float64) ** 2)))

    if a:
        left = source[:, a:a+n] if b > a else source[:, a-n:a][:, ::-1]
        gaps.append(abs(level(left) - level(donor[:, a:a+n])))
        out[:, a:a+n] = left * (1 - fade) + donor[:, a:a+n] * fade
    if b < source.shape[1]:
        right = source[:, b-n:b] if b > a else source[:, b:b+n][:, ::-1]
        gaps.append(abs(level(right) - level(donor[:, end-n:end])))
        out[:, end-n:end] = right * fade + donor[:, end-n:end] * (1 - fade)
    return out, end, round(sum(gaps) / max(1, len(gaps)), 3)


def saved_options(info, item, options):
    opts = dict(DEFAULTS, **info["render_options"])
    for k in ("download", "device", "low_vram", "keep_model_loaded"):
        if k in (options or {}):
            opts[k] = options[k]
    if item.get("adapters", "inherit") != "inherit":
        opts["loras"] = (options or {}).get("loras", []) if item["adapters"] == "options" else []
    opts.update(save_song=False, backend="bundled", transpose=0, sampler_seed=info["sampler_seed"])
    return opts


def render(meta, data, item, takes, options, unique_id, evaluate):
    from .generation import Session

    if item["op"] == "replace_word":
        from .word_edit import render as render_word

        yield from render_word(meta, data, item, takes, options, unique_id, evaluate)
        return

    if item["op"] in ("move", "break", "notes", "style") and not meta["info"].get("score_abc"):
        raise ValueError("This operation needs a saved ABC score.")
    if not available(meta):
        raise ValueError("Open a local ACE full mix saved with music codes and a plan. Re-render older songs first.")
    info = meta["info"]
    codes = info["audio_codes"]
    if len(codes) * FRAME != meta["frames"] or any(type(c) is not int or not 0 <= c < 32768 for c in codes):
        raise ValueError("Invalid saved music codes.")
    if item["op"] == "words":
        from . import pickup, word_edit

        if item.get("reuse"):
            recorded = yield from pickup.render(meta, data, item, takes, options, unique_id, evaluate)
            if recorded:
                return

        short = word_edit.phrase(meta, item)
        if short:
            yield from word_edit.render(meta, data, short, takes, options, unique_id, evaluate)
            return
    if item["op"] == "move":
        yield move(meta, data, item)
        return
    opts = saved_options(info, item, options)
    session = Session(opts, unique_id, info["model_name"])
    if session.weight_stamp != info["weight_stamp"]:
        raise ValueError("The original checkpoint changed. Render the source again before editing.")
    context = {}
    if info.get("import_settings") and item["op"] in ("words", "retake", "notes"):
        import torch
        from . import devices, word_edit
        from .constants import WORD_ENCODER

        device = torch.device("cpu") if opts["low_vram"] else devices.resolve(devices.validate(opts["device"]))
        encoder = word_edit.weights(WORD_ENCODER, opts, session.progress)
        anchor = word_edit.acoustic_context(torch.from_numpy(data.copy()), encoder, device)
        first = round(item["start"] * RATE) // FRAME
        stop = math.ceil(round(item["end"] * RATE) / FRAME)
        context["context"] = (anchor, first, stop)
    for number in range(takes):
        seed = (item["seed"] + number) % (MAX_SEED + 1)
        request, splice, a, b = recipe(meta, item, seed, session)
        audio, latent, _ = session.render(request, splice=splice, **context)
        if item["op"] == "break":
            from .vocals_only import voice_of

            vocals = voice_of(audio, opts, unique_id, session.progress)
            audio = dict(audio, waveform=audio["waveform"] - vocals["waveform"])
        donor, rate = songs.samples(audio)
        if item["op"] == "style":
            points = [round(v[0] * RATE) for v in meta["bars"]] + [meta["frames"]]
            out, combined, gaps = data, codes.copy(), []
            for first, stop in sections(meta, item):
                x, y = points[first], points[stop]
                out, _, difference = join(out, donor, x, y)
                part = slice(x // FRAME, math.ceil(y / FRAME))
                combined[part] = latent["audio_codes"][part]
                gaps.append(difference)
            latent["audio_codes"] = combined
            end, gap = b, round(sum(gaps) / len(gaps), 3)
        else:
            out, end, gap = join(data, donor, a, b)
        if item["op"] == "words":
            first = a // FRAME
            latent["audio_codes"][:first] = codes[:first]
        updated = dict(latent["info"], audio_codes=latent["audio_codes"], weight_stamp=session.weight_stamp,
                       decoder=info["decoder"], sample_rate=rate, seconds=out.shape[1] / rate, vocals_only=False)
        if info.get("import_settings"):
            updated["import_settings"] = info["import_settings"]
            if item["op"] not in ("continue", "break"):
                updated.update({k: info[k] for k in ("source_language", "source_beats") if k in info})
        grid, words = songs.grid_for(updated, updated["seconds"])
        if item["op"] == "retake" or (info.get("import_settings") and item["op"] in ("notes", "style")):
            grid, words = meta["bars"], meta["words"]
        if item["op"] == "continue" and not request["score_abc"]:
            grid, words = [], meta["words"]
        metrics = dict(seed=seed, gap_db=gap)
        if item["op"] == "continue":
            updated["added_lyrics"] = item["lyrics"]
        if evaluate or item["op"] == "words":
            assess(out, a, end, updated, opts, session.progress, metrics, notes=evaluate,
                   original=info["lyrics"] if item["op"] == "words" else None)
        yield out, updated, (grid, words), metrics


def assess(out, start, end, info, opts, progress, metrics, notes=True, original=None):
    """Optional estimates from installed models only. Missing evidence never counts as a zero score."""
    import torch
    from . import devices, discovery
    from .progress import interrupted
    from .sheetsage import abc_rebuild, events, runtime
    from .asr import model, runtime as speech

    wave = torch.from_numpy(out)
    device = devices.resolve(devices.validate(opts["device"]))
    key = songs.digest(out, RATE)
    a, b = start / RATE, end / RATE
    sheet = notation.read(info["score_abc"]) if info["score_abc"] else None

    def pitches(score):
        step = 60 / score["bpm"] / score["per_quarter"]
        return [n["pitch"] for n in score["notes"]["Vocal"] if a <= step * n["start"] < b]

    path = discovery.find_sheetsage() if notes else None
    if path:
        try:
            hearing = runtime.transcribe(path, device, wave, RATE, (key, runtime.stamp(path)),
                                         progress=progress, cancelled=interrupted)
            result = notation.read(abc_rebuild.build(events.score_rows(hearing["events"], hearing["seconds"]),
                                                     melody_only=False))
            metrics["bpm"] = result["bpm"]
            expected, heard = pitches(sheet) if sheet else [], pitches(result)
            metrics["vocal_notes"] = len(heard)
            if expected:
                metrics["notes"] = round(SequenceMatcher(None, expected, heard, autojunk=False).ratio(), 3)
        except ValueError:
            metrics["notes_unavailable"] = True
        finally:
            if not opts["keep_model_loaded"]:
                runtime.unload()
    folder = discovery.find_asr()
    if folder and info["lyrics"].strip() and b - a <= 30:
        try:
            clip = model.mono_16k(wave[:, start:end], RATE)
            language = plan_data(info.get("plan_yaml") or "").get("language")
            sung = re.sub(r"\[[^]]*\]", "", info["lyrics"]).casefold()
            if not language and re.search(r"[\u0430-\u044f]", sung):
                if re.search(r"\bRussian\b", info["caption"], re.I) or not re.search(
                        r"[a-z\u0452-\u045f\u0491]", sung):
                    language = "ru"
            text = speech.hear(folder, device, [(f"{key}-{start}-{end}", clip)],
                               language=speech.guide_language(language), progress=progress,
                               cancelled=interrupted, low_vram=opts["low_vram"])[0]["text"]
            metrics["heard"] = text[:512]
            if original is not None:
                metrics.update(word_scores(original, info["lyrics"], text))
            else:
                words = songs.grid_for(info, info["seconds"])[1]
                target = "".join(w for x, _, w in words if a <= x < b)
                if not target and not sheet:
                    target = re.sub(r"\[[^]]*\]", "", info.get("added_lyrics", ""))
                if clean(target):
                    metrics["words"] = similarity(target, text)
        except ValueError:
            metrics["words_unavailable"] = True
        finally:
            if not opts["keep_model_loaded"]:
                speech.unload()


def clean(text):
    return re.sub(r"[^\w]", "", text.casefold())


def similarity(target, heard):
    return round(SequenceMatcher(None, clean(target), clean(heard), autojunk=False).ratio(), 3)


def word_scores(original, replacement, heard):
    """Compare the same changed lines, including repeated choruses, against both versions."""
    from .transcribe import lyric_lines

    before, after = lyric_lines(original), lyric_lines(replacement)
    if len(before) == len(after):
        changed = [i for i, line in enumerate(before) if line != after[i]]
        if not changed:
            return {}
        span = slice(changed[0], changed[-1] + 1)
        old, new = " ".join(before[span]), " ".join(after[span])
    else:
        changes = SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
        old = " ".join(line for op, i, j, _, _ in changes if op != "equal" for line in before[i:j])
        new = " ".join(line for op, _, _, i, j in changes if op != "equal" for line in after[i:j])
    if not clean(new):
        return {}
    result = dict(words=similarity(new, heard))
    if clean(old) and clean(old) != clean(new):
        result["old_words"] = similarity(old, heard)
        left = [clean(w) for w in old.split() if clean(w)]
        right = [clean(w) for w in new.split() if clean(w)]
        changes = SequenceMatcher(None, left, right, autojunk=False).get_opcodes()
        added = ["".join(right[i:j]) for op, _, _, i, j in changes if op in ("replace", "insert")]
        result["confirmed"] = result["words"] > result["old_words"] and all(w in clean(heard) for w in added)
    return result


def best(takes):
    """Compare only evidence available for every candidate."""
    if all("old_words" in t and "words" in t for t in takes):
        return max(takes, key=lambda t: (t.get("confirmed", False), t["words"] > t["old_words"], t["words"],
                                         t.get("notes", 0), -t.get("gap_db", 0)))
    keys = [k for k in ("words", "notes") if all(k in t for t in takes)]
    return max(takes, key=lambda t: sum(t[k] for k in keys) - min(t.get("gap_db", 0), 30) / 100)
