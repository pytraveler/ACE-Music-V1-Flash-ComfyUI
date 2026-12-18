"""Short word and phrase edits in source sample coordinates."""

import hashlib
import math
from pathlib import Path
from statistics import median

from . import devices, download, paths, retakes, songs
from .asr.align import words_of
from .constants import AUX_DIGESTS, DEFAULTS, MAX_SEED, WORD_ENCODER, WORD_TOKENIZER
from .progress import NodeProgress, interrupted, translate_interrupt

RATE = 48000
WINDOW = 30


def position(before, after):
    left, right = words_of(before), words_of(after)
    changes = [i for i, (a, b) in enumerate(zip(left, right)) if a.casefold() != b.casefold()]
    if not 2 <= len(left) <= 64 or len(left) != len(right) or len(changes) != 1:
        raise ValueError("Enter the same sung line twice, changing exactly one word. Include a neighbouring word.")
    return changes[0]


def phrase(meta, item):
    """Use the short splice for a contiguous change inside one imported line."""
    from .transcribe import lyric_lines

    info = meta["info"]
    if not info.get("import_settings") or not 0.8 <= item["end"] - item["start"] <= 15:
        return None
    before, after = (lyric_lines(text) for text in (info["lyrics"], item["lyrics"]))
    changed = [i for i, pair in enumerate(zip(before, after)) if pair[0] != pair[1]]
    if len(before) != len(after) or len(changed) != 1:
        return None
    line = changed[0]
    left, right = (words_of(text.casefold()) for text in (before[line], after[line]))
    start, old, new = retakes.changed_span(left, right)
    if min(old, new) <= start or max(old, new) - start > 4 or (not start and old == len(left)):
        return None
    caption = info["caption"]
    if caption == "Studio recording":
        caption = (info.get("source_language", "") + " expressive lead vocals, studio recording").strip()
    tags = []
    tag = ""
    for row in info["lyrics"].splitlines():
        if row.strip().startswith("["):
            tag = row.strip()
        elif words_of(row):
            tags.append(tag)
    if len(tags) == len(before):
        first, stop = line, line + 1
        if line and tags[line - 1] == tags[line]:
            first -= 1
        if stop < len(tags) and tags[stop] == tags[line]:
            stop += 1
        context = before[first:stop]
        context[line - first] = after[line]
        if tags[line]:
            context.insert(0, tags[line])
    else:
        context = [after[line]]
    return dict(item, before=before[line], after=after[line], change=(start, old, new),
                line_index=line, local_lyrics="\n".join(context), caption=caption, lead_ms=400,
                score=bool(info["score_abc"]))


def parameters(item):
    result = {}
    if not 0.8 <= item["end"] - item["start"] <= 15:
        raise ValueError("Select a complete sung line between 0.8 and 15 seconds.")
    for key in ("before", "after", "caption"):
        value = item.get(key, "")
        if not isinstance(value, str) or len(value) > 1024 or any(c in value for c in "\r\n"):
            raise ValueError("Use a single line of up to 1024 characters.")
        result[key] = value.strip()
    position(result["before"], result["after"])
    context = item.get("context", "")
    if not isinstance(context, str) or len(context) > 4096:
        raise ValueError("Use up to 4096 characters of surrounding lyrics.")
    if context.strip() and context.strip().splitlines().count(result["before"]) != 1:
        raise ValueError("Include the original line exactly once in the surrounding lyrics.")
    if context.strip():
        result["context"] = context.strip()
    score = item.get("score", True)
    lead = item.get("lead_ms", 400)
    if type(score) is not bool or type(lead) is not int or not 0 <= lead <= 600:
        raise ValueError("Choose whether to use the score and a word lead-in from 0 to 600 ms.")
    return dict(result, score=score, lead_ms=lead)


def weights(model, opts, progress):
    repo, name = model
    path = next((Path(p) / name for p in paths.sheetsage_roots() if (Path(p) / name).is_file()), None)
    if path is None:
        path = Path(paths.audio_encoders_root()) / name
        if opts["download"] == "off":
            raise FileNotFoundError(f"Place {name} from {repo} in {path.parent} or enable automatic downloads.")
        download.fetch(repo, {name: str(path)}, "Downloading " + name, progress)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            check()
            digest.update(chunk)
    if digest.hexdigest() != AUX_DIGESTS[model]:
        raise ValueError(f"Unexpected SHA-256 for {path}. Check the file against {repo}.")
    return path


def check():
    if interrupted():
        translate_interrupt()


def window(data, rate, item):
    """Keep more context before the edit for the causal music LM."""
    import torch
    from torchaudio.functional import resample

    offset = min(max(0, data.shape[1] - WINDOW * rate), max(0, round((item["end"] - 25) * rate)))
    x = torch.from_numpy(data[:, offset:offset + WINDOW * rate].copy())
    if rate != RATE:
        x = resample(x, rate, RATE)
    x = torch.nn.functional.pad(x, (0, WINDOW * RATE - x.size(-1)))
    line = tuple(round((item[k] - offset / rate) * RATE) for k in ("start", "end"))
    return x.expand(2, -1).contiguous(), offset, line


def acoustic_context(audio, encoder, device):
    """Keep the original MS2 trajectory outside the selected Flash frames."""
    import torch
    from safetensors.torch import load_file
    from .vendor.ms2 import MS2Encoder

    with torch.inference_mode():
        count = audio.size(-1) // retakes.FRAME
        net = MS2Encoder()
        state = load_file(str(encoder))
        net.load_state_dict({k: v for k, v in state.items() if k != "subspace" and not k.startswith("bass_patch.")})
        net.to(device).eval()
        parts = []
        for i in range(0, count, 96):
            check()
            start = max(0, i - 16)
            chunk = audio[None, :, start * 1920:(i + 112) * 1920].to(device)
            parts.append(net(chunk)[0, i - start:i - start + 96].cpu())
        anchor = torch.cat(parts).T.contiguous()[None]
        if anchor.shape != (1, 128, count) or not torch.isfinite(anchor).all():
            raise ValueError("Invalid source encoding for Flash.")
        return anchor


def timing(audio, line, text, index, opts, device, progress, stop_index=None, cues=None):
    from .asr import runtime

    folder = download.ensure_aligner(opts, progress)
    reader = download.aligner_tokenizer(folder, opts, progress)
    starts, stops = [], []
    count = len(words_of(text))
    following = index + 1 if stop_index is None else stop_index
    try:
        for pad in (0, 5760, 11520):
            first = max(0, line[0] - pad)
            x = audio[:, first:line[1] + pad].contiguous()
            key = hashlib.sha256(x.numpy().tobytes()).hexdigest()
            times = runtime.word_times(folder, reader, device, x, RATE, text, key, progress=progress,
                                       cancelled=interrupted, low_vram=opts["low_vram"])
            if len(times) != count:
                continue
            start = first + round(times[index][1] * RATE)
            stop = first + round(times[following][1] * RATE) if following < len(times) else line[1]
            if line[0] - pad <= start < line[1]:
                starts.append(max(start, line[0]))
                if stop - start >= 3840:
                    stops.append(min(line[1], stop))
                    if cues is not None and not cues:
                        cues.extend((w, first / RATE + a, first / RATE + b) for w, a, b in times[index:following])
    except InterruptedError:
        translate_interrupt()
        raise
    finally:
        if not opts["keep_model_loaded"] or opts["low_vram"]:
            runtime.unload_aligner()
    if not starts or not stops or median(stops) - median(starts) < 3840:
        return None
    return round(median(starts)), round(median(stops))


def bounds(line, source, donor, lead_ms):
    """Cover both attacks. Hand back to the original before the next consonant."""
    onset, stop = source
    lead = lead_ms * 48
    left = onset - lead
    if donor is not None and lead:
        left = min(left, max(left - 5760, donor[0] - 1920))
    right = stop if stop == line[1] else stop - min(3840, (stop - onset) // 5)
    return max(line[0], left), min(line[1], right)


def token_span(line, source):
    """Regenerate from 360 ms before the word to 120 ms before the next onset.

    Leave the last three tokens to start the original consonant. At the end
    of the line keep the entire tail. DiT sees the whole line in both cases.
    """
    first, stop = line[0] // 1920, math.ceil(line[1] / 1920)
    start = max(first, source[0] // 1920 - 9)
    end = max(start + 2, math.ceil(source[1] / 1920) - (3 if source[1] < line[1] else 0))
    return first, stop, start, min(stop, end)


def mix(data, rate, offset, audio, donor, span):
    import torch
    from torchaudio.functional import resample

    a, b = span
    clip = donor[:, a:b]
    ratio = audio[:, a:b].square().mean().sqrt() / clip.square().mean().sqrt().clamp_min(1e-7)
    clip = clip * ratio.clamp(0.7, 1.4)
    if data.shape[0] == 1:
        clip = clip.mean(0, keepdim=True)
    lo, hi = offset + round(a * rate / RATE), min(data.shape[1], offset + round(b * rate / RATE))
    if rate != RATE:
        clip = resample(clip, RATE, rate)
    if hi <= lo or clip.size(-1) < hi - lo or not torch.isfinite(clip).all() or clip.abs().max() < 1e-6:
        raise ValueError("No usable replacement audio. Try another seed.")
    left = max(0, lo - 1)
    region = data[:, left:hi+1]
    replacement = region.copy()
    replacement[:, lo-left:hi-left] = clip[:, :hi-lo].numpy()
    result = data.copy()
    edited, _, gap = retakes.join(region, replacement, lo-left, hi-left, rate=rate)
    result[:, left:left + edited.shape[1]] = edited
    return result, gap, lo, hi


def updated(meta, item, seed, index):
    info = dict(meta["info"], lm_seed=seed)
    for k in ("audio_codes", "code_count", "code_seconds", "latent_shape"):
        info.pop(k, None)
    before, after = item["before"], item["after"]
    lyrics = info.get("lyrics", "")
    words = meta["words"]
    inside = [i for i, (a, b, _) in enumerate(words) if item["start"] <= (a + b) / 2 < item["end"]]
    lines = lyrics.splitlines()
    matches = [i for i, line in enumerate(lines) if line.strip() == before]
    if len(matches) > 1 and inside:
        matches = [i for i in matches if sum(len(words_of(s)) for s in lines[:i]
                   if not s.strip().startswith("[")) == inside[0]]
    if len(matches) == 1:
        lines[matches[0]] = after
        info["lyrics"] = "\n".join(lines)
    elif lyrics:
        info.pop("lyrics")
    if inside:
        if len(inside) == len(words_of(before)) and words_of(" ".join(words[i][2] for i in inside)) == words_of(before):
            words = list(words)
            i = inside[index]
            words[i] = [*words[i][:2], words_of(after)[index]]
        else:
            words = words[:inside[0]] + words[inside[-1]+1:]
    return info, (meta["bars"], words)


def phrase_cues(meta, item, offset, source, cues):
    """Replace only the changed word cues, leaving the neighbouring phrases intact."""
    from .edit_track import replacement_cues, word_cues
    from .transcribe import lyric_lines

    text = meta["info"]["lyrics"]
    words = meta["words"]
    lines = lyric_lines(text)
    if [v[2] for v in words] != words_of(" ".join(lines)):
        return replacement_cues(words, text, item)
    base = sum(len(words_of(row)) for row in lines[:item["line_index"]])
    start, old, new = item["change"]
    left = words[:base + start]
    right = words[base + old:]
    a = max(left[-1][1] if left else 0, (offset + source[0]) / RATE)
    b = min(right[0][0] if right else meta["seconds"], (offset + source[1]) / RATE)
    if b <= a:
        a, b = words[base + start][0], words[base + old - 1][1]
    local = word_cues([(w, offset / RATE + x - a, offset / RATE + y - a)
                       for w, x, y in cues], b - a)
    if not local:
        step = (b - a) / (new - start)
        local = [[i * step, (i + 1) * step, w] for i, w in enumerate(words_of(item["after"])[start:new])]
    return left + [[a + x, min(a + y, b), w] for x, y, w in local] + right


def render(meta, data, item, takes, options, unique_id, evaluate):
    """Render a word in a 30 s window. Longer tracks need a score on the local clock.

    Restore the trailing newline from abc_rebuild when reusing an imported score
    so Flash receives the same tokens as during local transcription.
    """
    import torch
    import yaml

    from . import languages
    from .generation import Session, stage
    from .planning import score_plan, plan_data
    from .sheetsage import abc_rebuild, events, runtime

    imported = meta["info"].get("import_settings") and retakes.available(meta)
    if imported:
        opts = retakes.saved_options(meta["info"], item, options)
    else:
        opts = {**DEFAULTS, **(options or {})}
    opts.update(save_song=False, backend="bundled", vocals_only=False, transpose=0,
                score_mode="provided" if item["score"] else "none")
    device = devices.resolve(devices.validate(opts["device"]))
    if opts["low_vram"]:
        device = torch.device("cpu")
    progress = NodeProgress(unique_id, title="Replace word")
    rate = meta["rate"]
    x, offset, line = window(data, rate, item)
    if item["op"] == "words":
        pos, old_stop, new_stop = item["change"]
    else:
        pos = position(item["before"], item["after"])
        old_stop = new_stop = pos + 1
    stage(progress, "Locating original word")
    source = timing(x, line, item["before"], pos, opts, device, progress, old_stop)
    if source is None:
        raise ValueError("Cannot locate the word. Select the whole line and check the original text.")
    abc = ""
    if imported and item["score"] and meta["frames"] <= WINDOW * RATE:
        score = meta["info"].get("score_abc", "")
        if score:
            abc = score.rstrip() + "\n"
    if item["score"] and not abc:
        stage(progress, "Transcribing local score")
        path = download.ensure_sheetsage(opts, progress)
        try:
            heard = runtime.transcribe(path, device, x, RATE, (songs.digest(x.numpy(), RATE), runtime.stamp(path)),
                                       progress=progress, cancelled=interrupted)
            abc = abc_rebuild.build(events.score_rows(heard["events"], heard["seconds"]), melody_only=False)
        except InterruptedError:
            translate_interrupt()
            raise
        finally:
            if not opts["keep_model_loaded"] or opts["low_vram"]:
                runtime.unload()
    stage(progress, "Encoding source audio")
    if imported and meta["frames"] == WINDOW * RATE and not meta.get("operations"):
        tokens = meta["info"]["audio_codes"]
    else:
        from .word_tokens import tokenize

        tokens = tokenize(x, weights(WORD_TOKENIZER, opts, progress), device, check)
    anchor = acoustic_context(x, weights(WORD_ENCODER, opts, progress), device)
    caption = item["caption"] or meta["info"].get("caption") or "Expressive lead vocals, full band, studio recording"
    lyrics = item.get("local_lyrics") or "\n".join(item["after"] if row == item["before"] else row
                                                  for row in item.get("context", item["before"]).splitlines())
    language = languages.whisper_code(languages.known(caption.split()[0].rstrip(",")))
    plan = ""
    if abc and language:
        fields = plan_data(score_plan(abc, "", caption, WINDOW))
        if "timesignature" in fields:
            fields["timesignature"] = str(fields["timesignature"])
        plan = yaml.safe_dump(dict(fields, language=language), allow_unicode=True)
    first, stop, start, end = token_span(line, source)
    splice = (tokens[:start], end - start, tokens[end:])
    session = Session(opts, unique_id)
    if imported and session.weight_stamp != meta["info"]["weight_stamp"]:
        raise ValueError("The checkpoint selected during import changed. Restore it before editing.")
    for i in range(takes):
        seed = (item["seed"] + i) % (MAX_SEED + 1)
        request = session.plan(caption, lyrics, WINDOW, seed, abc, plan)
        audio, latent, _ = session.render(request, splice=splice, context=(anchor, first, stop))
        codes = latent["audio_codes"]
        if len(codes) != len(tokens) or codes[:start] != tokens[:start] or codes[end:] != tokens[end:]:
            raise RuntimeError("Flash changed tokens outside the requested window.")
        donor = audio["waveform"][0].detach().cpu().float()
        stage(progress, "Checking the sung word")
        cues = []
        measured = timing(donor, line, item["after"], pos, opts, device, progress, new_stop, cues)
        span = bounds(line, source, measured, item["lead_ms"])
        result, gap, lo, hi = mix(data, rate, offset, x, donor, span)
        metrics = dict(seed=seed, gap_db=gap, word_start=lo / rate, word_end=hi / rate,
                       donor_timed=measured is not None)
        if evaluate or item["op"] == "words":
            heard, _, _ = window(result, rate, item)
            retakes.assess(heard.numpy(), *line, dict(request, lyrics=item["after"]), opts, progress,
                           metrics, notes=evaluate, original=item["before"])
        if item["op"] == "words":
            info = dict(meta["info"], lm_seed=seed, lyrics=item["lyrics"])
            timeline = (meta["bars"], phrase_cues(meta, item, offset, source, cues))
        else:
            info, timeline = updated(meta, item, seed, pos)
        if imported:
            from .import_audio import music_codes

            codes = music_codes(torch.from_numpy(result), opts, progress, meta["info"]["audio_codes"], (lo, hi))
            info.update(audio_codes=codes, code_count=len(codes), code_seconds=len(codes) / 25)
            info.setdefault("lyrics", "")
        yield result, info, timeline, metrics
