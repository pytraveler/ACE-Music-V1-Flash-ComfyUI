"""Fit one short word already sung in an import into the rest before a line."""

import math
from statistics import median

from .asr.align import normal, words_of
from .retakes import RATE


def request(meta, item):
    """Map a pure prefix insertion to the saved word clock, including repeated lines."""
    from .transcribe import lyric_lines

    info = meta["info"]
    if not info.get("import_settings") or not info.get("lyrics") or not meta.get("words"):
        return None
    before, after = [lyric_lines(row["lyrics"]) for row in (info, item)]
    changes = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    if len(before) != len(after) or len(changes) != 1:
        return None
    line = changes[0]
    old, new = words_of(before[line]), words_of(after[line])
    if (len(old) < 2 or len(new) != len(old) + 1 or not normal(new[0])
            or list(map(normal, old)) != list(map(normal, new[1:]))):
        return None
    tokens = words_of(" ".join(before))
    cues = meta["words"]
    if list(map(normal, tokens)) != [normal(w) for _, _, w in cues]:
        return None
    first = len(words_of(" ".join(before[:line])))
    if not item["start"] <= cues[first][0] < item["end"]:
        return None
    sources = [a for i, (a, _, word) in enumerate(cues)
               if normal(word) == normal(new[0]) and not first <= i < first + len(old)]
    if sources:
        left = item["start"]
        if meta.get("automatic_line"):
            left = max(0, left - .8, cues[first-1][1] if first else 0)
        return dict(first=first, word=new[0], anchor=new[1:], sources=sources,
                    verify_line=bool(meta.get("verify_line")),
                    start=left, end=item["end"], before=before[line], after=after[line])


def recovery_span(meta, item, times, cues):
    """Bound a missing line by reliable neighbours, for a verified vocal insert only."""
    spec = request(dict(meta, words=cues), dict(item, start=0, end=meta["seconds"]))
    if not spec:
        return None
    i = spec["first"]
    j = i + len(spec["anchor"])
    lost = getattr(times, "lost", ())
    if i == 0 or j >= len(times) or len(lost) != len(times) or lost[i - 1] or lost[j]:
        return None
    a, b = times[i - 1][2], times[j][1]
    if 0 <= a < b <= meta["seconds"] and .8 <= b - a <= 15:
        return a, b


def db(audio):
    import numpy as np

    return float(10 * np.log10(1e-12 + np.mean(audio ** 2)))


def regions(voice):
    """Detect vocal runs on a 10 ms grid, ignoring clicks and gaps inside syllables."""
    import numpy as np

    step = RATE // 100
    frames = voice[:, :voice.shape[1] // step * step].reshape(2, -1, step)
    levels = 10 * np.log10(1e-12 + np.mean(frames ** 2, axis=(0, 2)))
    loud = levels > max(-46, np.percentile(levels, 92) - 21)
    merged = []
    for a, b in np.flatnonzero(np.diff(np.r_[False, loud, False])).reshape(-1, 2):
        if b - a < 4:
            continue
        if merged and a - merged[-1][1] < 37:
            merged[-1][1] = int(b)
        else:
            merged.append([int(a), int(b)])
    return [(a / 100, b / 100) for a, b in merged if b - a > 38]


def profile(audio):
    """Estimate pitch, level and spectral balance over voiced 50 ms frames.

    A weak lower octave can give a slightly stronger correlation at twice
    the period. Prefer the shorter period only when both the correlation
    and the spectrum support it. Keep genuine low notes with a strong overtone.
    """
    import numpy as np

    if audio.shape[1] < 2400:
        return None
    mono = audio.mean(axis=0, dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(mono, 2400)[::480]
    level = 10 * np.log10(1e-12 + np.mean(frames ** 2, axis=1))
    win = np.hanning(2400)
    power = abs(np.fft.rfft(frames * win, 8192)) ** 2
    ac = np.fft.irfft(power)[:, :690]
    bias = np.correlate(win, win, "full")[2399:3089]
    ac = ac / np.maximum(ac[:, :1], 1e-10) * (bias[0] / bias)
    voiced, pitch = [], []
    for i in np.flatnonzero(level > max(-46, level.max() - 15)):
        row = ac[i]
        peaks = np.flatnonzero((row[1:-1] >= row[:-2]) & (row[1:-1] > row[2:]) & (row[1:-1] > .4)) + 1
        peaks = peaks[peaks >= 96]
        if not len(peaks):
            continue
        lag = peaks[np.argmax(row[peaks] - .015 * np.log2(peaks / 96))]
        for shorter in peaks[abs(peaks * 2 - lag) < .04 * lag]:
            low, high = round(8192 / lag), round(8192 / shorter)
            if (row[shorter] >= row[lag] - .08
                    and power[i, high-2:high+3].max() > 16 * power[i, low-2:low+3].max()):
                lag = shorter
                break
        pitch.append(RATE / lag)
        voiced.append(i)
    if len(pitch) < 3:
        return None
    spectrum = np.median(power[voiced], axis=0)
    bands = [round(f * 8192 / RATE) for f in (100, 400, 900, 1750, 3400, 7000)]
    color = [10 * math.log10(max(1e-6, spectrum[a:b].sum() / max(spectrum.sum(), 1e-9)))
             for a, b in zip(bands, bands[1:])]
    return median(pitch), float(np.median(level[voiced])), color, float(np.std(level[voiced]))


def segment(voice, a, b):
    return voice[:, max(0, round(a * RATE)):round(b * RATE)]


def candidate(voice, onset, times, index):
    """Require agreement on two clocks and guard the next consonant."""
    starts = [row[index][1] for row in times]
    stops = [min(row[index][2], row[index+1][1]) if index+1 < len(row) else row[index][2] for row in times]
    a, b = median(starts), median(stops)
    if (max(starts) - min(starts) > .14 or max(stops) - min(stops) > .16
            or not .135 <= b - a <= .75 or a < .16):
        return None
    isolated = index == 0 and abs(onset - a) <= .16
    if isolated:
        start = min(a - .016, onset - .056)
    else:
        points = [a + i * .004 for i in range(-18, 5)]
        start = min(points, key=lambda t: db(segment(voice, t - .008, t + .008)) + abs(t - a + .025) * 65)
    stop = b + .008
    if start < .08 or stop > voice.shape[1] / RATE:
        return None
    sound = profile(segment(voice, max(start, a - .02), b - .004))
    if sound is None:
        return None
    attack = db(segment(voice, start, start + .025))
    release = db(segment(voice, b - .025, b))
    boundary = max(0, attack - sound[1] + 8) / 32 + max(0, release - sound[1] + 4) / 32
    return dict(start=start, end=stop, sound=sound, isolated=isolated,
                edge=boundary, scatter=max(stops) - min(stops))


def rank(voice, onset, earliest, beat, candidates):
    """Score the audio actually being spliced, including the two edges inside the cut."""
    ref = profile(segment(voice, onset, onset + min(.9, 2 * beat)))
    if not ref:
        return []
    choices = []
    for c in candidates:
        duration = c["end"] - c["start"]
        start = onset - duration
        if (start < earliest or (c["start"] < onset + 1 and c["end"] > start - 1)
                or db(segment(voice, start, onset - .065)) > -36):
            continue
        hz, level, color, dynamics = c["sound"]
        register = abs(math.log2(hz / ref[0]))
        distance = median(abs(a - b) for a, b in zip(color, ref[2]))
        delta = ref[1] - level
        cost = (register + abs(math.log2(duration / (.7 * beat))) + distance / 16
                + abs(dynamics - ref[3]) / 12 + abs(delta) / 24
                + c["edge"] + 2 * c["scatter"])
        if register <= 1 and abs(delta) <= 10 and cost < 2.5:
            choices.append(dict(c, cost=cost, delta=max(-5, min(3, delta))))
    return sorted(choices, key=lambda c: c["cost"])


def insert(data, voice, choice, onset):
    """Overlay only the separated voice. Reserve headroom inside the insert."""
    import numpy as np

    word = segment(voice, choice["start"], choice["end"])
    hi = round(onset * RATE)
    lo = hi - word.shape[1]
    t = np.arange(word.shape[1]) / RATE

    def ramp(x, length):
        return .5 - .5 * np.cos(np.pi * np.clip(x / length, 0, 1))

    attack = 4 if choice["isolated"] else 1.5
    gain = choice["delta"] + attack * (1 - ramp(t - min(.08, t[-1] * .26), .021))
    fade = ramp(t, min(.020, t[-1] * .12)) * ramp(t[::-1], min(.052, t[-1] * .18))
    mixed = data[:, lo:hi] + word * (fade * 10 ** (gain / 20))
    peaks = np.maximum(1, abs(mixed).max(axis=0) / .995)
    pad = RATE // 100
    envelope = np.ones_like(peaks)
    for i in range(0, len(peaks), pad):
        peak = peaks[i:i+pad].max()
        if peak > 1:
            a, b = max(0, i - pad), min(len(t), i + 2 * pad)
            weight = ramp(t[a:b] - t[a], .01) * ramp(t[b-1] - t[a:b], .01)
            envelope[a:b] = np.maximum(envelope[a:b], 1 + (peak - 1) * weight)
    result = data.copy()
    result[:, lo:hi] = mixed / np.maximum(peaks, envelope)
    return result, lo, hi


def windows(voice, req):
    """Only hear phrases near a saved occurrence or inside the selected line."""
    runs = regions(voice)
    targets, sources = [], []
    for i, (a, b) in enumerate(runs):
        prev = runs[i - 1][1] if i else 0
        following = runs[i + 1][0] if i + 1 < len(runs) else voice.shape[1] / RATE
        left, right = max((prev + a) / 2, a - .44), min((following + b) / 2, b + .55)
        if req["start"] <= a < req["end"] and a - prev >= .22:
            targets.append((True, a, prev, left, min(right, a + 12)))
        elif b < req["start"] or a > req["end"]:
            for t in req["sources"]:
                if a - 1.4 <= t <= b + 1.4:
                    lo = max(left, min(t - 6, right - 14))
                    entry = (False, a, prev, lo, min(right, lo + 14))
                    if entry not in sources:
                        sources.append(entry)
    return targets + sources[:16] if 0 < len(targets) <= 4 and sources else []


def locate(voice, req, models, device, opts, language, progress):
    """Confirm the target and the donor word on separated vocals, then align twice."""
    import torch
    from .asr import model, runtime
    from .progress import interrupted
    from .songs import digest

    asr, aligner, tokenizer = models
    ranges = windows(voice, req)
    if not ranges:
        return None
    clips = []
    for _, _, _, a, b in ranges:
        audio = segment(voice, a, b).copy()
        clips.append((digest(audio, RATE), model.mono_16k(torch.from_numpy(audio), RATE)))
    release = opts["low_vram"] or not opts["keep_model_loaded"]
    try:
        texts = runtime.hear(asr, device, clips, runtime.guide_language(language),
                             interrupted, progress, low_vram=opts["low_vram"])
    finally:
        if release:
            runtime.unload()
    targets, donors = [], []
    anchor = list(map(normal, req["anchor"] if req["verify_line"] else req["anchor"][:2]))
    for window, heard in zip(ranges, texts):
        target, a, prev, left, right = window
        tokens = list(map(normal, words_of(heard["text"])))
        if target and tokens[:len(anchor)] == anchor:
            targets.append((a, prev, left, right, heard["text"]))
        if not target and normal(req["word"]) in tokens:
            donors.append((a, left, right, tokens, heard["text"]))
    if len(targets) != 1 or not donors:
        return None
    onset, prev, first, last, phrase = targets[0]
    choices = []
    try:
        sample = segment(voice, first, last).copy()
        local = runtime.word_times(aligner, tokenizer, device, torch.from_numpy(sample), RATE, phrase,
                                   digest(sample, RATE), progress=progress, cancelled=interrupted,
                                   low_vram=opts["low_vram"])
        if len(local) < 2 or abs(first + local[0][1] - onset) > .32:
            return None
        measured = [(normal(w), first + x, first + y) for w, x, y in local]
        for a, left, right, tokens, text in donors:
            clocks = []
            for start in (left, left + .08):
                audio = segment(voice, start, right).copy()
                times = runtime.word_times(aligner, tokenizer, device, torch.from_numpy(audio), RATE, text,
                                           digest(audio, RATE), progress=progress, cancelled=interrupted,
                                           low_vram=opts["low_vram"])
                if len(times) == len(tokens):
                    clocks.append([(w, start + x, start + y) for w, x, y in times])
            if len(clocks) != 2:
                continue
            for i, word in enumerate(tokens):
                if word != normal(req["word"]):
                    continue
                pick = candidate(voice, a, clocks, i)
                if (pick and min(abs(pick["start"] - t) for t in req["sources"]) <= 1.5
                        and all(abs(pick["start"] - c["start"]) > .135 for c in choices)):
                    choices.append(pick)
    finally:
        if release:
            runtime.unload_aligner()
    return onset, prev, choices, measured


def timeline(meta, req, lo, hi, measured):
    """Keep neighbouring lyrics at their original times even when the first cue was early."""
    cues = meta["words"]
    i = req["first"]
    count = len(req["anchor"])
    line = cues[i:i+count]
    a, b = lo / RATE, hi / RATE
    if (i and cues[i-1][1] > a) or (not req["verify_line"] and line[-1][1] <= b):
        return None
    local = [[x, y, w] for (x, y, _), w in zip(line, req["anchor"])]
    limit = min(req["end"], cues[i+count][0] if i + count < len(cues) else meta["seconds"])
    for j, (word, x, y) in enumerate(measured[:count]):
        if word != normal(line[j][2]) or x >= limit:
            break
        if y - x >= .04:
            local[j][:2] = [x, min(y, limit)]
    local[0][0] = b
    for j, cue in enumerate(local):
        if j:
            cue[0] = max(cue[0], local[j-1][1])
        cue[1] = max(cue[0] + .04, cue[1])
        if cue[1] > limit + 1e-6:
            return None
        cue[1] = min(cue[1], limit)
    return cues[:i] + [[a, b, req["word"]]] + local + cues[i+count:]


def search(meta, data, req, opts, progress):
    """Use only the pack's own models. A missing optional model leaves Flash in charge."""
    import torch
    from . import devices, download
    from .progress import Band
    from .vocals_only import voice_of

    try:
        asr = download.ensure_asr(opts, progress)
        aligner = download.ensure_aligner(opts, progress)
        reader = download.aligner_tokenizer(aligner, opts, progress)
        separator = download.ensure_vocals(opts, progress)
    except FileNotFoundError:
        return
    device = devices.resolve(devices.validate(opts["device"]))
    audio = dict(waveform=torch.from_numpy(data.copy())[None], sample_rate=RATE)
    with torch.inference_mode():
        voice = voice_of(audio, opts, None, Band(progress, 0, .35), separator)["waveform"][0].numpy()
        found = locate(voice, req, (asr, aligner, reader), device, opts,
                       meta["info"].get("source_language", ""), Band(progress, .35, .65))
    if not found:
        return
    onset, prev, donors, measured = found
    beats = [b[0] for b in meta["info"].get("source_beats", []) if abs(b[0] - onset) < 4]
    periods = [b - a for a, b in zip(beats, beats[1:]) if .2 < b - a < 1.5]
    choices = rank(voice, onset, max(req["start"], prev + .08), median(periods) if periods else .5, donors)
    for pick in choices:
        result, lo, hi = insert(data, voice, pick, onset)
        cues = timeline(meta, req, lo, hi, measured)
        if cues:
            yield result, lo, hi, pick, cues


def render(meta, data, item, takes, options, unique_id, evaluate):
    """Try recorded takes before asking Flash to regenerate a whole imported line."""
    from . import import_audio, retakes
    from .progress import Band, NodeProgress, announce, interrupted, translate_interrupt

    req = request(meta, item)
    if not req and meta.get("verify_line"):
        raise ValueError("Uncertain line timing. Select the whole sung phrase on the waveform.")
    if not req:
        return
    opts = retakes.saved_options(meta["info"], item, options)
    progress = NodeProgress(unique_id, title="Finding the sung word")
    count = 0
    try:
        for i, (sound, lo, hi, pick, cues) in enumerate(search(meta, data, req, opts, progress)):
            import torch

            if interrupted():
                translate_interrupt()
            info = dict(meta["info"], lyrics=item["lyrics"])
            band = Band(progress, .65 + .35 * i / takes, .65 + .35 * (i + 1) / takes)
            info["audio_codes"] = import_audio.music_codes(torch.from_numpy(sound), opts, band,
                                                          info["audio_codes"], (lo, hi))
            report = dict(reused_from=round(pick["start"], 3), word_start=lo / RATE, word_end=hi / RATE,
                          donor_timed=True, seed=item["seed"], selection_start=req["start"])
            if evaluate:
                a, b = round(req["start"] * RATE), round(req["end"] * RATE)
                retakes.assess(sound[:, a:b].copy(), 0, b - a, dict(info, lyrics=req["after"], score_abc=""),
                               opts, band, report, original=req["before"])
            count += 1
            yield sound, info, (meta["bars"], cues), report
            if count == takes:
                break
    except InterruptedError:
        translate_interrupt()
        raise
    progress.finish("Word search finished")
    if not count and req["verify_line"]:
        raise ValueError("Uncertain line timing. Select the whole sung phrase on the waveform.")
    if not count:
        announce(unique_id, [("info", "No suitable recording of this word. Rendering the phrase with Flash.")])
    return count
