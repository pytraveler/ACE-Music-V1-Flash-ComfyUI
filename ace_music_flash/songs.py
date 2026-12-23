"""Local ACE library. One transaction per immutable float32 recording and its metadata."""

import collections
import contextlib
import hashlib
import io
import json
import logging
import re
import sqlite3
import threading
import time
import wave
from pathlib import Path

from . import paths

LOG = logging.getLogger(__name__)
DISK_BYTES = 8 * 1024 ** 3
CACHE_BYTES = 128 * 1024 ** 2
LOCK = threading.RLock()
SOUNDS = collections.OrderedDict()
FORMAT = "ace-flash-song/1"
IMPORT = "ACE Flash Import Audio"


def valid(key):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid ACE song ID.")
    return key


@contextlib.contextmanager
def library():
    """Only this database belongs to the pack. Deletion never takes a file path."""
    home = Path(paths.user_dir()) / "songs"
    home.mkdir(parents=True, exist_ok=True)
    with LOCK, contextlib.closing(sqlite3.connect(home / "library.sqlite3", timeout=15)) as db:
        with db:
            db.execute("PRAGMA auto_vacuum=FULL")
            db.execute("""CREATE TABLE IF NOT EXISTS songs(
                id TEXT PRIMARY KEY, family TEXT NOT NULL, pcm16 TEXT, pcm24 TEXT, metadata TEXT,
                sound BLOB NOT NULL, note TEXT DEFAULT '', created REAL)""")
            yield db


def samples(audio):
    import numpy as np

    rate = int(audio["sample_rate"])
    waveforms = audio["waveform"]
    if waveforms.ndim != 3 or waveforms.shape[0] != 1 or waveforms.shape[1] not in (1, 2):
        raise ValueError("Edit Track accepts one mono or stereo recording at a time.")
    if not 8000 <= rate <= 192000 or not 1 <= waveforms.shape[-1] <= 600 * rate:
        raise ValueError("Use up to 600 seconds of audio at 8 to 192 kHz.")
    data = waveforms[0].detach().cpu().float().numpy().astype("<f4", copy=False)
    if not np.isfinite(data).all():
        raise ValueError("The recording contains non-finite samples.")
    return data, rate


def digest(data, rate, bits=32):
    """Match ComfyUI's round-to-nearest PCM conversions, preserving exact originals separately."""
    import numpy as np

    result = hashlib.sha256(f"ACE {rate} {data.shape} {bits}".encode())
    for channel in data:
        for i in range(0, len(channel), 1048576):
            block = channel[i:i + 1048576]
            if bits != 32:
                scale = 1 << (bits - 1)
                block = np.rint(block * scale).clip(-scale, scale - 1).astype("<i2" if bits == 16 else "<i4")
            result.update(block.tobytes())
    return result.hexdigest()


def find(data, rate):
    """Recognize lossless exports only. Refuse ambiguous quantized matches."""
    import numpy as np

    key = digest(data, rate)
    with library() as db:
        if db.execute("SELECT id FROM songs WHERE id=?", (key,)).fetchone():
            return key
        for bits in (16, 24):
            scale = 1 << (bits - 1)
            if not all(np.equal(x * scale, np.rint(x * scale)).all() for x in data):
                continue
            rows = db.execute(f"SELECT id FROM songs WHERE pcm{bits}=? LIMIT 2", (digest(data, rate, bits),)).fetchall()
            if len(rows) == 1:
                return rows[0][0]
    return ""


def recorded_grid(sheet, beats, seconds):
    """Map ABC ticks back onto the detected beats, including pickup padding."""
    from .sheetsage import abc_rebuild
    import bisect

    measured = [abc_rebuild.Beat(*row) for row in beats]
    spans = abc_rebuild.infer_bars(measured)
    if len(spans) != len(sheet["bars"]):
        return None
    points, times, divisions = [], [], []
    for bar, span in zip(sheet["bars"], spans):
        if bar["meter"] != f"{span.abc_numerator}/{span.abc_denominator}":
            return None
        per_beat = 4 * sheet["per_quarter"] / span.denominator
        offset = bar["length"] - span.numerator * per_beat if span.pad_before else 0
        stamps = [beat.time for beat in measured[span.start:span.end] if beat.time < seconds]
        if not stamps:
            return None
        divisions.append(stamps)
        for i, t in enumerate(stamps):
            points.append(bar["start"] + offset + i * per_beat)
            times.append(t)
    points.append(sheet["total"])
    times.append(seconds)
    if any(b <= a for a, b in zip(times, times[1:])):
        return None

    def clock(tick):
        i = bisect.bisect_right(points, tick) - 1
        if i < 0:
            return 0
        if i >= len(points) - 1:
            return seconds
        fraction = (tick - points[i]) / (points[i + 1] - points[i])
        return times[i] + fraction * (times[i + 1] - times[i])

    return clock, divisions


def vocal_spans(info, seconds):
    from . import notation

    if not info.get("source_beats") or not info.get("score_abc"):
        return []
    sheet = notation.read(info["score_abc"])
    measured = recorded_grid(sheet, info["source_beats"], seconds)
    if not measured:
        return []
    clock, _ = measured
    return sorted((clock(n["start"]), clock(n["start"] + n["length"])) for n in sheet["notes"]["Vocal"])


def grid_for(info, seconds):
    """Use the recording's clock when available. Retain the pickup before a section."""
    from . import grid, notation, underlay

    if not info.get("score_abc"):
        return [], []
    try:
        sheet = notation.read(info["score_abc"])
        step = 60 / (sheet["bpm"] * sheet["per_quarter"])
        measured = recorded_grid(sheet, info["source_beats"], seconds) if info.get("source_beats") else None
        clock, divisions = measured or (lambda tick: tick * step, None)
        bars = []
        for i, (bar, seam) in enumerate(zip(sheet["bars"], grid.seams(sheet))):
            start = clock(bar["start"])
            if start >= seconds:
                break
            pickup = max(0, clock(bar["start"] - max(0, seam.pickup)))
            beats = int(bar["meter"].split("/")[0])
            bars.append([start, str(bar.get("section") or ""), pickup, i + 1, beats])
            if divisions:
                bars[-1].append(divisions[i])
        notes = sorted(sheet["notes"]["Vocal"], key=lambda n: (n["start"], n["pitch"]))
        words = []
        for index, _, text in underlay.lay(sheet, info.get("lyrics", ""))["notes"]:
            n = notes[index]
            a, b = clock(n["start"]), clock(n["start"] + n["length"])
            if a < seconds:
                words.append([a, min(seconds, b), text])
        return bars, words
    except Exception:
        LOG.warning("No usable ACE score grid for this recording", exc_info=True)
        return [], []


def overview(data):
    import numpy as np

    width = max(1, (data.shape[1] + 1799) // 1800)
    return np.maximum.reduceat(np.max(np.abs(data), axis=0), np.arange(0, data.shape[1], width)).tolist()


def body_levels(data):
    """RMS for the inner part of the track waveform, in the same bins as overview."""
    import numpy as np

    width = max(1, (data.shape[1] + 1799) // 1800)
    return [float(np.sqrt(np.mean(np.square(data[:, i:i + width], dtype=np.float64))))
            for i in range(0, data.shape[1], width)]


def thumbnail(levels):
    """Compact overview for the library's folded takes."""
    step = max(1, (len(levels) + 239) // 240)
    return [min(255, round(255 * max(levels[i:i + step]))) for i in range(0, len(levels), step)]


def session_key(pcm_hash, session):
    """Separate service cursors even when two sessions rendered identical samples."""
    return hashlib.sha256(f"acemusic {pcm_hash} {session}".encode()).hexdigest()


def recorded_take_key(pcm_hash, parent, operations):
    """The same vocal samples can result from different edits, including different seeds."""
    plan = json.dumps(operations, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"recorded {pcm_hash} {parent} {plan}".encode()).hexdigest()


def check_space(db, extra):
    used = db.execute("SELECT coalesce(sum(length(sound)+length(CAST(metadata AS BLOB))),0) FROM songs").fetchone()[0]
    if used + extra > DISK_BYTES:
        raise ValueError("Saved songs is full. Remove unwanted takes before saving more.")


def reusable(meta, info):
    """Only a bare Edit Track recording can be promoted to an editable import."""
    if meta["origin"] == "Imported audio" and not meta["info"]:
        return False
    if (meta["origin"] == IMPORT and meta["info"].get("audio_codes")
            and all(meta["info"].get(k) == info[k] for k in ("caption", "lyrics", "score_abc", "model_name",
                                                              "weight_stamp", "import_settings"))):
        return True
    raise ValueError("This recording is already in Saved songs with different settings. "
                     "The existing song was kept. Open it in Edit Track or choose another recording.")


def existing_import(key, info, automatic=False):
    """Enrich an existing recording's timeline without changing its saved words or notes."""
    from . import notation

    with library() as db:
        row = db.execute("SELECT metadata FROM songs WHERE id=?", (key,)).fetchone()
        if not row:
            return None
        meta = json.loads(row[0])
        saved = meta["info"]
        candidate = info
        if automatic and saved.get("score_abc") and info.get("source_beats"):
            candidate = dict(info, score_abc=saved["score_abc"], lyrics=saved["lyrics"])
        if not reusable(meta, candidate):
            return None
        if info.get("source_beats") and not saved.get("source_beats"):
            if recorded_grid(notation.read(saved["score_abc"]), info["source_beats"], meta["seconds"]):
                saved.update(source_beats=info["source_beats"], source_language=info["source_language"])
                bars, words = grid_for(saved, meta["seconds"])
                meta["bars"] = bars
                if not meta.get("word_clock"):
                    meta["words"] = words
                encoded = json.dumps(meta, ensure_ascii=False, allow_nan=False)
                check_space(db, len(encoded.encode()) - len(row[0].encode()))
                db.execute("UPDATE songs SET metadata=? WHERE id=?", (encoded, key))
        return saved


def save(data, rate, info, origin, parent="", timeline=None, operations=None):
    """Keep the rendered audio for playback without a model or GPU.

    An identical take made before its source was imported can gain music codes
    when the same edits on the same parent reproduce it.
    """
    key = digest(data, rate)
    seconds = data.shape[1] / rate
    bars, words = timeline if timeline is not None else grid_for(info, seconds)
    meta = dict(format=FORMAT, id=key, origin=origin, parent=parent, rate=rate, channels=data.shape[0],
                frames=data.shape[1], seconds=seconds, info=info, bars=bars, words=words,
                peaks=overview(data), rms=body_levels(data), operations=operations or [])
    with library() as db:
        existing = db.execute("SELECT metadata FROM songs WHERE id=?", (key,)).fetchone()
        if existing:
            session = info.get("session_id") if origin == "acemusic" else None
            previous = json.loads(existing[0])
            imported = previous["origin"] == "Imported audio"
            same_run = previous["origin"] == origin and previous["info"].get("lm_seed") == info.get("lm_seed")
            promote = origin == IMPORT and not reusable(previous, info)
            upgrade_take = (origin == "Edit Track" and same_run and previous["parent"] == parent
                            and previous["operations"] == operations and info.get("import_settings")
                            and info.get("audio_codes") and not previous["info"].get("audio_codes"))
            if promote or upgrade_take or (origin in ("Generate Song", "Render Plan", "Decode Latents")
                    and info.get("audio_codes") and not previous["info"].get("audio_codes")
                    and (same_run or (imported and info.get("plan_yaml") and not info.get("vocals_only")))):
                previous.update(info=info, origin=origin)
                if imported or upgrade_take:
                    previous.update(bars=bars, words=words)
                encoded = json.dumps(previous, ensure_ascii=False, allow_nan=False)
                check_space(db, len(encoded.encode()) - len(existing[0].encode()))
                db.execute("UPDATE songs SET metadata=? WHERE id=?", (encoded, key))
                return key
            reused = origin == "Edit Track" and "reused_from" in info.get("assessment", {})
            if reused and (previous["parent"] != parent or previous["operations"] != operations):
                meta["pcm_hash"] = key
                key = meta["id"] = recorded_take_key(key, parent, operations)
            elif not session or (previous["origin"] == origin and previous["info"].get("session_id") == session):
                return key
            else:
                meta["pcm_hash"] = key
                key = meta["id"] = session_key(key, session)
            if db.execute("SELECT 1 FROM songs WHERE id=?", (key,)).fetchone():
                return key
        family = key
        if parent:
            row = db.execute("SELECT family FROM songs WHERE id=?", (valid(parent),)).fetchone()
            if not row:
                raise ValueError("The original song has been removed.")
            family = row[0]
        meta["family"] = family
        encoded = json.dumps(meta, ensure_ascii=False, allow_nan=False)
        check_space(db, data.nbytes + len(encoded.encode()))
        db.execute("""INSERT INTO songs(id,family,pcm16,pcm24,metadata,sound,created)
                      VALUES(?,?,?,?,?,?,?)""", (key, family, digest(data, rate, 16), digest(data, rate, 24),
                                                 encoded, data.tobytes(), time.time()))
    return key


def read(key, audio=True):
    """Check format, dimensions and digest before exposing any saved samples."""
    with library() as db:
        columns = "metadata,sound" if audio else "metadata"
        row = db.execute(f"SELECT {columns} FROM songs WHERE id=?", (valid(key),)).fetchone()
    if not row:
        raise ValueError("Song unavailable. Select another saved song or enable use_audio.")
    meta = json.loads(row[0])
    if meta.get("format") != FORMAT or meta.get("id") != key:
        raise ValueError("Incompatible ACE song format.")
    if not audio:
        return meta
    import numpy as np

    rate, channels, frames = meta["rate"], meta["channels"], meta["frames"]
    if (channels not in (1, 2) or not 8000 <= rate <= 192000 or not 1 <= frames <= 600 * rate
            or len(row[1]) != frames * channels * 4):
        raise ValueError("Invalid saved audio length.")
    data = np.frombuffer(row[1], dtype="<f4").reshape(channels, frames)
    checksum = digest(data, rate)
    if "pcm_hash" in meta and checksum == meta["pcm_hash"]:
        if meta["origin"] == "Edit Track":
            checksum = recorded_take_key(checksum, meta["parent"], meta["operations"])
        else:
            checksum = session_key(checksum, meta["info"].get("session_id"))
    if checksum != key:
        raise ValueError("Saved audio checksum mismatch.")
    return meta, data


def listing():
    rows = []
    with library() as db:
        for encoded, note, created, size in db.execute(
                "SELECT metadata,note,created,length(sound) FROM songs ORDER BY created DESC"):
            m = json.loads(encoded)
            info = m["info"]
            rows.append(dict(id=m["id"], parent=m["parent"], family=m["family"], origin=m["origin"],
                             service_mode=info.get("mode") if m["origin"] == "acemusic" else None,
                             fork_seconds=info.get("fork", {}).get("seconds") if m["origin"] == "acemusic" else None,
                             caption=info.get("caption", ""), seed=info.get("lm_seed"), lyrics=info.get("lyrics", ""),
                             vocals=info.get("vocals_only", False), note=note, created=created, size=size,
                             bars=len(m["bars"]), peaks=thumbnail(m["peaks"]) if m["parent"] else [],
                             body=thumbnail(m.get("rms", [])) if m["parent"] else [],
                             edit=[dict(op=op["op"], at=[op["start"], op["end"]], db=op.get("db"),
                                        took=op["end"] - op["start"]) for op in m["operations"]],
                             seconds=m["seconds"], edits=[op["op"] for op in m["operations"]]))
    return rows


def update(key, note=None, family=False):
    """Change a note or remove the selected row or family, including cached previews."""
    with library() as db:
        row = db.execute("SELECT family FROM songs WHERE id=?", (valid(key),)).fetchone()
        if not row:
            raise ValueError("Song unavailable.")
        if note is not None:
            if not isinstance(note, str) or len(note) > 2000:
                raise ValueError("Notes can hold up to 2000 characters.")
            db.execute("UPDATE songs SET note=? WHERE id=?", (note, key))
            return
        if family:
            db.execute("DELETE FROM songs WHERE family=?", row)
            SOUNDS.clear()
        else:
            db.execute("DELETE FROM songs WHERE id=?", (key,))
            SOUNDS.pop(key, None)


def delete_many(keys):
    """Delete exactly the confirmed recordings, or none if the selection is stale."""
    if not isinstance(keys, list) or not keys:
        raise ValueError("Select recordings to delete.")
    selected = {valid(key) for key in keys}
    if len(selected) != len(keys):
        raise ValueError("Duplicate recording in selection.")
    with LOCK:
        with library() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = dict(db.execute("SELECT id,family FROM songs"))
            if not selected.issubset(rows):
                raise ValueError("A recording is no longer available. Review the selection.")
            if any(family in selected and key not in selected for key, family in rows.items()):
                raise ValueError("Select all edits before deleting their original.")
            db.executemany("DELETE FROM songs WHERE id=?", ((key,) for key in selected))
        for key in selected:
            SOUNDS.pop(key, None)


def sound(key, selection=None):
    """A PCM16 WAV for playback or export. Only whole previews occupy the bounded RAM cache."""
    import numpy as np

    with LOCK:
        if selection is None and valid(key) in SOUNDS:
            SOUNDS.move_to_end(key)
            return SOUNDS[key]
        meta, data = read(key)
        rate = meta["rate"]
        if selection is not None:
            start, end = [round(float(value) * rate) for value in selection]
            if not 0 <= start < end <= data.shape[1]:
                raise ValueError("Invalid audio selection.")
            data = data[:, start:end]
        stream = io.BytesIO()
        with wave.open(stream, "wb") as target:
            target.setparams((data.shape[0], 2, rate, 0, "NONE", "NONE"))
            for i in range(0, data.shape[1], rate * 10):
                pcm = np.rint(data[:, i:i + rate * 10].T * 32768).clip(-32768, 32767)
                target.writeframesraw(pcm.astype("<i2").tobytes())
        blob = stream.getvalue()
        if selection is None and len(blob) <= CACHE_BYTES:
            SOUNDS[key] = blob
            while sum(map(len, SOUNDS.values())) > CACHE_BYTES:
                SOUNDS.popitem(last=False)
        return blob


def set_words(key, words):
    with library() as db:
        row = db.execute("SELECT metadata FROM songs WHERE id=?", (valid(key),)).fetchone()
        if not row:
            raise ValueError("Song unavailable.")
        meta = json.loads(row[0])
        meta["words"] = words
        meta["word_clock"] = "aligned"
        encoded = json.dumps(meta, ensure_ascii=False, allow_nan=False)
        check_space(db, len(encoded.encode()) - len(row[0].encode()))
        db.execute("UPDATE songs SET metadata=? WHERE id=?", (encoded, key))


def generated(audio, info, origin, parent=""):
    """Keep automatic saves optional. A full disk must never discard a successful generation."""
    data, rate = samples(audio)
    if info.get("decoder") != "flash-48k-v1" or info.get("latent_shape") != [1, 128, info["code_count"]]:
        raise ValueError("Unsupported ACE decoder or latent layout.")
    if rate != 48000 or data.shape != (2, info["code_count"] * 1920):
        raise ValueError("Audio length differs from the ACE token count.")
    return save(data, rate, info, origin, parent)
