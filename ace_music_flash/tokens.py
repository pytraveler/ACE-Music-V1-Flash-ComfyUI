"""Lyrics boundaries from the local Flash checkpoint. No weights or downloads needed."""

import json
from functools import lru_cache

from . import checkpoints


@lru_cache(maxsize=1)
def _load(path, size, mtime, file_id):
    from tokenizers import Tokenizer

    with open(path, "rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 2 <= length <= min(size - 8, 32 << 20):
            raise ValueError("Invalid checkpoint header")
        header = json.loads(stream.read(length))

        def load_one(stage):
            name = f"ace_{stage}_tokenizer_json"
            raw = header.get("__metadata__", {}).get(name)
            if raw:
                return Tokenizer.from_str(raw)
            start, end = header["text_encoders." + name]["data_offsets"]
            if not (0 <= start < end <= size - length - 8 and end - start <= 64 << 20):
                raise ValueError("Invalid tokenizer offsets")
            stream.seek(8 + length + start)
            return Tokenizer.from_buffer(stream.read(end - start))

        return load_one("lm"), load_one("dit")


def boundaries(tokenizer, lyrics):
    """Character positions match Array.from in the editor, including split UTF-8 bytes."""
    offsets = tokenizer.encode(lyrics, add_special_tokens=False).offsets
    cuts, torn = set(), set()
    previous = 0
    for start, end in offsets:
        if start < previous:
            torn.add(start)
        elif start:
            cuts.add(start)
        previous = end
    return {"tokens": len(offsets), "cuts": sorted(cuts), "torn": sorted(torn)}


def lyric_cuts(style, lyrics, checkpoint="auto"):
    """Count the raw lyric field separately from the chat and language framing."""
    try:
        _, path = checkpoints.resolve(checkpoint, policy="off")
    except (ValueError, OSError, RuntimeError):
        return {"ok": True, "available": False, "problem": "No local ACE Flash checkpoint for token preview."}
    lm, dit = _load(*checkpoints.fingerprint(path))
    return dict(ok=True, available=True, **boundaries(dit, lyrics),
                lm_tokens=len(lm.encode(lyrics, add_special_tokens=False).ids))
