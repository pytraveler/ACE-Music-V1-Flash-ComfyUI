"""Inputs and portable plan data, independent of GPU libraries."""

import math
import re

from .conditioning import dit_language, render_caption


def validate(caption, lyrics, duration):
    if not caption.strip():
        raise ValueError("Enter a caption describing the music")
    normalized = "\n".join(line.strip() for line in lyrics.splitlines())
    if not re.sub(r"\[[^\]]*\]", "", normalized).strip():
        normalized = "[Instrumental]"
    size = len(f"# Caption\n{caption.strip()}\n\n# Lyric\n{normalized}\n")
    if size > 4096:
        raise ValueError(f"Caption and lyrics require {size}/4096 characters. Shorten the input to keep the last verse.")
    if duration != 0 and not 0.08 <= duration <= 600:
        raise ValueError("Duration must be 0 (auto) or 0.08 to 600 seconds")


def duration_limit(duration, lyrics, abc):
    if duration:
        return duration, "explicit"
    tempo = re.search(r"(?m)^Q:\s*(?:1/4\s*=\s*)?(\d+)", abc)
    meter = re.search(r"(?m)^M:\s*(\d+)/(\d+)", abc)
    if tempo and meter and int(tempo[1]) and int(meter[2]):
        voices = {}
        voice = "default"
        for line in abc.splitlines():
            if match := re.match(r"^V:\s*(\S+)", line):
                voice = match[1]
            elif not re.match(r"^(?:\w:|%)", line):
                for bar in line.split("|")[:-1]:
                    rest = re.fullmatch(r"Z(\d+)", bar.strip())
                    voices[voice] = voices.get(voice, 0) + (int(rest[1]) if rest else int(bool(bar.strip(": "))))
        bars = max(voices.values(), default=0)
        if bars:
            beats = 4 * int(meter[1]) / int(meter[2])
            return min(600, math.ceil(bars * beats * 60 / int(tempo[1])) + 4), "score estimate"
    lines = sum(bool(line.strip()) for line in re.sub(r"\[[^\]]*\]", "", lyrics).splitlines())
    return min(600, max(30, 12 + lines * 5)), "lyrics estimate" if lines else "instrumental"


def plan_data(text):
    if not text.strip():
        return {}
    import yaml

    body = text.strip().removeprefix("<think>").removesuffix("</think>").strip()
    if len(body) > 32768:
        raise ValueError("Plan YAML is too large")
    try:
        data = yaml.safe_load(body)
    except yaml.YAMLError as exc:
        raise ValueError("Invalid ACE plan YAML") from exc
    if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
        raise ValueError("Expected an ACE YAML mapping")
    for key in ("caption", "language", "keyscale", "timesignature", "bpm"):
        value = data.get(key)
        if value is not None and type(value) not in (str, float, int):
            raise ValueError(f"Invalid plan field {key}")
    return data


def check_tokens(clip, caption, lyrics, duration, abc, plan, dit_caption="plan"):
    """Check the same framing as the reference encoder before it slices tokens."""
    meta = plan_data(plan)
    tokens = clip.tokenize(caption, lyrics=lyrics, duration=duration, plan=plan, abc=abc, use_abc=bool(abc))
    tok = tokens["tokenizer"]
    prefix = tokens["chat"]
    if plan:
        prefix += "<think>\n" + plan.strip().removeprefix("<think>").removesuffix("</think>").strip() + "\n</think>"
    if abc:
        prefix += "\n<abc>\n" + abc + "</abc>"
    used = len(tok.lm.encode(prefix + "\n\n", add_special_tokens=False).ids)
    capacity = clip.cond_stage_model.lm.initial_state.num_embeddings
    if used + max(1, math.floor(duration * 25)) > capacity:
        raise ValueError(f"LM context {capacity} exceeded. Shorten duration or ABC ({used} prefix tokens).")
    language = dit_language(meta.get("language"), lyrics)
    words = f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>\n"
    meter = str(meta.get("timesignature") or "N/A").replace("time signature", "").strip()
    prompt = (f"# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
              f"# Caption\n{render_caption(caption, meta.get('caption'), dit_caption)}\n\n# Metas\n"
              f"- bpm: {meta.get('bpm') or 'N/A'}\n- timesignature: {meter}\n- keyscale: {meta.get('keyscale') or 'N/A'}\n"
              f"- duration: {math.ceil(duration)} seconds\n<|endoftext|>\n")
    for name, value, limit in (("lyrics", words, 2048), ("caption", prompt, 512)):
        count = len(tok.dit.encode(value, add_special_tokens=False).ids)
        if count > limit:
            raise ValueError(f"Shorten {name}. DiT needs {count}/{limit} tokens including metadata.")


def score_plan(abc, text, caption, duration):
    """Align the first tempo, meter and key of an edited ABC with ACE plan fields."""
    import yaml

    meta = plan_data(text) if text.strip() else {"caption": caption}
    fields = {}
    if tempo := re.search(r"(?m)^Q:[ \t]*(?:1/4[ \t]*=[ \t]*)?(\d+)[ \t]*\r?$", abc):
        fields["bpm"] = int(tempo[1])
    if meter := re.search(r"(?m)^M:[ \t]*(\d+)/4[ \t]*\r?$", abc):
        fields["timesignature"] = int(meter[1])
    if key := re.search(r"(?m)^K:[ \t]*([A-G][#b]?)(m|min|maj)?[ \t]*\r?$", abc):
        fields["keyscale"] = key[1] + (" minor" if key[2] in ("m", "min") else " major")
    if not fields:
        return text
    fields["duration"] = int(duration) if int(duration) == duration else duration
    if all(str(meta.get(k)) == str(v) for k, v in fields.items()):
        return text
    meta.update(fields)
    return yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
