"""Vocal language for Flash's lyric encoder, independent of the LM prompt."""

import functools
import re
import warnings


TRAINING_LANGUAGES = (
    "en es pt ja fr ru ko de it tr id pl th hi sv vi ar he nl zh nb uk el tl fi "
    "hu cs hr da ca ro ms fa sr pa bn af ta az sk sw zu lv te bg lt kk is ur la"
).split()


def render_caption(caption, planned, source):
    """Select the description for the DiT without rewriting the LM plan."""
    if source == "input" or not isinstance(planned, str) or planned.strip().lower() in ("", "n/a", "none", "null"):
        return caption
    return planned


@functools.lru_cache(maxsize=1)
def _identifier():
    """Load the small local classifier only when a vocal plan lacks a language."""
    try:
        from py3langid.langid import MODEL_FILE, LanguageIdentifier
    except ImportError:
        warnings.warn("Install py3langid from requirements.txt for automatic Flash vocal language detection. "
                      "Using the previous English default for unspecified languages.", RuntimeWarning)
        return None
    identifier = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
    identifier.set_languages(TRAINING_LANGUAGES)
    return identifier


def dit_language(planned, lyrics):
    """Match ACE Music v0.3.2 when the plan is incomplete or contains multiple codes."""
    words = re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()
    if not words:
        return "zxx"
    first = str(planned or "").partition(",")[0].strip()
    if first.lower() not in ("", "unknown", "und", "zxx", "none", "null", "n/a", "auto"):
        return first
    identifier = _identifier()
    return identifier.classify(words)[0] if identifier is not None else "en"
