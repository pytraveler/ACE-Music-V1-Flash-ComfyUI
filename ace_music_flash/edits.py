"""Tie editor overrides to their source while leaving pasted ABC portable."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re

SCORE_UI = "aceflash_score"
"""Where a node hands the score the model wrote to the browser.

The score editor reads it from the node it edits for: 'ACE Flash Generate Song'
hands over its own, and 'ACE Flash Render Plan' is fed by whichever plan node is on
its plan input. Any node's 'ui' reaches the browser, but only an output node
can be run on its own, which is why the plan nodes are output nodes: the editor
queues one of them alone to get a score without a song. 'ACE Flash Generate Song'
is not one, because running it alone is running the whole song."""

WORDS_UI = "aceflash_words"
"""Where the same node hands over the mark of the words that score was written for."""

AUTO_SECONDS_UI = "aceflash_auto_seconds"
"""Where a node hands over the ceiling its lyrics give a song when 'duration' is 0.

The score editor draws where the singing stops. It counts the lines itself when
the lyrics are on the canvas, and needs this when they came in through a wire."""

SUNG_UI = "aceflash_sung"
"""Where the same node hands over the lyrics it was run with.

The score editor draws the words under the notes (see ``underlay``). It reads
them from the lyrics box when they are typed on the canvas, and needs this
when they came in through a wire."""

MARK_PREFIX = "%aceflash-words "
MARK_LINE = re.compile(r"%aceflash-words ([0-9a-f]{16})( keep)?[ \t\r]*")
KEEP = " keep"

OTHER_WORDS = (
    "The edited score on this node was made for other words: the caption, the lyrics "
    "or 'score_mode' have changed since it was edited. It was not sung, and {instead}, so "
    "old notes do not end up under new words. Put the words back and the edit is "
    "sung again, or open 'Edit score...' to edit the new score, or tick 'Keep for "
    "new words' there to sing the edit with these."
)

KEPT = (
    "The edited score on this node was made for other words and is kept for new "
    "ones, so these words are sung on its notes. A line added moves the lines "
    "after it along the tune, and the last line of a section can be lost."
)

SCORE_OFF = "Score disabled. The edit stays on this node."


@dataclasses.dataclass(frozen=True)
class Edit:
    """What a score box holds: the score, trimmed and without its mark, the mark, and whether it is kept for new words."""

    score: str
    words: str | None
    keep: bool = False
    plan: str = ""


def mark(caption, lyrics, score_mode) -> str:
    """Sixteen hex digits that name the words a score was written for.

    The caption and the lyrics are trimmed first, the way the nodes trim them
    before the model sees them, so a trailing newline is not a change of words.
    """
    payload = json.dumps([str(caption or "").strip(), str(lyrics or "").strip(),
                          str(score_mode or "")])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def read(text) -> Edit:
    """The score and its mark out of a node's score box.

    Every line that is a mark is taken out, wherever it sits, and the last one
    wins; a line that only looks like one stays in the score. The score is
    trimmed at the ends, as the nodes have always trimmed an edited score.
    """
    words = None
    keep = False
    plan = ""
    kept = []
    for line in str(text or "").split("\n"):
        found = MARK_LINE.fullmatch(line)
        if found:
            words, keep = found.group(1), bool(found.group(2))
        elif words and line.startswith("%aceflash-plan "):
            try:
                value = json.loads(line.removeprefix("%aceflash-plan "))
            except ValueError:
                value = None
            if isinstance(value, str):
                plan = value
        else:
            kept.append(line)
    return Edit("\n".join(kept).strip(), words, keep, plan)


def source_lyrics(text, track, original, findings, warning):
    """A bare empty widget inherits. A mark with keep and no words is an explicit blank."""
    edit = read(text)
    if not edit.score and not (edit.words and edit.keep):
        return original
    if edit.words and edit.words != track:
        findings.append(("warn", warning))
        return original
    return edit.score


def attach(score, words, keep=False) -> str:
    """The score with the mark as its last line, or the bare score when there is no mark."""
    clean = str(score or "").rstrip()
    return clean + "\n" + MARK_PREFIX + words + (KEEP if keep else "") if words else clean


def mismatch(edit, caption, lyrics, score_mode, instead) -> str:
    """Why this edit is not sung with these words, or '' when nothing stops it.

    *instead* says what the node does in its place, and is written into the
    message. No edit at all is never a mismatch, and neither is one kept for new
    words (see ``carried``).
    """
    if not edit.score:
        return ""
    if score_mode == "none":
        return SCORE_OFF
    if edit.words is not None and not edit.keep and edit.words != mark(caption, lyrics, score_mode):
        return OTHER_WORDS.format(instead=instead)
    return ""


def carried(edit, caption, lyrics, score_mode) -> str:
    """What the node says when it sings an edit kept for new words under words it was not made for, else ''."""
    if not edit.score or score_mode == "none" or not edit.keep:
        return ""
    return KEPT if edit.words != mark(caption, lyrics, score_mode) else ""


LYRICS_UI = "aceflash_lyrics"
"""Where 'ACE Flash Transcribe' and 'ACE Flash Load MIDI' hand the lyrics they would output to the browser."""

REVIEW_UI = "aceflash_lyrics_review"
"""The reviewed output and possible replacements, separate from the recognised lyrics used by Reset."""

TRACK_UI = "aceflash_track"
"""Where 'ACE Flash Transcribe' hands over the mark of the recording it transcribed, and 'ACE Flash Load MIDI' that of its file."""

MARKS_UI = "aceflash_marks"
"""Where those two nodes hand over the score marks of that recording or file in every mode, so the browser need not hash."""

MIDI_UI = "aceflash_midi"
"""Where 'ACE Flash Load MIDI' hands over the file's tracks and the facts of the score written from them, for its list."""

EDIT_TRACK_UI = "aceflash_edit_track"
"""Where 'ACE Flash Edit Track' hands over the track: its wave, its grid, the edits made and the takes to choose between."""


def audio_mark(data: bytes, rate) -> str:
    """Sixteen hex digits that name a recording: its samples and their rate.

    The transcriber's edits belong to a recording the way the singer's belong
    to words, so this is the mark they carry instead of ``mark``.
    """
    digest = hashlib.sha256()
    digest.update(str(int(rate)).encode("ascii") + b"\0")
    digest.update(memoryview(data))
    return digest.hexdigest()[:16]


def track_mark(audio: str, mode: str, listen=None) -> str:
    """The mark of a score transcribed from a recording in one mode: melody alone, or with chords.

    ``listen`` names the way the recording was listened to when that was not
    the usual one (see ``transcribe.LISTEN_CHOICES``): the same recording heard
    a minute at a time is a different score, and an edit of one does not belong
    to the other. It is left out of the mark otherwise, so a score edited
    before there was anything to choose keeps the mark it was saved with.
    """
    payload = [str(audio), str(mode)] + ([str(listen)] if listen else [])
    return hashlib.sha256(json.dumps(payload).encode("utf-8")).hexdigest()[:16]


def file_mark(data: bytes) -> str:
    """Sixteen hex digits that name a file by its bytes: the MIDI loader's edits belong to a file, not a name."""
    return hashlib.sha256(bytes(data)).hexdigest()[:16]


def midi_mark(file: str, mode: str, vocal, instrument) -> str:
    """The mark of a score written from a file in one mode, with one choice of voice and instrument tracks."""
    payload = json.dumps([str(file), str(mode), str(vocal), str(instrument)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


_CHORD_SYMBOL = re.compile(r'"[^"\n]*"')
_FIELD_LINE = re.compile(r"^\s*(%|[A-Za-z]:)")


def _music_lines(score) -> list:
    """The lines of a score that carry music rather than describe it.

    Header, voice and comment lines are passed over: the ``V:`` lines quote the
    voice names, and a quoted name is not a chord.
    """
    return [line for line in str(score or "").split("\n")
            if line.strip() and not _FIELD_LINE.match(line)]


def chorded(score) -> bool:
    """Whether a score names a chord over any of its music."""
    return any(_CHORD_SYMBOL.search(line) for line in _music_lines(score))


def chordless(score) -> bool:
    """Whether a score has music in it but not one chord symbol."""
    music = _music_lines(score)
    return bool(music) and not any(_CHORD_SYMBOL.search(line) for line in music)


def resolve(text, caption, lyrics, mode, node_id, rendering=False):
    """Decide at execution time using the actual upstream values, even after a reload."""
    from .progress import announce

    edit = read(text)
    fallback = "the original plan is used" if rendering else "a new score is requested"
    reason = mismatch(edit, caption, lyrics, mode, fallback)
    if reason:
        if mode == "provided" and not rendering:
            raise ValueError("This edit belongs to other words. Reset it or select 'Keep for new words'.")
        announce(node_id, [("warn", reason)])
        return "", False, ""
    note = carried(edit, caption, lyrics, mode)
    if note:
        announce(node_id, [("notice", note)])
    if edit.words:
        return edit.score, True, edit.plan if not note else ""
    return text, False, ""


def score_ui(plan):
    """Send untransposed source data so repeated renders never stack transpositions."""
    lyrics = plan.get("lyrics", "")
    mode = plan.get("options", {}).get("score_mode", "auto")
    return {"aceflash_yaml": [plan.get("plan_yaml") or ""], SCORE_UI: [plan["score_abc"]], WORDS_UI: [mark(plan.get("caption"), lyrics, mode)],
            AUTO_SECONDS_UI: [plan.get("duration", 0)], SUNG_UI: [lyrics]}
