"""Transcribe a recording to ABC, lyrics and optional line timings."""

from __future__ import annotations

import hashlib
import json
import re
import logging

from . import edits, languages
from .constants import CATEGORY, DEFAULTS, HEADBEATS, MAX_SECONDS, MAX_SEED, OPTIONS_TYPE, REFINED, SCORE_MODELS, WRITER_AUTO
from .progress import Band, NodeProgress, announce, interrupted, refuse, translate_interrupt

log = logging.getLogger(__name__)

MODE_CHOICES = ("full", "melody")
LISTEN_CHOICES = ("the whole song", "a minute at a time")
LAYOUT_TOKENS = 2048
LAYOUT_TEMPERATURE = 0.3
LAYOUT_TOP_P = 0.9

AUDIO_TOOLTIP = (
    "The recording to transcribe: a song with a singer works best. 'Load Audio' gives one.\n\n"
    "Only the first recording of a batch is used."
)
MODE_TOOLTIP = (
    "Full includes chords. Melody leaves the harmony to the new arrangement. "
    "Both use the same transcription."
)
LISTEN_TOOLTIP = (
    "Use overlapping five-minute windows, or one-minute windows for songs with tempo changes. "
    "Shorter windows can introduce extra seams."
)
RECOGNITION_TOOLTIP = (
    "Also recognise the words that are sung, and lay them out under the section tags, a line to a phrase.\n\n"
    "The first time, this downloads Qwen3-ASR-1.7B, a 3.8 GiB speech model (Apache-2.0), into models/ace_music_flash. "
    "The lines are laid out by the language model in 'model'; with none on this machine, the writer's "
    "own (2.55 GiB) is downloaded too, as ACE Flash Write Song does. "
    "The same model checks the final text for possible mishearings. Open 'Review...' to choose replacements."
)
MODEL_TOOLTIP = (
    "The language model that breaks recognised words into lines, and with 'second_hearing' on first chooses "
    "between the two hearings. It also suggests corrections in 'Review...'. Used only with "
    "'lyrics_auto_recognition' on; the same list as on ACE Flash Write "
    "Song, and 'auto' downloads the writer's own model (2.55 GiB) when the machine has none. A section whose "
    "words it changes is broken into lines at its punctuation instead."
)
SEED_TOOLTIP = (
    "Changes line breaks and choices between ASR and Whisper. Reuses cached recognition."
)
SCORE_EDIT_TOOLTIP = (
    "The edited score kept on this node. Empty at first, which means every run writes the "
    "transcription.\n\n'Edit score...' fills it after a run. The edit belongs to the recording "
    "and the mode it was made for: with another recording the node transcribes anew and says so. "
    "A score pasted before any run carries no recording and is output as it is."
)
LANGUAGE_TOOLTIP = (
    "The language the song is sung in, in English or as a code: 'Russian' or 'ru'. Several are separated by "
    "commas. Used only with 'lyrics_auto_recognition' on.\n\n"
    "'auto' lets the speech model tell, and it can be wrong: a song it takes for another language may come "
    "out translated. Name the language when the recognised words are not in it."
)
SECOND_HEARING_TOOLTIP = (
    "Hear the words a second time, with Whisper, and let the language model in 'model' take each word from "
    "whichever hearing makes sense. Used only with 'lyrics_auto_recognition' on.\n\n"
    "The first time, this downloads Whisper large-v3 turbo, a 1.51 GiB speech model (MIT), into models/ace_music_flash. "
    "The larger the model in 'model', the more words it mends; 'Model list...' shows what there is to choose."
)
LYRICS_EDIT_TOOLTIP = (
    "The edited lyrics kept on this node. Empty at first, which means the lyrics output is the "
    "section tags of the transcription, with the recognised words under them when "
    "'lyrics_auto_recognition' is on.\n\n'Edit lyrics...' fills it. An edit belongs to the "
    "recording it was written for; lyrics written before any run are output as they are. "
    "With recognition on, 'Review...' checks these lyrics against the recognised words. "
    "Suggestions do not change the output until you apply them and run the node again."
)

OTHER_TRACK_SCORE = (
    "The edited score on this node was made for another recording, for the other 'mode', or "
    "for another 'listen' or 'score_model'. It was left out and this recording was transcribed anew; open "
    "'Edit score...' to edit the new score, or press 'Reset score'."
)
OTHER_TRACK_LYRICS = (
    "The edited lyrics on this node were written for another recording, so this recording's "
    "own lyrics are given instead."
)
NO_SCORE = (
    "SheetSage2 listened to the recording but could not write a score from it: {reason}. "
    "That usually means it found no steady beat or no key -- a spoken or unpitched track, "
    "or one much shorter than a bar."
)
NO_WORDS = "No sung words were heard in this recording, so the lyrics are the section tags alone."
LAYOUT_FAILED = (
    "The language model could not lay the words out ({reason}), so they were broken into lines "
    "at their punctuation."
)
LAYOUT_CHANGED = (
    "The language model changed words in {changed} of {total} sections; those were broken into "
    "lines at their punctuation instead, with the words as heard."
)
BATCH_NOTE = "The audio input holds {count} recordings; only the first is transcribed."
MELODY_ONLY = "Melody leaves out chords. Choose full to include them without repeating transcription."
NO_LYRICS = "Section tags alone give an instrumental. Use Edit lyrics... or turn on lyrics_auto_recognition."
CUT_SHORT = (
    "SheetSage2 ran out of room in {parts} of the recording's {total} parts: it writes at most {tokens} "
    "tokens for a part, and those filled before the part's end, so the last seconds of them may be "
    "missing from the score."
)
TEMPO_HEARD = (
    "The score is written at {written} BPM, and the beat of this recording measures about "
    "{heard} BPM. Notes are placed on the beat the transcriber decided, so a gap that wide "
    "means their rhythm is not the recording's, and a song sung from this score will not sit "
    "in the beat. Its melody, chords and sections are still worth having. Set 'listen' to "
    "'a minute at a time': the beat is then heard afresh every minute, and on the recording "
    "this was measured on that wrote the tempo the recording actually has."
)
TEMPO_HEARD_MINUTE = (
    "The score is written at {written} BPM, and the beat of this recording measures about "
    "{heard} BPM. Notes are placed on the beat the transcriber decided, so a gap that wide "
    "means their rhythm is not the recording's, and a song sung from this score will not sit "
    "in the beat. Its melody, chords and sections are still worth having. This recording was "
    "already heard a minute at a time, which is the shortest window there is here, so its "
    "beat is beyond the transcriber."
)
LANGUAGE_DOUBT = (
    "The speech model took the song for {label}, yet wrote its words in {script} letters. If the song is not "
    "sung in {label}, write its language in 'language' and run the node again."
)
LANGUAGE_UNKNOWN = (
    "Qwen3-ASR does not know {name}, so it told the language itself and heard the song as {label}."
)
LANGUAGE_REHEARD = (
    "Whisper hears {language} in this song, and the words Qwen3-ASR wrote did not look like it, so Qwen3-ASR "
    "heard them again in {language}. If the song is sung in another language, write it in 'language'."
)
MEND_REFUSED = (
    "The language model's choice between the two hearings {why}, so the words are Qwen3-ASR's."
)
MEND_WHY = {
    "empty": "came back empty",
    "longer": "came out longer than either hearing",
    "shorter": "left out words both hearings have",
    "novel": "held too many words neither hearing has",
}
MEND_LEFT_OUT = "The second hearing was left out ({reason}), so the words are Qwen3-ASR's."
CANNOT_HEAR = "SheetSage2 could not transcribe this recording: {reason}."
CANNOT_RECOGNISE = "Qwen3-ASR could not hear this recording: {reason}."
WRITER_FETCHED = (
    "No language model was on this machine to lay the words out in lines, so the writer's own, "
    "{name} ({size}), is downloaded into the ComfyUI models folder, as ACE Flash Write Song does on first use."
)


class RecordingScore(str):
    """Keep the original beat times on the direct STRING link to Import Audio.

    The ABC text alone only carries the average tempo. Plain text, exported
    scores and unrelated recordings never inherit this recording's clock.
    """


def lyric_lines(lyrics):
    from .asr.align import words_of

    return [line.strip() for line in re.sub(r"\[[^\]\n]*\]", "", lyrics).splitlines() if words_of(line)]


def timed_lines(lines, times, seconds):
    """Report source times, flagging repaired timestamps and positions outside the recording."""
    from .asr.align import words_of

    result = []
    pos = 0
    for line in lines:
        end = pos + len(words_of(line))
        if end > len(times):
            raise ValueError("The aligner returned fewer words than the lyrics contain.")
        start, stop = times[pos][1], times[end - 1][2]
        uncertain = any(getattr(times, "lost", ())[pos:end]) or not 0 <= start < stop <= seconds
        result.append(dict(text=line, start=min(start, seconds), end=min(stop, seconds), uncertain=uncertain))
        pos = end
    return result


def track_of(audio) -> dict:
    """The first recording of a ComfyUI AUDIO value: samples, rate, how many there were, and its mark.

    The mark is taken from the samples as float32 and dropped with them: an
    hour of stereo is a gigabyte, not something to hold for the run.
    """
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("the audio input is not audio: connect 'Load Audio' or another audio output")
    batch = audio["waveform"]
    if batch.dim() not in (2, 3) or min(batch.shape) <= 0 or int(audio["sample_rate"]) <= 0:
        raise ValueError("Connect non-empty audio with a positive sample rate.")
    samples = batch[0] if batch.dim() == 3 else batch
    rate = int(audio["sample_rate"])
    mark = edits.audio_mark(samples.detach().float().cpu().contiguous().numpy(), rate)
    return {"samples": samples, "rate": rate, "count": int(batch.shape[0]) if batch.dim() == 3 else 1,
            "mark": mark, "seconds": samples.shape[-1] / float(rate)}


def _sections(score: str) -> list:
    from .sheetsage import sections

    try:
        return sections.sections(score)
    except ValueError:
        return []


def _written_tempo(score: str):
    """The BPM of a freshly written score, from the header line the dialect fixes."""
    import re

    from . import notation

    lines = (score or "").strip().splitlines()
    if len(lines) <= notation.TEMPO_LINE:
        return None
    found = re.fullmatch(r"Q:1/4=([1-9][0-9]*)", lines[notation.TEMPO_LINE])
    return int(found.group(1)) if found else None


def _listening(choice: str) -> tuple:
    """How many seconds the transcriber hears at a time, and whether a window continues the one before it.

    A window still continues the one before it in both. Measured against
    letting every minute start from nothing: continuing came as close to the
    recording's beat, usually wrote fewer bars of an odd length, and cost half
    the time, because a window handed its overlap has that much less to decode.
    """
    from .sheetsage import events, vocab

    if choice == LISTEN_CHOICES[1]:
        return events.MINUTE, True
    return vocab.WINDOW_SECONDS, True


def _listen_mark(choice: str, score_model=SCORE_MODELS[0]):
    """What the way of listening adds to a score's mark: nothing at all when it is the usual one.

    A score edited before there was a choice carries a mark made of the
    recording and the mode alone, and it has to go on matching.
    """
    if score_model != SCORE_MODELS[0]:
        return choice + "/" + score_model
    return None if choice == LISTEN_CHOICES[0] else choice


def told_language(named) -> str:
    """The one language Qwen3-ASR is told for the languages the field names, or "" to let it tell.

    One language is told as it is, when the model knows it. Of several, the
    first one it knows that is not English is told, and English only when it
    is the only one: told English, the model writes every other language as an
    English translation, while told another language it still writes the
    English it hears in English. Measured on 2026-10-01 on three songs the pack
    sang in Russian and English (WER, auto -> told Russian): Russian verses
    with an English chorus 0.557 -> 0.076, Russian and English lines taking
    turns 0.611 -> 0.028. English verses with a Russian chorus stayed
    translated either way (0.633 -> 0.608), and hearing each section on its own
    in its language mended that song but broke the lines taking turns (0.458),
    so it is not done.
    """
    known = [languages.qwen_name(name) for name in named if languages.qwen_name(name)]
    if len(named) == 1:
        return known[0] if known else ""
    others = [name for name in known if name != "English"]
    return others[0] if others else ""


def _language_findings(named, told: str, words: dict) -> list:
    """What the node says about the language the words were heard in.

    Named but unknown to the speech model, the language was its own guess,
    and the node says so. Left to it, a guess whose letters are not the ones
    the words came out in -- "English" over Cyrillic words -- is a sign the
    song is in another language, and the node points at the field.
    """
    label = words.get("language") or ""
    if named and not told:
        unknown = ", ".join(name for name in named if not languages.qwen_name(name))
        return [("notice", LANGUAGE_UNKNOWN.format(name=unknown, label=label or "no language"))]
    if named:
        return []
    expected = languages.script_of_language(languages.known(label)) if label else ""
    written = languages.script_of(words.get("text", ""))
    if expected and written and expected != written:
        return [("notice", LANGUAGE_DOUBT.format(label=label, script=written))]
    return []


def _beat_findings(track, score: str, listen: str = LISTEN_CHOICES[0]) -> list:
    """A warning when the pulse of the recording is not the one the score was written on.

    The transcriber decides the beat and everything else it writes hangs off
    that decision, so this is the one number worth checking against the audio
    itself. See ``sheetsage.beat`` for what was measured.
    """
    from .sheetsage import beat

    written = _written_tempo(score)
    if not written:
        return []
    found = beat.disagreement(track["samples"], track["rate"], written)
    if found is None:
        return []
    log.info("[ace_music_flash.transcribe] the score says %s BPM, the recording measures %s",
             written, found[0])
    said = TEMPO_HEARD_MINUTE if listen == LISTEN_CHOICES[1] else TEMPO_HEARD
    return [("warn", said.format(written=written, heard=found[0]))]


def cover_seconds(original, edited_score):
    """Allow a longer edited score to finish, keeping source timings on the original clock."""
    if edited_score:
        from . import notation, phrasing

        try:
            seconds = notation.read(edited_score)["seconds"]
        except ValueError:
            return original
        if seconds > original:
            return min(MAX_SECONDS, phrasing.ceiling(seconds))
    return original


class Transcribe:
    """A recording in, a cover-ready score and its lyrics out."""

    DESCRIPTION = (
        "Connect score_abc, lyrics and seconds to ACE Flash Generate Song and give the cover a new caption. "
        "The seconds output allows extra time for a longer edited score. Line timings follow the recording. "
        "Edit the lyrics or enable recognition for vocals. The original audio stays local. "
        "SheetSage2 weights are for non-commercial use (CC BY-NC 4.0)."
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        from . import llm

        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": AUDIO_TOOLTIP}),
                "mode": (list(MODE_CHOICES), {"default": MODE_CHOICES[0], "tooltip": MODE_TOOLTIP}),
                "lyrics_auto_recognition": ("BOOLEAN", {"default": False, "tooltip": RECOGNITION_TOOLTIP}),
                "model": (llm.choices(), {"tooltip": MODEL_TOOLTIP}),
                "seed": ("INT", {"default": 831001, "min": 0, "max": MAX_SEED,
                                 "control_after_generate": "fixed", "tooltip": SEED_TOOLTIP}),
            },
            "optional": {
                "options": (OPTIONS_TYPE,),
                "score_abc": ("STRING", {"multiline": True, "default": "", "tooltip": SCORE_EDIT_TOOLTIP}),
                "lyrics": ("STRING", {"multiline": True, "default": "", "tooltip": LYRICS_EDIT_TOOLTIP}),
                "listen": (list(LISTEN_CHOICES), {"default": LISTEN_CHOICES[0], "tooltip": LISTEN_TOOLTIP}),
                "language": ("STRING", {"default": languages.AUTO, "tooltip": LANGUAGE_TOOLTIP}),
                "second_hearing": ("BOOLEAN", {"default": False, "tooltip": SECOND_HEARING_TOOLTIP}),
                "align_lyrics": ("BOOLEAN", {"default": False, "tooltip":
                    "Time the final lyrics with Qwen3-ForcedAligner (1.71 GiB). Also works with manual lyrics."}),
                "score_model": (list(SCORE_MODELS), {"default": SCORE_MODELS[0], "tooltip":
                    "Use the merged BF16 file (1.29 GiB) or the original SheetSage2 and MERT2 files "
                    "(2.57 GiB) in FP32. FP32 uses more memory and can change notes or tempo. "
                    "Refined (2.76 GiB) adds detailed chords. HeadBeats uses an independent beat grid. "
                    "All score models are for non-commercial use only."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("STRING", "STRING", "FLOAT", "STRING")
    RETURN_NAMES = ("score_abc", "lyrics", "seconds", "line_timings")
    FUNCTION = "transcribe"
    CATEGORY = CATEGORY

    @classmethod
    def VALIDATE_INPUTS(cls, model=WRITER_AUTO, lyrics_auto_recognition=False, language=languages.AUTO):
        """The model and the language are checked only when the words are recognised, the only time they are used.

        ComfyUI checks a list widget against its list unless this names the
        input; see ``WriteSong.VALIDATE_INPUTS`` for why a choice the list
        no longer shows can still run. With recognition off neither is used,
        so a stale choice or a misspelt language does not stop the
        transcription.
        """
        from . import llm

        if lyrics_auto_recognition is not True:
            return True
        try:
            languages.parse(language)
        except ValueError as error:
            return str(error)
        return llm.known(model) or True

    def transcribe(self, audio, mode, lyrics_auto_recognition, model, seed, options=None,
                   score_abc="", lyrics="", listen=LISTEN_CHOICES[0], language=languages.AUTO, second_hearing=False,
                   align_lyrics=False, unique_id=None, score_model=SCORE_MODELS[0]):
        node_progress = NodeProgress(unique_id, title="ACE Flash Transcribe")
        progress = Band(node_progress, 0, 0.9) if align_lyrics else node_progress
        settings = {**DEFAULTS, **(options or {})}
        if score_model not in SCORE_MODELS:
            refuse(unique_id, "Unknown score_model.")
        settings["score_model"] = score_model
        if mode not in MODE_CHOICES:
            refuse(unique_id, "'mode' must be one of {}.".format(", ".join(MODE_CHOICES)))
        if listen not in LISTEN_CHOICES:
            refuse(unique_id, "'listen' must be one of {}.".format(", ".join(LISTEN_CHOICES)))
        named = ()
        if lyrics_auto_recognition:
            try:
                named = languages.parse(language)
            except ValueError as error:
                refuse(unique_id, str(error))
        try:
            track = track_of(audio)
        except (ValueError, AttributeError, TypeError) as error:
            refuse(unique_id, str(error))
        findings = []
        if mode == "melody":
            findings.append(("notice", MELODY_ONLY))
        if track["count"] > 1:
            findings.append(("notice", BATCH_NOTE.format(count=track["count"])))
        recording = track["mark"]
        score_mark = edits.track_mark(recording, mode, _listen_mark(listen, score_model))

        kept = edits.read(score_abc)
        keep_score = bool(kept.score) and kept.words in (None, score_mark)
        heard = None
        if not keep_score or lyrics_auto_recognition:
            band = Band(progress, 0.0, 0.35 if second_hearing else 0.4) if lyrics_auto_recognition else progress
            heard = self._heard(track, recording, settings, band, unique_id, listen)
            if heard.get("cut_short"):
                from .sheetsage import vocab

                findings.append(("notice", CUT_SHORT.format(parts=len(heard["cut_short"]), total=len(heard["windows"]),
                                                            tokens=vocab.MAX_TOKENS)))
        written = None
        if keep_score:
            score = kept.score
        else:
            if kept.score:
                findings.append(("warn", OTHER_TRACK_SCORE))
            written, beats = self._written(heard, mode, unique_id)
            score = written
            if mode == "full" and heard.get("simplified"):
                findings.append(("notice", "Simplified {} chord symbols for ABC.".format(heard["simplified"])))
            findings.extend(_beat_findings(track, written, listen))

        from .sheetsage import sections

        found = _sections(score)
        own = sections.skeleton(found)
        heard_in = ""
        taken = None
        review = None
        supplied = edits.source_lyrics(lyrics, recording, None, findings, OTHER_TRACK_LYRICS)
        if lyrics_auto_recognition:
            recognised, heard_in, taken, review = self._recognised(
                track, recording, heard, settings, model, seed, progress, unique_id, findings,
                named, bool(second_hearing), supplied)
            own = recognised or own
        words_out = own if supplied is None else supplied
        lines = lyric_lines(words_out)
        timings = []
        if not lines:
            if not lyrics_auto_recognition or align_lyrics:
                findings.append(("notice", NO_LYRICS))
        elif align_lyrics:
            settings["source_language"] = heard_in
            timings = self._timings(track, lines, settings, Band(node_progress, 0.9, 1.0), unique_id, findings)
        announce(unique_id, findings)
        ui = {edits.WORDS_UI: [score_mark], edits.TRACK_UI: [recording], edits.LYRICS_UI: [own],
              edits.MARKS_UI: [{chosen: edits.track_mark(recording, chosen, _listen_mark(listen, score_model))
                                for chosen in MODE_CHOICES}]}
        if written is not None:
            ui[edits.SCORE_UI] = [written]
        if review is not None:
            ui[edits.REVIEW_UI] = [review]
        limit = cover_seconds(track["seconds"], score if keep_score else "")
        summary = "{} sections, {:.0f} seconds".format(len(found), track["seconds"])
        if limit != track["seconds"]:
            summary += ", cover limit {:.1f} seconds".format(limit)
        if heard_in:
            summary += ", words heard in {}".format(heard_in)
        if taken is not None:
            summary += ", {} {} from Whisper".format(taken, "word" if taken == 1 else "words")
        if review and review["items"]:
            summary += ", {} to review".format(len(review["items"]))
        node_progress.finish(summary)
        if written is not None:
            score = RecordingScore(score)
            score.recording = recording
            score.beats = beats
            score.auto_lyrics = own if not lyrics.strip() else None
            score.language = heard_in
        return {"ui": ui, "result": (score, words_out, limit, json.dumps(timings, ensure_ascii=False))}

    def _timings(self, track, lines, settings, progress, unique_id, findings):
        from . import devices, download
        from .asr import runtime

        try:
            device = devices.resolve(devices.validate(settings["device"]))
            folder = download.ensure_aligner(settings, progress)
            reader = download.aligner_tokenizer(folder, settings, progress)
            times = runtime.song_times(folder, reader, device, track["samples"], track["rate"],
                                       "\n".join(lines), track["mark"], progress, interrupted, settings,
                                       track["seconds"], settings.get("source_language", ""))
            result = timed_lines(lines, times, track["seconds"])
            if any(row["uncertain"] for row in result):
                findings.append(("warn", "Some line times needed repair. Check the uncertain lines against the audio."))
            return result
        except InterruptedError:
            translate_interrupt()
            raise
        except (FileNotFoundError, download.DownloadError, ValueError) as error:
            refuse(unique_id, f"{error} Turn off align_lyrics to continue without line timings.")
        finally:
            if not settings["keep_model_loaded"]:
                runtime.unload_aligner()

    def _heard(self, track, recording, settings, progress, unique_id, listen) -> dict:
        """SheetSage2's transcription of the recording, from the cache when it has been heard before."""
        from . import devices, download
        from .sheetsage import runtime

        try:
            settings["device"] = devices.validate(settings["device"])
        except (ValueError, RuntimeError) as error:
            refuse(unique_id, str(error))
        length, carry = _listening(listen)
        selection = settings["score_model"]
        try:
            device = devices.resolve(settings["device"])
            if selection in (REFINED, HEADBEATS):
                from .sheetsage import refined

                return refined.transcribe(track, recording, settings, device, selection, length, progress, interrupted)
            path = download.ensure_sheetsage(settings, progress)
            return runtime.transcribe(path, device, track["samples"],
                                      track["rate"], key=(recording, runtime.stamp(path)),
                                      length=length, carry=carry,
                                      progress=progress, cancelled=interrupted)
        except InterruptedError:
            translate_interrupt()
            raise
        except (FileNotFoundError, download.DownloadError) as error:
            refuse(unique_id, str(error))
        except ValueError as error:
            refuse(unique_id, CANNOT_HEAR.format(reason=str(error).rstrip(".")))
        finally:
            if not settings["keep_model_loaded"]:
                runtime.unload()

    def _written(self, heard, mode, unique_id) -> tuple:
        from .sheetsage import abc_rebuild, events

        try:
            rows = events.score_rows(heard["events"], heard["seconds"])
            return abc_rebuild.build(rows, melody_only=(mode == "melody")), rows["beats"]
        except ValueError as error:
            refuse(unique_id, NO_SCORE.format(reason=str(error).rstrip(".")))

    def _recognised(self, track, recording, heard, settings, model, seed, progress, unique_id, findings,
                    named=(), second=False, supplied=None) -> tuple:
        """Return the layout, language, Whisper word count and a review of the actual output.

        ``named`` is what the 'language' field names (``languages.parse``);
        the speech model is told the one ``told_language`` picks from it.
        With ``second`` the words are heard a second time and mended
        (``_second_hearing``); the third value is then how many words the
        mending took from Whisper, and None when it did not run or its answer
        was refused.
        """
        from . import download, llm
        from .asr import layout
        from .sheetsage import events, sections

        try:
            timed = sections.timed(events.score_rows(heard["events"], heard["seconds"]), heard["seconds"])
        except ValueError:
            timed = [{"label": "", "tag": "Verse", "start": 0.0, "end": float(heard["seconds"]), "notes": 1}]
        if second:
            hearing, naming, listening, choosing, laying = (
                Band(progress, 0.35, 0.6), Band(progress, 0.6, 0.62), Band(progress, 0.62, 0.7),
                Band(progress, 0.7, 0.85), Band(progress, 0.85, 1.0))
        else:
            hearing, laying = Band(progress, 0.4, 0.8), Band(progress, 0.8, 1.0)
        try:
            folder = download.ensure_asr(settings, hearing)
        except (FileNotFoundError, download.DownloadError) as error:
            refuse(unique_id, f"{error} Turn off lyrics_auto_recognition to use manual lyrics.")
        told = told_language(named)
        words = self._words(folder, track, recording, timed, settings, hearing, unique_id, told)
        if not any(part.strip() for part in words["parts"]):
            findings.append(("notice", NO_WORDS))
            return "", words.get("language") or "", None, None
        parts, taken, context = words["parts"], None, 0
        if second:
            words, parts, taken, context = self._second_hearing(track, recording, timed, folder, words, named, model, seed,
                                                       settings, (hearing, naming, listening, choosing), unique_id,
                                                       findings)
        language = words.get("language") or ""
        pieces = [{"tag": section["tag"], "text": part} for section, part in zip(timed, parts)]
        wanted = sum(1 for piece in pieces if piece["text"].strip())
        findings.extend(_language_findings(named, told, words))
        try:
            answer, path, size = self._layout(pieces, language, model, seed, settings,
                                              Band(laying, 0, 0.65), findings, context)
            lyrics, kept = layout.lay_out(pieces, answer)
            if answer and kept < wanted:
                findings.append(("notice", LAYOUT_CHANGED.format(changed=wanted - kept, total=wanted)))
            text = lyrics if supplied is None else supplied
            readings = (lyrics, words["text"], words.get("whisper", ""))
            review = self._review(text, readings, language, path, seed, size, settings, Band(laying, 0.65, 1))
            return lyrics, language, taken, review
        finally:
            if not settings["keep_model_loaded"]:
                llm.unload()

    def _words(self, folder, track, recording, timed, settings, progress, unique_id, told) -> dict:
        """Qwen3-ASR's words for the recording, told ``told`` ("" lets it tell), from the cache when heard before."""
        from . import devices
        from .asr import runtime as asr_runtime

        try:
            return asr_runtime.recognise(folder, devices.resolve(settings["device"]), track["samples"],
                                         track["rate"], timed, key=(recording, asr_runtime.stamp(folder)),
                                         progress=progress, cancelled=interrupted,
                                         low_vram=bool(settings.get("low_vram")), language=told)
        except InterruptedError:
            translate_interrupt()
            raise
        except ValueError as error:
            refuse(unique_id, CANNOT_RECOGNISE.format(reason=str(error).rstrip(".")))
        finally:
            if not settings["keep_model_loaded"]:
                asr_runtime.unload()

    def _second_hearing(self, track, recording, timed, folder, words, named, model, seed, settings, bands,
                        unique_id, findings) -> tuple:
        """``(words, parts, taken, context)``: Qwen3-ASR's words and their sections, mended with Whisper's where the model takes them.

        The language is the field's; left at 'auto', it is Whisper's over the
        whole song (``asr.mend.language_plan``), and Qwen3-ASR hears the song
        again in it when its words say otherwise -- those words are returned
        then, mended or not. Several languages are told to Whisper window by
        window, the likelier of them in each: on three songs the pack sang in
        Russian and English, that heard two of them best of the ways tried.
        ``taken`` is None when the mending did not run or its answer was
        refused; the node says why. ``context`` is the context the language
        model was loaded with to choose, 0 when it was not asked: the layout
        asks for at least as much, so the model is not loaded twice. Whisper
        leaves the card at the end unless 'keep_model_loaded' keeps it.
        """
        from . import download
        from .whisper import runtime as whisper_runtime

        try:
            whisper_folder = download.ensure_whisper(settings, bands[2])
        except (FileNotFoundError, download.DownloadError) as error:
            refuse(unique_id, f"{error} Turn off second_hearing to use Qwen3-ASR alone.")
        try:
            return self._mended(track, recording, timed, folder, whisper_folder, words, named, model, seed, settings,
                                bands, unique_id, findings)
        finally:
            if not settings["keep_model_loaded"]:
                whisper_runtime.unload()

    def _mended(self, track, recording, timed, folder, whisper_folder, words, named, model, seed, settings, bands,
                unique_id, findings) -> tuple:
        """The second hearing between fetching Whisper and letting it go: see ``_second_hearing``."""
        from . import devices
        from .asr import mend, runtime as asr_runtime
        from .whisper import runtime as whisper_runtime

        hearing, naming, listening, choosing = bands
        device = devices.resolve(settings["device"])
        low_vram = bool(settings.get("low_vram"))
        unchanged = (words, words["parts"], None, 0)
        if named:
            codes = [languages.whisper_code(name) for name in named]
            language = mend.spoken(named)
        else:
            windows = self._whispered(lambda: whisper_runtime.identify(
                whisper_folder, device, track["samples"], track["rate"], recording, progress=naming,
                cancelled=interrupted, low_vram=low_vram), findings)
            if windows is None:
                return unchanged
            language, again = mend.language_plan(words, windows)
            if not language:
                findings.append(("notice", MEND_LEFT_OUT.format(reason="no language to hear the song in")))
                return unchanged
            if again:
                findings.append(("notice", LANGUAGE_REHEARD.format(language=language)))
                words = self._words(folder, track, recording, timed, settings, hearing, unique_id, language)
                unchanged = (words, words["parts"], None, 0)
            codes = [languages.whisper_code(language)]
        second = self._whispered(lambda: whisper_runtime.hear(
            whisper_folder, device, track["samples"], track["rate"], recording, codes[0] if len(codes) == 1 else codes,
            progress=listening, cancelled=interrupted, low_vram=low_vram), findings)
        if second is None:
            return unchanged
        if not second.get("text", "").strip():
            findings.append(("notice", MEND_LEFT_OUT.format(reason="Whisper heard no words")))
            return unchanged
        answer, context = self._choice(language, words["text"], second["text"], model, seed, settings, choosing,
                                       findings)
        if answer is None:
            return unchanged
        verdict = mend.judged(words["text"], second["text"], answer)
        if verdict["refused"]:
            findings.append(("notice", MEND_REFUSED.format(why=MEND_WHY[verdict["refused"]])))
            return words, words["parts"], None, context
        return (dict(words, whisper=second["text"]), asr_runtime.split(words, verdict["text"], timed),
                verdict["taken"], context)

    def _whispered(self, hear, findings):
        """``hear()``'s answer; None, with a notice, when Whisper could not hear the recording."""
        try:
            return hear()
        except InterruptedError:
            translate_interrupt()
            raise
        except ValueError as error:
            findings.append(("notice", MEND_LEFT_OUT.format(reason="Whisper could not hear the recording: "
                                                            + str(error).rstrip("."))))
            return None

    def _choice(self, language, first, second, model, seed, settings, progress, findings):
        """``(lyrics, context)``: what the language model writes from both hearings, and the context it was loaded with.

        The answer is kept per hearings, model and seed; it is None, with a
        notice, when the model fails. The model stays loaded for the layout
        that follows.
        """
        from . import llm, writer
        from .asr import mend, runtime as asr_runtime

        chat = mend.messages(language, first, second)
        context = writer.context_needed(chat, mend.ANSWER_TOKENS)
        _writer_notice(model, settings, findings)
        try:
            path = llm.resolve(model, settings, progress)
            digest = hashlib.sha256(repr(chat).encode("utf-8")).hexdigest()
            progress.ratio(0.0, "Choosing between the two hearings")
            return mend.answer_of(asr_runtime.chosen(
                (digest, asr_runtime.file_stamp(path), int(seed)),
                lambda: llm.run(path, chat, int(seed), context, settings["device"], keep_loaded=True,
                                progress=progress, settings=settings, greedy=False,
                                max_new_tokens=mend.ANSWER_TOKENS, temperature=mend.TEMPERATURE, top_p=mend.TOP_P,
                                top_k=mend.TOP_K, repetition_penalty=mend.REPEAT_PENALTY))), context
        except InterruptedError:
            translate_interrupt()
            raise
        except Exception as error:
            log.warning("[ace_music_flash] choosing between the two hearings failed", exc_info=True)
            findings.append(("notice", MEND_LEFT_OUT.format(reason="the language model gave no answer: "
                                                            + _reason(error))))
            return None, 0

    def _layout(self, pieces, language, model, seed, settings, progress, findings, context=0) -> tuple:
        """Return the layout answer and the model path and context to reuse for review.

        ``context`` is a context the model was just loaded with, to choose
        between two hearings: a smaller one than that is not asked for, so
        the loaded model serves the layout too. The context joins the key,
        since the same words in another context may come back laid out a
        little differently.
        """
        from . import llm, writer
        from .asr import layout, runtime as asr_runtime

        chat = layout.messages(pieces, language)
        size = max(writer.context_needed(chat, LAYOUT_TOKENS), int(context or 0))
        _writer_notice(model, settings, findings)
        try:
            path = llm.resolve(model, settings, progress)
            digest = hashlib.sha256(repr(chat).encode("utf-8")).hexdigest()
            progress.ratio(0.0, "Laying the words out in lines")
            answer = asr_runtime.laid_out(
                (digest, asr_runtime.file_stamp(path), int(seed), size),
                lambda: llm.run(path, chat, int(seed), size,
                                settings["device"], keep_loaded=True, progress=progress, settings=settings,
                                greedy=False, max_new_tokens=LAYOUT_TOKENS, temperature=LAYOUT_TEMPERATURE,
                                top_p=LAYOUT_TOP_P))
            return answer, path, size
        except InterruptedError:
            translate_interrupt()
            raise
        except Exception as error:
            log.warning("[ace_music_flash] laying the recognised words out failed", exc_info=True)
            findings.append(("notice", LAYOUT_FAILED.format(reason=_reason(error))))
            return "", None, size

    def _review(self, text, readings, language, path, seed, size, settings, progress):
        """A failed or malformed review must never take down the transcription."""
        from . import llm, writer
        from .asr import review, runtime as asr_runtime

        result = dict(text=text, items=[], incomplete=False)
        if not path:
            return dict(result, incomplete=True)
        try:
            pages = review.pages(text, readings, language)
            if not pages:
                return None
            stamp = asr_runtime.file_stamp(path)
            size = max(size, *(writer.context_needed(chat, review.ANSWER_TOKENS) for _, chat in pages))
            for i, (group, chat) in enumerate(pages):
                if interrupted():
                    raise InterruptedError()
                band = Band(progress, i / len(pages), (i + 1) / len(pages))
                band.ratio(0, f"Checking lyrics for misheard words ({i + 1}/{len(pages)})")
                digest = hashlib.sha256(repr(chat).encode("utf-8")).hexdigest()
                answer = asr_runtime.reviewed(
                    (digest, stamp, int(seed), size),
                    lambda: llm.run(path, chat, int(seed), size, settings["device"], keep_loaded=True,
                                    progress=band, settings=settings, greedy=False, temperature=0.5,
                                    top_p=0.92, top_k=32, max_new_tokens=review.ANSWER_TOKENS,
                                    repetition_penalty=1.1))
                try:
                    result["items"].extend(review.suggestions(group, answer))
                except ValueError as error:
                    log.info("[ace_music_flash] skipped lyrics review page %d: %s", i + 1, error)
                    result["incomplete"] = True
        except InterruptedError:
            translate_interrupt()
            raise
        except Exception:
            log.warning("[ace_music_flash] lyrics review failed", exc_info=True)
            result["incomplete"] = True
        return result


def _reason(error) -> str:
    """An error's first line, short enough for a notice, or its type when it says nothing."""
    text = str(error).strip()
    return text.splitlines()[0][:200] if text else type(error).__name__


def _writer_notice(model, settings, findings) -> None:
    """The notice that the writer's own model is being downloaded, once, when 'auto' finds no model on the machine."""
    from . import download, llm
    from .constants import WRITER_BYTES, WRITER_NAME

    if (model or llm.WRITER_AUTO).strip() != llm.WRITER_AUTO or llm.catalogue() \
            or settings.get("download", "auto") == "off":
        return
    notice = ("notice", WRITER_FETCHED.format(name=WRITER_NAME, size=download.human_size(WRITER_BYTES)))
    if notice not in findings:
        findings.append(notice)
