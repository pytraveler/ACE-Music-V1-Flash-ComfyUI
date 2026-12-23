"""Song, score, MIDI and writer catalogue routes for ComfyUI."""

import asyncio
import logging
import threading

log = logging.getLogger(__name__)
PREFIX = "/ace-flash"
UNEXPECTED = "{} failed. See the ComfyUI console."


LONGEST = 200000
"""Characters of style plus lyrics the token route will read.

A song's lyrics are a few thousand characters at most. The cap is there so a
pasted book cannot tie up a server thread, not to shape any real use."""


def answer_tokens(body) -> tuple:
    """``(payload, status)`` for one request to the token route.

    Kept apart from the aiohttp handler so it can be tested without a server.
    """
    if not isinstance(body, dict):
        return {"ok": False, "error": "Send a JSON object with style and lyrics."}, 400
    style = body.get("style", "")
    lyrics = body.get("lyrics", "")
    if not isinstance(style, str) or not isinstance(lyrics, str):
        return {"ok": False, "error": "style and lyrics must be strings."}, 400
    if len(style) + len(lyrics) > LONGEST:
        return {"ok": False, "error": "That is far longer than any song."}, 413

    from . import tokens

    try:
        return tokens.lyric_cuts(style, lyrics, str(body.get("checkpoint") or "auto")), 200
    except Exception as error:
        log.warning("[ace_music_flash.routes] token cuts failed: %s", error, exc_info=True)
        return {"ok": True, "available": False, "problem": UNEXPECTED.format("Drawing the token cuts")}, 200


def _score_problem(error) -> dict:
    """A failure the editor shows: what is wrong with the score as it is, anything else logged.

    A ValueError is the score's own fault and says which bar and why; any other
    failure is the pack's, and its words stay in the console.
    """
    if not isinstance(error, ValueError):
        log.warning("[ace_music_flash.routes] the score editor failed: %s", error, exc_info=True)
        return {"ok": False, "error": UNEXPECTED.format("The score editor")}
    return {"ok": False, "error": str(error)}


def answer_score_read(body) -> tuple:
    """``(payload, status)`` for the score editor asking to draw a score.

    A score cut off where the model ran out of room is drawn up to its last
    whole group, and the sheet says so with ``cut``.
    """
    if not isinstance(body, dict) or not isinstance(body.get("abc"), str):
        return {"ok": False, "error": "Send a JSON object with the score as 'abc'."}, 400

    from . import notation

    try:
        text, cut = notation.editable(body["abc"])
        sheet = notation.read(text)
        sheet["cut"] = cut
        return {"ok": True, "sheet": sheet}, 200
    except Exception as error:  # noqa: BLE001 - the window shows what went wrong
        return _score_problem(error), 200


def answer_score_write(body) -> tuple:
    """``(payload, status)`` for the score editor writing an edit into a score.

    The answer carries the new text, the bars that were written again, and the
    new text read back, so the window redraws from what the score now says
    rather than from what it asked for.

    A cut score is written on its whole groups, so an edit leaves the
    unfinished end out; an edit that changes nothing hands the score back as it
    came, end and all, so taking an edit back leaves the node as it was.
    """
    if not isinstance(body, dict) or not isinstance(body.get("abc"), str) \
            or "sheet" not in body:
        return {"ok": False, "error": "Send a JSON object with the score as 'abc' and "
                                      "the edit as 'sheet'."}, 400

    from . import notation

    try:
        text, cut = notation.editable(body["abc"])
        written = notation.write(text, body["sheet"])
        sheet = notation.read(written["abc"])
        same = cut and written["abc"].strip() == text.strip()
        sheet["cut"] = same
        return {"ok": True, "abc": body["abc"] if same else written["abc"], "bars": written["bars"],
                "sheet": sheet}, 200
    except Exception as error:  # noqa: BLE001 - the window shows what went wrong
        return _score_problem(error), 200


def answer_score_length(body) -> tuple:
    """``(payload, status)`` for the editor making a score longer, or making one from nothing.

    An empty ``abc`` asks for a blank score of that many bars, which is how the
    window offers a grid to someone with nothing to edit yet; anything else is
    the score to add empty bars to. The answer is read back before it is sent,
    so a text the roll could not draw never reaches the window.
    """
    if not isinstance(body, dict) or not isinstance(body.get("abc"), str) \
            or not isinstance(body.get("bars"), int) or isinstance(body.get("bars"), bool):
        return {"ok": False, "error": "Send a JSON object with the score as 'abc' and "
                                      "the bars wanted as a whole number 'bars'."}, 400

    from . import notation

    bpm = body.get("bpm", notation.BLANK_BPM)
    if not isinstance(bpm, int) or isinstance(bpm, bool):
        return {"ok": False, "error": "'bpm' must be a whole number."}, 400
    try:
        text = notation.blank(body["bars"], bpm) if not body["abc"].strip() \
            else notation.lengthened(notation.editable(body["abc"])[0], body["bars"])
        notation.read(text)
        return {"ok": True, "abc": text}, 200
    except Exception as error:  # noqa: BLE001 - the window shows what went wrong
        return _score_problem(error), 200


def answer_score_transpose(body) -> tuple:
    """``(payload, status)`` for the score editor moving the whole score to another key.

    The move is the one the 'transpose' option makes, so both parts, every
    chord symbol and every key field go together, and the moved text is read
    back note by note before it is handed over. Writing another K: into the
    text would do something else: the same letters read in the new key.

    A cut score is moved on its whole groups, as an edit is written on them. A
    score the move cannot spell is refused with the reason, and the window
    keeps the key it had.
    """
    if not isinstance(body, dict) or not isinstance(body.get("abc"), str):
        return {"ok": False, "error": "Send a JSON object with the score as 'abc' and "
                                      "the move as a whole number 'semitones'."}, 400
    semitones = body.get("semitones")
    if not isinstance(semitones, int) or isinstance(semitones, bool) or not 0 < abs(semitones) < 12:
        return {"ok": False, "error": "'semitones' must be a whole number from -11 to 11, not 0."}, 400
    if len(body["abc"]) > LONGEST:
        return {"ok": False, "error": "That is far longer than any score."}, 413

    from . import notation, transpose

    try:
        text, _cut = notation.editable(body["abc"])
        try:
            moved = transpose.move(text, semitones)
        except ValueError as error:
            return {"ok": False, "error": str(error).split("\n\n")[0]
                    + " The score stays in the key it is in."}, 200
        sheet = notation.read(moved.text)
        sheet["cut"] = False
        return {"ok": True, "abc": moved.text, "sheet": sheet, "before": moved.before,
                "after": moved.after}, 200
    except Exception as error:  # noqa: BLE001 - the window shows what went wrong
        return _score_problem(error), 200


def answer_score_words(body) -> tuple:
    """``(payload, status)`` for the score editor asking where the words of a song lie under its notes.

    The answer is ``underlay.lay`` on the score as the roll draws it, so the
    notes it counts are the ones in the window. A cut score is laid on its
    whole groups, as an edit is written on them.
    """
    if not isinstance(body, dict) or not isinstance(body.get("abc"), str) \
            or not isinstance(body.get("lyrics"), str):
        return {"ok": False, "error": "Send a JSON object with the score as 'abc' and the "
                                      "words as 'lyrics'."}, 400
    if len(body["abc"]) + len(body["lyrics"]) > LONGEST:
        return {"ok": False, "error": "That is far longer than any song."}, 413

    from . import notation, underlay

    try:
        text, _cut = notation.editable(body["abc"])
        laid = underlay.lay(notation.read(text), body["lyrics"])
        laid["ok"] = True
        return laid, 200
    except Exception as error:  # noqa: BLE001 - the window shows what went wrong
        return _score_problem(error), 200


def answer_midi_tracks(body) -> tuple:
    """``(payload, status)`` for 'ACE Flash Load MIDI' asking what a file in the input folder holds.

    Asked before any run, so the list on the node names the tracks while they
    are still being chosen. A file that cannot be read, or a choice of tracks
    that cannot be sung, is 200 with ``ok: false`` and the reason -- with the
    tracks, when the file itself could be read.
    """
    if not isinstance(body, dict) or not isinstance(body.get("name"), str):
        return {"ok": False, "error": "Send a JSON object with the file's name as 'name'."}, 400

    from . import load_midi

    choice = [str(body.get(key) or default)
              for key, default in (("mode", "melody"), ("vocal_track", "auto"), ("instrument_track", "auto"))]
    try:
        return load_midi.summary(body["name"], *choice), 200
    except ValueError as error:
        return {"ok": False, "error": str(error), "parts": []}, 200
    except OSError as error:
        log.warning("[ace_music_flash.routes] a MIDI file could not be read: %s", error)
        return {"ok": False, "error": load_midi.UNREADABLE, "parts": []}, 200
    except Exception as error:  # noqa: BLE001 - the node shows what went wrong
        log.warning("[ace_music_flash.routes] reading a MIDI file failed: %s", error, exc_info=True)
        return {"ok": False, "parts": [], "error": UNEXPECTED.format("Reading the file")}, 200


def answer_score_midi(body) -> tuple:
    """``(payload, status)`` for the score editor saving a score as a MIDI file, handed back as base64."""
    if not isinstance(body, dict) or not isinstance(body.get("abc"), str):
        return {"ok": False, "error": "Send a JSON object with the score as 'abc'."}, 400
    if len(body["abc"]) > LONGEST:
        return {"ok": False, "error": "That is far longer than any score."}, 413

    import base64

    from . import edits, notation
    from .midi import export

    try:
        score = edits.read(body["abc"]).score
        data = export.midi_of(notation.whole_groups(score) or score)
    except Exception as error:  # noqa: BLE001 - the window shows what went wrong
        return _score_problem(error), 200
    return {"ok": True, "data": base64.b64encode(data).decode("ascii")}, 200


_WRITER_LOCK = threading.RLock()


def _model_list(work, *args) -> tuple:
    """``(payload, status)`` for one Model list button: a refusal is read out, a failure logged too.

    A refusal is the ordinary case -- a name already taken, a network path, a
    list that does not parse -- and the window prints it beside the button, so
    it is a 200 like the score editor's.
    """
    from . import catalog

    try:
        with _WRITER_LOCK:
            return work(*args), 200
    except catalog.CatalogWriteError as error:
        return {"ok": False, "error": str(error)}, 200
    except Exception as error:  # noqa: BLE001 - the window shows what went wrong
        log.warning("[ace_music_flash.routes] the model list failed: %s", error, exc_info=True)
        return {"ok": False, "error": UNEXPECTED.format("The model list")}, 200


def answer_writers(local: bool = True) -> tuple:
    """``(payload, status)`` for the Model list window opening: the list, its state, the files found.

    ``local`` is whether the browser asking is on this machine. Anyone else
    sees the list with its paths cut short and is told why its buttons are
    off; see ``access``.
    """
    from . import access, model_list

    payload, status = _model_list(model_list.listing, local)
    if payload.get("ok"):
        payload["local"] = bool(local)
        payload["refused"] = "" if local else access.REMOTE
    return payload, status


def answer_writers_save(body) -> tuple:
    """``(payload, status)`` for Save in the entry form: ``{"was": old name or "", "entry": {...}}``."""
    if not isinstance(body, dict) or not isinstance(body.get("entry"), dict) \
            or not isinstance(body.get("was", ""), str):
        return {"ok": False, "error": "Send a JSON object with the 'entry' and the name it 'was'."}, 400
    from . import model_list

    return _model_list(model_list.save, body.get("was", ""), body["entry"])


def answer_writers_delete(body) -> tuple:
    """``(payload, status)`` for Delete on a card: ``{"name": ...}``."""
    if not isinstance(body, dict) or not isinstance(body.get("name"), str):
        return {"ok": False, "error": "Send a JSON object with the entry's 'name'."}, 400
    from . import model_list

    return _model_list(model_list.delete, body["name"])


def answer_writers_restore() -> tuple:
    """``(payload, status)`` for 'Restore the packaged entries'."""
    from . import model_list

    return _model_list(model_list.restore)


def answer_writers_check(body) -> tuple:
    """``(payload, status)`` for Check it in the entry form: ``{"entry": {...}}``; may ask the Hub."""
    if not isinstance(body, dict) or not isinstance(body.get("entry"), dict):
        return {"ok": False, "error": "Send a JSON object with the 'entry' to check."}, 400
    from . import model_list

    return _model_list(model_list.check, body["entry"])


def answer_writers_open(body) -> tuple:
    """``(payload, status)`` for 'Open writers.json' and 'Open the models folder': ``{"what": "list" | "folder"}``."""
    if not isinstance(body, dict) or body.get("what") not in ("list", "folder"):
        return {"ok": False, "error": "Send {\"what\": \"list\"} or {\"what\": \"folder\"}."}, 400
    from . import model_list

    return _model_list(model_list.reveal, body["what"])



def refused_answer(why: str) -> tuple:
    """``(payload, status)`` for a request from elsewhere to a route only this machine may use."""
    return {"ok": False, "error": why, "local": False}, 403


async def release_on_free(request, response):
    """Observe successful free requests without wrapping the queue or core methods."""
    if request.method != "POST" or request.path not in ("/free", "/api/free") or response.status != 200:
        return
    try:
        body = await request.json()
        if body.get("unload_models") or body.get("free_memory"):
            from . import llm
            from .backends.resolve import _load
            from .service import PREVIEWS

            from .asr import runtime as speech
            from .sheetsage import runtime as score
            from .vocals import runtime as vocals
            from .whisper import runtime as whisper

            PREVIEWS.clear()
            _load.cache_clear()
            for model in (speech, score, vocals, whisper):
                if model.is_loaded():
                    await asyncio.to_thread(model.unload)
            if speech.aligner_loaded():
                await asyncio.to_thread(speech.unload_aligner)
            if llm.is_loaded():
                await asyncio.to_thread(llm.unload)
    except Exception:
        log.exception("ACE Flash cache release failed")


def register() -> None:
    from aiohttp import web
    from server import PromptServer

    from . import access

    routes = PromptServer.instance.routes
    app = getattr(PromptServer.instance, "app", None)
    if app is not None and not app.frozen:
        app.on_response_prepare.append(release_on_free)

    async def body_of(request):
        try:
            return await request.json()
        except ValueError:
            return None

    def refused(request):
        """The 403 a route that changes what the pack keeps gives a request from elsewhere; None on this machine."""
        why = access.refusal_of(request)
        if not why:
            return None
        log.warning("[ace_music_flash.routes] refused %s %s from %s: only this machine may use it",
                    request.method, request.path, request.remote)
        payload, status = refused_answer(why)
        return web.json_response(payload, status=status)

    def editor(path, work, local=False):
        @routes.post(PREFIX + path)
        async def handler(request):
            if local:
                answer = refused(request)
                if answer is not None:
                    return answer
            body = await body_of(request)
            if isinstance(body, dict) and isinstance(body.get("abc"), str) and len(body["abc"]) > LONGEST:
                return web.json_response({"ok": False, "error": "Score too long."}, status=413)
            payload, status = await asyncio.to_thread(work, body)
            return web.json_response(payload, status=status)

    from . import songs

    def track(body):
        if not isinstance(body, dict):
            return {"ok": False, "error": "Expected a song request."}, 400
        try:
            action, key = body.get("action"), body.get("id")
            if action == "open":
                meta = songs.read(key, audio=False)
                song = {k: v for k, v in meta.items() if k != "info"}
                song["lyrics"] = meta["info"].get("lyrics", "")
                from . import retakes
                song["local_edit"] = retakes.available(meta)
                if song["local_edit"] and meta["info"].get("import_settings"):
                    song["can_reuse"] = True
                song["caption"] = meta["info"].get("caption", "")
                if song["local_edit"] or meta.get("origin") == "acemusic":
                    song["score_abc"] = meta["info"].get("score_abc", "")
                return {"ok": True, "song": song}, 200
            if action == "note" and isinstance(body.get("note"), str):
                songs.update(key, note=body["note"])
            elif action == "delete":
                songs.update(key, family=body.get("family") is True)
            elif action == "delete_many":
                songs.delete_many(body.get("ids"))
            elif action == "clear":
                with songs.LOCK:
                    songs.SOUNDS.clear()
            elif action not in ("list", "usage"):
                raise ValueError("Invalid library request.")
            with songs.LOCK:
                cached = sum(map(len, songs.SOUNDS.values()))
            result = {"ok": True, "cache": cached, "limit": songs.DISK_BYTES}
            if action != "usage":
                result["songs"] = songs.listing()
            return result, 200
        except ValueError as error:
            return {"ok": False, "error": str(error)}, 400

    editor("/songs", track, local=True)

    @routes.post(PREFIX + "/stream")
    async def stream(request):
        from .service import PREVIEWS

        denial = refused(request)
        if denial is not None:
            return denial
        try:
            data = await asyncio.to_thread(PREVIEWS.handle, await body_of(request))
            if data is None:
                return web.json_response({"ok": True})
            return web.Response(body=data, content_type="application/octet-stream", headers={"Cache-Control": "no-store"})
        except (ValueError, KeyError, ConnectionError) as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    @routes.get(PREFIX + "/sound")
    @routes.get(PREFIX + "/sound/selection")
    async def sound(request):
        denial = refused(request)
        if denial is not None:
            return denial
        try:
            key = request.query["id"]
            selection = None
            if request.path.endswith("/selection"):
                selection = request.query["start"], request.query["end"]
            blob = await asyncio.to_thread(songs.sound, key, selection)
        except (ValueError, KeyError, OverflowError) as error:
            return web.json_response({"ok": False, "error": str(error)}, status=400)
        headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, no-store"}
        if selection:
            headers["Content-Disposition"] = f'attachment; filename="ACE-{key[:10]}.wav"'
        status = 200
        if "Range" in request.headers:
            length = len(blob)
            try:
                start, stop, _ = request.http_range.indices(length)
                if start >= stop or request.headers["Range"] == "bytes=-0":
                    raise ValueError
            except ValueError:
                return web.Response(status=416, headers={"Content-Range": f"bytes */{length}"})
            status = 206
            headers["Content-Range"] = f"bytes {start}-{stop - 1}/{length}"
            blob = blob[start:stop]
        return web.Response(body=blob, content_type="audio/wav", status=status, headers=headers)

    editor("/midi/tracks", answer_midi_tracks, local=True)
    editor("/tokens", answer_tokens)
    editor("/score/read", answer_score_read)
    editor("/score/write", answer_score_write)
    editor("/score/length", answer_score_length)
    editor("/score/transpose", answer_score_transpose)
    editor("/score/words", answer_score_words)
    editor("/score/midi", answer_score_midi)

    @routes.get(PREFIX + "/writers")
    async def writers(request):
        """The model list and the writer files found, for the Model list window."""
        payload, status = await asyncio.to_thread(answer_writers, not access.refusal_of(request))
        return web.json_response(payload, status=status)

    @routes.post(PREFIX + "/writers/import")
    async def writers_import(request):
        from . import catalog

        answer = refused(request)
        if answer is not None:
            return answer
        payload, status = await asyncio.to_thread(_model_list, catalog.import_writers, await body_of(request))
        return web.json_response(payload, status=status)

    @routes.post(PREFIX + "/writers/configure")
    async def writers_configure(request):
        """Star a choice, change search depth, or force a scan."""
        from . import model_list

        answer = refused(request)
        if answer is not None:
            return answer
        body = await body_of(request)
        if not isinstance(body, dict):
            return web.json_response({"ok": False, "error": "Expected a JSON object."}, status=400)
        payload, status = await asyncio.to_thread(_model_list, model_list.configure, body)
        return web.json_response(payload, status=status)

    @routes.post(PREFIX + "/writers/save")
    async def writers_save(request):
        """An entry added, or edited in place; this machine only."""
        answer = refused(request)
        if answer is not None:
            return answer
        payload, status = await asyncio.to_thread(answer_writers_save, await body_of(request))
        return web.json_response(payload, status=status)

    @routes.post(PREFIX + "/writers/delete")
    async def writers_delete(request):
        """An entry deleted from the list, its file left where it is; this machine only."""
        answer = refused(request)
        if answer is not None:
            return answer
        payload, status = await asyncio.to_thread(answer_writers_delete, await body_of(request))
        return web.json_response(payload, status=status)

    @routes.post(PREFIX + "/writers/restore")
    async def writers_restore(request):
        """The pack's deleted entries put back; this machine only."""
        answer = refused(request)
        if answer is not None:
            return answer
        payload, status = await asyncio.to_thread(answer_writers_restore)
        return web.json_response(payload, status=status)

    @routes.post(PREFIX + "/writers/check")
    async def writers_check(request):
        """What an entry is, read from its header or asked of the Hub; this machine only."""
        answer = refused(request)
        if answer is not None:
            return answer
        payload, status = await asyncio.to_thread(answer_writers_check, await body_of(request))
        return web.json_response(payload, status=status)

    @routes.post(PREFIX + "/writers/open")
    async def writers_open(request):
        """The list file or the models folder, opened on the machine ComfyUI runs on; this machine only."""
        answer = refused(request)
        if answer is not None:
            return answer
        payload, status = await asyncio.to_thread(answer_writers_open, await body_of(request))
        return web.json_response(payload, status=status)



try:
    register()
except (ImportError, AttributeError):
    log.debug("Running outside ComfyUI")
