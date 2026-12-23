"""Optional local acemusic client. Only the Service node opens a connection."""

import http.client
import io
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import wave

from . import progress, songs
from .constants import CATEGORY, MAX_SEED

RATE = 48000
LIMIT = RATE * 600
WINDOW = RATE * 32
LOG = logging.getLogger(__name__)
MODES = ("generate", "retake audio", "retake score", "cover")


def session_id(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise ValueError("Invalid acemusic session ID.")
    return value


class Client:
    """Fixed loopback, no proxies, redirects, file paths or HTTP controls from workflows."""

    def __init__(self):
        self.port = int(os.environ.get("ACE_FLASH_SERVICE_PORT", "23765"))
        if not 1 <= self.port <= 65535:
            raise ValueError("Invalid ACE_FLASH_SERVICE_PORT.")

    def request(self, path, body=None, *, limit=8 << 20, binary=False, timeout=5):
        data = None if body is None else json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        if data and len(data) > 64000:
            raise ValueError("The acemusic request exceeds 64 kB. Shorten the lyrics or score.")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("GET" if data is None else "POST", "/api/" + path, data,
                         {"Content-Type": "application/json"})
            with conn.getresponse() as reply:
                ok = 200 <= reply.status < 300
                raw = reply.read((limit if ok else 4096) + 1)
                if not ok:
                    try:
                        reason = json.loads(raw)["error"]
                    except (ValueError, KeyError, TypeError):
                        reason = reply.reason
                    if reply.status == 409 and path.endswith("/score"):
                        reason = "Install SheetSage2 in acemusic or supply an ABC score."
                    raise ValueError(f"acemusic HTTP {reply.status}: {str(reason)[:512]}")
                if len(raw) > limit:
                    raise ValueError("Oversized acemusic reply.")
                if binary:
                    return raw
                result = json.loads(raw)
                if not isinstance(result, dict):
                    raise ValueError("Invalid acemusic response.")
                return result
        except (OSError, http.client.HTTPException) as exc:
            raise ConnectionError(f"Lost acemusic at 127.0.0.1:{self.port}. Start the local service "
                                  "or check ACE_FLASH_SERVICE_PORT.") from exc
        finally:
            conn.close()

    def ready(self, node=None):
        identity = self.request("identity")
        version = identity.get("version")
        if identity.get("service") != "acemusic" or not isinstance(version, str) or not version:
            raise ValueError("Expected the official acemusic service on the configured port.")
        waiting = None
        while True:
            info = self.request("info")
            if info.get("readiness") not in ("warming", "ready"):
                raise ValueError(f"acemusic {version} is not ready ({info.get('readiness')}). Check the service.")
            if progress.interrupted():
                progress.translate_interrupt()
                raise InterruptedError("Cancelled while waiting for acemusic.")
            warming = info["readiness"] == "warming"
            if not (warming or info.get("busy") or info.get("queued") or info.get("running")):
                if waiting:
                    progress.ConsoleBar.shut()
                break
            if waiting is None:
                waiting = progress.NodeProgress(node)
            waiting.text("Warming up acemusic" if warming else "Waiting for acemusic to become idle")
            time.sleep(.5)
        return dict(version=version, **{k: info.get(k) for k in (
            "lm_backend", "flash_precision", "audio_backend", "audio_device")})


def decode_wav(raw, frames):
    """The service publishes stereo PCM24. Decode in blocks to bound temporary allocations."""
    import numpy as np

    with wave.open(io.BytesIO(raw)) as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) != (
                2, 3, RATE, frames) or not 0 < frames <= LIMIT:
            raise ValueError("Expected a complete 48 kHz stereo PCM24 WAV matching the session.")
        data = np.empty((2, frames), dtype="<f4")
        for start in range(0, frames, RATE):
            count = min(RATE, frames - start)
            chunk = stream.readframes(count)
            if len(chunk) != count * 6:
                raise ValueError("Truncated acemusic WAV.")
            words = np.zeros((count, 2, 4), dtype="u1")
            words[:, :, 1:] = np.frombuffer(chunk, "u1").reshape(count, 2, 3)
            data[:, start:start + count] = words.view("<i4")[:, :, 0].T / 2147483648.0
        return data


class Stream:
    """Track one owned session. Audio offsets are sample frames, never DiT frames."""

    def __init__(self, client, sid, node, duration):
        self.client = client
        self.sid = session_id(sid)
        self.path = "sessions/" + sid
        self.token = secrets.token_hex(16)
        self.node = node
        self.duration = duration
        self.started = time.monotonic()
        self.seq = self.end = self.samples = 0
        self.first = self.final = None
        self.status = "created"
        self.plan = self.abc = self.stage = ""
        self.metadata = {}
        self.fork = {}
        self.warnings = []
        self.bar = progress.NodeProgress(node, 100, "acemusic")
        self.last_notice = None

    def notify(self):
        now = time.monotonic()
        state = (self.status, self.stage, self.end)
        if self.last_notice and self.last_notice[0] == state and now - self.last_notice[1] < 2:
            return
        self.last_notice = (state, now)
        text = f"{self.status} {self.stage}  {self.end / RATE:.2f} s"
        self.bar.ratio(min(.99, self.end / RATE / (self.duration or 600)), text)
        if self.node is None:
            return
        try:
            from server import PromptServer

            server = PromptServer.instance
            if server.client_id:
                server.send_sync("ace_music_flash.stream", {
                    "node": str(self.node), "token": self.token, "end": self.end,
                    "status": self.status, "stage": self.stage,
                }, server.client_id)
        except Exception:
            LOG.debug("No live ACE preview client", exc_info=True)

    def consume(self, page):
        self.status = page["status"]
        if self.status not in ("created", "queued", "running", "pausing", "paused", "stopped", "failed", "complete"):
            raise ValueError("Unknown acemusic status.")
        for event in page["events"]:
            seq = event["seq"]
            if type(seq) is not int:
                raise ValueError("Invalid acemusic event number.")
            if seq <= self.seq:
                continue
            self.seq = seq
            kind = event["event"]
            if kind == "audio":
                start, end = event["start"], event["end"]
                if (event.get("sample_rate", RATE) != RATE or type(end) is not int or type(start) is not int
                        or not 0 <= start <= end <= LIMIT):
                    raise ValueError("Invalid acemusic PCM range.")
                self.end = max(self.end, end)
                if self.first is None and end:
                    self.first = time.monotonic() - self.started
            elif kind == "status" and event.get("status") == "complete":
                self.samples = event["samples"]
            elif kind == "fork":
                self.fork = {k: event[k] for k in ("source", "cut_frame", "seconds", "seed") if k in event}
            elif kind == "metadata":
                self.metadata = event["metadata"]
            elif kind == "plan":
                self.plan = event.get("text") or ""
            elif kind in ("abc", "abc_final"):
                self.abc = event["text"].rstrip().removesuffix("</abc>").rstrip()
            elif kind in ("lm_progress", "stage_end", "dit", "decoder"):
                self.stage = event.get("stage", kind)
            elif kind == "warning":
                self.warnings.append(str(event["message"]))
            elif kind == "error":
                raise ValueError(f"acemusic: {event['message']}")

    def stop(self):
        if self.status not in ("complete", "finishing", "stopped", "failed"):
            try:
                self.client.request(self.path + "/stop", {})
            except Exception:
                LOG.exception("Could not stop acemusic session %s", self.sid)

    def check_interrupt(self):
        if progress.interrupted():
            self.stop()
            progress.translate_interrupt()
            raise InterruptedError("acemusic interrupted")

    def follow(self):
        failures = 0
        while True:
            self.check_interrupt()
            try:
                if self.seq == 0 and self.client.request(self.path)["status"] in ("queued", "created"):
                    self.status = "queued"
                    self.notify()
                    time.sleep(.3)
                    continue
                page = self.client.request(f"{self.path}/events?since={self.seq}")
            except ConnectionError:
                failures += 1
                if failures > 3:
                    raise
                time.sleep(.25 * failures)
                continue
            failures = 0
            before = self.seq
            self.consume(page)
            if len(page["events"]) >= 256 and self.seq > before:
                continue
            if self.status in ("failed", "stopped"):
                raise ValueError(f"acemusic session {self.sid} {self.status}.")
            if self.status == "complete":
                break
            self.notify()
            time.sleep(.3)
        if type(self.samples) is not int or not 0 < self.samples <= LIMIT or self.samples != self.end:
            raise ValueError("Incomplete acemusic audio events or sample count.")
        self.check_interrupt()
        self.stage = "WAV"
        self.status = "finishing"
        self.notify()
        raw = self.read_audio("/wav", 6 * self.samples + 4096, 90)
        self.final = decode_wav(raw, self.samples)
        self.check_interrupt()
        return self.final

    def read_audio(self, suffix, size, timeout=5):
        """Retry only reads. Retrying a POST could accidentally start a second song."""
        for attempt in range(3):
            try:
                return self.client.request(self.path + suffix, limit=size, binary=True, timeout=timeout)
            except ConnectionError:
                if attempt == 2:
                    raise
                time.sleep(.2 * (attempt + 1))

    def pcm(self, start, end):
        import numpy as np

        if type(start) is not int or type(end) is not int or not 0 <= start < end <= min(self.end, start + WINDOW):
            raise ValueError("Invalid ACE preview range.")
        if self.final is not None:
            return self.final[:, start:end].T.tobytes()
        size = (end - start) * 8
        raw = self.read_audio(f"/pcm?start={start}&end={end}&mix=preview", size)
        if len(raw) != size or not np.isfinite(np.frombuffer(raw, "<f4")).all():
            raise ValueError("Invalid acemusic preview samples.")
        return raw


class Previews:
    """One running entry per job and only the latest finished tensor, shared with AUDIO."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = {}
        self.last = None

    def clear(self):
        with self.lock:
            self.last = None

    def begin(self, stream):
        with self.lock:
            self.active[stream.token] = stream

    def finish(self, stream, success):
        with self.lock:
            self.active.pop(stream.token, None)
            if success:
                self.last = stream
        stream.status = "complete" if success else "ended"
        stream.stage = ""
        stream.notify()
        if success:
            stream.bar.finish("acemusic complete")
        else:
            progress.ConsoleBar.shut()

    def handle(self, body):
        if not isinstance(body, dict) or not isinstance(body.get("token"), str):
            raise ValueError("Missing ACE stream token.")
        token, action = body["token"], body.get("action")
        with self.lock:
            stream = self.active.get(token)
            if action == "pcm" and self.last and self.last.token == token:
                stream = self.last
        if not stream:
            raise ValueError("This preview expired. Use the AUDIO output or Saved songs.")
        if action == "pcm":
            return stream.pcm(body["start"], body["end"])
        if (action, stream.status) not in (("pause", "running"), ("resume", "paused")):
            raise ValueError("That control is unavailable for this session.")
        stream.client.request(stream.path + "/" + action, {})


PREVIEWS = Previews()


def start(client, mode, caption, lyrics, duration, seed, score_abc, song_key, seconds, abc,
          retake_duration=0., version=""):
    request = dict(caption=caption.strip(), lyrics=lyrics, seed=seed, streaming=True, abc=abc)
    if duration:
        request["duration"] = duration
    if mode not in MODES or not math.isfinite(duration) or not 0 <= duration <= 600:
        raise ValueError("Invalid service mode or duration.")
    parent = ""
    if mode != "generate":
        if not song_key:
            raise ValueError("Choose a saved acemusic song with Saved songs first.")
        saved = songs.read(song_key, audio=False)
        if saved["origin"] != "acemusic":
            raise ValueError("Choose an original acemusic session. Local edits and imports have no generation state.")
        parent = session_id(saved["info"].get("session_id"))
        path = "sessions/" + parent
        source = client.request(path)
        if source.get("status") != "complete" or source.get("id") != parent:
            raise ValueError("Only completed service songs can be used as a source.")
        if mode == "cover":
            request["score"] = client.request(path + "/score", {}, timeout=180)["abc"]
        else:
            body = {"seed": seed}
            if mode == "retake audio":
                if not 0 <= seconds < saved["seconds"]:
                    raise ValueError("Choose a point before the end of the source song.")
                body["seconds"] = seconds
                if retake_duration != 0:
                    if not .08 <= retake_duration <= 600 or retake_duration <= seconds:
                        raise ValueError("retake_duration must be 0 to inherit, or 0.08 to 600 seconds "
                                         "and longer than the retained audio.")
                    release = re.match(r"^v?(\d+)\.(\d+)\.(\d+)", version)
                    if release and tuple(map(int, release.groups())) < (0, 3, 4):
                        raise ValueError("Changing retake_duration requires acemusic 0.3.4 or newer. "
                                         "Set it to 0 to inherit the original settings.")
                    if source.get("options", {}).get("abc", bool(saved["info"].get("score_abc"))):
                        raise ValueError("Set retake_duration to 0 or choose a source generated with abc off. "
                                         "Changing abc on this retake cannot remove the source score.")
                    body.update(duration=retake_duration, max_duration=retake_duration)
            else:
                if not score_abc.strip() or not saved["info"]["score_abc"].startswith(score_abc):
                    raise ValueError("Supply the exact opening bars of the source ABC, including the header.")
                body["abc_prefix"] = score_abc
            return client.request(path + "/retake", body, timeout=30), parent
    elif score_abc.strip():
        request["score"] = score_abc
    if not request["caption"]:
        raise ValueError("Enter a caption for acemusic.")
    return client.request("sessions", request, timeout=30), parent


class Service:
    CATEGORY = CATEGORY
    FUNCTION = "render"
    RETURN_TYPES = ("AUDIO", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("audio", "generation_info", "score_abc", "song_key", "session_id")
    DESCRIPTION = ("Requires the separate official acemusic service on this computer. Listen during generation. "
                   "Retakes inherit the source song and replace the ending. The service keeps its own library.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mode": (MODES,),
            "caption": ("STRING", {"multiline": True, "default": "Warm jazz piano, brushed drums"}),
            "lyrics": ("STRING", {"multiline": True, "default": ""}),
            "duration": ("FLOAT", {"default": 30., "min": 0., "max": 600., "step": .08,
                                    "tooltip": "Seconds for generation or cover. 0 lets the service decide."}),
            "seed": ("INT", {"default": 7, "min": 0, "max": MAX_SEED, "control_after_generate": True}),
            "abc": ("BOOLEAN", {"default": True, "tooltip": "Write a score before generating music."}),
            "save_song": ("BOOLEAN", {"default": True, "tooltip": "Also keep the final WAV in local Saved songs."}),
            "seconds": ("FLOAT", {"default": 8., "min": 0., "max": 600., "step": .08,
                                  "tooltip": "Retake audio from this time to the end."}),
        }, "optional": {
            "song_key": ("STRING", {"default": "", "tooltip": "Local Saved songs key for a retake or cover."}),
            "score_abc": ("STRING", {"multiline": True, "default": "", "tooltip":
                "Optional score for generation. For retake score, keep the exact prefix through a bar line."}),
            "retake_duration": ("FLOAT", {"default": 0., "min": 0., "max": 600., "step": .08, "tooltip":
                "Retake audio only. 0 inherits the original settings. Otherwise set the total target and "
                "limit in seconds, including the part kept. Requires acemusic 0.3.4+ and a source made with abc off."}),
        }, "hidden": {"unique_id": "UNIQUE_ID"}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def render(self, mode, caption, lyrics, duration, seed, abc=True, save_song=True,
               seconds=8., song_key="", score_abc="", unique_id=None, retake_duration=0.):
        import torch

        client = Client()
        backend = client.ready(unique_id)
        reply, parent = start(client, mode, caption, lyrics, duration, seed, score_abc, song_key, seconds, abc,
                              retake_duration, backend["version"])
        opts = reply["options"]
        stream = Stream(client, reply["id"], unique_id, opts.get("duration") or 0)
        if stream.sid == parent:
            raise ValueError("Expected a new acemusic session.")
        success = False
        PREVIEWS.begin(stream)
        try:
            if mode == "retake audio" and retake_duration and opts.get("duration") != retake_duration:
                stream.warnings.append("acemusic did not confirm the requested retake duration. "
                                       "Check the service version and the source score.")
            try:
                data = stream.follow()
            except InterruptedError:
                raise
            except Exception:
                stream.stop()
                raise
            if mode.startswith("retake") and stream.fork.get("source") != parent:
                raise ValueError("Unexpected acemusic retake source.")
            if mode == "retake audio" and not 0 <= stream.fork.get("seconds", -1) <= seconds + 1e-6:
                raise ValueError("Missing acemusic retake boundary.")
            if not stream.plan and stream.metadata:
                import yaml

                stream.plan = yaml.safe_dump(stream.metadata, allow_unicode=True, sort_keys=False)
            info = dict(format="ace-flash-info/1", backend_requested="service", backend_used="service",
                        service=backend, session_id=stream.sid, parent_session_id=parent, mode=mode,
                        model_name="acemusic", caption=opts["caption"], lyrics=opts.get("lyrics", ""),
                        score_abc=stream.abc, plan_yaml=stream.plan, metadata=stream.metadata,
                        lm_seed=opts["seed"], sampler_seed=opts["seed"], steps=opts["steps"],
                        sampler=opts.get("sampler"), duration=stream.samples / RATE, samples=stream.samples,
                        fork=stream.fork, requested_seconds=seconds if mode == "retake audio" else None,
                        warnings=stream.warnings, first_pcm_seconds=stream.first,
                        render_seconds=time.monotonic() - stream.started)
            if mode == "retake audio" and retake_duration:
                info["requested_retake_duration"] = retake_duration
            key = ""
            if save_song:
                try:
                    key = songs.save(data, RATE, info, "acemusic", song_key if parent else "")
                except Exception as error:
                    LOG.warning("Could not save acemusic session %s locally", stream.sid, exc_info=True)
                    stream.warnings.append(f"Saved songs could not keep this audio. {error}")
            if stream.warnings:
                progress.announce(unique_id, [("warn", w) for w in stream.warnings])
            audio = {"sample_rate": RATE, "waveform": torch.from_numpy(data).unsqueeze(0)}
            text = json.dumps(dict(info, song_key=key), ensure_ascii=False, allow_nan=False)
            success = True
            return {"ui": {"ace_service": [dict(key=key, id=stream.sid, seconds=info["duration"])]},
                    "result": (audio, text, stream.abc, key, stream.sid)}
        finally:
            PREVIEWS.finish(stream, success)
