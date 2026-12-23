"""Exercise the acemusic protocol without installing it or using a GPU."""

import io
import json
import wave

import pytest

from ace_music_flash import nodes, paths, service as s, songs

SID = "a" * 32
CHILD = "b" * 32


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "user_dir", lambda: str(tmp_path))
    monkeypatch.setattr(s, "PREVIEWS", s.Previews())
    monkeypatch.setenv("ACE_FLASH_CONSOLE_PROGRESS", "0")
    monkeypatch.setattr(s.time, "sleep", lambda _: None)
    monkeypatch.setattr(s.progress, "interrupted", lambda: False)


class Client:
    def __init__(self, *pages):
        self.pages = iter(pages)
        self.calls = []

    def request(self, path, body=None, **kw):
        self.calls.append((path, body))
        value = next(self.pages)
        if isinstance(value, Exception):
            raise value
        return value


def wav(frames):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as file:
        file.setparams((2, 3, 48000, frames, "NONE", ""))
        file.writeframes(b"\0\0\x80\0\0\x40" * frames)
    return buf.getvalue()


def complete(end):
    return dict(status="complete", events=[
        dict(event="audio", seq=260, start=0, end=end, sample_rate=48000),
        dict(event="status", seq=261, samples=end, status="complete")])


def test_service_is_explicit(monkeypatch):
    monkeypatch.setattr(s.Client, "request", lambda *args: pytest.fail("unexpected request"))
    for cls in nodes.NODES:
        cls.INPUT_TYPES()
    assert "service" not in nodes.Options.INPUT_TYPES()["required"]["backend"][0]
    assert nodes.Service.INPUT_TYPES()["required"]["mode"][0] == s.MODES


def test_wait_and_identity(local, monkeypatch):
    client = s.Client()
    fake = Client(dict(service="other", version="1"), dict(service="acemusic", version="1"),
                  dict(readiness="cold"), dict(service="acemusic", version="1"),
                  dict(readiness="warming"), dict(readiness="ready", busy=True), dict(readiness="ready"))
    monkeypatch.setattr(client, "request", fake.request)
    with pytest.raises(ValueError, match="official"):
        client.ready()
    with pytest.raises(ValueError, match="cold"):
        client.ready()
    assert client.ready()["version"] == "1"
    assert [c[0] for c in fake.calls] == ["identity", "identity", "info", "identity", "info", "info", "info"]


def test_paging_reconnect_and_completion(local):
    pytest.importorskip("numpy")
    page = dict(status="complete", events=[dict(event="dit", seq=i, end=768) for i in range(1, 257)])
    last = complete(24)
    last["events"][:0] = [dict(event="error", seq=256), dict(event="plan", seq=257),
                          dict(event="abc_final", text="K:C\nC|\n</abc>", seq=258)]
    cl = Client(dict(status="queued"), dict(status="running"), page, ConnectionError(), last, ConnectionError(), wav(24))
    stream = s.Stream(cl, SID, None, 1)
    data = stream.follow()
    assert data.shape == (2, 24) and data[:, 0].tolist() == [-1., .5]
    assert stream.abc == "K:C\nC|"
    assert [p.split("/")[-1] for p, _ in cl.calls][-5:] == [
        "events?since=0", "events?since=256", "events?since=256", "wav", "wav"]
    assert stream.pcm(3, 7) == data[:, 3:7].T.tobytes()


def test_preview_is_bounded_and_scoped(local):
    pytest.importorskip("numpy")
    cl = Client({}, {}, b"\0" * 80, b"")
    stream = s.Stream(cl, SID, None, 64)
    stream.status = "running"
    stream.end = s.WINDOW * 2
    previews = s.PREVIEWS
    previews.begin(stream)
    with pytest.raises(ValueError):
        previews.handle(dict(token=SID, action="pause"))
    for action, status in [("pause", "running"), ("resume", "paused")]:
        stream.status = status
        previews.handle(dict(token=stream.token, action=action))
    assert cl.calls == [(f"sessions/{SID}/{op}", {}) for op in ("pause", "resume")]
    for a, b in [(0, s.WINDOW + 1), (-1, 4), (0, 0), (stream.end, stream.end + 1), (False, 1)]:
        with pytest.raises(ValueError):
            stream.pcm(a, b)
    assert len(previews.handle(dict(action="pcm", token=stream.token, start=0, end=10))) == 80
    with pytest.raises(ValueError, match="samples"):
        stream.pcm(10, 20)
    previews.finish(stream, False)
    with pytest.raises(ValueError, match="expired"):
        previews.handle(dict(token=stream.token, action="resume"))


def test_interrupt_stops_only_child(local, monkeypatch):
    cl = Client({})
    stream = s.Stream(cl, CHILD, None, 30)
    monkeypatch.setattr(s.progress, "interrupted", lambda: True)
    monkeypatch.setattr(s.progress, "translate_interrupt", lambda: None)
    with pytest.raises(InterruptedError):
        stream.follow()
    assert cl.calls == [(f"sessions/{CHILD}/stop", {})]


def test_wrong_samples_and_error(local):
    page = complete(24)
    page["events"][-1]["samples"] = 25
    with pytest.raises(ValueError, match="Incomplete"):
        s.Stream(Client({"status": "running"}, page), SID, None, 1).follow()
    with pytest.raises(ValueError, match="failed worker"):
        s.Stream(Client(), SID, None, 1).consume(
            dict(status="failed", events=[dict(event="error", seq=1, message="failed worker")]))
    with pytest.raises(ConnectionError):
        s.Stream(Client(*[ConnectionError()] * 4), SID, None, 1).follow()


@pytest.mark.parametrize("mode", ["retake audio", "retake score", "cover"])
def test_source_and_fork(local, monkeypatch, mode):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    score = "X:1\nK:C\nC|D|"
    source = songs.save(np.zeros((2, 4800), dtype="<f4"), s.RATE,
                        dict(session_id=SID, score_abc=score), "acemusic", timeline=([], []))
    reply = dict(id=CHILD, options=dict(seed=42, steps=15, caption="new"))
    page = complete(4800)
    if mode.startswith("retake"):
        page["events"].insert(0, dict(seq=1, event="fork", source=SID, seconds=.08))
    responses = [dict(id=SID, status="complete")]
    if mode == "cover":
        responses.append(dict(abc=score))
    cl = Client(*responses, reply, dict(status="running"), page, wav(4800))
    cl.ready = lambda node: dict(version="0.1.2")
    monkeypatch.setattr(s, "Client", lambda: cl)
    out = s.Service().render(mode, "new", "", .1, 42, seconds=.09,
                             song_key=source, score_abc=score[:-2])["result"]
    assert out[4] == CHILD and songs.read(out[3], False)["family"] == source
    assert nodes.GenerationInfo().parse(out[1])[1] == 42
    assert json.loads(out[1])["parent_session_id"] == SID
    if mode == "cover":
        assert cl.calls[1] == (f"sessions/{SID}/score", {})
        assert cl.calls[2][1]["score"] == score
    else:
        body = {"seconds": .09} if mode == "retake audio" else {"abc_prefix": score[:-2]}
        assert cl.calls[1] == (f"sessions/{SID}/retake", dict(seed=42, **body))


@pytest.mark.parametrize("target", [12., 48.])
def test_audio_duration_replaces_source_limit_only_on_request(local, monkeypatch, target):
    source = dict(id=SID, status="complete", options=dict(abc=False, duration=30, max_duration=30))
    monkeypatch.setattr(songs, "read", lambda *a, **k: dict(
        origin="acemusic", seconds=30, info=dict(session_id=SID)))
    client = Client(source, dict(id=CHILD))
    result, parent = s.start(client, "retake audio", "", "", 60, 42, "", SID * 2, 8, True, target, "0.3.4")
    assert parent == SID and result["id"] == CHILD
    assert client.calls[-1] == (f"sessions/{SID}/retake",
                                dict(seed=42, seconds=8, duration=target, max_duration=target))
    assert source["options"]["duration"] == 30
    assert list(s.Service.INPUT_TYPES()["optional"]) == ["song_key", "score_abc", "retake_duration"]
    assert s.Service.INPUT_TYPES()["optional"]["retake_duration"][1]["default"] == 0


@pytest.mark.parametrize("target,version,abc,reason", [
    (-1, "0.3.4", False, "retake_duration"), (8, "0.3.4", False, "retake_duration"),
    (601, "0.3.4", False, "retake_duration"), (float("nan"), "0.3.4", False, "retake_duration"),
    (20, "v0.3.3", False, "0.3.4"), (20, "0.3.4", True, "abc off"),
])
def test_retake_duration_rejected_before_branch(local, monkeypatch, target, version, abc, reason):
    monkeypatch.setattr(songs, "read", lambda *a, **k: dict(
        origin="acemusic", seconds=30, info=dict(session_id=SID)))
    client = Client(dict(id=SID, status="complete", options={"abc": abc}))
    with pytest.raises(ValueError, match=reason):
        s.start(client, "retake audio", "", "", 30, 42, "", SID * 2, 8, False, target, version)
    assert client.calls == [(f"sessions/{SID}", None)]


@pytest.mark.parametrize("accepted", [False, True])
def test_retake_reports_requested_and_actual_duration(local, monkeypatch, accepted):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    source = songs.save(np.zeros((2, 9600), dtype="<f4"), s.RATE,
                        dict(session_id=SID), "acemusic", timeline=([], []))
    opts = dict(seed=42, steps=15, caption="Piano", duration=.32 if accepted else .2)
    page = complete(9600)
    page["events"].insert(0, dict(seq=1, event="fork", source=SID, seconds=.08))
    client = Client(dict(id=SID, status="complete", options={"abc": False}),
                    dict(id=CHILD, options=opts), dict(status="running"), page, wav(9600))
    client.ready = lambda node: dict(version="0.3.4")
    monkeypatch.setattr(s, "Client", lambda: client)
    result = s.Service().render("retake audio", "", "", 30, 42, seconds=.09,
                                song_key=source, retake_duration=.32)["result"]
    info = json.loads(result[1])
    assert info["requested_retake_duration"] == .32 and info["duration"] == .2
    assert info["fork"]["seconds"] == .08 and bool(info["warnings"]) != accepted
    assert songs.read(result[3], False)["info"]["requested_retake_duration"] == .32


def test_import_is_not_a_session(local, monkeypatch):
    monkeypatch.setattr(songs, "read", lambda *a, **k: dict(origin="Edit Track", info=dict(session_id=SID)))
    with pytest.raises(ValueError, match="Local edits"):
        s.start(Client(), "retake audio", "", "", 3, 1, "", SID * 2, 1, True)


def test_identical_audio_with_different_cursors(local):
    np = pytest.importorskip("numpy")
    data = np.zeros((2, 80), dtype="<f4")
    first = songs.save(data, s.RATE, dict(session_id=SID), "acemusic")
    other = songs.save(data, s.RATE, dict(session_id=CHILD), "acemusic", first)
    assert first != other
    assert songs.save(data, s.RATE, dict(session_id=CHILD), "acemusic", first) == other
    assert songs.read(other)[0]["info"]["session_id"] == CHILD
    assert songs.read(first)[0]["info"]["session_id"] == SID


def test_full_library_keeps_finished_service_audio(local, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(songs, "DISK_BYTES", 1)
    reply = dict(id=SID, options=dict(seed=42, steps=15, caption="test"))
    client = Client(reply, dict(status="running"), complete(4800), wav(4800))
    client.ready = lambda node: dict(version="test")
    monkeypatch.setattr(s, "Client", lambda: client)
    notices = []
    monkeypatch.setattr(s.progress, "announce", lambda node, entries: notices.extend(entries))
    result = s.Service().render("generate", "music", "", .1, 42)
    audio, info, _, key, session = result["result"]
    assert session == SID and key == result["ui"]["ace_service"][0]["key"] == ""
    assert not songs.listing() and audio["sample_rate"] == 48000
    assert audio["waveform"].shape == (1, 2, 4800)
    assert audio["waveform"][0, :, 0].tolist() == [-1., .5]
    assert s.PREVIEWS.last.status == "complete"
    assert notices[0][0] == "warn" and "full" in notices[0][1]
    assert json.loads(info)["warnings"] == [notices[0][1]]
    assert client.calls[-1] == (f"sessions/{SID}/wav", None)
