"""Source-clock word edits are available even without a saved Flash plan."""

import hashlib
import json

import pytest

from ace_music_flash import edit_track, retakes, word_edit as word


def selection(**changes):
    item = dict(op="replace_word", before="I can sing", after="I will sing", start=1.0, end=3.0)
    item.update(changes)
    return item


def parse(*items):
    return edit_track.parse(json.dumps(dict(song="key", items=items)), "key", 44100, 441000)


def test_replace_is_one_local_operation():
    item, level = parse(selection(), dict(op="gain", start=3, end=4, db=-1))
    assert item["score"] and item["lead_ms"] == 400
    assert word.position(item["before"], item["after"]) == 1
    assert level["db"] == -1
    assert parse(selection(score=False, lead_ms=0, context="[Verse]\nI can sing"))[0]["score"] is False
    with pytest.raises(ValueError):
        parse(level, item)
    with pytest.raises(ValueError):
        parse(item, item)


@pytest.mark.parametrize("changes", [
    {"after": "I CAN sing!"}, {"after": "I will dance"}, {"before": "I sing"},
    {"before": "sing", "after": "dance"}, {"before": "I\ncan sing"}, {"start": 2.5},
    {"lead_ms": -1}, {"lead_ms": True}, {"lead_ms": 601}, {"score": "false"},
    {"context": "Wrong words"}, {"context": "I can sing\nI can sing"}, {"caption": None},
])
def test_malformed_replacements_rejected_before_model_load(changes):
    with pytest.raises(ValueError):
        parse(selection(**changes))


def test_guard_original_and_replacement_onsets():
    def frames(a, b):
        return a * 48, b * 48

    line = frames(20800, 24760)
    original = frames(21760, 23040)
    assert word.token_span(line, original) == (520, 619, 535, 573)
    assert word.token_span(line, frames(20900, 24760)) == (520, 619, 520, 619)
    assert word.bounds(line, original, frames(21600, 23040), 400) == frames(21360, 22960)
    assert word.bounds(line, original, frames(21200, 23040), 400) == frames(21240, 22960)
    assert word.bounds(line, original, frames(21200, 23040), 0) == frames(21760, 22960)
    assert word.bounds(line, original, None, 400) == frames(21360, 22960)
    assert word.bounds(line, frames(20900, 24760), None, 600) == line


def test_repeated_line_uses_timing_and_discards_stale_codes():
    meta = dict(info=dict(lyrics="[Verse]\nI can sing\nI can sing", audio_codes=[1], code_count=1),
                words=[[i, i + 0.9, w] for i, w in enumerate("I can sing I can sing".split())], bars=[])
    info, (_, words) = word.updated(meta, selection(start=3, end=6), 7, 1)
    assert info["lyrics"] == "[Verse]\nI can sing\nI will sing"
    assert words[4] == [4, 4.9, "will"] and words[1][2] == "can"
    assert not retakes.available(dict(info=info)) and "audio_codes" not in info
    assert meta["words"][4][2] == "can" and meta["info"]["audio_codes"] == [1]


@pytest.mark.parametrize("rate,channels", [(44100, 1), (48000, 2), (8000, 2)])
def test_mix_preserves_every_other_sample(rate, channels):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    source = torch.full((channels, rate * 32), 0.25).numpy()
    clip, offset, line = word.window(source, rate, selection(start=29, end=31))
    assert offset == rate * 2 and clip.shape == (2, 30 * word.RATE)
    assert line == (27 * word.RATE, 29 * word.RATE)
    out, gap, l, h = word.mix(source, rate, offset, clip, -clip, line)
    assert (l, h) == (29 * rate, 31 * rate)
    assert out.shape == source.shape and gap < 0.1
    assert (source[:, :l] == out[:, :l]).all() and (source[:, h:] == out[:, h:]).all()
    assert out[:, l+rate].max() < -0.2 and source.min() == 0.25


def test_only_pinned_weights_are_accepted(tmp_path, monkeypatch):
    model = word.WORD_TOKENIZER
    monkeypatch.setattr(word.paths, "sheetsage_roots", lambda: [tmp_path])
    monkeypatch.setattr(word.paths, "audio_encoders_root", lambda: tmp_path)
    monkeypatch.setattr(word, "check", lambda: None)
    with pytest.raises(FileNotFoundError):
        word.weights(model, {"download": "off"}, None)
    path = tmp_path / model[1]
    path.write_bytes(b"partial")
    with pytest.raises(ValueError, match="SHA-256"):
        word.weights(model, {"download": "auto"}, None)
    assert path.read_bytes() == b"partial"
    monkeypatch.setitem(word.AUX_DIGESTS, model, hashlib.sha256(b"partial").hexdigest())
    assert word.weights(model, {"download": "off"}, None) == path


def test_collapsed_word_cannot_borrow_the_next_onset():
    class Times(list):
        lost = ()

    line = (0, 7 * word.RATE)
    lost = Times([("keep", 0, 2), ("me", 6.24, 6.24), ("here", 6.32, 6.6)])
    repaired = Times([("keep", 0, 2), ("me", 6.16, 6.24), ("here", 6.32, 6.6)])
    repaired.lost = (0, 1, 0)
    good = [("keep", 0, 2), ("me", 4, 4.8), ("here", 6.32, 6.6)]
    assert word.consensus([(0, lost), (0, repaired), (0, good)], line, 1, 2) is None
    assert word.consensus([(0, lost)] * 3, line, 1, 3) is None
    assert word.consensus([(0, good), (0, list(repaired))], line, 1, 2) is None


def test_timing_keeps_coherent_passes_on_the_local_clock():
    line = (word.RATE, 7 * word.RATE)
    wrong = [("keep", 0, 1), ("me", 1, 1.4), ("here", 1.6, 2)]
    good = [("keep", 0, 2), ("me", 3, 3.8), ("here", 5, 5.6)]
    reads = [(word.RATE, wrong), (word.RATE, good), (word.RATE - 3840, good)]
    span, times = word.consensus(reads, line, 1, 2)
    assert span == (4 * word.RATE - 1920, 6 * word.RATE - 1920)
    assert times[1] == ("me", 4, 4.8)
    assert word.consensus(reads, line, 2, 3)[0][1] == line[1]


def test_recovered_word_unblocks_stale_neighbour_without_touching_source():
    words = [[0, 1, "intro"], [1, 6.2, "keep"], [6.2, 6.24, "me"], [6.24, 7, "here"], [7, 8, "outro"]]
    meta = dict(words=words, seconds=8, info=dict(lyrics="intro\nkeep me here\noutro"))
    item = dict(start=1, end=7, line_index=1, before="keep me here", after="keep MINO here", change=(1, 2, 2))
    times = [("keep", 1, 2), ("me", 3, 3.8), ("here", 5, 5.6)]
    span = (3 * word.RATE, 5 * word.RATE)
    fixed = word.repair_cues(meta, item, 1, span, times, 1, 2)
    cues = word.phrase_cues(fixed, item, word.RATE, span, [("MINO", 3, 3.7)])
    assert cues[2] == [4, 4.7, "MINO"]
    assert cues[1][1] == 3 and cues[3][0] == 6
    assert cues[0] == words[0] and cues[-1] == words[-1]
    assert meta["words"][1][1] == 6.2 and meta["words"][2][2] == "me"


def test_isolated_voice_only_when_needed(monkeypatch):
    torch = pytest.importorskip("torch")
    from ace_music_flash import generation, vocals_only

    monkeypatch.setattr(generation, "stage", lambda *args: None)
    source = torch.ones(2, 48000)
    opts = {"download": "off"}
    expected = ((24000, 48000), [("keep", 0, .5), ("me", .5, 1)])
    calls = []

    def separate(audio, settings, uid, progress, path):
        assert path == "installed" and settings == opts
        assert torch.equal(audio["waveform"][0], source)
        calls.append(path)
        return dict(waveform=-source[None])

    monkeypatch.setattr(word.download, "ensure_vocals", lambda settings, progress: "installed")
    monkeypatch.setattr(vocals_only, "voice_of", separate)
    monkeypatch.setattr(word, "timing", lambda audio, *args: expected if audio[0, 0] < 0 else None)
    args = ((0, 48000), "keep me", 1, opts, "cpu", None, 2)
    assert word.locate(-source, *args) == expected and not calls
    assert word.locate(source, *args) == expected and calls == ["installed"]
    monkeypatch.setattr(word, "timing", lambda *args: expected)
    assert word.locate(source, *args, verify_vocals=True) == expected
    assert calls == ["installed", "installed"]
    monkeypatch.setattr(word, "timing", lambda *args: None)
    with pytest.raises(ValueError, match="reliably"):
        word.locate(source, *args)
