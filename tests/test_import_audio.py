"""Import Audio contract and library safety. No model downloads."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ace_music_flash import import_audio as imp, nodes, notation, retakes, songs
from ace_music_flash.edit_track import EditTrack


def test_import_workflow():
    assert nodes.NODE_CLASS_MAPPINGS["AceFlashImportAudio"] is imp.ImportAudio
    ports = imp.ImportAudio.INPUT_TYPES()
    assert list(ports["required"]) == ["audio"]
    assert list(ports["optional"]) == ["options", "score_abc", "style", "lyrics"]
    assert ports["optional"]["score_abc"][1]["forceInput"]
    assert imp.ImportAudio.RETURN_TYPES == ("AUDIO",)
    path = Path(__file__).parents[1] / "example_workflows" / "13 - Import audio.json"
    graph = json.loads(path.read_text(encoding="utf8"))
    by_id = {node["id"]: node for node in graph["nodes"]}
    wiring = {(by_id[end]["type"], by_id[end]["inputs"][slot]["name"]): (by_id[start]["type"], output)
              for _, start, output, end, slot, _ in graph["links"]}
    assert wiring["AceFlashImportAudio", "audio"] == ("LoadAudio", 0)
    assert wiring["AceFlashImportAudio", "score_abc"] == ("AceFlashTranscribe", 0)
    assert wiring["AceFlashImportAudio", "lyrics"] == ("AceFlashTranscribe", 1)
    assert wiring["AceFlashEditTrack", "audio"] == ("AceFlashImportAudio", 0)


@pytest.mark.parametrize("count", [25, 749, 750, 751, 1349, 1350, 1351, 15000])
def test_window_coverage(count):
    stop = 0
    for start, left, right in imp.windows(count):
        assert left == stop
        assert start <= left < right <= start + 750
        stop = right
    assert stop == count and start == max(0, count - 750)


@pytest.fixture
def recording(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    pytest.importorskip("yaml")
    monkeypatch.setattr(songs.paths, "user_dir", lambda: tmp_path)
    file = tmp_path / "flash.safetensors"
    file.touch()
    monkeypatch.setattr(imp.checkpoints, "resolve", lambda *args: (file.name, file))
    monkeypatch.setattr(imp, "music_codes", lambda wave, *_: list(range(wave.shape[-1] // 1920)))
    return dict(waveform=torch.full((1, 2, 96000), 0.125), sample_rate=48000)


def test_upgrade_reuse_and_protect(recording, monkeypatch):
    import torch

    original = EditTrack().edit(audio=recording)["ui"]["ace_track"][0]["source"]
    songs.update(original, note="keep")
    args = dict(score_abc=notation.blank(1, 120), style="English pop", lyrics="One two")
    run = imp.ImportAudio().import_audio
    out, = run(recording, **args)
    assert torch.equal(out["waveform"], recording["waveform"])
    meta = songs.read(original, audio=False)
    assert retakes.available(meta) and meta["origin"] == songs.IMPORT
    assert len(meta["bars"]) == 1 and meta["info"]["code_count"] == 50
    request, _, _, _ = retakes.recipe(meta, dict(op="words", start=0, end=2, lyrics="One three"),
                                      45, SimpleNamespace(opts={}))
    assert request["lyrics"] == "One three" and request["score_abc"] == args["score_abc"].strip()
    monkeypatch.setattr(imp, "music_codes", lambda *_: pytest.fail("unnecessary encoding"))
    run(recording, options={"download": "off"}, **args)
    for change in (dict(lyrics="Other"), dict(style="Blues"), dict(score_abc=""), dict(options={"steps": 7})):
        with pytest.raises(ValueError, match="different settings"):
            run(recording, **{**args, **change})
    assert songs.read(original, audio=False) == meta
    assert [row["note"] for row in songs.listing()] == ["keep"]


def test_failed_encoding_and_generated_collision(recording, monkeypatch):
    def fail(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(imp, "music_codes", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        imp.ImportAudio().import_audio(recording)
    assert not songs.listing()
    key = songs.save(*songs.samples(recording), {"caption": "keep"}, "Generate Song")
    with pytest.raises(ValueError, match="different settings"):
        imp.ImportAudio().import_audio(recording)
    assert songs.read(key, audio=False)["info"] == {"caption": "keep"}


def test_existing_take_can_gain_codes_for_same_edit(recording):
    data, rate = songs.samples(recording)
    parent = songs.save(data, rate, {}, "Imported audio")
    take = data * 0.5
    edit = [dict(op="replace_word", start=0, end=2)]
    key = songs.save(take, rate, {"lm_seed": 1}, "Edit Track", parent, operations=edit)
    songs.update(key, note="favourite")
    imp.ImportAudio().import_audio(recording)
    info = dict(songs.read(parent, audio=False)["info"], lm_seed=1)
    songs.save(take, rate, info, "Edit Track", parent, operations=[dict(edit[0], end=1)])
    assert not retakes.available(songs.read(key, audio=False))
    songs.save(take, rate, info, "Edit Track", parent, operations=edit)
    assert retakes.available(songs.read(key, audio=False))
    assert next(row for row in songs.listing() if row["id"] == key)["note"] == "favourite"


def test_reencode_changed_windows_only(monkeypatch):
    torch = pytest.importorskip("torch")
    tensors = pytest.importorskip("safetensors.torch")
    from ace_music_flash import word_edit, word_tokens

    calls = []

    def encode(chunk, *args, **kwargs):
        assert chunk.shape == (2, 750 * 1920)
        calls.append(True)
        return [7] * 750

    monkeypatch.setattr(word_edit, "weights", lambda *args: "test")
    monkeypatch.setattr(word_tokens, "encode_window", encode)
    monkeypatch.setattr(tensors, "load_file", lambda *_: {})
    wave = torch.zeros(1).expand(2, 1350 * 1920)
    progress = SimpleNamespace(ratio=lambda *args: None)
    result = imp.music_codes(wave, {"low_vram": True}, progress, [2] * 1350, (0, 1920))
    assert len(calls) == 1 and result == [7] * 675 + [2] * 675


def test_mono_resample_and_padding(recording):
    import torch
    pytest.importorskip("torchaudio")

    mono = recording["waveform"][:, :1, :44101]
    wave = imp.recording(dict(waveform=mono, sample_rate=44100))
    assert wave.shape == (2, 49920) and torch.equal(wave[0], wave[1])
    assert not wave[:, 48002:].any()
    with pytest.raises(ValueError, match="one second"):
        imp.recording(dict(recording, waveform=mono))
    with pytest.raises(ValueError, match="non-silent"):
        imp.recording(dict(recording, waveform=recording["waveform"] * 0))


def test_grid_upgrades_only_the_same_recording(recording):
    from ace_music_flash import edit_track, transcribe

    abc = notation.blank(1, 120)
    node = imp.ImportAudio()
    node.import_audio(recording, score_abc=abc, lyrics="One two")
    key = songs.digest(*songs.samples(recording))
    songs.update(key, note="keep")
    score = transcribe.RecordingScore(abc)
    score.recording = "unrelated"
    score.auto_lyrics = "One two"
    score.language = "English"
    score.beats = [[t, i + 1, 4, 4] for i, t in enumerate([0.13, 0.51, 0.94, 1.47])] + [[2, 1, 4, 4]]
    node.import_audio(recording, score_abc=score, lyrics="One two")
    assert songs.read(key, False)["bars"][0][0] == 0
    score.recording = transcribe.track_of(recording)["mark"]
    score.auto_lyrics = "Unexpected new transcription"
    node.import_audio(recording, score_abc=score, lyrics=score.auto_lyrics)
    assert songs.listing()[0]["note"] == "keep"
    meta = songs.read(key, False)
    assert meta["info"]["lyrics"] == "One two" and meta["info"]["source_language"] == "English"
    assert meta["bars"][0][0] == 0.13 and meta["bars"][0][5] == [0.13, 0.51, 0.94, 1.47]
    _, (grid, _) = edit_track.apply(songs.samples(recording)[0], 48000, [dict(op="cut", start=0, end=0.1)],
                                   meta["bars"], [])
    assert grid[0][5] == pytest.approx([0.03, 0.41, 0.84, 1.37])
    with pytest.raises(ValueError, match="different settings"):
        node.import_audio(recording, score_abc=score, lyrics="Manual change")
