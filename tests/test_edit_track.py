"""Library and timeline regressions using short generated buffers."""

import io
import json
from pathlib import Path
import shutil
import subprocess
import wave

import pytest

from ace_music_flash import edit_track, nodes, paths, songs


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "user_dir", lambda: str(tmp_path))
    monkeypatch.setattr(songs, "SOUNDS", songs.collections.OrderedDict())
    return tmp_path


@pytest.fixture
def audio(library):
    torch = pytest.importorskip("torch")
    return dict(sample_rate=8000, waveform=torch.linspace(-0.9, 0.9, 32000).reshape(1, 2, 16000))


def test_lazy_edit_contract():
    node = nodes.NODE_CLASS_MAPPINGS["AceFlashEditTrack"]()
    assert node.INPUT_TYPES()["optional"]["audio"][1]["lazy"]
    assert node.check_lazy_status() == []
    assert node.check_lazy_status(audio=None, use_audio=False) == []
    assert node.check_lazy_status(audio=None, use_audio=True) == ["audio"]
    assert node.check_lazy_status(audio={}) == []
    assert node.OUTPUT_NODE and node.RETURN_TYPES == ("AUDIO",)


def test_save_edit_reopen_and_switch_back(audio):
    import torch

    node = edit_track.EditTrack()
    key = node.edit(audio=audio)["ui"]["ace_track"][0]["source"]
    edits = json.dumps(dict(song=key, items=[
        dict(op="cut", start=0.25, end=0.5), dict(op="fade_in", start=0, end=0.25),
        dict(op="fade_out", start=1.5, end=2)]))
    out = node.edit(use_audio=False, audio={"invalid": True}, song_key=key, edits=edits)
    wave = out["result"][0]["waveform"]
    assert wave.shape == (1, 2, 14000)
    assert torch.equal(wave[:, :, 2000:10000], audio["waveform"][:, :, 4000:12000])
    assert (wave[:, :, [0, -1]] == 0).all()
    again = node.edit(use_audio=True, audio=audio, song_key="ignored", edits=edits)
    assert torch.equal(again["result"][0]["waveform"], wave)
    assert len(songs.listing()) == 2
    take = out["ui"]["ace_track"][0]["output"]
    assert songs.read(take, False)["parent"] == key
    with pytest.raises(ValueError, match="different song"):
        node.edit(song_key=take, edits=edits)
    assert torch.equal(node.edit(song_key=key)["result"][0]["waveform"], audio["waveform"])


def test_mute_and_grid_on_saved_take(audio):
    from ace_music_flash import notation

    data, rate = songs.samples(audio)
    info = {"score_abc": notation.blank(2, 120)}
    key = songs.save(data, rate, info, "Generate Song")
    plan = json.dumps(dict(song=key, items=[dict(op="mute", start=0.25, end=0.75)]))
    out = edit_track.EditTrack().edit(song_key=key, edits=plan, use_audio=False)
    take, result = songs.read(out["ui"]["ace_track"][0]["output"])
    assert take["bars"][0][4] == 4
    assert (result[:, :2000] == data[:, :2000]).all()
    assert (result[:, 2000:6000] == 0).all()
    assert (result[:, 6000:] == data[:, 6000:]).all()
    assert (songs.read(key)[1] == data).all()
    row = next(r for r in songs.listing() if r["id"] == take["id"])
    assert row["family"] == key and row["edit"][0]["op"] == "mute"
    assert 0 < len(row["body"]) == len(row["peaks"]) <= 240
    assert max(row["peaks"]) <= 255


def test_level_edits_grid_and_pickup(audio):
    data, rate = songs.samples(audio)
    bars = [[0, "verse", 0, 1], [1, "chorus", 0.875, 2]]
    words = [[0.1, 0.3, "a"], [0.8, 1, "b"]]
    operations = [dict(op="cut", start=0, end=0.5), dict(op="cut", start=1.75, end=2),
                  dict(op="gain", start=0.5, end=1, db=-6),
                  dict(op="normalize_peak", start=1, end=1.75, db=-3)]
    result, timeline = edit_track.apply(data, rate, operations, bars, words)
    assert result.shape == (2, 10000)
    assert result[0, 0] == pytest.approx(data[0, 4000] * 10 ** -0.3)
    assert abs(result[:, 4000:]).max() == pytest.approx(10 ** -0.15)
    assert timeline == ([[0.5, "chorus", 0.375, 2]], [[0.3, 0.5, "b"]])
    with pytest.raises(ValueError, match="overlap"):
        edit_track.apply(data, rate, [operations[0]] * 2, bars, words)
    with pytest.raises(ValueError, match="leave some"):
        edit_track.apply(data, rate, [dict(op="cut", start=0, end=2)], [], [])


@pytest.mark.parametrize("item", [
    {}, {"op": "retake"}, dict(op="cut", start=1, end=1), dict(op="cut", start=-1, end=1),
    dict(op="cut", start=0, end=3), dict(op="gain", start=0, end=1, db=float("nan")),
    dict(op="normalize_peak", start=0, end=1, db=4),
])
def test_refuse_bad_edits(item):
    with pytest.raises(ValueError):
        edit_track.parse(json.dumps(dict(song="a", items=[item])), "a", 8000, 16000)


def test_song_id_and_limit(library, monkeypatch):
    for key in ["../secret", "", None, "A" * 64, "f" * 65]:
        with pytest.raises(ValueError):
            songs.update(key)
    np = pytest.importorskip("numpy")
    data = np.ones((1, 100), dtype="float32")
    key = songs.save(data, 8000, {}, "example")
    monkeypatch.setattr(songs, "DISK_BYTES", 1)
    with pytest.raises(ValueError, match="full"):
        songs.save(data * 0.5, 8000, {}, "other")
    assert songs.listing()[0]["id"] == key


@pytest.mark.parametrize("bits", [16, 24])
def test_export_recognized_and_cache_cleanup(audio, bits):
    import numpy as np

    data, rate = songs.samples(audio)
    key = songs.save(data, rate, {}, "Imported audio")
    scale = 2 ** (bits - 1)
    assert songs.find(np.rint(data * scale) / scale, rate) == key
    whole = songs.sound(key)
    assert key in songs.SOUNDS
    with wave.open(io.BytesIO(songs.sound(key, (0.25, 1.25)))) as selection:
        assert selection.getnframes() == 8000 and selection.getnchannels() == 2
        assert selection.readframes(8000) == whole[44 + 8000:44 + 40000]
    songs.SOUNDS.clear()
    assert songs.sound(key) == whole
    with pytest.raises(ValueError):
        songs.sound(key, (2, 1))


def test_delete_single_and_family_with_notes(audio):
    data, rate = songs.samples(audio)
    key = songs.save(data, rate, {}, "input")
    other = songs.save(-data, rate, {}, "other")
    take = songs.save(data * 0.5, rate, {}, "edit", key)
    child = songs.save(data * 0.25, rate, {}, "edit", take)
    songs.update(child, note="keep")
    songs.update(take)
    assert songs.read(child, False)["family"] == key
    assert {s["id"]: s["note"] for s in songs.listing()}[child] == "keep"
    songs.update(child, family=True)
    assert [s["id"] for s in songs.listing()] == [other]


def test_corrupt_library_audio(audio):
    data, rate = songs.samples(audio)
    key = songs.save(data, rate, {}, "example")
    for blob in (bytes(data.nbytes), b"bad"):
        with songs.library() as db:
            db.execute("UPDATE songs SET sound=?", (blob,))
        with pytest.raises(ValueError, match="checksum|length"):
            songs.read(key)


def test_only_ace_decoder_and_128_channel_latents(audio):
    with pytest.raises(ValueError, match="latent"):
        songs.generated(audio, dict(decoder="flash-48k-v1", latent_shape=[1, 64, 50], code_count=50), "render")
    assert not songs.listing()


def test_switch_to_cut_take_rebases_pending_edits(tmp_path):
    """Run the actual browser timeline helpers as ES modules without loading ComfyUI."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed for the browser timeline regression")
    js = Path(__file__).resolve().parents[1] / "web" / "js"
    for name in ("aceflash_editlist.js", "aceflash_roll.js"):
        shutil.copyfile(js / name, tmp_path / name)
    (tmp_path / "package.json").write_text('{"type":"module"}', encoding="ascii")
    script = """
        import assert from 'node:assert/strict';
        import {remainingEdits, sourceSpan} from './aceflash_editlist.js';
        const cut = (start, end) => ({op:'cut', start, end, db:0});
        const done = [cut(2.4, 7.199999999999999)];
        const [start, end] = sourceSpan({from:12, to:14.4}, done);
        const mute = {op:'mute', start, end, db:0};
        const edits = [...done, mute];
        assert.deepEqual(remainingEdits(edits, done, 48000), [{...mute, start:12, end:14.4}]);
        assert.equal(edits[1].start, start);
        assert.deepEqual(remainingEdits(done, done, 48000), []);
        const cuts = [cut(6, 8), cut(1, 2)];
        const gain = {op:'gain', start:4, end:9, db:-3};
        assert.deepEqual(remainingEdits([...cuts, gain, cut(10,11)], cuts, 8000),
            [{...gain, start:3, end:6}, cut(7,8)]);
        assert.equal(remainingEdits([...cuts, {...mute, start:6, end:7}], cuts, 8000), null);
        assert.deepEqual(remainingEdits([gain, mute], [gain], 8000), [mute]);
    """
    subprocess.run([node, "--input-type=module", "-e", script], cwd=tmp_path, check=True, timeout=20)


@pytest.mark.parametrize("origin", ["Generate Song", "Render Plan", "Decode Latents"])
def test_generated_mix_recovers_imported_audio(library, origin, monkeypatch):
    np = pytest.importorskip("numpy")
    from ace_music_flash import notation, retakes

    data = np.ones((2, 96000), dtype="<f4")
    key = songs.save(data, 48000, {}, "Imported audio")
    songs.update(key, note="keep")
    take = songs.save(-data, 48000, {}, "Edit Track", key)
    info = dict(lyrics="hello", plan_yaml="bpm: 120", score_abc=notation.blank(1, 120),
                decoder="flash-48k-v1", audio_codes=list(range(50)), lm_seed=7)
    with monkeypatch.context() as patch:
        patch.setattr(songs, "DISK_BYTES", 1)
        with pytest.raises(ValueError, match="full"):
            songs.save(data, 48000, info, origin)
        assert songs.read(key, False)["origin"] == "Imported audio"
    assert songs.save(data, 48000, info, origin) == key
    recovered, pcm = songs.read(key)
    assert recovered["origin"] == origin and retakes.available(recovered)
    assert recovered["bars"] and recovered["info"] == info and np.array_equal(data, pcm)
    assert songs.read(take, False)["family"] == recovered["family"] == key
    assert {row["id"]: row["note"] for row in songs.listing()} == {key: "keep", take: ""}
    songs.save(data, 48000, {}, "Imported audio")
    assert songs.read(key, False) == recovered
