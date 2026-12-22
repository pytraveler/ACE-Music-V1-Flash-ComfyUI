"""Numbered song exports without ComfyUI or model weights."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ace_music_flash import notation, save_song
from ace_music_flash.midi import smf


def test_generation_info_and_independent_overrides():
    score = notation.blank(4, 125) + "\n\n"
    text = json.dumps(dict(format="ace-flash-info/1", score_abc=score, lyrics="rain", lm_seed=5))
    files, warnings = save_song.companions(text, None, None, True, True, True, True)
    assert not warnings
    assert files["abc"].decode() == score
    assert files["txt"] == b"rain"
    assert files["json"].decode() == text
    assert smf.read(files["mid"]).format == 1
    other = notation.blank(1, 90)
    files, warnings = save_song.companions(text, other, "snow", True, False, True, False)
    assert files == {"abc": other.encode(), "txt": b"snow"}
    assert not warnings
    files, warnings = save_song.companions(text, "", "", False, False, True, False)
    assert not files and not warnings


def test_no_score_or_incomplete_score():
    files, warnings = save_song.companions("", "X:1", None, True, True, True, True)
    assert files == {"abc": b"X:1"}
    assert any("MIDI" in note for note in warnings)
    files, warnings = save_song.companions("", None, None, False, False, False, False)
    assert not files and not warnings
    with pytest.raises(ValueError):
        save_song.companions("{}", None, None, True, True, True, True)


def test_concurrent_takes_do_not_mix_or_replace_existing_files(monkeypatch, tmp_path):
    monkeypatch.setattr(save_song, "write_audio", lambda file, wave, *_: file.write(wave))
    (tmp_path / "Song_00001.abc").write_bytes(b"existing")

    def render(index):
        data = str(index).encode()
        fmt = ("flac", "mp3")[index % 2]
        return save_song.write_take(tmp_path, "Song", 1, data, 48000, {}, {"txt": data}, fmt)[0]

    with ThreadPoolExecutor(max_workers=4) as pool:
        names = list(pool.map(render, range(8)))
    assert len({name.split(".")[0] for name in names}) == 8
    for i, name in enumerate(names):
        assert (tmp_path / name).read_bytes() == (tmp_path / name).with_suffix(".txt").read_bytes() == str(i).encode()
    assert (tmp_path / "Song_00001.abc").read_bytes() == b"existing"
    assert not (tmp_path / "Song_00001.flac").exists()


@pytest.mark.parametrize("fmt", ["flac", "mp3"])
def test_write_failure_leaves_no_partial_files(monkeypatch, tmp_path, fmt):
    def fail(file, *args):
        file.write(b"incomplete")
        raise OSError("no space")

    monkeypatch.setattr(save_song, "write_audio", fail)
    with pytest.raises(OSError, match="no space"):
        save_song.write_take(tmp_path, "Song", 1, None, 48000, {}, {"abc": b"score"}, fmt)
    assert not list(tmp_path.iterdir())


def test_node_batch_and_output_boundary(monkeypatch, tmp_path):
    class Wave(list):
        ndim = 3
        shape = (2, 1, 4800)

    audio = dict(waveform=Wave([b"a", b"b"]), sample_rate=48000)
    folder = SimpleNamespace(get_output_directory=lambda: str(tmp_path),
                             get_save_image_path=lambda *args: (tmp_path, "test", 4, "", "test"))
    monkeypatch.setitem(sys.modules, "folder_paths", folder)
    monkeypatch.setitem(sys.modules, "comfy.cli_args", SimpleNamespace(args=SimpleNamespace(disable_metadata=True)))
    monkeypatch.setattr(save_song, "write_audio", lambda file, wave, *_: file.write(wave))
    save = save_song.SaveSong().save
    with pytest.raises(ValueError, match="output"):
        save(audio, "../outside")
    out = save(audio, "test", False, False, True, False, lyrics="hello")
    assert [a["filename"] for a in out["ui"]["audio"]] == ["test_00004.flac", "test_00005.flac"]
    assert sorted(p.suffix for p in tmp_path.iterdir()) == [".flac", ".flac", ".txt", ".txt"]
    out = save(audio, "test", False, False, False, False, audio_format="mp3")
    assert [a["filename"] for a in out["ui"]["audio"]] == ["test_00006.mp3", "test_00007.mp3"]
    with pytest.raises(ValueError, match="flac or mp3"):
        save(audio, "test", audio_format="txt")


def test_export_widgets_are_appended_in_order():
    spec = save_song.SaveSong.INPUT_TYPES()
    assert list(spec["required"]) == ["audio", "filename_prefix", "save_abc", "save_midi", "save_lyrics", "save_json"]
    assert list(spec["optional"])[-2:] == ["audio_format", "protect_peaks"]
    assert spec["optional"]["protect_peaks"][1]["default"] is True
    formats, settings = spec["optional"]["audio_format"]
    assert formats == ["flac", "mp3"] and settings["default"] == "flac"


@pytest.mark.parametrize("fmt,channels,rate", [("flac", 2, 48000), ("mp3", 2, 48000), ("mp3", 1, 44100),
                                               ("mp3", 1, 24000)])
def test_audio_round_trip(tmp_path, fmt, channels, rate):
    av = pytest.importorskip("av")
    torch = pytest.importorskip("torch")
    wave = torch.sin(torch.arange(rate) * (440 * 6.283185 / rate)).repeat(channels, 1) * 0.4
    metadata = dict(workflow='{"nodes":[]}', prompt='{"1":{}}')
    name, _ = save_song.write_take(tmp_path, "Test", 1, wave, rate, metadata, {"abc": b"score"}, fmt)
    assert name == "Test_00001." + fmt and (tmp_path / "Test_00001.abc").read_bytes() == b"score"
    with av.open(str(tmp_path / name)) as container:
        stream = container.streams.audio[0]
        assert stream.channels == channels and container.format.name == fmt
        assert metadata.items() <= container.metadata.items()
        if fmt == "mp3":
            assert stream.bit_rate == 320000
        assert sum(frame.samples for frame in container.decode(audio=0)) == stream.rate
