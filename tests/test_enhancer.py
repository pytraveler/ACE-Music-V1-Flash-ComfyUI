"""Release regressions for optional audio post-processing and ABC plan metadata."""

import hashlib

import pytest

from ace_music_flash import enhancer, planning, save_song


@pytest.mark.parametrize("text, fields", [
    ("K:D minor\nM:6/8\nQ:3/8=120", dict(keyscale="D minor", timesignature=6, bpm=180)),
    ("K:Bb min\r\nM:3/2\r\nQ:90.5", dict(keyscale="B\u266d minor", timesignature=3, bpm=90.5)),
    ("K:A m\nQ:1/8=170.2", dict(keyscale="A minor", bpm=85.1)),
    ("K:F#maj % title\nM:C|", dict(keyscale="F# major", timesignature=2)),
    ("Q:60\nQ:80\nK:Ddor\nK:G", dict(bpm=60)),
    ("M:4/0\nK:Ddor\nQ:1/0=120", {}),
    ("Q:1=C=90", {}),
])
def test_score_headers(text, fields):
    assert planning.score_fields(text) == fields


def test_compound_meter_estimate_uses_the_same_quarter_note_tempo():
    assert planning.duration_limit(0, "", "M:6/8\nQ:3/8=120\nV:1\nZ4|") == (8, "score estimate")


def test_hissyfilter_offline_and_pinned(monkeypatch, tmp_path):
    from ace_music_flash import download

    monkeypatch.setenv("ACE_FLASH_MODELS_ROOT", str(tmp_path))
    path = tmp_path / enhancer.WEIGHTS
    calls = []

    def fetch(repo, wanted, title, progress, revision, sizes):
        calls.append((repo, revision))
        assert wanted == {path.name: str(path)} and sizes == {path.name: 4}
        path.write_bytes(b"test")

    monkeypatch.setattr(download, "fetch", fetch)
    monkeypatch.setattr(enhancer, "SIZE", 4)
    monkeypatch.setattr(enhancer, "SHA256", hashlib.sha256(b"test").hexdigest())
    offline = {"download": "off"}
    with pytest.raises(FileNotFoundError):
        enhancer.weights(offline, None)
    assert not calls
    assert enhancer.weights({}, None) == enhancer.weights(offline, None) == b"test"
    path.write_bytes(b"bad!")
    with pytest.raises(ValueError, match="Unexpected"):
        enhancer.weights({}, None)
    assert path.read_bytes() == b"bad!" and calls == [(enhancer.REPO, enhancer.REVISION)]


def test_peak_protection_preserves_stereo_and_leaves_in_range_takes_alone():
    torch = pytest.importorskip("torch")
    wave = torch.tensor([[-2., 1.], [.5, -.8]])
    before = wave.clone()
    out = save_song.protected_wave(wave)
    assert torch.equal(before, wave)
    torch.testing.assert_close(out, before * .495)
    assert save_song.protected_wave(out) is out
    with pytest.raises(ValueError, match="non-finite"):
        save_song.protected_wave(torch.tensor([float("nan")]))


def test_export_protects_only_over_range_and_can_be_disabled(tmp_path):
    av = pytest.importorskip("av")
    torch = pytest.importorskip("torch")
    wave = torch.tensor([[2., -1., .5]]).repeat(1, 2000)
    for protect, expected in [(True, -.495), (False, -1.)]:
        file = tmp_path / "out.flac"
        with file.open("wb") as stream:
            save_song.write_audio(stream, wave, 48000, {}, "flac", protect)
        with av.open(str(file)) as container:
            frame = next(container.decode(audio=0))
            assert frame.to_ndarray()[0, 1] / 32768 == pytest.approx(expected, abs=1 / 32768)


@pytest.mark.parametrize("channels,rate,size", [(1, 44100, 17531), (2, 48000, 1), (2, 48000, 28571)])
def test_enhancer_preserves_input_shape_batch_and_rate(monkeypatch, channels, rate, size):
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    monkeypatch.setattr(enhancer, "load_filter", lambda *a: pytest.fail("unexpected download"))
    node = enhancer.AudioEnhancer()
    wave = torch.zeros(2, channels, size)
    wave[0, :, size // 2] = .4
    before = wave.clone()
    audio = dict(waveform=wave, sample_rate=rate)
    assert node.enhance(audio, 0, 0)[0] is audio
    out = node.enhance(audio, vocals=audio)[0]
    assert out["sample_rate"] == rate and out["waveform"].shape == wave.shape
    assert torch.isfinite(out["waveform"]).all() and torch.equal(before, wave)
    assert out["waveform"][1].count_nonzero() == 0
    assert out["waveform"][0, 0].abs().argmax() == size // 2
    with pytest.raises(ValueError, match="same mix"):
        node.enhance(audio, vocals=dict(audio, sample_rate=24000))


def test_grid_filter_reduces_synthetic_grid_but_keeps_bass_and_stereo():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from ace_music_flash import spectral

    x = np.zeros(48000 * 9, dtype="f")
    x[::1920] = .2
    x += .04 * np.sin(np.arange(len(x)) * 2 * np.pi * 220 / 48000)
    y = spectral.clean(np.stack((x, x), axis=1), lambda: None)
    assert np.isfinite(y).all() and np.array_equal(y[:, 0], y[:, 1])
    before, after = [np.abs(np.fft.rfft(w[48000:96000])) for w in (x, y[:, 0])]
    assert after[220] == pytest.approx(before[220], rel=1e-4)
    assert np.median(after[6000:14000:25]) < .85 * np.median(before[6000:14000:25])


def test_cancel_before_load(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(enhancer, "interrupted", lambda: True)
    monkeypatch.setattr(enhancer, "translate_interrupt", lambda: None)
    with pytest.raises(InterruptedError):
        enhancer.AudioEnhancer().enhance(dict(waveform=torch.ones(1, 1, 16), sample_rate=48000), hissyfilter=1)


@pytest.mark.parametrize("rate", [8000, 44100, 48000])
def test_comparison_matches_each_pair_without_changing_the_output(monkeypatch, rate):
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    t = torch.arange(rate * 10) / rate
    wave = torch.sin(t * 440 * 6.2831853) * .6
    wave[:rate * 2] = 0
    stereo = torch.stack([wave, wave * .5])
    source = torch.stack([stereo, stereo * .2])
    before = source.clone()
    audio = dict(waveform=source, sample_rate=rate)
    monkeypatch.setattr(enhancer, "filtered", lambda item, *args: item * (2 if item.abs().max() > .5 else .5))
    full, ab = enhancer.AudioEnhancer().enhance(audio, compare_start=999)
    assert torch.equal(before, source)
    assert torch.equal(full["waveform"][0], source[0] * 2)
    assert torch.equal(full["waveform"][1], source[1] * .5)
    assert ab["sample_rate"] == rate
    a, pause, b = ab["waveform"].split([rate * 8, rate // 2, rate * 8], dim=-1)
    assert not pause.count_nonzero() and a[0, 0, rate // 10:rate].abs().max() > .55
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a[:, 1], a[:, 0] * .5)


def test_comparison_silence_and_shared_headroom():
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    wave = torch.zeros(2, 1, 4000)
    wave[0, 0, 2000] = 2.
    audio = dict(waveform=wave, sample_rate=48000)
    full, ab = enhancer.AudioEnhancer().enhance(audio, 0, 0)
    assert full is audio and wave.max() == 2.
    assert ab["waveform"].abs().max().item() == pytest.approx(.95)
    assert not ab["waveform"][1].count_nonzero()
    with pytest.raises(ValueError, match="comparison"):
        enhancer.AudioEnhancer().enhance(audio, 0, 0, compare_start=float("nan"))
