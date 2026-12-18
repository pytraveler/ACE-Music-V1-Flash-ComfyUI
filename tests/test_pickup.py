"""Recorded word inserts use original song coordinates and never require a second generator."""

import json

import pytest

from ace_music_flash import edit_track, paths, pickup, retakes, songs


def example():
    words = [[1, 1.3, "You"], [1.4, 1.8, "stay"], [3, 3.4, "Come"], [3.4, 4, "back"],
             [5, 5.4, "Come"], [5.4, 6, "back"]]
    info = dict(lyrics="[Verse]\nYou stay\nCome back\nCome back", import_settings={"x": 1})
    item = dict(op="words", lyrics="[Verse]\nYou stay\nCome back\nYou come back!", reuse=True,
                seed=7, start=4.8, end=6.2)
    return dict(info=info, words=words, seconds=7), item


def test_prefix_uses_correct_repeat_and_respects_manual_start():
    meta, item = example()
    req = pickup.request(meta, item)
    assert req["sources"] == [1] and req["first"] == 4 and req["start"] == 4.8
    meta["automatic_line"] = True
    assert pickup.request(meta, item)["start"] == 4
    assert pickup.request(meta, dict(item, start=2, end=4)) is None
    assert pickup.request(dict(meta, words=meta["words"][:-1]), item) is None
    assert pickup.request(dict(meta, info=dict(meta["info"], import_settings={})), item) is None


@pytest.mark.parametrize("line", ["Come back", "Never come back", "You can come back", "You come home",
                                   "Come you back", "Come back you", "You come back\nNew line"])
def test_other_edits_fall_through(line):
    meta, item = example()
    assert pickup.request(meta, dict(item, lyrics="[Verse]\nYou stay\nCome back\n" + line)) is None


def test_reuse_setting_is_optional_and_boolean():
    _, item = example()
    assert retakes.parameters(item)["reuse"] is True
    assert retakes.parameters(dict(item, reuse=False))["reuse"] is False
    with pytest.raises(ValueError):
        retakes.parameters(dict(item, reuse="false"))
    del item["reuse"]
    assert "reuse" not in retakes.parameters(item)


def test_retiming_does_not_move_the_other_line():
    meta, item = example()
    req = pickup.request(meta, item)
    local = [("come", 5.1, 5.45), ("back", 5.45, 6)]
    out = pickup.timeline(meta, req, 228000, 240000, local)
    assert out[:4] == meta["words"][:4]
    assert out[4:] == [[4.75, 5, "You"], [5, 5.45, "come"], [5.45, 6, "back"]]
    assert meta["words"][4] == [5, 5.4, "Come"]
    assert pickup.timeline(meta, req, 180000, 240000, local) is None


def test_missing_line_is_bounded_by_reliable_neighbours_only():
    class Times(list):
        lost = (0, 0, 1, 1, 0, 0)

    meta, item = example()
    item["lyrics"] = "You stay\nYou come back\nCome back"
    times = Times((w, a, b) for a, b, w in meta["words"])
    with pytest.raises(ValueError, match="Uncertain"):
        edit_track.phrase_span(meta["info"]["lyrics"], item["lyrics"], times, meta["seconds"])
    assert pickup.recovery_span(meta, item, times, meta["words"]) == (1.8, 5)
    times.lost = (0, 1, 1, 1, 0, 0)
    assert pickup.recovery_span(meta, item, times, meta["words"]) is None
    assert pickup.recovery_span(meta, dict(item, lyrics="Different"), times, meta["words"]) is None


def test_unconfirmed_recovery_never_invokes_flash(monkeypatch):
    meta, item = example()
    meta["verify_line"] = True
    monkeypatch.setattr(pickup, "search", lambda *args: iter(()))
    monkeypatch.setattr(retakes, "saved_options", lambda *args: {})
    with pytest.raises(ValueError, match="Uncertain"):
        list(pickup.render(meta, None, item, 2, None, None, False))


@pytest.mark.parametrize("low,high,expected", [(.2, 0, 123), (.2, .4, 123), (.025, .24, 246)])
def test_faint_subharmonic_and_strong_overtones(low, high, expected):
    np = pytest.importorskip("numpy")
    t = np.arange(14400) / pickup.RATE
    signal = low * np.sin(2 * np.pi * 123 * t) + high * np.sin(2 * np.pi * 246 * t)
    assert pickup.profile(np.stack([signal, signal]))[0] == pytest.approx(expected, rel=.02)
    assert pickup.profile(np.zeros((2, 14400))) is None


def example_voice():
    np = pytest.importorskip("numpy")
    voice = np.zeros((2, 7 * pickup.RATE), dtype=np.float32)
    for a, b in [(1, 1.8), (3, 4), (5, 6)]:
        part = pickup.segment(voice, a, b)
        part[:] = .4 * np.sin(2 * np.pi * 200 * np.arange(part.shape[1]) / pickup.RATE)
    return voice


def test_candidate_requires_rest_and_consistent_boundaries():
    voice = example_voice()
    assert pickup.regions(voice) == [(1, 1.8), (3, 4), (5, 6)]
    times = [("you", 1., 1.28), ("stay", 1.3, 1.8)]
    pick = pickup.candidate(voice, 1, [times, times], 0)
    assert pickup.candidate(voice, 1, [times, [("you", .7, 1.2)]], 0) is None
    assert pickup.candidate(voice, 1, [times, [("you", 1., 1.6)]], 0) is None
    assert pickup.rank(voice, 5, 4, .5, [pick])
    assert not pickup.rank(voice, 5, 4.9, .5, [pick])
    assert not pickup.rank(voice, 1, 0, .5, [pick])
    pickup.segment(voice, 4.6, 4.84)[:] = .1
    assert not pickup.rank(voice, 5, 4, .5, [pick])


def test_insert_is_local_stereo_and_peak_safe():
    np = pytest.importorskip("numpy")
    voice = example_voice()
    src = np.full_like(voice, .91)
    take, a, b = pickup.insert(src, voice, dict(start=.95, end=1.3, isolated=True, delta=3), 5)
    assert (a, b) == (223200, 240000)
    assert np.array_equal(take[:, :a], src[:, :a]) and np.array_equal(take[:, b:], src[:, b:])
    assert take.shape == src.shape and take.dtype == src.dtype
    assert np.isfinite(take).all() and abs(take).max() <= 1 and not np.array_equal(take, src)


def test_missing_models_leave_search_empty(monkeypatch):
    pytest.importorskip("torch")
    from ace_music_flash import download

    def missing(settings, progress):
        assert settings["download"] == "off"
        raise FileNotFoundError

    monkeypatch.setattr(download, "ensure_asr", missing)
    assert list(pickup.search({}, None, {}, {"download": "off"}, None)) == []


def test_recorded_takes_can_be_reselected_after_a_seed_change(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    from ace_music_flash import import_audio

    monkeypatch.setattr(paths, "user_dir", lambda: str(tmp_path))
    monkeypatch.setattr(edit_track, "import_timing", lambda meta: False)
    meta, item = example()
    source = example_voice()
    codes = [1] * 175
    meta["info"].update(audio_codes=codes, code_count=len(codes), plan_yaml="duration: 7",
                        decoder="flash-48k-v1", render_options={}, sampler_seed=7)
    key = songs.save(source, pickup.RATE, meta["info"], songs.IMPORT, timeline=([], meta["words"]))
    item["start"] = 4.5

    def search(meta, data, req, opts, progress):
        for i in range(2):
            pick = dict(start=1.0 + i, end=1.3 + i, isolated=True, delta=0)
            donor = np.roll(data, i * pickup.RATE, axis=1)
            sound, a, b = pickup.insert(data, donor, dict(pick, delta=-i), 5)
            yield sound, a, b, pick, pickup.timeline(meta, req, a, b, [])

    def encode(wave, opts, band, previous, changed):
        assert previous == codes and changed == (225600, 240000)
        return [2] * len(codes)

    monkeypatch.setattr(import_audio, "music_codes", encode)
    monkeypatch.setattr(pickup, "search", search)
    node = edit_track.EditTrack()
    ids = []
    for seed in [7, 8, 8]:
        plan = dict(song=key, items=[dict(item, seed=seed)])
        out = node.edit(song_key=key, edits=json.dumps(plan), takes=2)
        ui = out["ui"]["ace_track"][0]
        assert len(ui["takes"]) == 2 and ui["output"] == ui["takes"][0]["id"]
        second = ui["takes"][1]["id"]
        ids.append(second)
        saved, data = songs.read(second)
        assert saved["info"]["audio_codes"] == [2] * len(codes)
        assert saved["words"][4] == [4.7, 5, "You"]
        chosen = node.edit(song_key=key, edits=json.dumps(dict(plan, take=second)))
        assert np.array_equal(chosen["result"][0]["waveform"][0].numpy(), data)
    assert ids[0] != ids[1] and ids[1] == ids[2]
    assert np.array_equal(songs.read(key)[1], source)
