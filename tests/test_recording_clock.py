"""Regression cases for editing short phrases on a recorded timeline."""

import pytest

from ace_music_flash import edit_track, notation, songs, word_edit
from ace_music_flash.asr import align


def test_repeated_choruses_do_not_swallow_intervening_verses():
    chorus = "the same long refrain once again"
    parts = ["a first line", chorus, "a second verse", chorus, "last verse", chorus]
    guides = ["a first line", "the tame long refrain once again", "a second verse",
              "the same loud refrain once again", "last verse", chorus]
    assert align.split(" ".join(parts), guides) == parts


def test_hearing_places_window_edges_in_vocal_rests():
    assert align.hearing_windows(63, []) == [0, 21, 42, 63]
    a, b, c, d = align.hearing_windows(63, [(6, 22), (24, 35), (45, 59)])
    assert a == 0 and 22 < b < 24 and 35 < c < 45 and d == 63


def test_uneven_bars_do_not_drift_to_average_tempo():
    sheet = notation.read(notation.blank(3, 120))
    times = [0, 0.7, 1.2, 1.8, 2.4, 3.0, 3.6, 4.2, 4.8, 5.1, 5.4, 5.7, 6]
    beats = [[t, i % 4 + 1, 4, 4] for i, t in enumerate(times)]
    clock, _ = songs.recorded_grid(sheet, beats, 6)
    assert [clock(bar["start"]) for bar in sheet["bars"]] == [0, 2.4, 4.8]
    assert clock(sheet["per_quarter"] / 2) == pytest.approx(0.35)
    assert songs.recorded_grid(sheet, beats[:5], 6) is None


def test_new_words_splices_only_the_changed_middle_of_one_imported_line():
    before = "[Verse]\nWe begin\nKeep the old two words here\nSing again"
    after = before.replace("old two", "three brand new")
    info = dict(lyrics=before, import_settings={"steps": 15}, caption="Studio recording",
                source_language="English", score_abc="abc")
    op = dict(op="words", seed=7, start=2, end=8, lyrics=after)
    tokens = "We begin Keep the old two words here Sing again".split()
    words = [[i, i + 0.9, w] for i, w in enumerate(tokens)]
    meta = dict(info=info, words=words, seconds=10)
    narrow = word_edit.phrase(meta, op)
    assert narrow["change"] == (2, 4, 5)
    assert narrow["caption"].startswith("English ") and narrow["local_lyrics"] == after
    cues = word_edit.phrase_cues(meta, narrow, 0, (4 * word_edit.RATE, 6 * word_edit.RATE),
                                [("three", 4, 4.3), ("brand", 4.4, 5.1), ("new", 5.2, 5.9)])
    assert cues[:4] == words[:4] and cues[7:] == words[6:]
    assert [cue[2] for cue in cues[4:7]] == ["three", "brand", "new"]
    assert word_edit.phrase(meta, dict(op, lyrics=after.replace("begin", "leave"))) is None
    assert word_edit.phrase(meta, dict(op, lyrics=before.replace("old two ", ""))) is None
    assert word_edit.phrase(dict(info=dict(info, import_settings=None)), op) is None


def test_unrelated_intro_cannot_take_the_first_words():
    tokens = "this was a dream come true".split()
    guides = ["I will make you mine", "this is the dream come true"]
    notes = [(23.47, 23.69), (23.69, 23.91)]
    cleaned = align.vocal_guides(tokens, guides, [0, 20, 40], notes)
    assert cleaned == ["", guides[1]]
    assert align.split(" ".join(tokens), cleaned) == ["", " ".join(tokens)]
    assert align.vocal_guides(tokens, guides, [0, 20, 40], []) == guides
    assert align.vocal_guides(tokens, guides, [0, 20, 40], [(7, 9)]) == guides
    actual = ["this was", "this is a dream come true"]
    assert align.vocal_guides(tokens, actual, [0, 20, 40], notes) == actual


def test_overlong_imported_line_never_regenerates_the_intro(monkeypatch):
    info = dict(lyrics="this was a dream come true", caption="Studio recording", source_beats=[[0, 1]],
                score_abc="abc", import_settings={"steps": 16})
    meta = dict(info=info, seconds=100)
    op = dict(op="words", lyrics="this was a song come true", seed=7, start=6.78, end=29.24)
    monkeypatch.setattr(songs, "vocal_spans", lambda *_: [(23.47, 23.69), (28.51, 28.99), (31, 32)])
    short = word_edit.phrase(meta, op)
    assert short["start"] == pytest.approx(22.92) and short["end"] == 29.24
    assert short["change"] == (3, 4, 4) and short["verify_vocals"]
    assert word_edit.phrase(meta, dict(op, start=22.3)) == short
    assert op["start"] == 6.78
    monkeypatch.setattr(songs, "vocal_spans", lambda *_: [])
    assert word_edit.phrase(meta, op)["verify_vocals"]
    with pytest.raises(ValueError, match="sung line"):
        word_edit.phrase(meta, dict(op, end=44))


def test_collapsed_timestamp_does_not_shift_subsequent_indexes():
    cues = edit_track.word_cues([("a", 0, 0), ("b", 0, 0.5), ("c", 1, 1.5)], 2)
    assert [c[2] for c in cues] == ["a", "b", "c"]
    assert cues[0][0] < cues[0][1] <= cues[1][0] and cues[2] == [1, 1.5, "c"]


def test_long_song_aligns_guide_chunks_on_absolute_clock(monkeypatch):
    torch = pytest.importorskip("torch")
    from ace_music_flash import discovery
    from ace_music_flash.asr import aligner, model, runtime

    monkeypatch.setattr(discovery, "find_asr", lambda: "speech")
    monkeypatch.setattr(model, "mono_16k", lambda x, rate: x[0])
    monkeypatch.setattr(runtime, "hear", lambda *args, **kwargs: [
        {"text": "a little song"}, {"text": ""}, {"text": "a little song"}])
    monkeypatch.setattr(runtime, "unload", lambda: None)
    calls = []

    def measure(folder, tokenizer, device, wave, rate, part, key, *args, **kwargs):
        calls.append((key, part))
        return aligner.Times([(w, i + 1, i + 1.5) for i, w in enumerate(part.split())])

    monkeypatch.setattr(runtime, "word_times", measure)
    result = runtime.song_times("align", "tok", "cpu", torch.zeros(2, 630), 10,
                                "a little song\na little song", "source", None, None,
                                dict(low_vram=False, keep_model_loaded=False), 63)
    assert len(calls) == 2 and calls[0][0] != calls[1][0]
    assert len(result) == 6 and len(result.lost) == 6
    assert result[0] == ("a", 1.0, 1.5) and result[3] == ("a", 42.2, 42.7)
