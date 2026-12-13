"""Local splice, section, take and adapter invariants without checkpoint downloads."""

import json
from types import SimpleNamespace

import pytest

from ace_music_flash import adapters, edit_track, notation, retakes, songs


def parse(*items):
    return edit_track.parse(json.dumps(dict(song="s", items=items)), "s", 48000, 48000 * 12)


@pytest.mark.parametrize("op,extra", [
    ("retake", {"seed": True}), ("retake", {"seed": -1}), ("notes", {"abc": ""}),
    ("words", {"lyrics": 1}), ("break", {"bars": 0}), ("move", {"before": 1.5}),
    ("continue", {"seconds": 121}), ("style", {"caption": "pop", "melody": "bad"}),
    ("style", {"caption": "pop", "adapters": "unknown"}),
    ("style", {"caption": "pop", "voice": "unknown"}),
    ("style", {"caption": "pop", "octave": True}),
    ("style", {"caption": "pop", "octave": 2}),
])
def test_bad_parameters(op, extra):
    with pytest.raises(ValueError):
        parse(dict(op=op, start=1, end=2, **extra))


def test_order():
    take = dict(op="retake", start=1, end=3)
    level = dict(op="gain", start=4, end=5, db=-4)
    assert parse(take, level) == [dict(take, seed=7), level]
    with pytest.raises(ValueError, match="Start with one"):
        parse(level, take)
    with pytest.raises(ValueError):
        parse(take, take)


@pytest.mark.parametrize("a,b,extra", [(0, 9000, 0), (5310, 11111, 0), (0, 20000, 0),
                                         (5000, 5000, 9000), (20000, 20000, 12000)])
def test_exact_splice(a, b, extra):
    np = pytest.importorskip("numpy")
    data = np.linspace(-1, 1, 40000, dtype=np.float32).reshape(2, 20000)
    donor = np.zeros((2, 20000 + extra), dtype=np.float32)
    result, end, gap = retakes.join(data, donor, a, b)
    assert end == b + extra and np.isfinite(gap)
    assert np.array_equal(result[:, :a], data[:, :a])
    assert np.array_equal(result[:, end:], data[:, b:])
    assert not result[:, (a + end) // 2].any()
    if a:
        assert np.array_equal(result[:, a], data[:, a if a != b else a-1])


def track():
    abc = notation.blank(6, 120)
    sheet = notation.read(abc)
    sheet["sections"] = [dict(bar=i, bars=2, name=name)
                         for i, name in [(0, "chorus"), (2, "verse"), (4, "chorus")]]
    abc = notation.write(abc, sheet)["abc"]
    info = dict(caption="Jazz", plan_yaml="bpm: 120", score_abc=abc, audio_codes=list(range(300)),
                lyrics="[Chorus]\nOne\n[Verse]\nTwo\n[Chorus]\nThree", seconds=12)
    bars, words = songs.grid_for(info, 12)
    return dict(info=info, frames=12 * 48000, bars=bars, words=words)


def test_vocal_caption():
    assert retakes.vocal_caption("Jazz", "female") == "female lead vocals, Jazz"
    assert retakes.vocal_caption("Warm MALE lead vocal, bass", "female") == "Warm female lead vocal, bass"
    assert retakes.vocal_caption("Gentle female vocals", "male") == "Gentle male vocals"
    assert retakes.vocal_caption("Female vocals", "caption") == "Female vocals"
    ru = "\u043c\u0443\u0436\u0441\u043a\u043e\u0439 \u0433\u043e\u043b\u043e\u0441"
    assert ru not in retakes.vocal_caption(ru, "female")


@pytest.mark.parametrize("octave,voice", [(-1, "male"), (1, "female"), (0, "female")])
def test_style_vocals(octave, voice):
    yaml = pytest.importorskip("yaml")
    meta = track()
    info = meta["info"]
    sheet = notation.read(info["score_abc"])
    for bar in sheet["bars"]:
        for part, pitch in [("Vocal", 64), ("Ins", 48)]:
            sheet["notes"][part].append(dict(start=bar["start"], length=bar["length"], pitch=pitch))
    info["score_abc"] = notation.write(info["score_abc"], sheet)["abc"]
    raw = dict(op="style", caption="Jazz", start=0, end=4, repeat=True)
    old = parse(raw)[0]
    assert "voice" not in old and "octave" not in old
    item = parse(dict(raw, voice=voice, octave=octave))[0]
    plan, _, _, _ = retakes.recipe(meta, item, 7, SimpleNamespace(opts={}))
    assert yaml.safe_load(plan["plan_yaml"])["caption"] == plan["caption"] == voice + " lead vocals, Jazz"
    assert plan["lyrics"] == info["lyrics"]
    new = notation.read(plan["score_abc"])
    assert new["notes"]["Ins"] == sheet["notes"]["Ins"]
    assert new["chords"] == sheet["chords"]
    for i, note in enumerate(new["notes"]["Vocal"]):
        assert note == dict(sheet["notes"]["Vocal"][i], pitch=64 + (0 if i in (2, 3) else octave * 12))


def test_new_melody_with_octave():
    abc = track()["info"]["score_abc"]
    sheet = notation.read(abc)
    step = sheet["per_quarter"]
    sheet["notes"]["Vocal"] = [dict(start=i * step, length=step, pitch=60) for i in range(2)]
    base = notation.write(abc, sheet)["abc"]
    sheet["notes"]["Vocal"][1]["pitch"] = 62
    donor = notation.write(abc, sheet)["abc"]
    edited = retakes.melody(base, donor, 0, 1, -1)
    assert [n["pitch"] for n in notation.read(edited)["notes"]["Vocal"]] == [48, 50]
    with pytest.raises(ValueError, match="vocal notes"):
        retakes.melody(base, None, 1, 2, 1)


def test_move_section():
    np = pytest.importorskip("numpy")
    meta = track()
    data = np.arange(2 * meta["frames"], dtype=np.float32).reshape(2, -1)
    result, info, (bars, _), _ = retakes.move(meta, data, dict(start=4, end=8, before=1))
    assert info["lyrics"].startswith("[Verse]\nTwo")
    assert info["audio_codes"][:100] == list(range(100, 200))
    assert bars[0][1] == "verse" and len(bars) == 6
    assert np.array_equal(result[:, :100], data[:, 192000:192100])
    assert result.shape == data.shape
    with pytest.raises(ValueError, match="complete sections"):
        retakes.move(meta, data, dict(start=4, end=6, before=1))


def test_repeat_and_extension():
    meta = track()
    assert retakes.sections(meta, dict(start=0, end=4, repeat=True)) == [(0, 2), (4, 6)]
    with pytest.raises(ValueError):
        retakes.sections(meta, dict(start=4, end=8, repeat=True))
    original = meta["info"]["score_abc"]
    assert retakes.extend_score(original, 11, 4, "") == ""
    written = retakes.extend_score(original, 12, 4, "another line")
    assert notation.read(written)["seconds"] == 16


def test_recipe_and_note_limits():
    pytest.importorskip("yaml")
    meta = track()
    ctx = SimpleNamespace(opts={})
    item = dict(op="retake", start=1.011, end=3.005)
    plan, (prefix, length, suffix), a, b = retakes.recipe(meta, item, 1, ctx)
    assert plan["lm_seed"] == 1
    assert prefix == list(range(25)) and suffix == list(range(76, 300)) and length == 51
    assert a == 48528 and b == 144240
    abc = meta["info"]["score_abc"]
    with pytest.raises(ValueError, match="inside"):
        retakes.recipe(meta, dict(op="notes", start=0, end=4, abc=abc), 1, ctx)
    plan, (_, length, _), a, b = retakes.recipe(meta, dict(op="break", start=4, end=8, bars=2), 1, ctx)
    assert a == b and length == 100 and plan["duration"] == 16
    assert len(notation.read(plan["score_abc"])["bars"]) == 8


def test_compare_common_evidence():
    takes = [dict(seed=7, gap_db=3.5, notes=0.9), dict(seed=8, gap_db=0.1)]
    assert retakes.best(takes)["seed"] == 8
    takes[1]["notes"] = 0.4
    assert retakes.best(takes)["seed"] == 7


def test_zero_bypass_and_stack(monkeypatch):
    stack = adapters.LoRA().stack
    assert "loras" not in stack("missing", 0, 0)[0]
    monkeypatch.setattr(adapters, "paths", lambda: {"a": "", "b": ""})
    first = stack("a", 1, 0)[0]
    second = stack("b", 0, -0.5, first)[0]
    assert len(first["loras"]) == 1
    assert second["loras"][1] == {"name": "b", "dit": 0, "lm": -0.5}
    with pytest.raises(ValueError):
        stack("../a", 1, 1)


def test_adapter_targets():
    torch = pytest.importorskip("torch")
    base = "lm.layers.8.linear_attn.in_proj_qkv"
    state = {"text_encoders." + base + ".lora_A.weight": torch.ones(2, 8),
             "text_encoders." + base + ".lora_B.weight": torch.ones(16, 2)}
    sizes = dict(lm={base + ".weight": (16, 8)}, dit={})
    assert adapters.targets(state, sizes)["lm"] == {"text_encoders." + base: base + ".weight"}
    with pytest.raises(ValueError):
        adapters.targets(dict(state, unknown=torch.ones(1)), sizes)
    with pytest.raises(ValueError):
        adapters.targets(state, dict(lm={}, dit={}))
    state[next(iter(state))].fill_(float("nan"))
    with pytest.raises(ValueError):
        adapters.targets(state, sizes)


def test_reopen_local_take_and_apply_following_edit(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("yaml")
    from ace_music_flash import paths, generation

    monkeypatch.setattr(paths, "user_dir", lambda: str(tmp_path))
    source = torch.ones(1, 2, 96000)
    info = dict(caption="Jazz", lyrics="", score_abc="", plan_yaml="bpm: 120", decoder="flash-48k-v1",
                sampler_seed=7, lm_seed=7, render_options={}, weight_stamp=[1, 2], model_name="flash")
    key = songs.save(source[0].numpy(), 48000, info, "Generate Song")
    songs.update(key, note="keep")
    songs.save(source[0].numpy(), 48000, dict(info, audio_codes=list(range(50))), "Generate Song")
    assert songs.listing()[0]["note"] == "keep"
    assert retakes.available(songs.read(key, False))

    class Session:
        weight_stamp = [1, 2]

        def __init__(self, opts, unique_id, pinned):
            assert opts["backend"] == "bundled" and not opts["save_song"]
            self.opts = opts

        def render(self, request, splice):
            left, n, right = splice
            assert len(left) == 10 and n == 20 and len(right) == 20
            sound = source * (request["lm_seed"] / 10)
            return (dict(waveform=sound, sample_rate=48000),
                    dict(info=dict(request, code_count=50), audio_codes=left + [1] * n + right), "")

    monkeypatch.setattr(generation, "Session", Session)
    node = edit_track.EditTrack()
    edits = json.dumps(dict(song=key, items=[dict(op="retake", start=0.4, end=1.2),
                                              dict(op="mute", start=1.8, end=2)]))
    out = node.edit(song_key=key, use_audio=False, takes=2, edits=edits)
    ui = out["ui"]["ace_track"][0]
    assert len(ui["takes"]) == 2 and ui["output"] == ui["takes"][1]["id"]
    for row in ui["takes"]:
        picked = node.edit(song_key=row["id"], use_audio=False)["result"][0]["waveform"]
        assert picked[0, 0, 36000].item() == pytest.approx(row["seed"] / 10)
        assert not picked[:, :, -9600:].any()
    assert torch.equal(node.edit(song_key=key)["result"][0]["waveform"], source)


def test_word_timing_requires_whole_phrase_or_automatic():
    item = dict(op="words", lyrics="a different line")
    assert parse(item) == [dict(item, seed=7)]
    with pytest.raises(ValueError, match="whole sung line"):
        parse(dict(item, start=5.83495, end=5.98058))
    with pytest.raises(ValueError):
        parse(dict(item, start=1))
    with pytest.raises(ValueError):
        parse(dict(op="retake"))
    assert parse(dict(item, start=2, end=5))[0]["end"] == 5


def test_repeated_line_uses_original_vocal_indices_and_retains_neighbours():
    old = "[Verse]\none two\n\n[Chorus]\none two\nnext"
    new = "[Verse]\none two\n\n[Chorus]\nred blue green\nnext"
    timed = [("one", 0, 0), ("two", 1, 2), ("one", 3, 4), ("two", 4, 5), ("next", 5.4, 6)]
    start, end = edit_track.phrase_span(old, new, timed, 6)
    assert (start, end) == (2.5, 5.2)
    cues = [[a, b, w] for w, a, b in timed if a < b]
    new_cues = edit_track.replacement_cues(cues, old, dict(start=start, end=end, lyrics=new))
    assert new_cues[0] == cues[0] and new_cues[-1] == cues[-1]
    assert [w for _, _, w in new_cues[1:-1]] == ["red", "blue", "green"]
    assert new_cues[1][0] == 3 and new_cues[-2][1] == 5
    with pytest.raises(ValueError, match="Incomplete"):
        edit_track.phrase_span(old, new, timed[:3], 6)
    with pytest.raises(ValueError, match="Uncertain"):
        edit_track.phrase_span(old, new, timed, 4)
    with pytest.raises(ValueError, match="same number"):
        edit_track.phrase_span(old, new + "\nmore", timed, 6)


def test_word_context_preserves_requested_pcm_range():
    pytest.importorskip("yaml")
    meta = track()
    item = dict(op="words", start=4, end=6, lyrics="A new day")
    plan, (prefix, length, suffix), a, b = retakes.recipe(meta, item, 1, SimpleNamespace(opts={}))
    assert prefix == list(range(70)) and length == 80 and suffix == list(range(150, 300))
    assert plan["lyrics"] == item["lyrics"] and (a, b) == (4 * 48000, 6 * 48000)


def test_words_prefer_changed_phrase_over_smoother_original():
    before, after = "the red sun\nthe red sun", "the red sun\nthe big moon"
    kept = retakes.word_scores(before, after, "the red sun")
    made = retakes.word_scores(before, after, "The big moon!")
    assert kept["old_words"] == made["words"] == 1
    assert kept["words"] < 1 and made["old_words"] < 1
    assert made["confirmed"] and not kept["confirmed"]
    near = retakes.word_scores("here comes the sun", "here comes the moon", "here comes the mood")
    assert near["words"] > near["old_words"] and not near["confirmed"]
    takes = [dict(kept, notes=1, gap_db=0), dict(made, notes=0, gap_db=20)]
    assert retakes.best(takes) is takes[1]
