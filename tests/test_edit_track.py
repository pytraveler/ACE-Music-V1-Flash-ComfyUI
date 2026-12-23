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


@pytest.mark.parametrize("connected", [False, True])
def test_apply_saved_take_skips_inference_and_checks_source_and_edits(audio, monkeypatch, connected):
    import torch

    data, rate = songs.samples(audio)
    key = songs.save(data, rate, {}, "Imported audio")
    other = songs.save(-data, rate, {}, "Imported audio")
    items = [dict(op="retake", start=0.25, end=1.5, seed=7)]
    first, second = [songs.save(data * scale, rate, {}, "Edit Track", key, operations=items)
                     for scale in (0.25, 0.5)]
    node = edit_track.EditTrack()
    monkeypatch.setattr(edit_track.retakes, "render", lambda *args: pytest.fail("rendered a saved take"))
    monkeypatch.setattr(edit_track, "aligned", lambda *args: pytest.fail("aligned an existing take"))
    for selected, scale in [(second, 0.5), (first, 0.25)]:
        plan = dict(song=key, items=items, take=selected)
        out = node.edit(audio=audio, use_audio=connected, song_key=key,
                        align_lyrics=True, takes=2, edits=json.dumps(plan))
        assert out["ui"]["ace_track"][0]["output"] == selected
        assert torch.equal(out["result"][0]["waveform"], audio["waveform"] * scale)
    for change in (dict(song=other), dict(items=[dict(items[0], seed=9)]), dict(items=[]),
                   dict(take="../bad"), dict(take="a" * 64)):
        with pytest.raises(ValueError):
            node.edit(song_key=change.get("song", key), edits=json.dumps({**plan, **change}))
    with pytest.raises(ValueError, match="different song"):
        node.edit(audio=dict(audio, waveform=-audio["waveform"]), edits=json.dumps(plan))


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


def test_delete_many_is_atomic_and_keeps_unselected_previews(audio):
    """A render finishing during confirmation must not disappear with its original."""
    data, rate = songs.samples(audio)
    key = songs.save(data, rate, {}, "input")
    take = songs.save(data * .5, rate, {}, "edit", key)
    other = songs.save(-data, rate, {}, "other")
    songs.update(other, note="keep")
    for row in (key, take, other):
        songs.sound(row)
    recent = songs.save(data * .25, rate, {}, "edit", key)
    for ids in (None, [], key, [take, take], [take, "bad"], [take, None], [take, "0" * 64], [key, take]):
        with pytest.raises(ValueError):
            songs.delete_many(ids)
        assert len(songs.listing()) == 4
        assert set(songs.SOUNDS) == {key, take, other}
    songs.delete_many([take, recent])
    assert set(songs.SOUNDS) == {key, other}
    last = songs.save(data * .75, rate, {}, "edit", key)
    songs.delete_many([last, key])
    assert set(songs.SOUNDS) == {other}
    assert [(s["id"], s["note"]) for s in songs.listing()] == [(other, "keep")]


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


def test_track_compare_and_apply(tmp_path):
    """Exercise the actual window methods with browser events and ComfyUI queue calls stubbed."""
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed for the track window regression")
    js = Path(__file__).resolve().parents[1] / "web" / "js"
    work = tmp_path / "web" / "js"
    work.mkdir(parents=True)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (tmp_path / "package.json").write_text('{"type":"module"}', encoding="ascii")
    (scripts / "app.js").write_text("export const app = {registerExtension(){}};", encoding="ascii")
    (scripts / "api.js").write_text("export const api = {};", encoding="ascii")
    for name in ("aceflash_editlist.js", "aceflash_roll.js", "aceflash_songs.js", "aceflash_controls.js"):
        shutil.copyfile(js / name, work / name)
    shutil.copyfile(js / "aceflash_retakes.js", work / "aceflash_retakes.js")
    (work / "aceflash_score.js").write_text("export const openScoreFor=null;", encoding="ascii")
    source = (js / "aceflash_track.js").read_text(encoding="ascii")
    (work / "track.js").write_text(source.replace("buttonRow, confirmed,", "buttonRow,")
                                   + "\nexport {TrackWindow};", encoding="ascii")
    script = """
        import assert from 'node:assert/strict';
        import {app} from '../../scripts/app.js';
        import {TrackWindow} from './track.js';
        import {takeLabel} from './aceflash_retakes.js';
        const kept = {id:'same', seed:7, confirmed:false, words:.9, old_words:1, heard:'old text'};
        assert.match(takeLabel(kept, 'same'), /^Check words.*ASR heard the original words.*old text/);
        assert.doesNotMatch(takeLabel(kept, 'same'), /Suggested|90%/);
        assert.match(takeLabel({...kept, confirmed:true}, 'same'), /^Suggested/);
        const ops = [{op:'retake', start:4, end:7, seed:7}];
        const plan = JSON.stringify({song:'original',items:ops});
        const widgets = [{name:'song_key',value:'original'}, {name:'use_audio',value:true},
                         {name:'edits',value:plan}];
        const node = {widgets, inputs:[{name:'audio',link:1}]};
        const song = {id:'original',seconds:20,words:[],bars:[]};
        const take = {...song,id:'second',operations:ops};
        const section = {from:4,to:7};
        const t = Object.assign(Object.create(TrackWindow.prototype), {
            node, payload:{song,take}, current:song, view:{from:3,span:9},
            selection:section, loop:section, until:7, sound:{currentTime:5.5},
            split:{}, words:{}, hint:{}, pickup:{parentElement:{}}, snapLabel:{}, snapWords:{parentElement:{}},
            timer:null, paintWords(){}, paintButtons(){}, paintTakes(){}, refresh(){},
            showAudioTools(){}, setStatus(){}, close(){this.isClosed=true},
            playSong(...args){this.resumed=args}
        });
        t.showTake(true,true);
        const change = [{op:'words', start:6.78, end:29.24, seed:7, lyrics:'abc'}];
        widgets[2].value = JSON.stringify({song:'original',items:change});
        take.operations = change;
        t.payload.takes = [{id:'first',word_start:9,word_end:10},{id:'second',word_start:23.98,word_end:25.02}];
        assert.deepEqual(t.madeSpan(), [23.98,25.02]);
        widgets[2].value = plan;
        assert.deepEqual(t.madeSpan(), [4,7]);
        take.operations = ops;
        t.payload.takes = [];
        assert.deepEqual(t.resumed,[5.5,7,section]);
        assert.equal(t.selection,section);
        assert.equal(t.view.from,3);
        assert.deepEqual(t.seam(0),{edge:0, anchor:4, from:0, to:8});
        assert.deepEqual(t.seam(1),{edge:1, anchor:7, from:3, to:11});
        take.operations=[{op:'cut',start:5,end:8}];
        take.seconds=17;
        t.loop=t.seam(1);
        t.sound={currentTime:5.5};
        t.showTake(false,true);
        assert.deepEqual(t.resumed,[8.5,null,{edge:1,anchor:8,from:4,to:12}]);
        t.loop=t.resumed[2];
        t.sound={currentTime:8.75};
        t.showTake(true,true);
        assert.deepEqual(t.resumed,[5.75,null,{edge:1,anchor:5,from:1,to:9}]);
        take.operations=ops;
        take.seconds=20;
        let questions=0, choice=false;
        globalThis.confirmed = async (_,options)=>{questions++;assert.ok(options.alternative);return choice};
        const calls=[];
        app.graph={links:{1:{origin_id:5}}, getNodeById:()=>({})};
        const queue=async (...args)=>calls.push([args,widgets[1].value,JSON.parse(widgets[2].value).take]);
        app.queuePrompt=queue;
        for(const field of ['working','draft','takeRequest','isClosed']){
            t[field]=true; await t.applyAndRun(); t[field]=false;
        }
        t.edited=false; await t.applyAndRun(); t.edited=true;
        widgets[2].value=plan.replace('"seed":7','"seed":8');
        await t.applyAndRun(); widgets[2].value=plan;
        assert.equal(questions,0);
        await Promise.all([t.applyAndRun(),t.applyAndRun()]);
        assert.equal(questions,1);
        assert.equal(calls.length,0);
        choice=true;
        for(const failure of [async()=>false,async()=>{throw Error('offline')}]){
            app.queuePrompt=failure; await t.applyAndRun();
            assert.ok(widgets[1].value && !t.isClosed && !t.queueingWorkflow);
            assert.equal(widgets[2].value,plan);
        }
        app.queuePrompt=queue;
        for(choice of ['alternative',true,true]){
            t.isClosed=false;await Promise.all([t.applyAndRun(),t.applyAndRun()]);
            assert.ok(t.isClosed && !t.queueingWorkflow);
            assert.equal(node.inputs[0].link,1);
        }
        assert.equal(questions,5);
        assert.deepEqual(calls,[[[0,1],true,'second'],[[0,1],false,'second'],[[0,1],false,'second']]);
    """
    subprocess.run([node, "--input-type=module", "-e", script], cwd=work, check=True, timeout=20)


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
        import {remainingEdits, sourceSpan, seamLoop} from './aceflash_editlist.js';
        const song={seconds:20,bars:[[0],[4],[8],[12],[16]]};
        const at=(op,seconds=20,edge=1,report={})=>seamLoop(song,
            {seconds,operations:[{op,start:1,end:19}]},report,true,edge);
        assert.deepEqual(at("mute",20,0),{edge:0,anchor:1,from:0,to:8});
        assert.deepEqual(at("mute"),{edge:1,anchor:19,from:12,to:20});
        assert.deepEqual(at("cut",2),{edge:1,anchor:1,from:0,to:2});
        assert.equal(at("words",20,1,{word_start:8,word_end:10}).anchor,10);
        assert.equal(at("continue",34).anchor,20);
        assert.equal(at("break",24).anchor,5);
        assert.equal(seamLoop(song,{seconds:20,operations:[]},null,true,0),null);
        assert.equal(seamLoop(song,{seconds:20,operations:[{op:'move',start:4,end:8,before:5}]},
            null,true,0).anchor,12);
        assert.equal(seamLoop(song,{seconds:14,operations:[{op:'cut',start:2,end:6},
            {op:'cut',start:13,end:15}]},null,true,1).anchor,9);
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
