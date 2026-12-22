"""Regression checks using small synthetic headers, no weights or network."""

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import pytest

from ace_music_flash import checkpoints as ck, download, nodes, planning
from ace_music_flash.backends import resolve
from ace_music_flash.constants import DEFAULTS


def test_split_groups_pause_the_allocation_graph_only_between_groups():
    """Keep ComfyUI #18385 when updating the bundled engine, including in CPU-only CI."""
    source = Path(resolve.__file__).parent / "bundled" / "ace_music_flash.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    lm = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FlashLM")
    step = next(n for n in lm.body if isinstance(n, ast.FunctionDef) and n.name == "step")
    calls = [n for n in ast.walk(step) if isinstance(n, ast.Call) and ast.unparse(n.func) == "inject"]
    pauses = [n for n in ast.walk(step) if isinstance(n, ast.With)
              and any(ast.unparse(item.context_expr) == "prefetch.pause_malloc_graph()" for item in n.items)]
    assert len(pauses) == 1
    guarded = set(ast.walk(pauses[0]))
    assert {ast.unparse(call): call in guarded for call in calls} == {
        "inject(visit)": True, "inject(offset)": False,
    }


def header(dtype=None):
    data = {k: {"data_offsets": [0, 1]} for k in ck.KEYS}
    data.update({"text_encoders.ace_" + k + "_tokenizer_json": {"data_offsets": [0, 1]} for k in ("lm", "dit")})
    if dtype:
        for prefix in ("model.diffusion_model", "text_encoders.lm"):
            data[prefix + ".layers.0.mlp.down_proj.weight"] = {"dtype": dtype, "data_offsets": [0, 1]}
    raw = json.dumps(data).encode()
    return len(raw).to_bytes(8, "little") + raw + b"x"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(ck, "roots", lambda: [tmp_path])
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(
        get_filename_list=lambda _: [p.name for p in tmp_path.glob("*.safetensors")]))
    monkeypatch.setattr(download, "access_token", lambda: None)
    monkeypatch.setattr(download, "_get", lambda *a, **k: pytest.fail("unexpected network"))
    return tmp_path


def test_checkpoint_presets_preserve_auto_and_manual_selection(folder):
    choices = nodes.Options.INPUT_TYPES()["required"]["checkpoint"][0]
    assert choices == ["auto", ck.INT8, ck.BF16]
    int8 = folder / ck.NAME
    int8.write_bytes(header("I8"))
    with pytest.raises(FileNotFoundError, match=ck.BF16_NAME):
        ck.resolve(ck.BF16, "off")
    bf16 = folder / "renamed.safetensors"
    bf16.write_bytes(header("BF16"))
    assert ck.resolve() == ck.resolve(ck.INT8) == (int8.name, int8)
    assert ck.resolve(ck.BF16, "off") == (bf16.name, bf16)
    (folder / "other.safetensors").write_bytes(header("BF16"))
    with pytest.raises(ValueError, match="Multiple"):
        ck.resolve(ck.BF16)
    assert ck.resolve(bf16.name) == (bf16.name, bf16)
    (folder / ck.BF16_NAME).write_bytes(header("I8"))
    with pytest.raises(ValueError, match="does not match"):
        ck.resolve(ck.BF16)


def test_select_bf16_downloads_only_the_pinned_checkpoint(folder, monkeypatch):
    calls = []

    def fetch(repo, item, revision, token, base, report):
        calls.append((repo, item.repo_path, revision, item.size, item.sha256))
        Path(item.dest).write_bytes(header("BF16"))

    monkeypatch.setattr(download, "fetch_item", fetch)
    monkeypatch.setattr(download, "check_space", lambda *args: None)
    (folder / ck.NAME).write_bytes(header("I8"))
    assert ck.resolve(ck.BF16) == ck.resolve(ck.BF16, "off") == (ck.BF16_NAME, folder / ck.BF16_NAME)
    assert calls == [(ck.BF16_REPO, ck.BF16_NAME, ck.BF16_REVISION, ck.BF16_SIZE, ck.BF16_SHA)]
    assert ck.resolve()[0] == ck.NAME


def test_local_renamed_and_replaced(folder):
    path = folder / "renamed.safetensors"
    path.write_bytes(header())
    assert ck.resolve() == (path.name, path)
    assert ck.resolve(policy="off")[1] == path
    identity = nodes.GenerateSong.IS_CHANGED()
    path.write_bytes(header()[:-1])
    assert identity != nodes.GenerateSong.IS_CHANGED()
    with pytest.raises(ValueError):
        ck.resolve(path.name)
    with pytest.raises(FileNotFoundError, match=ck.NAME):
        ck.resolve(policy="off")
    with pytest.raises(FileNotFoundError, match="selected"):
        ck.resolve("missing.safetensors")


@pytest.mark.parametrize("name", ["../a.safetensors", "D:/a.safetensors", "//host/a.safetensors",
                                  r"..\a.safetensors", "/etc/x.safetensors", "weights.ckpt",
                                  r"sub\../a.safetensors", "file:stream.safetensors",
                                  "a\0b.safetensors", None])
def test_relative_only(folder, name):
    with pytest.raises(ValueError):
        ck.resolve(name)


def link_to(link, target):
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows requires permission to create symbolic links")
        raise


def test_checkpoint_file_link(folder, monkeypatch):
    outside = folder / "archive"
    outside.mkdir()
    target = outside / "model.safetensors"
    target.write_bytes(header())
    models = folder / "checkpoints"
    models.mkdir()
    monkeypatch.setattr(ck, "roots", lambda: [models])
    monkeypatch.setattr(sys.modules["folder_paths"], "get_filename_list", lambda _: [ck.NAME])
    link = models / ck.NAME
    link_to(link, target)
    assert ck.choices() == [ck.NAME]
    assert ck.resolve() == ck.resolve(ck.NAME, "off") == (ck.NAME, link)
    target.write_bytes(header()[:-1])
    assert ck.choices() == []
    with pytest.raises(ValueError, match="Invalid or incomplete"):
        ck.resolve()
    assert target.read_bytes() == header()[:-1]
    link.unlink()
    link.write_bytes(header())
    assert ck.resolve() == (ck.NAME, link)


def test_checkpoint_directory_link(folder, monkeypatch):
    models = folder / "checkpoints"
    models.mkdir()
    archive = folder / "archive"
    archive.mkdir()
    (archive / ck.NAME).write_bytes(header())
    monkeypatch.setattr(ck, "roots", lambda: [models])
    link_to(models / "remote", archive)
    name = "remote/" + ck.NAME
    assert ck.resolve(name, "off") == (name, models / name)
    with pytest.raises(ValueError, match="relative"):
        ck.resolve("remote/../archive/" + ck.NAME)


@pytest.mark.parametrize("suffix", ["", ".part"])
def test_no_download_through_link(folder, suffix):
    target = folder / "missing"
    link = folder / (ck.NAME + suffix)
    link_to(link, target)
    with pytest.raises(ValueError, match="symbolic link"):
        ck.resolve()
    assert link.is_symlink() and not target.exists()


def test_one_transfer_and_resume(folder, monkeypatch):
    raw = header()
    part = folder / (ck.NAME + ".part")
    part.write_bytes(raw[:9])
    monkeypatch.setattr(ck, "SIZE", len(raw))
    monkeypatch.setattr(ck, "SHA", hashlib.sha256(raw).hexdigest())
    calls = []

    class Reply:
        status_code = 206

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_content(self, chunk_size):
            assert not (folder / ck.NAME).exists()
            yield raw[9:]

    def receive(url, headers, stream):
        calls.append(headers["Range"])
        return Reply()

    monkeypatch.setattr(download, "_get", receive)
    monkeypatch.setattr(download, "_requests", lambda: SimpleNamespace())
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: ck.resolve(), range(2)))
    assert results == [(ck.NAME, folder / ck.NAME)] * 2
    assert calls == ["bytes=9-"]
    assert not part.exists()


def test_never_publish_wrong_digest(folder):
    part = folder / "file.part"
    part.write_bytes(b"bad")
    dest = folder / "file"
    with pytest.raises(download.DownloadError, match="SHA-256"):
        download._finalize(str(part), download.Item("file", str(dest), 3, "bad"))
    assert not dest.exists() and not part.exists()


def test_backend_resolution(monkeypatch):
    monkeypatch.setattr(resolve.native, "operations", lambda: "ops")
    monkeypatch.setitem(sys.modules, "comfyui_version", SimpleNamespace(__version__="test"))
    assert resolve.resolve("auto").name == "native"

    def absent():
        raise ImportError("No Flash")

    monkeypatch.setattr(resolve.native, "operations", absent)
    monkeypatch.setattr(resolve, "bundled", lambda: ("ops", "local"))
    assert resolve.resolve("auto").name == "bundled"
    with pytest.raises(RuntimeError, match="Native"):
        resolve.resolve("native")
    def partial():
        raise RuntimeError("Missing native AB3")

    monkeypatch.setattr(resolve.native, "operations", partial)
    assert resolve.resolve("auto").name == "bundled"
    with pytest.raises(RuntimeError, match="Missing native AB3"):
        resolve.resolve("native")
    monkeypatch.setattr(resolve, "bundled", absent)
    with pytest.raises(RuntimeError, match="Bundled"):
        resolve.resolve("auto")


@pytest.mark.parametrize("kind", [nodes.GenerateSong, nodes.Plan, nodes.PlanBatch])
def test_duration_mode_is_appended_to_existing_widgets(kind):
    fields = kind.INPUT_TYPES()["optional"]
    assert list(fields)[-1] == "duration_mode"
    assert fields["duration_mode"][0] == ["maximum", "fixed"]


def test_fixed_duration_validation_before_model_load():
    from ace_music_flash import generation

    with pytest.raises(ValueError, match="positive duration"):
        nodes.GenerateSong().generate("piano", "", 0, 7, duration_mode="fixed")
    with pytest.raises(ValueError, match="backend auto or bundled"):
        generation.prepare("piano", "", 120, "", {"backend": "native"}, None, "fixed")


def test_dit_caption_is_appended_and_validated_before_loading():
    from ace_music_flash import generation

    fields = nodes.Options.INPUT_TYPES()["optional"]
    assert list(fields)[-2:] == ["save_song", "dit_caption"]
    assert fields["dit_caption"][0] == ["plan", "input"]
    assert nodes.Options().build()[0]["dit_caption"] == "plan"
    with pytest.raises(ValueError, match="backend auto or bundled"):
        generation.Session({"backend": "native", "dit_caption": "input"}, None)
    with pytest.raises(ValueError, match="caption source"):
        generation.Session({"dit_caption": "other"}, None)


def test_sampling_choices_reach_the_renderer_and_metadata(monkeypatch):
    from ace_music_flash import generation

    fields = nodes.Options.INPUT_TYPES()["required"]
    assert fields["sampler"][0] == ["ab3", "euler", "heun", "dpmpp_2m", "midpoint"]
    assert fields["scheduler"][0] == ["simple", "normal", "beta"]
    monkeypatch.setitem(sys.modules, "comfyui_version", SimpleNamespace(__version__="test"))
    zero = SimpleNamespace(zero_out=lambda cond: ("negative",))
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(ConditioningZeroOut=lambda: zero))
    monkeypatch.setattr(generation, "check_tokens", lambda *args: None)
    monkeypatch.setattr(generation, "stage", lambda *args: None)
    session = generation.Session.__new__(generation.Session)
    session.model = session.clip = session.progress = None
    session.name, session.adapters = "flash", []
    calls = []
    runtime = SimpleNamespace(sample=lambda *args: calls.append(args) or args[3])
    session.backend = SimpleNamespace(name="bundled", revision="test", reason="", runtime=runtime)
    codes = SimpleNamespace(shape=(1, 2), reshape=lambda n: SimpleNamespace(tolist=lambda: [1, 2]))
    latent = {"samples": SimpleNamespace(shape=(1, 128, 2))}
    encodes = []
    session.ops = SimpleNamespace(
        TextEncodeAceMusicFlash=SimpleNamespace(execute=lambda *a, **k: encodes.append(k) or SimpleNamespace(
            result=([[None, {"audio_codes": codes}]], 0.08))),
        EmptyAceMusicFlashLatentAudio=SimpleNamespace(execute=lambda *a: SimpleNamespace(result=(latent,))))
    session.decode = lambda *args: (None, "")
    plan = dict(format="ace-flash-plan/1", caption="pop", lyrics="", duration=0.08, lm_seed=7,
                score_abc="", plan_yaml="", score_source="none")
    for sampler in fields["sampler"][0]:
        for scheduler in fields["scheduler"][0]:
            session.opts = nodes.Options().build(sampler=sampler, scheduler=scheduler)[0]
            info = session.render(plan)[1]["info"]
            assert calls[-1][4:] == (7, 15, 1.0, sampler, scheduler)
            assert (info["sampler"], info["scheduler"]) == (sampler, scheduler)
            assert "splice" not in encodes[-1]
    with monkeypatch.context() as patch:
        patch.setattr(generation, "plan_data", lambda text: {"caption": "layered vocals"})
        supplied = dict(plan, plan_yaml="caption: layered vocals")
        for source, expected in (("plan", "layered vocals"), ("input", "pop")):
            session.opts = nodes.Options().build(dit_caption=source)[0]
            info = session.render(supplied)[1]["info"]
            assert info["effective_caption"] == expected
            assert info["plan_yaml"] == supplied["plan_yaml"] == encodes[-1]["plan_mode"]["plan"]
            assert encodes[-1].get("dit_caption", "plan") == source
    with monkeypatch.context() as patch:
        patch.setattr(generation, "plan_data", lambda text: {})
        info = session.render(plan, score_abc="Q:3/8=140", plan_yaml="bpm: 75")[1]["info"]
        assert info["plan_yaml"] == "bpm: 75"
    session.opts = nodes.Options().build()[0]
    session.opts["duration_mode"] = "fixed"
    session.render(plan)
    assert encodes[-1]["splice"] == ([], 2, [])
    with pytest.raises(RuntimeError, match="requested number"):
        session.render(dict(plan, duration=120))
    session.render(plan, splice=([1], 1, []))
    assert encodes[-1]["splice"] == ([1], 1, [])


@pytest.mark.parametrize("option", ["sampler", "scheduler"])
def test_invalid_sampling_setting_fails_before_loading_weights(option):
    from ace_music_flash import generation

    with pytest.raises(ValueError, match="Unsupported Flash sampling"):
        generation.Session({option: "unknown"}, None)


def test_schemas_and_metadata(folder):
    spec = nodes.Options.INPUT_TYPES()
    fields = {**spec["required"], **spec["optional"]}
    defaults = {k: v[1]["default"] if len(v) > 1 else v[0][0] for k, v in fields.items()}
    assert defaults == DEFAULTS == nodes.Options().build()[0]
    assert len(nodes.NODE_CLASS_MAPPINGS) == 19
    info = dict(format="ace-flash-info/1", lm_seed=0, sampler_seed=2**53-1, steps=15,
                lyrics="test", caption="cap", model_name="flash", score_abc="abc", plan_yaml=None)
    out = nodes.GenerationInfo().parse(json.dumps(info))
    assert out[1] == 0 and out[6:] == (2**53-1, "abc", "")
    del info["lm_seed"]
    with pytest.raises(ValueError, match="lm_seed"):
        nodes.GenerationInfo().parse(json.dumps(info))


def test_select_plan():
    item = {"score_abc": "X:1", "plan_yaml": "bpm: 120"}
    assert nodes.SelectPlan().select([item], 8)["result"] == (item, "X:1", "bpm: 120")
    with pytest.raises(ValueError):
        nodes.SelectPlan().select([], 0)


def test_prompt_limits():
    for length in (0, 0.08, 600):
        planning.validate("music", "[Verse]", length)
    for length in (-1, 0.04, 601):
        with pytest.raises(ValueError):
            planning.validate("music", "", length)
    with pytest.raises(ValueError, match="4096"):
        planning.validate("music", "\u044f" * 4096, 31)
    assert planning.duration_limit(0, "", "M:4/4\nQ:1/4=120\nV: 1\nA|B|\nV: 2\nZ2|\nV: 1\nC|")[0] == 10
    assert planning.duration_limit(12, "", "") == (12, "explicit")


def test_no_download_on_invalid_input(monkeypatch):
    monkeypatch.setattr(ck, "resolve", lambda *a: pytest.fail("touched weights"))
    with pytest.raises(ValueError, match="caption"):
        nodes.GenerateSong().generate("", "", 10, 7)


def test_incomplete_gguf(tmp_path, monkeypatch):
    from ace_music_flash import llm

    first = tmp_path / "big-00001-of-00002.gguf"
    first.write_bytes(b"gguf")
    monkeypatch.setattr(llm, "_kind", lambda _: {"why": ""})
    assert "missing GGUF part" in llm.unfit(str(first))


def test_supplied_score_is_required_before_loading(monkeypatch):
    monkeypatch.setattr(ck, "resolve", lambda *a: pytest.fail("touched weights"))
    with pytest.raises(ValueError, match="ABC"):
        nodes.GenerateSong().generate("piano", "", 10, 7, options={"score_mode": "provided"})


def test_writer_instrumental_and_repair(monkeypatch):
    from ace_music_flash import llm, write_song

    seeds = []
    answers = iter(["Piano instrumental, 80 BPM", "Missing lyrics", "STYLE\nPop, 120 BPM\nLYRICS\n[Verse]\nRain falls"])

    def respond(path, messages, seed, *args, **kwargs):
        seeds.append(seed)
        return next(answers)

    monkeypatch.setenv("ACE_FLASH_CONSOLE_PROGRESS", "0")
    monkeypatch.setattr(llm, "run", respond)
    monkeypatch.setattr(llm, "resolve", lambda *args: "test.gguf")
    monkeypatch.setattr(llm, "unload", lambda: None)
    monkeypatch.setattr(write_song.devices, "validate", lambda value: value)
    call = nodes.WriteSong().write
    assert call("piano", "auto", "auto", "short", 0, False, instrumental=True)[1] == ""
    assert "Rain falls" in call("rain", "auto", "auto", "short", 7, False)[1]
    assert seeds == [0, 7, 8]


def test_cover_synchronizes_the_generated_plan_but_keeps_user_yaml(monkeypatch):
    pytest.importorskip("yaml")
    from ace_music_flash import generation

    calls = []

    def make_plan(*args, **kwargs):
        calls.append(kwargs["max_abc_tokens"])
        return SimpleNamespace(result=("ignore me", "language: ru\ncaption: swing\nbpm: 75"))

    session = generation.Session.__new__(generation.Session)
    session.ops = SimpleNamespace(AceMusicFlashGenerateABC=SimpleNamespace(execute=make_plan))
    session.progress = session.clip = None
    session.backend = SimpleNamespace(name="test", revision="123")
    session.opts, session.name = DEFAULTS.copy(), "flash"
    monkeypatch.setattr(generation, "check_tokens", lambda *a: None)
    monkeypatch.setattr(generation, "stage", lambda *a: None)
    score = "X:1\nM:3/4\nQ:1/4=104\nK:Cm\nV: Vocal\nC3|"
    for supplied in ["", "caption: waltz\nbpm: 94"]:
        plan = session.plan("folk", "[Verse]\nRain", 28, 1, score, supplied)
        assert plan["score_abc"] == score and plan["score_source"] == "provided"
        if supplied:
            assert plan["plan_yaml"] == supplied
        else:
            assert planning.plan_data(plan["plan_yaml"]) == dict(
                bpm=104, timesignature=3, duration=28, caption="swing", language="ru", keyscale="C minor")
    assert calls == [1]
    session.ops.AceMusicFlashGenerateABC.execute = lambda *a, **k: SimpleNamespace(
        result=(score, k["plan_mode"].get("plan", "bpm: 75")))
    for supplied in ["", "bpm: 88"]:
        plan = session.plan("folk", "", 28, 1, "", supplied, force=True)
        assert planning.plan_data(plan["plan_yaml"])["bpm"] == (88 if supplied else 104)
    session.opts["duration_mode"] = "fixed"
    plan = session.plan("folk", "", 119.99, 1, score, "")
    assert plan["duration"] == 120
    assert plan["options"]["duration_mode"] == "fixed"
    assert planning.plan_data(plan["plan_yaml"])["duration"] == 120


def test_decode_overrides_separation_without_changing_latents(monkeypatch):
    from ace_music_flash import generation

    items = []
    info = dict(render_options=dict(vocals_only=True, steps=17), model_name="flash", backend_used="bundled")
    data = dict(format="ace-flash-latents/1", info=info)

    def fake(opts, unique_id, pinned):
        items.append(opts)
        return SimpleNamespace(decode=lambda tensor: (tensor, ""))

    monkeypatch.setattr(generation, "Session", fake)
    for options in (None, {"vocals_only": False, "steps": 10}):
        assert nodes.DecodeLatents().decode(data, options=options)[0] is data
    assert [opts["vocals_only"] for opts in items] == [True, False]
    assert all(opts["steps"] == 17 for opts in items)
    assert info["render_options"]["vocals_only"] is True
