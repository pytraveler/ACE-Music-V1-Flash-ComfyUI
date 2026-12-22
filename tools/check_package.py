"""Check release artifacts and import the entry point without ComfyUI."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile


def check(root, kind):
    files = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    required = {
        "__init__.py", "pyproject.toml", "requirements.txt", "LICENSE", "NOTICE.md",
        "licenses/Apache-2.0.txt", "ace_music_flash/writers.json", "ace_music_flash/nodes.py",
        "ace_music_flash/backends/bundled/local.py", "ace_music_flash/backends/bundled/qwen35.py",
        "ace_music_flash/backends/kv.py", "ace_music_flash/backends/sampling.py", "ace_music_flash/conditioning.py",
        "ace_music_flash/sheetsage/refined.py", "ace_music_flash/vendor/sheetsage2_refined/LICENSE",
        *(f"ace_music_flash/vendor/sheetsage2_refined/{name}.py" for name in
          "__init__ bar_tracker beats decoder encoder engine grammar heads model pipeline theory transcribe vocab".split()),
        "ace_music_flash/save_song.py", "ace_music_flash/songs.py", "ace_music_flash/edit_track.py", "web/js/aceflash_track.js", "web/js/aceflash_songs.js",
        "ace_music_flash/retakes.py", "ace_music_flash/adapters.py", "web/js/aceflash_retakes.js",
        "ace_music_flash/word_edit.py", "ace_music_flash/word_tokens.py", "ace_music_flash/pickup.py",
        "ace_music_flash/vendor/ms2.py", "ace_music_flash/vendor/hissyfilter.py",
        "ace_music_flash/enhancer.py", "ace_music_flash/spectral.py", "web/js/aceflash_options.js",
        "example_workflows/14 - Audio enhancer.json", "docs/enhancer.jpg",
        "ace_music_flash/import_audio.py", "example_workflows/13 - Import audio.json",
        "web/js/aceflash_editlist.js", "ace_music_flash/service.py", "web/js/aceflash_service.js",
        "ace_music_flash/backends/bundled/music_flash_decoder.py", "ace_music_flash/backends/native.py",
        "locales/ru/nodeDefs.json", "web/js/aceflash_plan.js", "web/js/aceflash_controls.js",
        "ace_music_flash/load_abc.py", "ace_music_flash/score_files.py", "web/js/aceflash_save.js", "docs/load_abc.jpg",
        "ace_music_flash/load_midi.py", "ace_music_flash/vendor/yue2_music/abc_tools.py",
        "web/js/vendor/abcjs-LICENSE.md", "web/js/vendor/abcjs-basic-min.cjs",
        *(f"web/js/piano/{pitch}.ogg" for pitch in range(21, 109, 3)),
        *(f"web/js/aceflash_{name}.js" for name in "editor styles sheet score roll piano midi sounds".split()),
        "ace_music_flash/transcribe.py", "ace_music_flash/vocals_only.py", "ace_music_flash/asr/aligner.py",
        "ace_music_flash/asr/review.py", "web/js/aceflash_review.js", "docs/review.jpg",
        "ace_music_flash/discovery.py", "ace_music_flash/quantized.py", "ace_music_flash/languages.py",
        *(f"ace_music_flash/{name}/{file}.py" for name in ("asr", "whisper", "vocals", "sheetsage")
          for file in ("__init__", "runtime", "model", "network")),
        "web/js/aceflash_writers.js", "web/js/flash_notices.js",
        "docs/save.jpg", "docs/cover.jpg", "docs/vocals.jpg", "docs/track.jpg", "docs/takes.jpg", "docs/songs.jpg", "docs/service.jpg",
        "README.md", "README_RU.md", "README_ZH.md", "CHANGELOG.md", "CHANGELOG_RU.md",
    }
    if kind != "registry":
        required.add("tests/test_flash.py")
    assert not required - files, required - files
    if kind != "source":
        for name in files:
            assert not name.startswith(("tools/", ".github/", "dev-junction", ".git", "scratch/", "output/")), name
            assert name not in ("comfyui-path.txt", "ROADMAP.md", ".env", ".mcp.json"), name
            assert not name.endswith((".gguf", ".part", ".safetensors", ".ckpt", ".flac", ".pyc")), name
            assert kind != "registry" or not name.startswith("tests/"), name
    examples = sorted((root / "example_workflows").glob("*.json"))
    assert len(examples) >= 14
    for example in examples:
        assert example.with_suffix(".jpg").is_file()
        graph = json.loads(example.read_text("utf8"))
        for node in graph["nodes"]:
            if node["type"] == "LoadAudio":
                assert not node["widgets_values"][0]
            assert not set(node["properties"]) & {"aceflash_source", "ace_flash_result", "aceflash_lyrics_review"}, example
        ids = {node["id"] for node in graph["nodes"]}
        assert all(link[1] in ids and link[3] in ids for link in graph["links"])
        nodes = {node["id"]: node for node in graph["nodes"]}
        for link, source, output, target, slot, kind_name in graph["links"]:
            port = nodes[source]["outputs"][output]
            socket = nodes[target]["inputs"][slot]
            assert link in port["links"] and socket["link"] == link, example
            assert port["type"] == kind_name, example
    with tempfile.TemporaryDirectory() as folder:
        for key in ("HOME", "USERPROFILE", "HF_HOME", "HF_HUB_CACHE", "OLLAMA_MODELS",
                    "ACE_FLASH_MODELS_ROOT", "ACE_FLASH_OLLAMA_MODELS"):
            os.environ[key] = folder
        spec = importlib.util.spec_from_file_location("flash_check", root / "__init__.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        from flash_check.ace_music_flash import paths

        paths.user_dir = lambda: folder
        assert len(module.NODE_CLASS_MAPPINGS) == 19
        for node in module.NODE_CLASS_MAPPINGS.values():
            assert node.INPUT_TYPES()["required"]
            assert callable(getattr(node, node.FUNCTION))
    print(kind, "OK", len(examples), "examples")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) > 2 else "source")
