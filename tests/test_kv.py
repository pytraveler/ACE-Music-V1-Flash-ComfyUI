"""Coverage for device-local caches (#5) and Dynamic VRAM without prefetch (#2)."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ace_music_flash.backends import kv, resolve


def test_legacy_host_can_import_bundled_encoders_without_managed_kv(monkeypatch):
    """Prevent unconditional imports from blocking backend resolution before the first song."""
    for file in ("ace_music_flash.py", "qwen35.py"):
        source = Path(kv.__file__).parent / "bundled" / file
        imports = [n for n in ast.parse(source.read_text("utf8")).body if isinstance(n, ast.ImportFrom)]
        assert not any(n.module == "comfy.model_state" for n in imports)
        assert not any(alias.name == "KVCacheModel" for n in imports for alias in n.names)
    monkeypatch.setitem(sys.modules, "comfy.text_encoders", SimpleNamespace(llama=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "comfy.model_state", None)
    assert kv.cache_state() is None


def test_managed_host_gets_a_new_state_per_stage(monkeypatch):
    llama = SimpleNamespace(KVCacheModel=object)
    monkeypatch.setitem(sys.modules, "comfy.text_encoders", SimpleNamespace(llama=llama))
    monkeypatch.setitem(sys.modules, "comfy.model_state", SimpleNamespace(ModelState=object))
    assert kv.cache_state() is not kv.cache_state()


def host(monkeypatch, dynamic, streams, nonblocking):
    mm = SimpleNamespace(NUM_STREAMS=streams, is_device_cpu=lambda d: d == "cpu",
                         device_supports_non_blocking=lambda d: nonblocking, text_encoder_device=lambda: "cuda:1")
    comfy = SimpleNamespace(memory_management=SimpleNamespace(aimdo_enabled=dynamic), model_management=mm)
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    return comfy


@pytest.mark.parametrize("dynamic,streams,nonblocking,device", [
    (True, 2, True, "cuda:1"),
    (True, 0, False, "cpu"),
    (False, 0, True, "cuda:1"),
])
def test_managed_cache_is_preserved(monkeypatch, dynamic, streams, nonblocking, device):
    host(monkeypatch, dynamic, streams, nonblocking)
    state, caches, managed = object(), [object()], [object()]

    class Model:
        def __init__(self, layers):
            assert layers is caches

        def load(self, snapshot, target):
            assert snapshot is state and target == device
            return SimpleNamespace(caches=managed)

    monkeypatch.setitem(sys.modules, "comfy.text_encoders.llama", SimpleNamespace(KVCacheModel=Model))
    assert kv.stage_caches(caches, state, device) is managed


@pytest.mark.parametrize("streams,nonblocking", [(0, True), (2, False)])
def test_no_prefetch_realizes_only_placeholders(monkeypatch, streams, nonblocking):
    host(monkeypatch, True, streams, nonblocking)
    monkeypatch.setitem(sys.modules, "comfy.text_encoders.llama", None)
    existing = SimpleNamespace(is_meta=False)
    empty = SimpleNamespace(is_meta=True, shape=(2, 4), new_zeros=lambda shape, device: (shape, device))
    packed = SimpleNamespace(scale=empty)
    cache = SimpleNamespace(storage=None, key=empty, value=existing)
    cache.state_tensors = lambda: dict(key=(cache, "key"), value=(cache, "value"), packed_scale=(packed, "scale"))
    layers = [cache]
    assert kv.stage_caches(layers, object(), "cuda:1") is layers
    assert cache.storage is None and cache.value is existing
    assert cache.key == packed.scale == ((2, 4), "cuda:1")


def test_dynamic_without_prefetch_selects_bundled(monkeypatch):
    comfy = host(monkeypatch, True, 0, True)
    comfy.samplers = comfy.supported_models = comfy.sd = comfy.model_detection = None
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "comfy_extras", SimpleNamespace(nodes_ace=None))
    monkeypatch.setitem(sys.modules, "comfy.text_encoders", SimpleNamespace(ace_music_flash=None))
    monkeypatch.setitem(sys.modules, "comfy.ldm.ace", SimpleNamespace(music_flash_decoder=None))
    monkeypatch.setattr(resolve, "bundled", lambda: ("ops", "local"))
    auto = resolve.resolve("auto")
    assert auto.name == "bundled" and "KV prefetch" in auto.reason
    with pytest.raises(RuntimeError, match="auto or bundled"):
        resolve.resolve("native")
