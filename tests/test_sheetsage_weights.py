"""Finding and fetching SheetSage2's weights, without the 1.3 GB file."""

from __future__ import annotations

import os

import pytest

from ace_music_flash import constants, discovery, download, paths
import json
import struct


def write_safetensors(path, names):
    header = {name: {"dtype": "F32", "shape": [1], "data_offsets": [4*i, 4*i+4]} for i, name in enumerate(names)}
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(len(names)*4))

SHEETSAGE_KEYS = list(constants.SHEETSAGE_MARKERS) + ["decoder.layers.0.fc1.weight", "encoder.layers.0.attn.key_proj.weight"]


@pytest.fixture(autouse=True)
def forget_identifications(monkeypatch):
    discovery._identified.cache_clear()


def test_the_published_name_is_found_in_an_audio_encoders_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    folder = tmp_path / "audio_encoders"
    folder.mkdir()
    write_safetensors(folder / constants.SHEETSAGE_NAME, SHEETSAGE_KEYS)
    assert discovery.find_sheetsage() == str(folder / constants.SHEETSAGE_NAME)


def test_a_renamed_file_is_found_by_its_tensors(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    write_safetensors(tmp_path / "transcriber.safetensors", SHEETSAGE_KEYS)
    write_safetensors(tmp_path / "other.safetensors", ["model.weight"])
    assert discovery.find_sheetsage() == str(tmp_path / "transcriber.safetensors")


def test_sheetsage_dropped_into_a_vae_folder_is_not_taken_for_the_yue2_decoder(tmp_path):
    """Its decoder keys would pass the VAE check, which runs after this one."""
    write_safetensors(tmp_path / "vae.safetensors", SHEETSAGE_KEYS)
    assert discovery.identify(str(tmp_path / "vae.safetensors")) == "sheetsage"


def test_nothing_found_is_an_empty_answer(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    write_safetensors(tmp_path / "other.safetensors", ["decoder.layers.0.weight"])
    assert discovery.find_sheetsage() == ""


def test_a_downloaded_comfy_org_repository_beside_the_checkout_is_searched(tmp_path, monkeypatch):
    monkeypatch.delenv(paths.ENV_ROOT, raising=False)
    monkeypatch.setattr(paths, "_folder_paths", lambda: None)
    monkeypatch.setattr(paths, "hf_cache_roots", lambda: [])
    monkeypatch.setattr(paths, "checkout_sibling_root", lambda: str(tmp_path))
    folder = tmp_path / "ComfyOrg-YuE2" / "audio_encoders"
    folder.mkdir(parents=True)
    write_safetensors(folder / constants.SHEETSAGE_NAME, SHEETSAGE_KEYS)
    assert str(folder) in paths.sheetsage_roots()
    assert discovery.find_sheetsage() == str(folder / constants.SHEETSAGE_NAME)


def test_the_refusal_names_the_link_the_folder_and_where_it_looked(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    message = discovery.sheetsage_missing_message([str(tmp_path)])
    assert "https://huggingface.co/Comfy-Org/YuE2/resolve/" + constants.AUX_REVISIONS[constants.REPACK_REPO] + "/audio_encoders/sheetsage2_bf16.safetensors" in message
    assert os.path.join(str(tmp_path), "audio_encoders", constants.SHEETSAGE_NAME) in message
    assert "Looked in 1 place" in message and "CC BY-NC 4.0" in message


def test_the_download_lands_in_audio_encoders(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "audio_encoders_root", lambda: str(tmp_path))
    fetched = []
    monkeypatch.setattr(download, "fetch", lambda repo, wanted, title, progress=None: fetched.append((repo, wanted, title)))
    assert download.fetch_sheetsage() == str(tmp_path / constants.SHEETSAGE_NAME)
    repo, wanted, title = fetched[0]
    assert repo == "Comfy-Org/YuE2"
    assert wanted == {"audio_encoders/sheetsage2_bf16.safetensors": str(tmp_path / constants.SHEETSAGE_NAME)}
    assert "1.29 GB" in title or "1.3" in title


def test_nothing_is_fetched_when_the_file_is_here(monkeypatch):
    monkeypatch.setattr(discovery, "find_sheetsage", lambda roots=None: "here.safetensors")
    monkeypatch.setattr(download, "fetch_sheetsage", lambda progress=None: pytest.fail("fetched"))
    assert download.ensure_sheetsage({"download": "off"}) == "here.safetensors"


def test_downloading_off_explains_instead_of_fetching(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    monkeypatch.setattr(download, "fetch_sheetsage", lambda progress=None: pytest.fail("fetched"))
    with pytest.raises(FileNotFoundError) as refused:
        download.ensure_sheetsage({"download": "off"})
    assert "audio_encoders" in str(refused.value) and "'download' in ACE Flash Options" in str(refused.value)


@pytest.mark.parametrize("choice", ["auto", "comfy-org", "original"])
def test_every_other_download_choice_fetches_the_comfy_org_file(monkeypatch, tmp_path, choice):
    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    monkeypatch.setattr(download, "fetch_sheetsage", lambda progress=None: "fetched.safetensors")
    assert download.ensure_sheetsage({"download": choice}) == "fetched.safetensors"


def test_published_name_cannot_mask_wrong_or_truncated_weights(tmp_path):
    path = tmp_path / constants.SHEETSAGE_NAME
    write_safetensors(path, ["other"])
    assert not discovery.find_sheetsage([str(tmp_path)])
    write_safetensors(path, SHEETSAGE_KEYS)
    path.write_bytes(path.read_bytes()[:-1])
    assert not discovery.find_sheetsage([str(tmp_path)])


def test_pinned_download_checks_digest(monkeypatch, tmp_path):
    repo = constants.REPACK_REPO
    rev = constants.AUX_REVISIONS[repo]
    name = constants.SHEETSAGE_PATH
    monkeypatch.setattr(download, "list_repo_files", lambda *args: {name: 100})
    item, = download.plan(repo, {name: str(tmp_path / "weights")}, rev)
    assert len(rev) == 40 and len(item.sha256) == 64
    assert item.sha256 == constants.AUX_DIGESTS[repo, name]


def full_file(path, name):
    marker, shape, extra = {
        "SheetSage2": ("adapter.layers.0.attn.query_proj.lora_A.weight", [64, 1024], "token_embedding.weight"),
        "MERT2": ("layers.23.attn.key_proj.weight", [1024, 1024], "feature_extractor.mel_mean"),
    }[name]
    header = {marker: {"dtype": "F32", "shape": shape, "data_offsets": [0, 4]}, extra: {"data_offsets": [4, 8]}}
    encoded = json.dumps(header).encode()
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(8))


def test_full_pair_local_offline_and_cache_identity(tmp_path, monkeypatch):
    from ace_music_flash.sheetsage.runtime import stamp

    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    settings = {"download": "off", "score_model": constants.SCORE_MODELS[1]}
    files = [tmp_path / name / constants.WEIGHTS_NAME for _, name in constants.SHEET_PARTS]
    with pytest.raises(FileNotFoundError) as error:
        download.ensure_sheetsage(settings)
    for (repo, name), path in zip(constants.SHEET_PARTS, files):
        assert constants.AUX_REVISIONS[repo] in str(error.value)
        assert len(constants.AUX_DIGESTS[repo, constants.WEIGHTS_NAME]) == 64
        full_file(path, name)
    pair = download.ensure_sheetsage(settings)
    assert pair == tuple(map(str, files))
    key = stamp(pair)
    files[1].write_bytes(b"bad")
    assert stamp(pair) != key
    with pytest.raises(ValueError, match="MERT2"):
        download.ensure_sheetsage(settings)


def test_full_download_only_missing_part(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    full_file(tmp_path / "MERT2" / constants.WEIGHTS_NAME, "MERT2")
    calls = []
    monkeypatch.setattr(download, "fetch", lambda repo, files, *args: calls.append((repo, files)))
    pair = download.full_sheetsage({})
    assert calls == [(constants.SHEET_REPO, {constants.WEIGHTS_NAME: pair[0]})]
    assert pair[0] == str(tmp_path / "SheetSage2" / constants.WEIGHTS_NAME)


def test_sheet_merge_uses_b_times_a_and_tied_embedding(monkeypatch):
    torch = pytest.importorskip("torch")
    from ace_music_flash.sheetsage import model

    monkeypatch.setattr(model.network, "BLOCKS", 1)
    monkeypatch.setattr(model.network, "WIDTH", 2)
    adapter = {"token_embedding.weight": torch.ones(3, 2)}
    encoder = {}
    for projection in ("key", "query", "value", "out"):
        stem = f"layers.0.attn.{projection}_proj"
        adapter[f"adapter.{stem}.lora_A.weight"] = torch.ones(64, 2)
        adapter[f"adapter.{stem}.lora_B.weight"] = torch.ones(2, 64)
        encoder[stem + ".weight"] = torch.eye(2)
    merged = model.merge(adapter, encoder)
    assert merged["output_projection.weight"] is adapter["token_embedding.weight"]
    assert torch.equal(merged["encoder.layers.0.attn.out_proj.weight"], torch.eye(2) + 128)
    assert not any(key.startswith("adapter.") for key in merged)


def test_refined_downloads_only_the_selected_components(tmp_path, monkeypatch):
    from ace_music_flash.sheetsage import refined

    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    requests = []

    def fetch(repo, wanted, title, progress, revision, sizes):
        requests.append(set(wanted))
        assert repo == refined.REPO and revision == refined.REVISION
        assert set(wanted) == set(sizes)
        raise download.DownloadError("test")

    monkeypatch.setattr(download, "fetch", fetch)
    with pytest.raises(FileNotFoundError, match="sheetsage2_refined"):
        refined.weights(True, {"download": "off"}, None)
    for hybrid in (False, True):
        with pytest.raises(download.DownloadError, match="test"):
            refined.weights(hybrid, {}, None)
    assert requests == [set(refined.FILES), set(refined.FILES) | {refined.BEAT_HEAD}]


def test_refined_adds_only_missing_beat_head_and_respects_conflicts(tmp_path, monkeypatch):
    from ace_music_flash.sheetsage import refined
    import hashlib
    from pathlib import Path

    monkeypatch.setenv(paths.ENV_ROOT, str(tmp_path))
    root = tmp_path / "audio_encoders" / refined.DIRECTORY
    root.mkdir(parents=True)
    (root / "config.json").write_bytes(b"{}")
    monkeypatch.setattr(refined, "CONFIG_HASH", hashlib.sha256(b"{}").hexdigest())
    monkeypatch.setattr(refined, "FILES", {"config.json": 2})
    calls = []

    def transfer(repo, item, revision, token, base, progress):
        calls.append(item.dest)
        assert revision == refined.REVISION
        path = Path(item.dest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(item.size))
        return item.size

    monkeypatch.setattr(download, "fetch_item", transfer)
    monkeypatch.setattr(download, "access_token", lambda: None)
    monkeypatch.setattr(download, "plan", lambda *args: pytest.fail("No network listing"))
    assert refined.weights(False, {"download": "off"}, None)[0] == root
    with pytest.raises(FileNotFoundError):
        refined.weights(True, {"download": "off"}, None)
    assert not calls
    assert refined.weights(True, {}, None)[0] == root
    head = root / refined.BEAT_HEAD
    assert calls == [str(head)]
    head.write_bytes(b"local")
    with pytest.raises(download.DownloadError, match="different size"):
        refined.weights(True, {}, None)
    assert head.read_bytes() == b"local"
    assert calls == [str(head)]
