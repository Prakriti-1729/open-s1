"""Pinned Hugging Face snapshots resolve from the local cache only."""
import json

import pytest

import hub


@pytest.fixture
def fake_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    return tmp_path


def snapshot(cache, repo, rev):
    d = cache / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    d.mkdir(parents=True)
    return d


def test_hub_path_finds_snapshot_and_file(fake_cache):
    d = snapshot(fake_cache, "org/model", "abc123")
    (d / "w.pt").write_bytes(b"x")
    assert hub.hub_path("org/model", "abc123") == str(d)
    assert hub.hub_path("org/model", "abc123", "w.pt") == str(d / "w.pt")


def test_hub_path_missing_says_how_to_download(fake_cache):
    with pytest.raises(FileNotFoundError, match="huggingface-cli download org/model --revision abc123"):
        hub.hub_path("org/model", "abc123")


def test_gemma_path_env_override(fake_cache, monkeypatch):
    monkeypatch.setenv("GEMMA_PATH", "/models/gemma")
    assert hub.gemma_path() == "/models/gemma"
    monkeypatch.delenv("GEMMA_PATH")
    d = snapshot(fake_cache, hub.GEMMA_REPO, hub.GEMMA_REVISION)
    assert hub.gemma_path() == str(d)


def test_qwen_reference_fills_in_local_paths(fake_cache):
    ref = json.loads((hub.Path(hub.__file__).with_name("qwen_reference.json")).read_text())
    enc = snapshot(fake_cache, ref["encoder_repo"], ref["encoder_revision"])
    heads = snapshot(fake_cache, ref["heads_repo"], ref["heads_revision"])
    (heads / ref["head_file"]).write_bytes(b"x")
    out = hub.qwen_reference()
    assert out["encoder_path"] == str(enc)
    assert out["head_path"] == str(heads / ref["head_file"])
