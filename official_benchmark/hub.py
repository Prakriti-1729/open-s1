"""Pinned Hugging Face Hub snapshots used across the project, resolved from the local HF cache.

Nothing is downloaded here: run `huggingface-cli download <repo> --revision <rev>` once first.
Set GEMMA_PATH to point at a local copy of Gemma 4 12B instead of the cache.
"""
import json
import os
from pathlib import Path

GEMMA_REPO = "google/gemma-4-12B"
GEMMA_REVISION = "1a2c7729392586f5ecddae8807ee2ef741eabb9a"


def hub_path(repo, revision, filename=None):
    """Local path of a pinned snapshot (or of one file in it) in the local HF cache."""
    from huggingface_hub.constants import HF_HUB_CACHE
    snap = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    path = snap / filename if filename else snap
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `huggingface-cli download {repo} --revision {revision}` first")
    return str(path)


def gemma_path():
    return os.environ.get("GEMMA_PATH") or hub_path(GEMMA_REPO, GEMMA_REVISION)


def qwen_reference():
    """CLM-v0.1-8B reference (Qwen3-8B encoder + CLM's heads), with local paths filled in."""
    ref = json.loads(Path(__file__).with_name("qwen_reference.json").read_text())
    ref["encoder_path"] = hub_path(ref["encoder_repo"], ref["encoder_revision"])
    ref["head_path"] = hub_path(ref["heads_repo"], ref["heads_revision"], ref["head_file"])
    return ref
