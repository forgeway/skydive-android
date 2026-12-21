"""Model resolution and resumable downloading: local path -> ModelScope cache -> HF cache -> ModelScope -> HuggingFace."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

DEFAULT_ORG = "mlx-community"


def _has_weights(folder: Path) -> bool:
    return folder.is_dir() and ((folder / "config.json").is_file() or any(folder.glob("*.safetensors")))


def find_cached(repo_or_name: str) -> Path | None:
    """Return an already-downloaded local directory for `repo_or_name`, or None without touching the network."""
    direct = Path(os.path.expanduser(repo_or_name))
    if _has_weights(direct):
        return direct

    repo = repo_or_name if "/" in repo_or_name else f"{DEFAULT_ORG}/{repo_or_name}"
    org, name = repo.split("/", 1)

    # 1. Explicit local models folder ($SKYDIVE_MODELS_DIR or ~/.local/share/skydive-android/models)
    local_root = Path(os.environ.get("SKYDIVE_MODELS_DIR", os.path.expanduser("~/.local/share/skydive-android/models")))
    for candidate in (local_root / name, local_root / repo):
        if _has_weights(candidate):
            return candidate.resolve()

    # 2. ModelScope hub cache (checks both literal name and '.' -> '___' escaped directory names)
    ms_root = Path(os.environ.get("MODELSCOPE_CACHE", os.path.expanduser("~/.cache/modelscope/hub/models")))
    escaped = name.replace(".", "___")
    for candidate in (ms_root / org / name, ms_root / org / escaped):
        if _has_weights(candidate):
            return candidate

    # 3. HuggingFace hub cache snapshots
    hf_root = Path(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
    snapshots = hf_root / f"models--{org}--{name}" / "snapshots"
    if snapshots.is_dir():
        for snap in sorted(snapshots.iterdir(), reverse=True):
            if _has_weights(snap):
                return snap
    return None


def resolve_model(repo_or_name: str, retries: int = 10) -> str:
    """Resolve `repo_or_name` to a local directory, downloading from ModelScope first and HuggingFace as fallback."""
    cached = find_cached(repo_or_name)
    if cached is not None:
        return str(cached)

    repo = repo_or_name if "/" in repo_or_name else f"{DEFAULT_ORG}/{repo_or_name}"
    try:
        from modelscope import snapshot_download as ms_download
    except ImportError:
        ms_download = None

    if ms_download is not None:
        for attempt in range(1, max(1, retries) + 1):
            try:
                return str(ms_download(repo))
            except Exception as err:  # noqa: BLE001 - network resets resume from partial shards
                print(f"[hub] ModelScope attempt {attempt}/{retries} for {repo}: {err}", file=sys.stderr)
                if attempt < retries:
                    time.sleep(5)

    from huggingface_hub import snapshot_download as hf_download
    return str(hf_download(repo))
