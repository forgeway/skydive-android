"""Download VLM weights (ModelScope first, HuggingFace fallback) and write RAM-only hot-cache oMLX configuration."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pilot.hub import find_cached, resolve_model  # noqa: E402

VLM_FULL = ("Qwen4-35B-A3B-mmap", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp")
VLM_LITE = ("Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-4B-4bit")


def host_ram_gb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return int(out) / (1024**3)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 64.0


def write_omlx_configs(home: Path, ram_gb: float) -> None:
    omlx_dir = home / "omlx"
    omlx_dir.mkdir(parents=True, exist_ok=True)
    ceiling_gb = max(12.0, round(min(44.0, ram_gb * 0.62), 1))
    hot_gb = "6GB" if ram_gb >= 48 else "2GB"

    settings_path = omlx_dir / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.is_file() else {"version": "1.0"}
    settings.setdefault("server", {}).update({"host": "127.0.0.1", "port": int(os.environ.get("VP_PORT", "8791"))})
    models_dir = str(home / "models")
    settings["model"] = {"model_dirs": [models_dir], "model_dir": models_dir, "model_fallback": False, "hide_helper_models": False}
    settings.setdefault("memory", {}).update({
        "prefill_memory_guard": True,
        "memory_guard_tier": "custom",
        "memory_guard_custom_ceiling_gb": ceiling_gb,
    })
    settings["cache"] = {
        "enabled": True,
        "hot_cache_only": True,
        "gdn_ssd_split_enabled": False,
        "gdn_snapshot_storage": "embedded",
        "gdn_ssd_pending_max_size": "512MB",
        "gdn_sidecar_precision": "fp32",
        "ssd_cache_dir": None,
        "ssd_cache_max_size": "1MB",
        "hot_cache_max_size": hot_gb,
        "hot_cache_write_through": False,
        "ane_compile_cache": False,
        "initial_cache_blocks": 256,
    }
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")

    ane_common = {
        "turboquant_kv_scheme": "turboquant",
        "turboquant_kv_bits": 4.0,
        "turboquant_skip_last": True,
        "qwen35_ane_prefill_sequence_length": 2048,
        "qwen35_ane_prefill_shared_fraction": 1.0,
        "qwen35_ane_prefill_max_layers": 64,
        "qwen35_ane_prefill_dual_ane": True,
        "qwen35_ane_prefill_gdn": True,
        "qwen35_ane_prefill_gdn_fraction": 0.5,
        "qwen35_ane_prefill_gdn_max_layers": 48,
        "qwen35_ane_prefill_cpu_fraction": 0.135,
        "qwen35_ane_prefill_cpu_threads": 8,
        "qwen35_ane_prefill_cpu_shared_resource": True,
        "a8_prefill_min_tokens": 128,
        "moe_expert_offload_resident_fraction": 0.25,
        "ttl_seconds": 900,
        "is_pinned": False,
    }
    q4_cfg = {
        **ane_common,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "qwen4_ple_ssd_offload": True,
        "mtp_enabled": True,
        "trust_remote_code": True,
    }
    q35_cfg = {**ane_common, "top_p": 0.95, "top_k": 20}
    (omlx_dir / "model_settings.json").write_text(
        json.dumps({"version": 1, "models": {"Qwen4-35B-A3B-mmap": q4_cfg, "Qwen3.5-4B-4bit": q35_cfg}}, indent=2) + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", default=os.path.expanduser("~/.local/share/skydive-android"))
    ap.add_argument("--lite", action="store_true")
    ap.add_argument("--link-only", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    home = Path(args.home)
    models_dir = home / "models"
    ram = host_ram_gb()
    use_lite = args.lite or ram < 44.0
    wanted = [VLM_LITE] if use_lite else [VLM_FULL, VLM_LITE]

    if args.check:
        ok = True
        for alias, repo in wanted:
            found = find_cached(repo)
            print(f"  vlm model {alias:18s} : {found or 'MISSING (' + repo + ')'}")
            if found is None and alias == wanted[0][0]:
                ok = False
        cfg = home / "omlx" / "settings.json"
        hot_ok = cfg.is_file() and json.loads(cfg.read_text()).get("cache", {}).get("hot_cache_only") is True
        print(f"  vlm hot_cache_only config    : {'OK' if hot_ok else 'MISSING'} ({cfg})")
        sys.exit(0 if (ok and hot_ok) else 1)

    models_dir.mkdir(parents=True, exist_ok=True)
    for alias, repo in wanted:
        if args.link_only:
            found = find_cached(repo)
            if found is None:
                continue
            target = str(found)
        else:
            print(f"[vlm] Ensuring {repo} ...")
            target = resolve_model(repo)
        link = models_dir / alias
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
        print(f"[vlm] Linked {link} -> {target}")

    write_omlx_configs(home, ram)


if __name__ == "__main__":
    main()
