"""Patch a local GraspNetAPI checkout for inference-only Python 3.11 use.

The upstream package imports the offline Dex-Net evaluation stack at package
import time. That stack depends on the abandoned pyreadline 2.1 package, while
online inference only needs Grasp/GraspGroup. Keep GraspNetEval available via a
lazy import without forcing its optional dependencies into every process.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def patch_api(root: Path) -> bool:
    init = root / "graspnetAPI" / "__init__.py"
    if not init.exists():
        raise FileNotFoundError(f"not a GraspNetAPI checkout: {root}")
    original = init.read_text(encoding="utf-8")
    updated = original.replace("from .graspnet_eval import GraspNetEval\n", "")
    lazy = (
        "\n\ndef __getattr__(name):\n"
        "    if name == 'GraspNetEval':\n"
        "        from .graspnet_eval import GraspNetEval\n"
        "        return GraspNetEval\n"
        "    raise AttributeError(name)\n"
    )
    if "def __getattr__(name):" not in updated:
        updated += lazy
    if updated == original:
        return False
    init.write_text(updated, encoding="utf-8", newline="\n")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print("patched GraspNetAPI" if patch_api(args.root) else "GraspNetAPI already patched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
