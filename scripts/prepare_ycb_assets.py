"""Convert downloaded YCB GLB assets into MuJoCo visual/collision meshes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import trimesh

OBJECTS = {
    "banana": "011_banana",
    "apple": "013_apple",
    "pear": "016_pear",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(source_root: Path, output_root: Path) -> dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "source": "https://huggingface.co/datasets/ai-habitat/ycb",
        "source_revision": "29be64fdd95b4881f244152ad653058e0a48c28f",
        "license": "CC-BY-4.0",
        "objects": {},
    }
    for short_name, ycb_name in OBJECTS.items():
        source = source_root / "meshes" / ycb_name / "google_16k" / "textured.glb.orig"
        if not source.exists():
            raise FileNotFoundError(f"missing {source}; download YCB assets first")
        with source.open("rb") as handle:
            scene = trimesh.load(handle, file_type="glb", force="scene")
        mesh = scene.to_mesh()
        folder = output_root / short_name
        folder.mkdir(parents=True, exist_ok=True)

        visual_obj = folder / "visual.obj"
        exported = trimesh.exchange.obj.export_obj(
            mesh, include_texture=True, return_texture=True, write_texture=True
        )
        obj_text, texture_files = exported
        visual_obj.write_text(obj_text, encoding="utf-8", newline="\n")
        for name, contents in texture_files.items():
            (folder / name).write_bytes(contents)

        collision = mesh.convex_hull
        collision_obj = folder / "collision.obj"
        collision_obj.write_text(
            trimesh.exchange.obj.export_obj(collision, include_texture=False),
            encoding="utf-8",
            newline="\n",
        )
        manifest["objects"][short_name] = {
            "ycb_id": ycb_name,
            "source_sha256": sha256(source),
            "visual_sha256": sha256(visual_obj),
            "collision_sha256": sha256(collision_obj),
            "extents_m": mesh.extents.tolist(),
        }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8", newline="\n"
    )
    (output_root / "LICENSE_SOURCE.md").write_text(
        "# YCB fruit assets\n\n"
        "The apple (`013_apple`), banana (`011_banana`), and pear (`016_pear`) "
        "meshes are derived from the "
        "YCB Object and Model Set via the `ai-habitat/ycb` mirror. That dataset is marked "
        "CC-BY-4.0. Visual meshes retain the scanned geometry/texture; collision meshes are "
        "convex hulls generated locally from the same geometry.\n\n"
        "Source: https://huggingface.co/datasets/ai-habitat/ycb\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("third_party/ycb"))
    parser.add_argument("--output", type=Path, default=Path("graspfruit/assets/ycb"))
    args = parser.parse_args()
    manifest = prepare(args.source, args.output)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
