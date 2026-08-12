"""Patch a freshly cloned official GraspNet PointNet++ tree for modern PyTorch/MSVC.

The official GraspNet license does not permit redistributing modified derivatives. This script
therefore patches the user's own non-commercial research checkout in third_party/.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def patch_sources(root: Path) -> int:
    source_root = root / "pointnet2" / "_ext_src"
    changed = 0
    for path in [*source_root.rglob("*.cpp"), *source_root.rglob("*.cu")]:
        original = path.read_text(encoding="utf-8")
        updated = original.replace(".type().is_cuda()", ".is_cuda()")
        for scalar in ("float", "int", "long", "double"):
            updated = updated.replace(f".data<{scalar}>()", f".data_ptr<{scalar}>()")
        if updated != original:
            path.write_text(updated, encoding="utf-8", newline="\n")
            changed += 1
    setup = root / "pointnet2" / "setup.py"
    text = setup.read_text(encoding="utf-8")
    text = text.replace(
        "            sources=_ext_sources,\n            extra_compile_args={",
        "            sources=_ext_sources,\n"
        "            include_dirs=[os.path.join(ROOT, _ext_src_root, 'include')],\n"
        "            extra_compile_args={",
    )
    text = text.replace(
        '"cxx": ["-O2", "-I{}".format("{}/{}/include".format(ROOT, _ext_src_root))],',
        '"cxx": ["/O2", "/std:c++17"],',
    )
    text = text.replace(
        '"nvcc": ["-O2", "-I{}".format("{}/{}/include".format(ROOT, _ext_src_root))],',
        '"nvcc": ["-O2", "--use-local-env", "-std=c++17"],',
    )
    setup.write_text(text, encoding="utf-8", newline="\n")

    # The upstream setup names the extension ``pointnet2._ext`` but does not
    # include the corresponding package directory. Legacy ``setup.py install``
    # happened to tolerate that layout; modern editable wheels on Windows do
    # not and fail while copying the compiled .pyd.
    package_dir = root / "pointnet2" / "pointnet2"
    package_dir.mkdir(exist_ok=True)
    init = package_dir / "__init__.py"
    if not init.exists():
        init.write_text("\"\"\"Compiled PointNet++ CUDA extension package.\"\"\"\n", encoding="utf-8")

    # GraspNet imports its legacy k-NN label-generation extension at module
    # import time even for inference. Keep label generation available for
    # training, but defer those imports so online inference only needs
    # PointNet++ as intended.
    model = root / "models" / "graspnet.py"
    if model.exists():
        model_text = model.read_text(encoding="utf-8")
        model_text = model_text.replace(
            "from loss_utils import GRASP_MAX_WIDTH, GRASP_MAX_TOLERANCE\n"
            "from label_generation import process_grasp_labels, match_grasp_view_and_label, batch_viewpoint_params_to_matrix\n",
            "from loss_utils import GRASP_MAX_WIDTH, GRASP_MAX_TOLERANCE, batch_viewpoint_params_to_matrix\n",
        )
        model_text = model_text.replace(
            "        if self.is_training:\n"
            "            grasp_top_views_rot, _, _, _, end_points = match_grasp_view_and_label(end_points)\n",
            "        if self.is_training:\n"
            "            from label_generation import match_grasp_view_and_label\n"
            "            grasp_top_views_rot, _, _, _, end_points = match_grasp_view_and_label(end_points)\n",
        )
        model_text = model_text.replace(
            "        if self.is_training:\n"
            "            end_points = process_grasp_labels(end_points)\n",
            "        if self.is_training:\n"
            "            from label_generation import process_grasp_labels\n"
            "            end_points = process_grasp_labels(end_points)\n",
        )
        model.write_text(model_text, encoding="utf-8", newline="\n")

    loss_utils = root / "utils" / "loss_utils.py"
    if loss_utils.exists():
        loss_text = loss_utils.read_text(encoding="utf-8")
        loss_text = loss_text.replace(
            "torch.cross(axis_x, axis_y)", "torch.cross(axis_x, axis_y, dim=-1)"
        )
        loss_utils.write_text(loss_text, encoding="utf-8", newline="\n")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if not (args.root / "pointnet2" / "setup.py").exists():
        raise SystemExit(f"not a GraspNet checkout: {args.root}")
    print(f"patched {patch_sources(args.root)} PointNet++ source files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
