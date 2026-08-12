from pathlib import Path

from scripts.patch_graspnet_windows import patch_sources

SETUP = '''from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
_ext_src_root = "_ext_src"
_ext_sources = []
setup(ext_modules=[CUDAExtension(
            name='pointnet2._ext',
            sources=_ext_sources,
            extra_compile_args={
                "cxx": ["-O2", "-I{}".format("{}/{}/include".format(ROOT, _ext_src_root))],
                "nvcc": ["-O2", "-I{}".format("{}/{}/include".format(ROOT, _ext_src_root))],
            },
)])
'''


def test_windows_patch_updates_pytorch_api_and_msvc_flags(tmp_path: Path):
    root = tmp_path / "graspnet"
    source = root / "pointnet2" / "_ext_src" / "src"
    source.mkdir(parents=True)
    (source / "op.cpp").write_text(
        "if (x.type().is_cuda()) { auto p=x.data<float>(); }", encoding="utf-8"
    )
    setup = root / "pointnet2" / "setup.py"
    setup.write_text(SETUP, encoding="utf-8")
    assert patch_sources(root) == 1
    assert ".is_cuda()" in (source / "op.cpp").read_text(encoding="utf-8")
    assert "data_ptr<float>()" in (source / "op.cpp").read_text(encoding="utf-8")
    patched_setup = setup.read_text(encoding="utf-8")
    assert '"/O2", "/std:c++17"' in patched_setup
    assert "include_dirs=" in patched_setup
    assert "--use-local-env" in patched_setup

