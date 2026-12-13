"""Build both atlas layouts from the same implementation, with distinct objects."""
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


class AtlasBuild(BuildExtension):
    def build_extension(self, ext):
        # Separate object directories prevent stale compiler flags between layouts.
        original = self.build_temp
        self.build_temp = str(Path(original) / ext.name)
        try:
            super().build_extension(ext)
        finally:
            self.build_temp = original


packages = ["diff_puzzle_rasterization", "diff_puzzle_multichart"]
sources = ["cuda_rasterizer/rasterizer_impl.cu", "cuda_rasterizer/forward.cu",
           "cuda_rasterizer/backward.cu", "rasterize_points.cu", "ext.cpp"]
glm = str(Path(__file__).resolve().parent.parent / "third_party/glm")
setup(
    name="diff_puzzle_rasterization",
    version="0.1.0",
    packages=packages,
    package_dir={name: packages[0] for name in packages},
    ext_modules=[
        CUDAExtension(
            name + "._C", sources=sources, include_dirs=[glm],
            define_macros=[("PUZZLE_MULTICHART", "1")] if name == packages[1] else [],
        ) for name in packages
    ],
    cmdclass={"build_ext": AtlasBuild},
)
