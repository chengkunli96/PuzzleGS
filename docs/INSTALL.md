# Installation

Use Linux, an NVIDIA GPU and a CUDA toolkit compatible with PyTorch. The chair checks used Python 3.10, PyTorch 2.7.1 with CUDA 12.8, torchvision 0.22.1 and GPU compute capability 8.0. Choose builds for your hardware.

Create an isolated environment and install the matching PyTorch and torchvision wheels. For the tested CUDA family, the setup starts with

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install setuptools wheel
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Install [PyTorch3D](https://github.com/facebookresearch/pytorch3d) with native operators compatible with your PyTorch build. FPS, KNN and Chamfer distance depend on those operators. The supplied presets use PyTorch grid sampling. Only install [nvdiffrast](https://github.com/NVlabs/nvdiffrast) or [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) when selecting the corresponding optional sampler or network.

Use a clean checkout with no compiled objects. Set `CUDA_HOME` to your toolkit if automatic detection fails. Build from the repository root.

```bash
./install.sh
```

The installer requires an environment free of previously installed PuzzleGS extensions. It builds KNN, the geometry rasterizer and two atlas rasterizers. It uses two parallel build jobs by default. Use `MAX_JOBS=1 ./install.sh` to reduce memory use. The script verifies each import and prints the installed paths and binary hashes. The [extension sources](../extensions) use the bundled headers in `extensions/third_party/glm/`.

See [validation](VALIDATION.md) for the tested dependency setup and numerical checks. The dependency list allows compatible versions and is not a complete lockfile.
