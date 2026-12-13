# Third-party notices

Keep the upstream copyright headers and the applicable notices with the corresponding source files.

| Component | Notice |
| --- | --- |
| Texture-GS framework | [MIT](LICENSES/Texture-GS-MIT.txt) |
| Four-chart UV mapping | [MIT](#four-chart-uv-mapping) |
| 3D Gaussian Splatting rasterizer | [Upstream terms](src/submodules/diff-gaussian-rasterization/LICENSE.md) |
| simple-knn | [Upstream terms](src/submodules/simple-knn/LICENSE.md) |
| GLM | [Upstream terms](src/submodules/third_party/glm/copying.txt) |

The PuzzleGS rasterizer incorporates earlier Gaussian splatting work and retains its inherited headers. Its source snapshot lacks a separate license file. Confirm redistribution terms and attribution for the derived rasterizer and the license for PuzzleGS-specific contributions before publishing. This repository makes no additional license grant over upstream code.

External libraries retain their own licenses.

## Four-chart UV mapping

`src/models/modules/multichart_atlas.py` and `src/models/multichart_mapping.py`
adapt the network and mapping objective from [PointGT](https://github.com/zvict/pointgt/tree/cb1c807b26cc06d0307867d0f09d81bac4821f87)
(`uv/nuvo.py`, `uv/losses.py` and `train_uv.py`).

```text
MIT License

Copyright (c) 2026 Yanshu Zhang, George Shramko, Pratul P. Srinivasan, Ke Li

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
