# Pipeline validation

## CPU checks

From the repository root, run the following commands with Python 3.10 or newer.

```bash
python -m pip install PyYAML==6.0.3
python -m unittest discover -s tests -v
```

These checks exercise preset selection, stage commands, bundled textures and checkpoint structure without CUDA or training data. Use the [Blender smoke test](BLENDER.md) to check training and rendering on a GPU.

## Stage-by-stage training and editing

Revision `1a04f97` ran each stage in a separate process on Blender chair with one and four charts. Both short runs rendered three test views. The original one-command workflow with `--output` also passed on DTU scan55.

For both chart counts, the editor loaded the final checkpoint from the run directory. Applying the red brick atlas with `--replace` and reapplying the resulting atlas with `--paint` produced identical renders. A separate 8 × 8 patch test preserved every texel outside the patch. The single-chart model received only eight appearance updates and showed almost no visible response to the replacement. These checks cover execution and texture handling only.

## Unified entry point

On 2026-12-13, revision `e3e8d9a` passed all four `train_pipeline.py --smoke-test` runs. Each run trained geometry, extracted Gaussian centers, learned the UV mapping, trained both appearance layers and reloaded the final checkpoint in a separate process. Training and test camera poses were disjoint.

| Scene | Charts | Training views | Held-out views rendered |
| --- | --- | ---: | ---: |
| Blender chair | 1 and 4 | 8 | 3 per run |
| DTU scan55 (NeILF) | 1 and 4 | 45 | 4 per run |

Both four-chart runs preserved all 54 frozen mapping tensors. These short runs check execution and checkpoint loading. Full training schedules were checked in configuration tests only.

## Earlier chair checks

Tested on 2026-12-13 with executable source revision `6cf3ead`.

## Environment

The isolated Python 3.10 environment used a private copy of the scientific dependencies, including PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, PyTorch3D 0.7.9 and NumPy 1.23.4. The four project-specific modules were excluded from the copy and rebuilt with CUDA 12.8 for SM 8.0. Their Python import locations, binary hashes and compiler include and library prefixes were checked. Installation of all dependencies from an empty environment remains untested.

The source check covered 50 Python files and 13 YAML configurations. The CPU tests cover camera split selection, duplicate poses, Blender schedules and valid and invalid V3 checkpoint schemas.

## Four-chart training and restart checks

The short Blender schedule ran on a prepared chair scene with eight training cameras and three disjoint test cameras. The full preset and all 100 training and 200 test inputs also passed the split checks. Only the short schedule ran from scratch.

- Geometry initialized from 8,192 points. After 32 updates, FPS selected 6,144 Gaussian centers.
- The four-chart UV model trained for 600 iterations using batches of 5,120. Mixed precision skipped three initial inverse network updates. The chart and forward networks each updated 600 times, and the inverse network updated 597 times. Each cosine schedule advanced with its own optimizer.
- Of 16,384 inverse grid samples, the four charts retained 3,596, 2,466, 2,568 and 2,605 within the original support threshold. The RGB atlas received nonzero gradients. The run froze it at step 10, began residual optimization at step 16 and finished at step 24. Adaptive growth produced 12,385 texture and 13,004 residual surfels. All 54 frozen mapping tensors matched the input mapping exactly.
- A separate process reloaded the checkpoint and produced full and pure atlas renders at the three test poses. This run measures execution, not converged reconstruction quality.
- Two additional runs resumed at steps 15 and 16. They completed step 24 with the same test metrics as uninterrupted training. The largest absolute tensor differences were 3.34e-6 and 6.56e-7 respectively. Differences occurred in residual parameters and optimizer state. The restart test does not establish bitwise training reproducibility.

## Single-chart regression

The `--charts 1` check used eight training views and three disjoint test views at quarter resolution. It completed ten geometry updates, FPS from 100,000 centers to 2,048 points, eight UV updates and eight single-chart PuzzleGS updates. The run transitioned to the residual layer at iteration five and recorded nonzero gradients in both stages. A separate process loaded the final checkpoint and rendered the three test views, including one additional pure atlas image.

The smoke preset reduces the grid and texture resolutions, disables adaptive control, and saves after the final update. This checks execution and serialization only. The four-chart check above uses the original atlas and grid resolutions.

## Historical four-chart inference

Two independent runs of the original implementation established the reference on Blender chair. The camera paths and poses of the training and test splits were disjoint. The reference and release used the same step-10,000 checkpoint and camera metadata. The loader reported no missing or unexpected keys.

Comparison used clamped float32 RGB arrays at 800×800 in test file order on a black background. Both reference runs produced identical arrays, so the acceptance threshold was zero for each error measure.

| Output | Test views | Maximum absolute error | MAE | RMSE |
| --- | ---: | ---: | ---: | ---: |
| Full V3 | 200 | 0 | 0 | 0 |
| Pure Layer 0 | 4 | 0 | 0 | 0 |

The full result averaged **32.70144 dB PSNR** and **0.977542 SSIM**. The historical PSNR convention averages channel PSNRs within each image and then averages images. Pure Layer 0 was tested only at indices 0, 50, 100 and 150, with unit shading, zero SH and no residual layer. No geometric edits were tested. These results cover one checkpoint and one hardware and software configuration.
