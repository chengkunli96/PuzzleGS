# Data and coordinates

Place datasets outside version control, for example under `data/`, and pass an absolute scene path using `--data-root`. The reader supports several scene layouts; do not substitute datasets solely because scene numbers match.

- DTU NeILF-derived scenes use `inputs/sfm_scene.json` and the corresponding image, camera and mask files.
- Other prepared DTU scenes may use a different transforms-based layout and coordinate normalization.
- Blender-style scenes use their explicit camera split files. Keep train and test views separate.

Use one matching scene/camera convention across geometry, point extraction, UV learning and final appearance training. A UV checkpoint trained in a different coordinate system is not interchangeable even if the scene identifier is identical.

The point extractor returns Gaussian centers, applying farthest-point sampling only when their count exceeds `--max-points`. This is not a fused surface reconstruction and FPS is not an outlier-removal method.

The supplied DTU configurations retain the research numerical settings. Adjust only paths initially; document any additional changes and compare using the same held-out cameras and masks.

## Pipeline inputs

The unified entry point detects the scene layout from the dataset files. For DTU, use either the transforms layout or the NeILF layout described above. The NeILF reader expects `dtu` in the scene path. The prepared DTU reader determines the held-out split. A quick check keeps this split and reduces the training budget.

For Blender, provide `transforms_train.json` and `transforms_test.json` with distinct images and poses. The short check samples eight training and three test cameras. Full schedules use both complete splits. Single-chart Blender runs use a white background at all stages. The four-chart presets below have separate geometry and appearance backgrounds.

## Blender four-chart inputs

The prepared chair scene has the following files.

```text
chair/
  transforms_train.json
  transforms_test.json
  train/r_0.png ...
  test/r_0.png ...
  init_lod/pcd_8192.ply
```

The PLY supplies the original geometry initialization. It must be in the same scene frame as the cameras. Plain NeRF Synthetic downloads may lack this file. For a different prepared scene, supply an equivalent initializer or adjust the two Blender presets explicitly. The pipeline checks that selected train and test images and camera poses are distinct.

Geometry uses a white background. V3 and its test renders use a black background. All stages use the same world coordinates. Pass the extracted XYZ array directly to the UV trainer without rescaling or adding colors. SH DC values are never used as observed texture colors.
