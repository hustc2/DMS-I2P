# DMS-I2P

Official PyTorch implementation of **DMS-I2P: Depth-aware multi-scale image-to-point cloud registration method**.

**Zhanfei Chen, Bo Xiao, Fengnian Tian, Lin Hu, and Renfu Li** · Huazhong University of Science and Technology

DMS-I2P estimates the relative pose between an RGB image and a 3D point cloud. A shared DINOv3 ConvNeXt-Tiny backbone encodes RGB and estimated depth, and KPConv extracts point-cloud features. The model fuses features across modalities, uses coarse correspondences to restrict the search at finer scales, and refines the resulting pixel-to-point matches. The evaluation scripts estimate the pose with PnP and RANSAC.

This repository provides model definitions, data loaders, and evaluation entry points for 7-Scenes and RGB-D Scenes V2. Running the benchmarks also requires the preprocessed datasets, their DMS-I2P checkpoints, the DINOv3 backbone weights, and precomputed monocular depth maps.

## Installation

Use a Linux environment with an NVIDIA GPU, a CUDA-enabled PyTorch and TorchVision installation, and a C++ toolchain for the Vision3D extension. Run the evaluation commands from the repository root so the model can find the bundled `dinov3/` code and its local weights.

1. Install matching CUDA builds of PyTorch and TorchVision using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
2. Build and install [Vision3D](https://github.com/qinzheng93/vision3d#installation) in the same Python environment. It provides the benchmark loaders, point-cloud operations, and pose solver used here.
3. Install the remaining Python dependencies.

   ```bash
   python -m pip install numpy tqdm hdbscan opencv-python -r dinov3/requirements.txt
   ```

## Data preparation

Download the preprocessed test and training splits from the [2D3D-MATR benchmark instructions](https://github.com/minhaolee/2D3DMATR#7scenes). Both splits are needed because the evaluation loader uses training samples to calibrate point-cloud neighborhood limits before loading test pairs. Keep the benchmark metadata and scene directory names intact.

```text
data/
├── 7Scenes/
│   ├── metadata/
│   └── data/
└── RGBDScenesV2/
    ├── metadata/
    └── data/
```

### Model weights

| Weights | Expected path |
| --- | --- |
| DINOv3 ConvNeXt-Tiny (LVD-1689M) | `ckpt/dinov3_convnext_tiny.pth` |
| DMS-I2P for 7-Scenes | `output/7Scenes/ckpt_dir/ckpt_14.pth` |
| DMS-I2P for RGB-D Scenes V2 | `output/RGBDScenesV2/ckpt_dir/ckpt_13.pth` |

Obtain the backbone weights from [Meta's DINOv3 release](https://github.com/facebookresearch/dinov3#pretrained-models) and save them under the filename above. The two DMS-I2P checkpoints are required separately. The evaluation scripts expect each to contain `model`, `optimizer`, `cosineScheduler`, and `epoch`. Contact the paper authors for the DMS-I2P checkpoints.

### Predicted depth

The paper uses [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) for monocular depth estimation. Generate depth predictions from the RGB test images and save each as a single-channel NumPy array (`.npy`) of shape `(480, 640)`, aligned to the RGB image. Use the corresponding sample's dataset-relative `depth_file` value as the filename under `depth/test/`, preserving its subdirectories and replacing its extension with `.npy`. Use the preprocessing and depth normalization associated with the DMS-I2P checkpoint when reproducing the paper results.

The scripts resolve the depth paths as follows.

```text
output/7Scenes/depth/test/<depth_file with .npy extension>
output/RGBDScenesV2/depth/test/<depth_file with .npy extension>
```

Keep the benchmark's sensor depth files in the dataset tree for the geometric computations in the evaluation pipeline.

## Evaluation

Run the corresponding command from the repository root.

```bash
python test_7scenes.py --dataset_dir data/7Scenes --output_root output/7Scenes --ckptnum 14
python test_rgbdscenes.py --dataset_dir data/RGBDScenesV2 --output_root output/RGBDScenesV2 --ckptnum 13
```

The scripts print per-scene and mean scores and write a timestamped `testing_log_*.txt` under `--output_root`. If you change the output root, place both `ckpt_dir/` and `depth/test/` under the new location. Use `--test_num_workers 0` to load data in the main process when debugging.

## Results reported in the paper

Mean scores across test scenes from Tables 1 and 2.

| Benchmark | Inlier ratio (IR) | Feature matching recall (FMR) | Registration recall (RR) |
| --- | ---: | ---: | ---: |
| 7-Scenes | 68.1% | 93.9% | 80.4% |
| RGB-D Scenes V2 | 63.8% | 98.9% | 89.4% |

## Citation

Please cite the paper if you use this implementation. A preprint is indexed at [SSRN](https://doi.org/10.2139/ssrn.5934800).

```bibtex
@misc{chen_dms_i2p,
  title  = {{DMS-I2P}: Depth-aware multi-scale image-to-point cloud registration method},
  author = {Chen, Zhanfei and Xiao, Bo and Tian, Fengnian and Hu, Lin and Li, Renfu}
}
```

## Acknowledgments

The implementation uses Vision3D, DINOv3, and the 2D3D-MATR benchmark data. The bundled DINOv3 files are distributed under the [DINOv3 License](dinov3/LICENSE.md).
