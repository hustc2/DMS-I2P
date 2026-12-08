# DMS-I2P

Official PyTorch implementation of **DMS-I2P: Depth-aware multi-scale image-to-point cloud registration method**.

**Zhanfei Chen, Bo Xiao, Fengnian Tian, Lin Hu, and Renfu Li**

DMS-I2P estimates the relative pose between an RGB image and a 3D point cloud. 

This repository provides model definitions and evaluation for 7-Scenes and RGB-D Scenes V2.
## Installation

1. Install matching CUDA builds of PyTorch and TorchVision using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
2. Build and install [Vision3D](https://github.com/qinzheng93/vision3d#installation) in the same Python environment.
3. Install the remaining Python dependencies.

   ```bash
   python -m pip install numpy tqdm hdbscan opencv-python -r dinov3/requirements.txt
   ```

## Data preparation

Download the preprocessed test and training splits from the [2D3D-MATR benchmark instructions](https://github.com/minhaolee/2D3DMATR#7scenes).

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

| Weights | Expected path | Download | Extraction code |
| --- | --- | --- | --- |
| DMS-I2P for 7-Scenes | `ckpt/model_7scenes.pth` | [Baidu Netdisk](https://pan.baidu.com/s/1hLCxh3Or0hxsgXIamc66cg?pwd=f8ac) | `f8ac` |
| DMS-I2P for RGB-D Scenes V2 | `ckpt/model_rgbdscenes.pth` | [Baidu Netdisk](https://pan.baidu.com/s/1xI6SKgLWVGPCQsyMBYNxSQ?pwd=fdur) | `fdur` |

Both model checkpoints include the DINOv3 ConvNeXt-Tiny backbone. If you use a checkpoint that omits backbone weights, save the standalone weights from [Meta's DINOv3 release](https://github.com/facebookresearch/dinov3#pretrained-models) as `ckpt/dinov3_convnext_tiny.pth`.


### Predicted depth

The depth maps were generated with the `depth_anything_v2_metric_hypersim_vitl` checkpoint from [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).

| Dataset | Extract to | Download | Extraction code |
| --- | --- | --- | --- |
| 7-Scenes | `output/` | [Baidu Netdisk](https://pan.baidu.com/s/1R_TADXNz_ndSIa9Bdf1_dQ?pwd=64ik) | `64ik` |
| RGBDScenesV2 | `output/` | [Baidu Netdisk](https://pan.baidu.com/s/1BlybUmd3uAWyue1LEde9AQ?pwd=megq) | `megq` |

Extract both archives directly into `output/`. Each archive already contains its dataset directory and the required subdirectories. Each depth map is a single-channel NumPy array of shape `(480, 640)`. The evaluation scripts look for each sample's relative `depth_file` path under `depth/test/`, with the extension replaced by `.npy`. If you set `--output_root`, use its `depth/test/` subdirectory.

## Evaluation

Run the corresponding command from the repository root.

```bash
python test_7scenes.py
python test_rgbdscenes.py
```

## Acknowledgments

- ConvNeXt-Tiny image backbone from [DINOv3](https://github.com/facebookresearch/dinov3)
- Preprocessed benchmark datasets from [2D3D-MATR](https://github.com/minhaolee/2D3DMATR)
- Point-cloud operations and registration utilities from [Vision3D](https://github.com/qinzheng93/vision3d)
- Monocular depth estimation from [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)

The bundled DINOv3 files are distributed under the [DINOv3 License](dinov3/LICENSE.md).
