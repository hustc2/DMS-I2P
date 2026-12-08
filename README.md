# DMS-I2P

Official PyTorch implementation of **DMS-I2P: Depth-aware multi-scale image-to-point cloud registration method**.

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

The evaluation scripts accept a model state dict or a training checkpoint containing `model`. Use the checkpoint utility to inspect checkpoint contents and export weights for evaluation. Extraction writes a new file and keeps the source intact.

```bash
python ckpt/checkpoint.py inspect ckpt/ckpt_7scenes.pth --list-tensors
python ckpt/checkpoint.py extract ckpt/ckpt_7scenes.pth ckpt/model_7scenes.pth
python ckpt/checkpoint.py extract ckpt/ckpt_rgbdscenes.pth ckpt/model_rgbdscenes.pth
```

### Predicted depth

The paper uses [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) with the `depth_anything_v2_metric_hypersim_vitl` checkpoint for monocular depth estimation. Generate depth predictions from the RGB test images and save each as a single-channel NumPy array (`.npy`) of shape `(480, 640)`.

Store predicted depth under `output/7Scenes/depth/test/` or `output/RGBDScenesV2/depth/test/`. Mirror each sample's relative `depth_file` path and replace its extension with `.npy`. `--output_root` changes the base directory for predicted depth and evaluation outputs.

## Evaluation

Run the corresponding command from the repository root.

```bash
python test_7scenes.py
python test_rgbdscenes.py
```

The default paths for weights, data, and outputs are relative to the repository root. Use `--checkpoint PATH` or `--dataset_dir PATH` to override the weights or dataset location. To use the legacy `<output_root>/ckpt_dir/ckpt_<N>.pth` layout, pass `--ckptnum N`. An explicit `--checkpoint` takes precedence over `--ckptnum`.

## Acknowledgments

- ConvNeXt-Tiny image backbone from [DINOv3](https://github.com/facebookresearch/dinov3)
- Preprocessed benchmark datasets from [2D3D-MATR](https://github.com/minhaolee/2D3DMATR)
- Point-cloud operations and registration utilities from [Vision3D](https://github.com/qinzheng93/vision3d)
- Monocular depth estimation from [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)

The bundled DINOv3 files are distributed under the [DINOv3 License](dinov3/LICENSE.md).
