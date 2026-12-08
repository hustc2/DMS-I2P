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

| Weights | Expected path |
| --- | --- |
| DINOv3 ConvNeXt-Tiny (LVD-1689M) | `ckpt/dinov3_convnext_tiny.pth` |
| DMS-I2P for 7-Scenes | `output/7Scenes/ckpt_dir/ckpt_14.pth` |
| DMS-I2P for RGB-D Scenes V2 | `output/RGBDScenesV2/ckpt_dir/ckpt_13.pth` |

Obtain the backbone weights from [Meta's DINOv3 release](https://github.com/facebookresearch/dinov3#pretrained-models) and save them under the filename above.

The evaluation scripts accept a model state dict or a training checkpoint containing `model`. Use the checkpoint utility to inspect checkpoint contents and export weights for evaluation. Extraction writes a new file and keeps the source intact.

```bash
python ckpt/checkpoint.py inspect ckpt/ckpt_7scenes.pth --list-tensors
python ckpt/checkpoint.py extract ckpt/ckpt_7scenes.pth ckpt/model_7scenes.pth
python ckpt/checkpoint.py extract ckpt/ckpt_rgbdscenes.pth ckpt/model_rgbdscenes.pth
```

### Predicted depth

The paper uses [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) for monocular depth estimation. Generate depth predictions from the RGB test images and save each as a single-channel NumPy array (`.npy`) of shape `(480, 640)`.

## Evaluation

Run the corresponding command from the repository root.

```bash
python test_7scenes.py
python test_rgbdscenes.py
```

To load the extracted weights from the `ckpt/` directory, pass the file path explicitly.

```bash
python test_7scenes.py --checkpoint ckpt/model_7scenes.pth
python test_rgbdscenes.py --checkpoint ckpt/model_rgbdscenes.pth
```

When `--checkpoint` is omitted, `--output_root` and `--ckptnum` determine the checkpoint path as shown above.

## Acknowledgments

The implementation uses Vision3D, DINOv3, and the 2D3D-MATR benchmark data. The bundled DINOv3 files are distributed under the [DINOv3 License](dinov3/LICENSE.md).
