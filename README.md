# DWTSRNet

<p align="center">
  <img src="images/dwtsrnet_architecture.png" alt="DWTSRNet architecture for brain MR image super-resolution" width="100%">
</p>

## Training

Train a single-slice or multislice DWTSRNet for 2× super-resolution of brain MR images.

On Linux with an NVIDIA GPU, create the environment once for training and evaluation.

```bash
conda env create -f environment.yml
conda activate dwtsrnet-ixi
```

```bash
python train.py --opt /path/to/train.json --epochs 100 --seed 42
```

| Argument | Description | Default |
|---|---|---|
| `--opt` | Training configuration with paired LR and HR images for training and validation | Required |
| `--epochs` | Total number of epochs | `train.max_epochs` or `100` |
| `--seed` | Random seed | `train.manual_seed` or random |
| `--weights` | Initialize a new run from a checkpoint | From configuration |
| `--resume` | Resume training from the experiment directory | Disabled |
| `--deterministic` | Request deterministic operations | Disabled |

Each experiment stores the configuration in `options/`, the best checkpoint
in `models/best_G.pth` and the training history in `train.csv` and `train.log`.

## Evaluation

Evaluate a pretrained model on paired low-resolution and high-resolution images.

Extract the archive in the repository root and replace `<model>` with a model
directory name. Place the matching slices in `IXI/LR/bicubic_x2/test/` and
`IXI/HR/test/`, or set the paths in `options/test.json`. For multislice models,
use `img_<volume>_<slice>.png` with consecutive slice indices.

```bash
MODEL="DWTSRNet-IXI-x2/<model>"
PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 \
python test.py "$MODEL" --gpu env --seed 42 --lpips vgg
```

| Argument | Description | Default |
|---|---|---|
| `experiment_root` | Model directory containing `models/` and `options/` | Required |
| `--opt` | Evaluation configuration | Newest JSON in `options/` |
| `--weights` | Path to a specific checkpoint | `models/best_G.pth` if available |
| `--checkpoint-label` | Checkpoint label when `--weights` is omitted | `best` |
| `--legacy-last` | Load the latest numbered checkpoint | Disabled |
| `--gpu` | GPU index, `auto` or `env` to use the first visible GPU | `auto` |
| `--exclude-gpus` | Comma-separated GPU indices to exclude from automatic selection | None |
| `--scale` | Border width in pixels for PSNR and SSIM | Scale factor |
| `--seed` | Random seed | From configuration or `1234` |
| `--lpips` | LPIPS backbone (`vgg`) or `none` to disable LPIPS | From configuration or `vgg` |

Evaluation replaces `test.log` and `test.csv` in the model directory.
The CSV reports PSNR, SSIM, PSNR-Y, SSIM-Y and LPIPS-VGG for each
dataset and overall.

## Pretrained models

See the [release](https://github.com/pcestola/DWTSRNet/releases/tag/v1.0.0)
for pretrained DWTSRNet weights and evaluation configurations for IXI.
