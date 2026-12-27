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

Extract `DWTSRNet-IXI-x2.zip` and `IXI-test-x2.zip` in the repository root.
The test configurations expect paired images in `IXI/HR/test/` and
`IXI/LR/bicubic_x2/test/`.

Run the following command from the repository root, replacing `<path>`
with the directory of the model to evaluate (`DWTSRNet-IXI-x2/<model>`).

```bash
python test.py <path>
```

Each model directory contains `models/best_G.pth` and `options/test.json`.
Evaluation uses the first visible CUDA device and replaces `test.log` and
`test.csv` in that directory. The CSV reports PSNR, SSIM, PSNR-Y, SSIM-Y
and LPIPS-VGG for each dataset and overall.

## Pretrained models

See the [release](https://github.com/pcestola/DWTSRNet/releases/tag/v1.0.0)
for pretrained DWTSRNet weights and evaluation configurations for IXI.
