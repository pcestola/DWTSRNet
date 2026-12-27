# Third-party notices

## KAIR

This project adapts [KAIR](https://github.com/cszn/KAIR) by Kai Zhang. Copyright © 2019 Kai Zhang. The MIT notice is reproduced in [LICENSE](LICENSE).

The adaptation includes dataset selection, adjacent-slice loading, network selection, wavelet losses, checkpoint handling and image evaluation. The [KAIR comparison revision](https://github.com/cszn/KAIR/tree/fc1732f4a4514e42ce15e5b3a1e18c828af47a1e) identifies the upstream snapshot used for review. The original fork point is unknown.

## Reference architectures

The following links identify the upstream projects for the included reference architectures. Each project publishes its code under Apache License 2.0. The license text is included in [LICENSE](LICENSE).

| Local implementation | Upstream project and authors |
|---|---|
| `models/network_swinir.py` | [SwinIR](https://github.com/JingyunLiang/SwinIR), Jingyun Liang and collaborators. The source credits Ze Liu for the original Transformer code. The local KAIR adaptation extends the nearest-neighbour upsampling branch. |
| `models/network_swin2sr.py` | [Swin2SR](https://github.com/mv-lab/swin2sr), Marcos V. Conde, Ui-Jin Choi and collaborators. |
| `models/network_hat.py` | [HAT](https://github.com/XPixelGroup/HAT), Xiangyu Chen and collaborators. The local implementation includes wavelet modules and credits [timm](https://github.com/huggingface/pytorch-image-models) for stochastic depth. Copyright © 2019 Ross Wightman for the referenced timm code. |

The SwinIR and Swin2SR files retain their source credits. The exact upstream revisions of the three reference models are unknown.

## Data and weights

The [IXI Dataset](https://brain-development.org/ixi-dataset/) was funded by EPSRC grant GR/S21533/02 and is available under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The pretrained model archive excludes IXI images.

LPIPS evaluation uses [PerceptualSimilarity](https://github.com/richzhang/PerceptualSimilarity) by Richard Zhang and collaborators. The associated pretrained weights are obtained separately. Runtime libraries and external weights retain their respective terms.
