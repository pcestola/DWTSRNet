from __future__ import annotations

from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_wavelets import DWTForward, DWTInverse

from models.network_dwtsrnet import (
    Tensor,
    init_swin_body,
    init_weights,
    no_weight_decay,
    no_weight_decay_keywords,
    forward_swin_features,
    flops_swin_layers,
)


Bands = tuple[Tensor, Tensor, Tensor, Tensor]
Output = Literal['image', 'bands', 'residuals']


def _split_bands(x: Tensor) -> Bands:
    return x[:, 0:1], x[:, 1:2], x[:, 2:3], x[:, 3:4]


class MultisliceDWTSRNet(nn.Module):

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 1,
        in_chans: int = 3,
        embed_dim: int = 96,
        depths: Sequence[int] = (6, 6, 6, 6),
        num_heads: Sequence[int] = (6, 6, 6, 6),
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        ape: bool = False,
        patch_norm: bool = True,
        use_checkpoint: bool = False,
        upscale: int = 2,
        img_range: float = 1.0,
        resi_connection: str = '1conv',
        interp_mode: str = 'bicubic',
        **kwargs,
    ) -> None:
        super().__init__()
        if upscale != 2:
            raise ValueError('One-level Haar reconstruction supports upscale=2 only.')
        if in_chans != 3:
            raise ValueError('Expected three LR slices: previous, central, next.')
        if interp_mode not in ('nearest', 'bilinear', 'bicubic'):
            raise ValueError(f'Unsupported interp_mode: {interp_mode}')

        self.in_dim = in_chans
        self.img_range = img_range
        self.upscale = upscale
        self.window_size = window_size
        self.interp_mode = interp_mode

        self.conv_first = nn.Conv2d(3, embed_dim, 3, 1, 1)
        init_swin_body(
            self,
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            ape=ape,
            patch_norm=patch_norm,
            use_checkpoint=use_checkpoint,
            resi_connection=resi_connection,
        )
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        self.conv_last = nn.Conv2d(embed_dim, 4, 3, 1, 1)
        self.idwt = DWTInverse(wave='haar', mode='zero')
        self.apply(self._init_weights)

        self.dwt = DWTForward(J=1, wave='haar', mode='zero')
        for module in self.dwt.modules():
            for name, buffer in list(module.named_buffers(recurse=False)):
                module.register_buffer(name, buffer, persistent=False)

    def _init_weights(self, module: nn.Module) -> None:
        init_weights(module)

    @torch.jit.ignore
    def no_weight_decay(self) -> set[str]:
        return no_weight_decay()

    @torch.jit.ignore
    def no_weight_decay_keywords(self) -> set[str]:
        return no_weight_decay_keywords()

    def forward_features(self, x: Tensor) -> Tensor:
        return forward_swin_features(self, x)

    def flops(self) -> int:
        return flops_swin_layers(self)

    def check_image_size(self, x: Tensor) -> Tensor:
        _, _, h, w = x.size()
        pad_h = (self.window_size - h % self.window_size) % self.window_size
        pad_w = (self.window_size - w % self.window_size) % self.window_size
        return F.pad(x, (0, pad_w, 0, pad_h), 'constant', 0)

    def predict_residuals(self, x: Tensor) -> Bands:
        h, w = x.shape[-2:]
        z = self.check_image_size(x)
        z = self.conv_first(z)
        z = self.conv_after_body(self.forward_features(z)) + z
        z = self.conv_last(z)
        z = z[:, :, :h, :w]
        return _split_bands(z)

    def reconstruct_bands(self, x: Tensor, residuals: Bands) -> Bands:
        dLL, dLH, dHL, dHH = residuals
        central = x[:, 1:2]
        if self.interp_mode == 'nearest':
            return 2.0 * central + dLL, dLH, dHL, dHH

        reference = F.interpolate(
            central,
            scale_factor=2,
            mode=self.interp_mode,
            align_corners=False,
            antialias=False,
        )
        ll, details = self.dwt(reference)
        lh, hl, hh = details[0].unbind(dim=2)
        return ll + dLL, lh + dLH, hl + dHL, hh + dHH

    def forward(
        self,
        x: Tensor,
        return_bands: bool = False,
        *,
        output: Output | None = None,
    ) -> Tensor | Bands:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f'Expected [B,3,H,W], received {tuple(x.shape)}.')
        if return_bands and output is not None:
            raise ValueError('Use either legacy return_bands=True or output, not both.')
        if output is None:
            output = 'residuals' if return_bands else ('bands' if self.training else 'image')
        if output not in ('image', 'bands', 'residuals'):
            raise ValueError(f'Unsupported output: {output}')

        residuals = self.predict_residuals(x)
        if output == 'residuals':
            return residuals
        ll, lh, hl, hh = self.reconstruct_bands(x, residuals)
        if output == 'bands':
            return ll, lh, hl, hh
        return self.idwt([ll, [torch.stack((lh, hl, hh), dim=2)]])
