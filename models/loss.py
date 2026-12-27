from torch.nn import functional as F
from torch.nn.modules.loss import _Loss
from pytorch_wavelets import DWTForward


class L1WaveletLoss_v1(_Loss):

    __constants__ = ['reduction','weights','wavelet']

    def __init__(self, weights:list = [1.0,1.0,1.0,1.0], wavelet: str = 'haar', size_average=None, reduce=None, reduction: str = 'mean') -> None:
        super(L1WaveletLoss_v1, self).__init__(size_average, reduce, reduction)
        self.dwt = DWTForward(J=1, wave=wavelet, mode='zero')
        self.w_ll, self.w_lh, self.w_hl, self.w_hh = weights

    def forward(self, input, target):
        x_ll, x_lh, x_hl, x_hh = input

        y_ll, details = self.dwt(target)
        y_lh, y_hl, y_hh = details[0][:,:,0], details[0][:,:,1], details[0][:,:,2]

        loss_ll = self.w_ll * F.l1_loss(x_ll, y_ll, reduction=self.reduction)
        loss_lh = self.w_lh * F.l1_loss(x_lh, y_lh, reduction=self.reduction)
        loss_hl = self.w_hl * F.l1_loss(x_hl, y_hl, reduction=self.reduction)
        loss_hh = self.w_hh * F.l1_loss(x_hh, y_hh, reduction=self.reduction)

        return loss_ll + loss_lh + loss_hl + loss_hh


class L1WaveletLoss_v2(_Loss):

    __constants__ = ['reduction','weights','wavelet']

    def __init__(self, weights:list = [1.0,1.0,1.0,1.0], wavelet: str = 'haar', size_average=None, reduce=None, reduction: str = 'mean') -> None:
        super(L1WaveletLoss_v2, self).__init__(size_average, reduce, reduction)
        self.dwt = DWTForward(J=1, wave=wavelet, mode='zero')
        self.w_ll, self.w_lh, self.w_hl, self.w_hh = weights

    def forward(self, input, target):
        x_ll, x_lh, x_hl, x_hh = input

        y_ll, details = self.dwt(target.unsqueeze(dim=1))
        y_lh, y_hl, y_hh = details[0][:,:,0], details[0][:,:,1], details[0][:,:,2]

        loss_ll = self.w_ll * F.l1_loss(x_ll, y_ll, reduction=self.reduction)
        loss_lh = self.w_lh * F.l1_loss(x_lh, y_lh, reduction=self.reduction)
        loss_hl = self.w_hl * F.l1_loss(x_hl, y_hl, reduction=self.reduction)
        loss_hh = self.w_hh * F.l1_loss(x_hh, y_hh, reduction=self.reduction)

        return loss_ll + loss_lh + loss_hl + loss_hh
