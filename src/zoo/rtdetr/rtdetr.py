"""by lyuwenyu
"""

import torch.nn as nn 
import torch.nn.functional as F 

import numpy as np 

from src.core import register


__all__ = ['RTDETRX']


@register
class RTDETRX(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self, backbone: nn.Module, encoder, decoder, multi_scale=None):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder
        self.multi_scale = multi_scale

    def forward(self, x, x1, targets=None):
        if self.multi_scale and self.training:
            sz = np.random.choice(self.multi_scale)
            x = F.interpolate(x, size=[sz, sz])
            x1 = F.interpolate(x1, size=[sz, sz])

        x, x1 = self.backbone(x, x1)

        try:
            feats = self.encoder(x, x1, targets=targets)
        except TypeError:
            feats = self.encoder(x, x1)

        out = self.decoder(feats, targets)

        if hasattr(self.encoder, "latest_losses") and self.encoder.latest_losses:
            out.update(self.encoder.latest_losses)

        return out

    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self
