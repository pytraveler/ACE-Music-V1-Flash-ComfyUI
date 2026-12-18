# SPDX-License-Identifier: Apache-2.0
"""MS2 latent encoder: 48 kHz stereo audio -> ACE Music v1 Flash latents [T, 128] at 25 Hz (1920 samples per frame).

Adapted from mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder (Apache-2.0).
Only the trunk is used for context. No bass correction or extra decoder.
See NOTICE.md and licenses/Apache-2.0.txt for attribution and terms.
"""
import torch
from torch import nn
from torch.nn import functional as F

FRAME = 1920

WIDE = 2 * 4 * 1024  # mid and side x 4 hops per frame x 1024 magnitude bins



class Down(nn.Module):
    def __init__(self, ci, co, ft, ff):
        super().__init__()
        self.down = nn.Conv2d(ci, co, (ft + 2, ff + 2), stride=(ft, ff), padding=1)
        self.local = nn.Sequential(nn.GroupNorm(8, co), nn.SiLU(), nn.Conv2d(co, co, 3, padding=1),
                                   nn.GroupNorm(8, co), nn.SiLU(), nn.Conv2d(co, co, 1))

    def forward(self, x):
        x = self.down(x)
        return x + self.local(x)


class TimeBlock(nn.Module):
    def __init__(self, d, dilation):
        super().__init__()
        self.pre = nn.LayerNorm(d)
        self.expand = nn.Linear(d, 4 * d)
        self.conv = nn.Conv1d(2 * d, 2 * d, 5, groups=2 * d, padding=2 * dilation, dilation=dilation)
        self.out = nn.Linear(2 * d, d)

    def forward(self, x):
        a, b = self.expand(self.pre(x)).chunk(2, -1)
        return x + self.out(F.silu(self.conv(a.transpose(1, 2)).transpose(1, 2)) * b)


def _rel(unit):
    """Phase advance between adjacent hops (unit phasors), continuous through wraps."""
    return unit * F.pad(unit[:, :-1], (0, 0, 1, 0)).conj()


class MS2Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(4096), persistent=False)

        self.joint = nn.Sequential(Down(48, 96, 1, 4), Down(96, 192, 1, 4))
        self.fuse = nn.Sequential(Down(192, 192, 2, 2), Down(192, 256, 2, 2))
        self.proj = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 640))
        self.low = nn.Linear(4 * 64 * 2, 640)
        self.wide = nn.Sequential(nn.LayerNorm(WIDE), nn.Linear(WIDE, 640))
        self.seq = nn.Sequential(*(TimeBlock(640, d) for d in (1, 2, 4, 1, 2, 4)))
        self.seq2 = nn.Sequential(*(TimeBlock(640, d) for d in (1, 2, 4, 1, 2, 4)))
        self.head = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, 128))
        self.register_buffer('mean', torch.zeros(128))
        self.register_buffer('std', torch.ones(128))

    def forward(self, x):
        """x [B, 2, T*1920] -> latent [B, T, 128]."""
        b, _, n = x.shape
        t = n // FRAME
        ms = torch.stack((x.mean(1), (x[:, 0] - x[:, 1]) * .5), 1)
        spec = torch.stft(ms.flatten(0, 1), 4096, 480, window=self.window, return_complex=True,
                          pad_mode='constant')[:, :2048, :4 * t].transpose(1, 2)  # [2B, 4T, 2048]
        mag = spec.abs()
        comp = spec / (mag + 1e-4).pow(.7)
        low = torch.view_as_real(comp[::2, :, :64]).reshape(b, t, -1)
        unit = spec / (mag + 1e-4)
        planes = torch.stack((comp.real, comp.imag, _rel(unit).real, _rel(unit).imag), -1)
        um, us = unit[0::2], unit[1::2]
        mm, sm = mag[0::2], mag[1::2]
        cross = us * um.conj()
        ratio = ((sm + 1e-4) / (mm + 1e-4)).log() / 4
        share = sm / (mm + sm + 1e-4)
        xp = torch.stack((cross.real, cross.imag, ratio, share), -1)
        h = torch.cat((planes[0::2], planes[1::2], xp), -1)  # [B, 4T, 2048, 12]
        h = h.reshape(b, 4 * t, 512, 48).permute(0, 3, 1, 2)
        wide = (mag + 1e-4).pow(.3).reshape(2 * b, 4 * t, 1024, 2).mean(-1)
        wide = wide.reshape(b, 2, t, 4, 1024).permute(0, 2, 1, 3, 4).reshape(b, t, WIDE)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda and torch.cuda.is_bf16_supported()):
            h = self.joint(h)
            h = self.fuse(h)
            h = self.proj(h.permute(0, 2, 1, 3).reshape(b, t, -1)) + self.low(low) + self.wide(wide)
            z = self.head(self.seq2(self.seq(h)))
        return self.mean + self.std * z.float()
