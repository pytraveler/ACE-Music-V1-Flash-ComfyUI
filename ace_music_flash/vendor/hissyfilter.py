# SPDX-License-Identifier: Apache-2.0
"""Adapted 2026-12-22 from mcnameface Hissyfilter 514702c under Apache-2.0.
CPU transforms, separate compute device, guarded CUDA BF16 and external chunking.

Hissyfilter: a post-filter for the ACE Music v1 Flash audio decoder.

The network reads the decoder output's 4096-point STFT (hop 480, the decoder's own grid) as mid and side and
returns a complex gain per cell. Strength s scales that gain in polar form (|g|^s, angle(g)*s), so s=0.5 is a true
half-strength filter rather than a wet/dry mix, which would comb-filter where the two versions differ in phase.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_FFT, HOP, SR = 4096, 480, 48000

def to_ms(v):  # [B, 2 (L, R), n] -> [B, 2 (mid, side), n]
    return torch.stack((v.mean(1), (v[:, 0] - v[:, 1]) * .5), 1)


def to_lr(v):  # [B, 2 (mid, side), n] -> [B, 2 (L, R), n]
    return torch.stack((v[:, 0] + v[:, 1], v[:, 0] - v[:, 1]), 1)


class ChanNorm(nn.Module):
    """LayerNorm over the channels of each cell. Unlike GroupNorm it has no statistics across time or frequency, so
    the output does not depend on how long a chunk is."""

    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, h):
        return self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, c, dt, df, chnorm=True):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=(df, dt), dilation=(df, dt))
        self.mix = nn.Conv2d(c, c, 1)
        self.norm = ChanNorm(c) if chnorm else nn.GroupNorm(8, c)

    def forward(self, h):
        return h + self.mix(F.gelu(self.conv(self.norm(h))))


class Hissyfilter(nn.Module):
    """[B, 2 (mid, side), 2049, frames] complex -> same. Time dilations 1..16 frames (10-160 ms), frequency
    dilations 1..4 bins. The output layer is zero-initialised, so an untrained filter is the identity. chnorm=False
    builds the GroupNorm variant of the first release (pf4 weights)."""

    def __init__(self, ch=48, chnorm=True):
        super().__init__()
        self.use_bf16 = False
        self.inp = nn.Conv2d(6, ch, 3, padding=1)
        self.blocks = nn.Sequential(*(Block(ch, dt, df, chnorm) for dt, df in
                                      ((1, 1), (2, 1), (4, 2), (8, 1), (16, 4), (1, 2), (2, 1), (4, 1), (8, 2), (16, 1))))
        self.out = nn.Conv2d(ch, 4, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.window = torch.hann_window(N_FFT, device="cpu")

    def gain(self, S):
        mag = S.abs()
        comp = S / (mag + 1e-5).pow(.7)
        x = torch.cat((comp.real, comp.imag, (mag + 1e-5).log() * .2), 1)
        device = self.inp.weight.device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            m = self.out(self.blocks(self.inp(x.to(device)))).float().to(S.device)
        return 1 + torch.complex(m[:, 0:2], m[:, 2:4])

    def forward(self, S, strength=1.):
        g = self.gain(S)
        if strength != 1.:
            g = torch.polar((g.abs() + 1e-8).pow(strength), g.angle() * strength)
        return S * g

    def stft(self, v):  # [B, 2, n] -> [B, 2, 2049, frames]
        b = v.shape[0]
        return torch.stft(v.flatten(0, 1), N_FFT, HOP, window=self.window, return_complex=True).unflatten(0, (b, 2))

    def istft(self, S, n):
        b = S.shape[0]
        return torch.istft(S.flatten(0, 1), N_FFT, HOP, window=self.window, length=n).unflatten(0, (b, 2))

    def filter_audio(self, y, strength=1.):
        """y [B, 2 (L, R), n] at 48 kHz -> filtered, same shape. One pass; use apply() for long audio."""
        return to_lr(self.istft(self(self.stft(to_ms(y)), strength), y.shape[-1]))
