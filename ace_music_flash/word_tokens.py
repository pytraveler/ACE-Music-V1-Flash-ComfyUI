"""Inference for HoppouAI Flash Audio Tokenizer v1, fixed 30 s at 48 kHz.

Read only the safetensors weights. MERT2 causal Conformer and the CVQ head
operate at the same 25 Hz clock as the Flash LM. No remote Python modules.
"""

import torch
from torch.nn import functional as F


def frontend(audio, weights, device, allow_silence):
    from torchaudio.functional import resample

    mono = resample(audio.mean(0), 48000, 24000).to(device)
    power = mono.reshape(750, 960).square().mean(1)
    active = power[power > power.max() * 1e-4]
    if not active.numel() and not allow_silence:
        raise ValueError("No audible signal in the selected window.")
    level = float(10 * active.mean().log10()) if active.numel() else -16
    gain = min(-13, max(-19, level)) - level
    if abs(gain) >= 0.5:
        mono = (mono * 10 ** (gain / 20)).clamp(-1, 1)
    spec = torch.stft(mono, 2048, 240, window=weights["spectrogram.window"], return_complex=True)
    mel = spec.abs().square().T[:-1] @ weights["mel_scale.fb"]
    db = 10 * mel.clamp_min(1e-10).log10()
    return ((db - weights["mel_mean"]) / weights["mel_std"].clamp_min(1e-5))[None]


class Block:
    """Evaluate one group of weights, keeping only this block on the device."""

    def __init__(self, state, prefix, device):
        self.w = {k[len(prefix):]: v.to(device) for k, v in state.items() if k.startswith(prefix)}

    def linear(self, x, key):
        return F.linear(x, self.w[key + ".weight"], self.w.get(key + ".bias"))

    def norm(self, x, key, eps=1e-5):
        return F.layer_norm(x, (x.size(-1),), self.w[key + ".weight"], self.w[key + ".bias"], eps)

    def conv(self, x, key, stride=1, groups=1):
        kernel = self.w[key + ".weight"]
        y = F.conv1d(x.transpose(1, 2), kernel, self.w.get(key + ".bias"), stride=stride,
                     padding=(kernel.size(-1) - 1) // 2, groups=groups)
        return y.transpose(1, 2)

    def downsample(self, x, depth):
        if "resampling_layer.2.weight" in self.w:
            x = self.conv(self.norm(x, "resampling_layer.0", 1e-6), "resampling_layer.2", 2)
        for i in range(depth):
            base = f"convnext_layers.{i}."
            p = base + "pointwise_block."
            y = self.conv(x, base + "depthwise_block.1", groups=x.size(-1))
            y = F.gelu(self.linear(self.norm(y, p + "0", 1e-6), p + "1"))
            energy = y.norm(dim=1, keepdim=True)
            ratio = energy / (energy.mean(-1, keepdim=True) + 1e-6)
            y = self.w[p + "3.weight"] * (y * ratio) + self.w[p + "3.bias"] + y
            x = x + self.linear(y, p + "4")
        return x

    def feed(self, x, name):
        h = self.norm(x, name + "_layer_norm")
        return x + self.linear(F.gelu(self.linear(h, name + ".w_1")), name + ".w_2") * 0.5

    def conformer(self, x, cos, sin):
        x = self.feed(x, "ffn1")
        h = self.norm(x, "attn_layer_norm")
        heads = []
        for name in ("query", "key", "value"):
            y = self.linear(h, f"attn.{name}_proj").unflatten(-1, (16, 64))
            if name != "value":
                a, b = y.chunk(2, -1)
                y = y * cos + torch.cat((-b, a), -1) * sin
            heads.append(y.transpose(1, 2))
        context = F.scaled_dot_product_attention(*heads, is_causal=True)
        x = self.linear(context.transpose(1, 2).flatten(2), "attn.out_proj") + x
        p = "conv_module.conv_block."
        h = F.glu(self.conv(self.norm(x, "conv_module.layer_norm"), p + "1"), dim=-1)
        h = self.norm(self.conv(h, p + "3", groups=1024), p + "4.1")
        x = x + self.conv(F.gelu(h), p + "6")
        return self.norm(self.feed(x, "ffn2"), "final_layer_norm")

    def codes(self, x):
        h = self.norm(x, "adapter.norm")
        gated = F.silu(self.linear(h, "adapter.gate")) * self.linear(h, "adapter.up")
        hidden = x + self.linear(gated, "adapter.down")
        vectors = F.normalize(self.linear(hidden, "proj"), dim=-1)
        book = F.normalize(self.w["codebook"], dim=-1)
        return torch.cat([((part @ book.T) / 0.07).argmax(-1) for part in vectors.split(128, 1)], 1)


@torch.inference_mode()
def tokenize(audio, path, device, check):
    from safetensors.torch import load_file

    return encode_window(audio, load_file(str(path)), device, check)


@torch.inference_mode()
def encode_window(audio, state, device, check, allow_silence=False):
    x = frontend(audio, Block(state, "encoder.feature_extractor.", device).w, device, allow_silence)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" and
                        torch.cuda.is_bf16_supported()):
        for layer, depth in enumerate((3, 4, 5)):
            check()
            x = Block(state, f"encoder.subsampling_module.{layer}.", device).downsample(x, depth)
        freq = 1 / (10000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
        angles = torch.einsum("i,j->ij", torch.arange(750, device=device).float(), freq.to(device))
        phase = angles.repeat(1, 2)[:, None]
        cos, sin = phase.cos().to(x), phase.sin().to(x)
        for layer in range(14):
            check()
            x = Block(state, f"encoder.layers.{layer}.", device).conformer(x, cos, sin)
        windows = torch.cat((x[:, :512], x[:, -512:])).half().float()
        ids = Block(state, "head.", device).codes(windows)
        return torch.cat((ids[0, :366], ids[1, 128:])).tolist()
