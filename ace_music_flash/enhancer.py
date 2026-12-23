"""Optional filtering of decoded Flash audio. Never modifies the recording or latents."""

import hashlib
from pathlib import Path

from . import devices, paths
from .constants import CATEGORY, OPTIONS_TYPE
from .progress import NodeProgress, interrupted, translate_interrupt

REPO = "mcnameface/ACE-Music-v1-Flash-hissyfilter"
REVISION = "514702c059ac71b1518a768dda3e0cf0bf7fe771"
WEIGHTS = "hissyfilter.safetensors"
SIZE = 952200
SHA256 = "74f58da31229bf72b22a19006f5ce66076ae7c3e74aabccc6726f52b1a1ec1ee"
RATE = 48000


def weights(settings, progress):
    """Check the very bytes passed to safetensors, including local and offline copies."""
    path = next((Path(p) / WEIGHTS for p in paths.search_roots() if (Path(p) / WEIGHTS).is_file()), None)
    if path is None:
        if settings.get("download", "auto") != "auto":
            raise FileNotFoundError(f"Place {WEIGHTS} in models/ace_music_flash or enable downloads in Options.")
        from . import download

        path = Path(paths.models_root()) / WEIGHTS
        download.fetch(REPO, {WEIGHTS: str(path)}, "Downloading Hissyfilter", progress,
                       revision=REVISION, sizes={WEIGHTS: SIZE})
    with path.open("rb") as stream:
        data = stream.read(SIZE + 1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Unexpected {WEIGHTS}. Check the file against {REPO} at {REVISION}.")
    return data


def load_filter(settings, progress):
    import torch
    from safetensors.torch import load
    from .vendor.hissyfilter import Hissyfilter

    device = devices.resolve(devices.validate(settings.get("device", "auto")))
    state = load(weights(settings, progress))
    with torch.random.fork_rng(devices=[]):
        model = Hissyfilter()
    model.load_state_dict(state)
    if device.type == "cuda":
        with torch.cuda.device(device):
            model.use_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    else:
        device = torch.device("cpu")
    return model.eval().to(device)


def check():
    if interrupted():
        translate_interrupt()
        raise InterruptedError


def neural(wave, model, strength, report=None):
    """Keep 0.8 seconds of context on each inner edge, aligned to the 480-sample hop."""
    import torch

    channels, length = wave.shape
    x = wave.expand(2, -1) if channels == 1 else wave
    if length <= 2048:
        x = torch.nn.functional.pad(x, (0, 2049 - length))
    step, margin = 4 * RATE, 38400
    result = torch.empty_like(wave)
    for start in range(0, length, step):
        check()
        end = min(start + step, length)
        left = max(0, start - margin)
        part = model.filter_audio(x[None, :, left:end + margin], strength)[0, :, start-left:end-left]
        result[:, start:end] = part if channels == 2 else part.mean(dim=0)
        if report:
            report(end / length)
    return result


def filtered(wave, rate, strength, model, hiss, vocal, report):
    """Resample the correction only. Keep the original duration and out-of-band audio."""
    import numpy as np
    import torch
    from scipy.signal import resample_poly
    from . import spectral

    def convert(item):
        data = item.detach().cpu().float().numpy().T
        return data if rate == RATE else resample_poly(data, RATE, rate, axis=0)

    original = convert(wave)
    data = original
    first = (0.4 if strength else 1.0) if model is not None else 0
    last = 0.7 if vocal is not None else 1.0
    if model is not None:
        data = neural(torch.from_numpy(data.T), model, hiss, lambda t: report(first * t)).numpy().T
    if strength:
        cleaned = spectral.clean(data, check, lambda t: report(first + (last - first) * t))
        if vocal is not None:
            cleaned = spectral.voice_clean(cleaned, convert(vocal), check, lambda t: report(last + (1 - last) * t))
        data = data + strength * (cleaned - data)
    if rate != RATE:
        delta = resample_poly(data - original, rate, RATE, axis=0)
        data = wave.detach().cpu().float().numpy().T + delta[:wave.shape[-1]]
    if not np.isfinite(data).all():
        raise ValueError("The filter produced non-finite audio.")
    return torch.from_numpy(np.ascontiguousarray(data.T)).to(wave.device)


def loudness(samples, rate):
    """K-weighted, gated loudness for one mono or stereo excerpt, in LUFS.

    Use 400 ms windows at 100 ms intervals. For shorter clips take the
    available samples as a single window. Silence has no matching gain.
    """
    import numpy as np
    from scipy.signal import lfilter

    k = np.tan(np.pi * 1681.974450955533 / rate)
    v = 10 ** (3.999843853973347 / 20)
    mid = v ** 0.4996667741545416 * k / 0.7071752369554196
    q = k / 0.7071752369554196
    high = lfilter([v + mid + k*k, 2 * (k*k - v), v - mid + k*k],
                   [1 + q + k*k, 2 * (k*k - 1), 1 - q + k*k], samples)
    k = np.tan(np.pi * 38.13547087602444 / rate)
    q = k / 0.5003270373238773
    weighted = lfilter([1, -2, 1], [1 + q + k*k, 2 * (k*k - 1), 1 - q + k*k], high)
    power = np.sum(weighted * weighted, axis=0)
    size = min(len(power), round(rate * 0.4))
    blocks = np.lib.stride_tricks.sliding_window_view(power, size)[::round(rate * 0.1)].mean(axis=1)
    active = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not active.size:
        return None
    return -0.691 + 10 * np.log10(active[active >= active.mean() / 10].mean())


def comparison(audio, output, start):
    """A then B for each take. Match with one gain per stereo clip and shared peak headroom."""
    import numpy as np
    import torch

    rate = audio["sample_rate"]
    length = audio["waveform"].shape[-1]
    size = min(length, 8 * rate)
    offset = min(max(0, round(start * rate)), length - size)
    gap = rate // 2
    clips = []
    for data in (audio, output):
        clip = data["waveform"][..., offset:offset + size].detach().cpu().float().numpy().copy()
        fade = min(rate // 200, size // 4)
        if fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            clip[..., :fade] *= ramp
            clip[..., -fade:] *= ramp[::-1]
        clips.append(clip)
    for original, processed in zip(*clips):
        before, after = loudness(original, rate), loudness(processed, rate)
        if before is not None and after is not None:
            target = min(before, after)
            original *= 10 ** ((target - before) / 20)
            processed *= 10 ** ((target - after) / 20)
        gain = 0.95 / max(0.95, float(np.max(np.abs(original))), float(np.max(np.abs(processed))))
        original *= gain
        processed *= gain
    silence = np.zeros((*clips[0].shape[:-1], gap), dtype=np.float32)
    return {"sample_rate": rate, "waveform": torch.from_numpy(np.concatenate((clips[0], silence, clips[1]), axis=-1))}


class AudioEnhancer:
    CATEGORY = CATEGORY
    FUNCTION = "enhance"
    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("audio", "compare_ab")
    OUTPUT_TOOLTIPS = ("Full filtered audio for Save Song.",
                       "Level-matched preview. Original first, half a second of silence, then filtered.")
    DESCRIPTION = (
        "Experimental reduction of metallic noise in ACE Music Flash audio. Connect between Generate Song "
        "and Save Song. Send compare_ab to Preview Audio to hear the original followed by the filtered excerpt "
        "at matched loudness. Strong filtering may soften consonants and cymbals."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                    "Reduce stable artifacts on the 25 Hz decoder grid. Runs on CPU. Zero bypasses this stage."}),
                "hissyfilter": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip":
                    "Above zero, apply mcnameface Hissyfilter first. Research and learning only. "
                    "Downloads 0.95 MB under the ACE Music v1 Flash Community License."}),
            },
            "optional": {
                "options": (OPTIONS_TYPE, {"tooltip": "Hissyfilter uses device and download from Options."}),
                "vocals": ("AUDIO", {"tooltip": "Optional Vocals Only output from this same mix. Guides extra "
                                      "noise reduction when strength is above zero. May soften high frequencies."}),
                "compare_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1, "tooltip":
                    "Start in seconds for compare_ab only. Preview up to eight seconds twice. "
                    "Near the end, use the last eight seconds."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def enhance(self, audio, strength=0.7, hissyfilter=0.0, options=None, vocals=None, unique_id=None, compare_start=0.0):
        import torch

        if not (0 <= strength <= 1 and 0 <= hissyfilter <= 1):
            raise ValueError("Filter strengths must be between 0 and 1.")
        if not 0 <= compare_start <= 86400:
            raise ValueError("Choose a comparison start between 0 and 86400 seconds.")
        wave = audio["waveform"]
        rate = audio["sample_rate"]
        if wave.ndim != 3 or wave.shape[1] not in (1, 2) or not wave.numel() or not wave.is_floating_point():
            raise ValueError("Connect nonempty floating-point mono or stereo audio.")
        if not isinstance(rate, int) or not 8000 <= rate <= 384000:
            raise ValueError("Use a sample rate between 8000 and 384000 Hz.")
        guide = vocals["waveform"] if vocals is not None and strength else None
        if guide is not None and (guide.shape != wave.shape or vocals["sample_rate"] != rate):
            raise ValueError("Connect vocals from the same mix with identical dimensions and sample rate.")
        if not torch.isfinite(wave).all() or (guide is not None and not torch.isfinite(guide).all()):
            raise ValueError("Cannot filter non-finite audio.")
        if not strength and not hissyfilter:
            return audio, comparison(audio, audio, compare_start)
        progress = NodeProgress(unique_id, title="ACE Flash Audio Enhancer")
        check()
        with torch.inference_mode():
            model = load_filter(options or {}, progress) if hissyfilter else None
            items = []
            for index, item in enumerate(wave):
                check()
                def report(fraction, take=index):
                    progress.ratio((take + fraction) / len(wave), f"Filtering take {take + 1} of {len(wave)}")

                report(0)
                vocal = guide[index] if guide is not None else None
                items.append(filtered(item, rate, strength, model, hissyfilter, vocal, report))
            result = torch.stack(items)
        progress.finish("Audio ready")
        output = dict(audio, waveform=result)
        return output, comparison(audio, output, compare_start)
