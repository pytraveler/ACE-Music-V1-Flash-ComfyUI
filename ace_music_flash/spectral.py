"""Estimate repeatable decoder artifacts on the 25 Hz Flash frame grid at 48 kHz."""

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter1d as gaussian, maximum_filter1d, uniform_filter1d as smooth

RATE = 48000


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def spectrum(x, size, hop):
    padded = np.pad(x, ((size, size + (-len(x)) % hop), (0, 0)), mode="reflect")
    window = np.hanning(size + 1)[:-1].astype("f")
    frames = np.lib.stride_tricks.sliding_window_view(padded, size, axis=0)[::hop]
    return fft.rfft(frames * window, axis=-1)


def restore(z, size, hop, length):
    window = np.hanning(size + 1)[:-1].astype("f")
    y = np.zeros(((len(z) - 1) * hop + size, z.shape[1]), "f")
    for start in range(0, len(z), 128):
        frames = fft.irfft(z[start:start + 128], axis=-1) * window
        for index, frame in enumerate(frames, start=start):
            y[index * hop:index * hop + size] += frame.T
    weights = (window ** 2).reshape(-1, hop).sum(0)
    return y[size:size + length] / np.resize(weights, length)[:, None]


def cancel(z, check):
    """Fit the coherent part of each frequency on other four-second blocks.

    Each frame advances 40 ms. A ridge fit predicts complex amplitude from the
    local energy envelope. Only subtract predictions that correlate with the
    held-out signal across neighbouring bins.
    """
    count, width = z.shape
    magnitude = np.abs(z)
    broad = smooth(magnitude, 25, axis=1)
    local = smooth(magnitude, 7, axis=1)
    scale = .48 * local + .35 * broad + .17 * smooth(local, 3, axis=0) + .0001
    guess = np.empty_like(z)
    folds = np.arange(count) // 100 % 4
    for start in range(0, width, 64):
        check()
        band = slice(start, min(start + 64, width))
        bins = np.arange(start, band.stop)
        env = local[:, band]
        features = np.stack((env, broad[:, band], magnitude[:, band], smooth(magnitude[:, band], 3, axis=0),
                             np.roll(env, 1, axis=0), np.roll(env, -1, axis=0),
                             local[:, np.minimum(bins + 5, width - 1)], local[:, np.maximum(bins - 5, 0)]), -1)
        features /= scale[:, band, None]
        x = np.ascontiguousarray(features.transpose(1, 0, 2))
        part = z[:, band] / scale[:, band]
        y = np.ascontiguousarray(np.stack((part.real, part.imag), -1).transpose(1, 0, 2))
        xx = x.transpose(0, 2, 1) @ x + np.eye(x.shape[-1], dtype="f") * (count * .06)
        xy = x.transpose(0, 2, 1) @ y
        for fold in np.unique(folds):
            mask = folds == fold
            held = np.ascontiguousarray(x[:, mask])
            left = held.transpose(0, 2, 1)
            fit = np.linalg.solve(xx - left @ held, xy - left @ y[:, mask])
            pred = (held @ fit).transpose(1, 0, 2)
            guess[mask, band] = pred[..., 0] + 1j * pred[..., 1]
    dot = np.mean(((z / scale) * guess.conj()).real, axis=0)
    power = np.mean(np.abs(guess) ** 2, axis=0)
    confidence = ramp(smooth(dot, 7), .001, .013)
    gain = np.clip(smooth(dot, 5) / (smooth(power, 5) + 1e-6), 0, 1.08) * confidence
    strength = .97 * ramp(np.arange(width) * 12.5, 850, 1750) * gain
    z -= guess * scale * strength.astype("f")


def phase_clean(x, check, report):
    """Bound the fit to one minute at a time and crossfade adjacent fits."""
    size, overlap = 60 * RATE, 4 * RATE
    if len(x) < 8 * RATE:
        return x
    result = np.empty_like(x)
    for start in range(0, len(x), size - overlap):
        stop = min(start + size, len(x))
        part = x[start:stop]
        z = spectrum(part, 3840, 1920)
        if z.shape[1] == 2:
            mid = (z[:, 0] + z[:, 1]) * .5
            side = (z[:, 0] - z[:, 1]) * .5
            cancel(mid, check)
            cancel(side, check)
            z[:, 0], z[:, 1] = mid + side, mid - side
        else:
            cancel(z[:, 0], check)
        cleaned = restore(z, 3840, 1920, len(part))
        if start:
            fade = np.linspace(0, 1, overlap, dtype="f")[:, None]
            cleaned[:overlap] = result[start:start + overlap] * (1 - fade) + cleaned[:overlap] * fade
        result[start:stop] = cleaned
        report(.65 * stop / len(x))
        if stop == len(x):
            break
    return result


def clean(x, check, report=lambda fraction: None):
    """Measure common excess at multiples of 25 Hz with 1 Hz resolution.

    Compare each tooth to nearby frequencies, pool 40 teeth per band,
    and apply a linked stereo mask. Leave frequencies below 1.4 kHz alone.
    """
    if len(x) < RATE // 4:
        return x
    x = phase_clean(x, check, report)
    hop = RATE // 4
    padded = np.pad(x, ((RATE, RATE + (-len(x)) % hop), (0, 0)), mode="reflect")
    y = np.zeros_like(padded)
    window = np.hanning(RATE + 1)[:-1].astype("f")[:, None]
    shape = np.array([0] * 10 + [.09, .52, 1, .52, .09] + [0] * 10, dtype="f")
    high = np.clip((np.arange(RATE // 2, dtype="f") - 1400) / 1600, 0, 1)
    for start in range(0, len(y) - RATE + 1, hop):
        check()
        if start % RATE == 0:
            report(.65 + .35 * start / (len(y) - RATE))
        frame = slice(start, start + RATE)
        z = fft.rfft(padded[frame] * window, axis=0)
        power = np.abs(z[:-1].mean(axis=1)) ** 2
        db = 10 * np.log10(1.e-10 + np.roll(power, 12).reshape(960, 25))
        neighbours = np.median(db[:, [2, 3, 4, 5, 6, 7, 17, 18, 19, 20, 21, 22]], axis=1)
        excess = np.median((db[:, 12] - neighbours).reshape(24, 40), axis=1)
        depth = np.clip(smooth(excess, 3) - .65, 0, 7)
        mask = np.roll((np.repeat(depth, 40)[:, None] * shape).ravel(), -12) * high
        z[:-1] *= 10 ** (-mask[:, None] / 20)
        y[frame] += fft.irfft(z, axis=0) * window
    return y[RATE:RATE + len(x)] / 1.5


def voice_clean(x, vocals, check, report):
    """Use a synchronized stem to attenuate diffuse highs during voiced portions only."""
    y = np.empty_like(x)
    size, hop = 2880, 480
    freq = fft.rfftfreq(size, 1 / RATE).astype("f")
    shape = 2.35 * ramp(freq, 1800, 3250) + 5.65 * ramp(freq, 3650, 7100)

    def energy(power):
        return gaussian(gaussian(power, 2.1, axis=0), 3., axis=1)

    def level(power, low, high):
        return 10 * np.log10(power[:, (freq >= low) & (freq < high)].sum(1) / 1555200 + 1.e-12)

    for start in range(0, len(x), RATE * 8):
        check()
        stop = min(len(x), start + RATE * 8)
        left, right = max(0, start - RATE), min(stop + RATE, len(x))
        z = spectrum(x[left:right], size, hop)
        v = spectrum(vocals[left:right], size, hop)
        voice = np.mean(np.abs(v) ** 2, axis=1)
        bed = energy(np.mean(np.abs(z - v) ** 2, axis=1))
        vs = energy(voice)
        salience = ramp(vs / (vs + bed + 1.e-7), .08, .91) ** .7
        low = level(voice, 160, 2200)
        high = level(voice, 5400, 14500)
        voiced = gaussian(ramp(low, -50, -32), 2.)
        active = voiced * (1 - .83 * ramp(high - low, -12., 0.))
        attack = ramp(high - np.roll(high, 3), 4., 16.)
        protect = gaussian(maximum_filter1d(attack, 5), 1.2)
        active = gaussian(active * (1 - .7 * protect), 1.8)
        mag = np.sqrt(voice + 1.e-8)
        prominence = gaussian(mag, 1.05, axis=1) / np.maximum(gaussian(mag, 10., axis=1), 1.e-6)
        amount = (1 - .94 * ramp(prominence, 1., 2.05)) * salience * active[:, None]
        db = gaussian(gaussian(amount, 1.35, axis=0), .95, axis=1) * shape
        z *= 10 ** (-db[:, None, :] / 20)
        report(stop / len(x))
        y[start:stop] = restore(z, size, hop, right - left)[start - left:stop - left]
    return y
