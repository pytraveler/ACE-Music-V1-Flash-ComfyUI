"""Orchestrate the Flash stages. Plan data is JSON, only latents carry a tensor."""

import json
import time

from . import checkpoints
from .backends.resolve import resolve
from .conditioning import render_caption
from .constants import DEFAULTS, FIELDS, SAMPLERS, SCHEDULERS
from .planning import check_tokens, duration_limit, plan_data, score_fields, score_plan, score_tempo, validate
from .progress import NodeProgress, announce


def stage(progress, name):
    from comfy.model_management import throw_exception_if_processing_interrupted

    throw_exception_if_processing_interrupted()
    progress.text(name, force=True)


def sampling(options, *stages):
    return {f"{s}_{k}": options[f"{s}_{k}"] for s in stages for k in FIELDS}


def mode(options, yaml):
    if yaml.strip():
        return {"plan_mode": "use supplied plan", "plan": yaml}
    return {"plan_mode": "generate", **sampling(options, "plan")}


def check_version(value, kind):
    if not isinstance(value, dict) or value.get("format") != f"ace-flash-{kind}/1":
        raise ValueError(f"Incompatible ACE Flash {kind} format")


class Session:
    """Hold the selected backend for all stages, including a batch of plans."""

    def __init__(self, options, unique_id, pinned=None):
        self.progress = NodeProgress(unique_id, title="ACE Flash")
        self.opts = opts = {**DEFAULTS, **(options or {})}
        if opts["sampler"] not in SAMPLERS or opts["scheduler"] not in SCHEDULERS:
            raise ValueError(f"Unsupported Flash sampling settings: {opts['sampler']} / {opts['scheduler']}")
        requested = opts["backend"]
        if opts["dit_caption"] not in ("plan", "input"):
            raise ValueError("Unknown DiT caption source")
        if opts["dit_caption"] == "input":
            if requested == "native":
                raise ValueError("Using the input caption for DiT requires backend auto or bundled.")
            requested = "bundled"
        if opts.get("duration_mode") == "fixed":
            if requested == "native":
                raise ValueError("Fixed duration requires backend auto or bundled.")
            requested = "bundled"
        self.backend = resolve(requested)
        stage(self.progress, "Loading ACE Music Flash")
        choice = opts["checkpoint"]
        if pinned and choice == "auto":
            choice = pinned
        self.name, path = checkpoints.resolve(choice, opts["download"], self.progress)
        self.weight_stamp = list(checkpoints.fingerprint(path)[1:3])
        self.model, self.clip, self.vae = self.backend.load(self.name, path)
        self.adapters = []
        if opts.get("loras"):
            from .adapters import apply

            self.model, self.clip, self.adapters = apply(self.model, self.clip, opts["loras"])
        self.ops = self.backend.ops

    def plan(self, caption, lyrics, duration, seed, abc, yaml, force=False):
        opts = self.opts
        requested = opts["score_mode"]
        if force and requested != "auto":
            announce(self.progress.node_id, [("info", "Plan always generates a new score.")])
        if force:
            abc = ""
        elif requested == "none":
            if abc.strip():
                announce(self.progress.node_id, [("warn", "Score disabled. Ignoring the ABC input.")])
            abc = ""
        elif requested == "provided" and not abc.strip():
            raise ValueError("Connect or paste an ABC score in provided mode")
        limit, source = duration_limit(duration, lyrics, abc)
        if opts.get("duration_mode") == "fixed":
            limit = round(limit * 25) / 25
        check_tokens(self.clip, caption, lyrics, limit, abc, yaml, opts["dit_caption"])
        supplied = bool(yaml.strip())
        generated = force or (requested == "auto" and not abc.strip())
        cover = bool(abc.strip() and not supplied and score_fields(abc))
        if generated or cover:
            stage(self.progress, "Planning the cover" if cover else "Writing plan and ABC score")
            proposed, yaml = self.ops.AceMusicFlashGenerateABC.execute(
                self.clip, caption, lyrics, limit, seed, max_abc_tokens=1 if cover else opts["max_abc_tokens"],
                plan_mode=mode(opts, yaml), loop_depth=opts["loop_depth"], **sampling(opts, "abc")).result
            if generated:
                abc = proposed
            if not abc.strip() or not yaml.strip():
                raise ValueError("Empty score or plan. Increase max_abc_tokens or try another seed.")
            plan_data(yaml)
            if not supplied:
                yaml = score_plan(abc, yaml, caption, limit)
        return dict(format="ace-flash-plan/1", caption=caption, lyrics=lyrics, lm_seed=seed,
                    duration=limit, duration_source=source, score_abc=abc, plan_yaml=yaml or None,
                    model_name=self.name, backend=self.backend.name, revision=self.backend.revision,
                    score_source="generated" if generated else "provided" if abc else "none",
                    options=dict(opts))

    def _separator(self):
        if self.opts["vocals_only"]:
            from .vocals_only import separator_weights

            return separator_weights(self.opts, self.progress.node_id, self.progress)
        return None

    def render(self, plan, score_abc="", plan_yaml="", splice=None, context=None):
        """Fixed length uses the bundled edit sampler with no preserved prefix or suffix."""
        from comfyui_version import __version__
        from nodes import ConditioningZeroOut

        check_version(plan, "plan")
        separator = self._separator()
        start = time.perf_counter()
        opts = self.opts
        cap, lyrics, limit = plan["caption"], plan["lyrics"], plan["duration"]
        seed = plan["lm_seed"]
        abc = score_abc if score_abc.strip() else plan["score_abc"]
        yaml = plan_yaml if plan_yaml.strip() else plan["plan_yaml"] or ""
        shift = opts["transpose"]
        if shift and abc:
            from .transpose import move

            abc = move(abc, shift).text
        if abc and not plan_yaml.strip() and (shift or score_abc.strip() or plan["score_source"] == "edited"):
            yaml = score_plan(abc, yaml, cap, limit)
        check_tokens(self.clip, cap, lyrics, limit, abc, yaml, opts["dit_caption"])
        meta = plan_data(yaml)
        tempo = score_tempo(abc)
        if tempo and meta.get("bpm") and str(meta["bpm"]) != str(tempo):
            announce(self.progress.node_id, [("warn", f"ABC tempo {tempo}. DiT uses plan BPM {meta['bpm']}.")])
        stage(self.progress, "Generating music tokens")
        fixed = not splice and opts.get("duration_mode") == "fixed"
        if fixed:
            splice = ([], round(limit * 25), [])
        if splice and self.backend.name != "bundled":
            raise ValueError("Local token edits require the bundled Flash backend.")
        cond, seconds = self.ops.TextEncodeAceMusicFlash.execute(
            self.clip, cap, lyrics, limit, seed, use_abc=context is not None and bool(abc), abc=abc,
            plan_mode=mode(opts, yaml),
            loop_depth=opts["loop_depth"], **sampling(opts, "music"),
            **({"dit_caption": "input"} if opts["dit_caption"] == "input" else {}),
            **({"splice": splice} if splice else {})).result
        resolved = cond[0][1].pop("resolved_plan", "")
        if resolved and not yaml:
            yaml = resolved
            meta = plan_data(yaml)
        count = cond[0][1]["audio_codes"].shape[-1]
        if fixed and count != splice[1]:
            raise RuntimeError("ACE Flash did not generate the requested number of music tokens.")
        latent = self.ops.EmptyAceMusicFlashLatentAudio.execute(seconds, 1).result[0]
        if list(latent["samples"].shape) != [1, 128, count]:
            raise RuntimeError("ACE Flash latent length differs from the music tokens")
        if context is not None:
            anchor, first, stop = context
            if not splice or anchor.shape != latent["samples"].shape or not 0 <= first < stop <= count:
                raise ValueError("Invalid Flash word context.")
            mask = anchor.new_zeros((1, 1, count))
            mask[:, :, first:stop] = 1
            latent = dict(latent, samples=anchor * (1 - mask), noise_mask=mask)
        neg = ConditioningZeroOut().zero_out(cond)[0]
        sampler_seed = opts["sampler_seed"] if opts["sampler_seed"] >= 0 else seed
        sampler, scheduler = opts["sampler"], opts["scheduler"]
        stage(self.progress, f"Sampling {sampler.upper()} / {scheduler}")
        samples = self.backend.runtime.sample(self.model, cond, neg, latent, sampler_seed, opts["steps"], opts["cfg"],
                                              sampler, scheduler)
        info = dict(plan, format="ace-flash-info/1", score_abc=abc, plan_yaml=yaml or None,
                    model_name=self.name, sampler_seed=sampler_seed, music_seed=(seed + 1) % (2 ** 64),
                    score_source="edited" if score_abc.strip() else plan["score_source"],
                    effective_caption=render_caption(cap, meta.get("caption"), opts["dit_caption"])
                    if yaml.strip() or opts["dit_caption"] == "input" else None,
                    applied_loras=self.adapters, backend_requested=opts["backend"], backend_used=self.backend.name,
                    backend_revision=self.backend.revision, backend_reason=self.backend.reason,
                    comfyui_version=__version__, steps=opts["steps"], cfg=opts["cfg"],
                    sampler=sampler, scheduler=scheduler, denoise=1.0, render_options=opts,
                    code_count=count, code_seconds=seconds, latent_shape=list(samples["samples"].shape),
                    render_seconds=round(time.perf_counter() - start, 3))
        data = dict(format="ace-flash-latents/1", samples=samples, info=info, decoder="flash-48k-v1")
        data["audio_codes"] = cond[0][1]["audio_codes"].reshape(-1).tolist()
        audio, text = self.decode(data, separator, getattr(self, "origin", "Render Plan"))
        return audio, data, text

    def decode(self, data, separator=None, origin="Decode Latents"):
        import torch
        from comfy_extras.nodes_audio import VAEDecodeAudio

        check_version(data, "latents")
        count = data["info"]["code_count"]
        if data["decoder"] != "flash-48k-v1" or list(data["samples"]["samples"].shape) != [1, 128, count]:
            raise ValueError("Incompatible ACE Flash latents or decoder")
        stage(self.progress, "Decoding stereo audio")
        audio = VAEDecodeAudio.execute(self.vae, data["samples"]).result[0]
        wave = audio["waveform"]
        if audio["sample_rate"] != 48000 or list(wave.shape) != [1, 2, count * 1920]:
            raise ValueError("Unexpected Flash audio dimensions or sample rate")
        if not torch.isfinite(wave).all() or not (wave.abs().amax(dim=-1) > 0).all():
            raise ValueError("Decoder returned silent or non-finite audio")
        info = dict(data["info"], sample_rate=48000, seconds=wave.shape[-1] / 48000,
                    decoder=data["decoder"], decoder_backend=self.backend.name)
        info["vocals_only"] = self.opts["vocals_only"]
        if self.opts["vocals_only"]:
            from .vocals_only import voice_of

            stage(self.progress, "Separating vocals")
            audio = voice_of(audio, self.opts, self.progress.node_id, self.progress, separator)
        if self.opts["save_song"]:
            from . import songs

            try:
                info["weight_stamp"] = self.weight_stamp
                saved = dict(info, audio_codes=data["audio_codes"]) if "audio_codes" in data else info
                key = songs.generated(audio, saved, origin, data.get("song_key", ""))
                info["song_key"] = key
                if origin != "Decode Latents":
                    data["song_key"] = key
            except Exception as error:
                songs.LOG.warning("ACE library save failed", exc_info=True)
                announce(self.progress.node_id, [("warn", f"Saved songs could not keep this audio. {error}")])
        self.progress.finish("ACE Flash ready")
        return audio, json.dumps(info, ensure_ascii=False, indent=2)


def prepare(caption, lyrics, duration, plan_yaml, options, unique_id, duration_mode="maximum"):
    validate(caption, lyrics, duration)
    plan_data(plan_yaml)
    if duration_mode not in ("maximum", "fixed"):
        raise ValueError("Unknown duration mode")
    if duration_mode == "fixed":
        if not duration:
            raise ValueError("Fixed duration requires a positive duration in seconds.")
        options = dict(options or {}, duration_mode=duration_mode)
    return Session(options, unique_id)
