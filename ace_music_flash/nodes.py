"""Public ComfyUI node contracts. Keep widget order stable across releases."""

import json

from . import checkpoints, edits, generation
from .edit_track import EditTrack
from .enhancer import AudioEnhancer
from .import_audio import ImportAudio
from .service import Service
from .save_song import SaveSong
from .adapters import LoRA
from .load_abc import LoadAbc
from .load_midi import LoadMidi
from .transcribe import Transcribe
from .vocals_only import VocalsOnly
from .write_song import WriteSong
from .constants import ADVANCED_CATEGORY, CATEGORY, DEFAULTS, FIELDS, MAX_SEED, SAMPLERS, SCHEDULERS, STAGES
from .progress import announce

OPTIONS = "ACE_FLASH_OPTIONS"
PLAN = "ACE_FLASH_PLAN"
PLANS = "ACE_FLASH_PLANS"
LATENTS = "ACE_FLASH_LATENTS"
TEXT = ("STRING", {"multiline": True, "default": ""})
HIDDEN = {"unique_id": "UNIQUE_ID"}


def inputs(generate=False, batch=False):
    required = {
        "caption": ("STRING", {"multiline": True, "default": "Warm acoustic pop with piano and guitar"}),
        "lyrics": TEXT,
        "duration": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 600.0, "step": 0.04,
                               "tooltip": "Seconds. In maximum mode, 0 estimates from score or lyrics."}),
        "seed": ("INT", {"default": 7, "min": 0, "max": MAX_SEED, "control_after_generate": True}),
    }
    if batch:
        required["count"] = ("INT", {"default": 3, "min": 1, "max": 16})
    optional = {"score_abc": TEXT} if generate else {}
    optional.update(options=(OPTIONS,), plan_yaml=TEXT)
    optional["duration_mode"] = (["maximum", "fixed"], {"default": "maximum", "tooltip":
        "Maximum allows an earlier ending. Fixed generates the requested seconds in 0.04 s steps "
        "using the bundled backend. Set duration above zero. The final phrase may be cut short."})
    return {"required": required, "optional": optional, "hidden": HIDDEN}


def plan_output(plan):
    return {"ui": {**edits.score_ui(plan), "ace_flash_plan": [json.dumps(plan, ensure_ascii=False, indent=2)]},
            "result": (plan, plan["score_abc"], plan["plan_yaml"] or "")}


class Options:
    CATEGORY = CATEGORY
    RETURN_TYPES = (OPTIONS,)
    RETURN_NAMES = ("options",)
    FUNCTION = "build"

    @classmethod
    def INPUT_TYPES(cls):
        fields = {
            "checkpoint": (["auto", checkpoints.INT8, checkpoints.BF16, *checkpoints.choices()], {"default": "auto", "tooltip":
                "Auto prefers local INT8 ConvRot, then another local Flash model. Choose INT8 or BF16 to use a "
                "matching local checkpoint or download it on first run. Set download to off for local files only. "
                "Select a filename to pin that exact file."}),
            "backend": (["auto", "native", "bundled"],),
            "score_mode": (["auto", "provided", "none"],),
            "steps": ("INT", {"default": 15, "min": 1, "max": 200}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
            "sampler_seed": ("INT", {"default": -1, "min": -1, "max": MAX_SEED, "tooltip": "-1 follows seed"}),
            "download": (["auto", "off"],),
            "loop_depth": ("INT", {"default": 2, "min": 1, "max": 3}),
            "max_abc_tokens": ("INT", {"default": 8192, "min": 1, "max": 8192}),
            "sampler": (list(SAMPLERS), {"default": "ab3", "tooltip":
                "DiT sampler. AB3 is the pack default. Try midpoint with 16 steps and simple for the ACE app preset (32 model calls)."}),
            "scheduler": (list(SCHEDULERS), {"default": "simple", "tooltip":
                "Noise schedule for the DiT sampler. Use simple to reproduce the original Flash settings."}),
        }
        for stage in STAGES:
            for field, (kind, low, high, step) in FIELDS.items():
                key = f"{stage}_{field}"
                fields[key] = (kind, {"default": DEFAULTS[key], "min": low, "max": high,
                                      "step": step, "advanced": True})
        required, fields = fields, {}
        fields["transpose"] = ("INT", {"default": 0, "min": -12, "max": 12,
                                       "tooltip": "Shift both parts, key and chords by semitones at render time."})
        from . import devices

        fields["vocals_only"] = ("BOOLEAN", {"default": False, "tooltip":
            "Separate vocals after decoding. The latents still contain the full mix."})
        fields["device"] = (devices.choices(), {"default": "auto", "tooltip": "Device for Transcribe and vocal separation."})
        fields["low_vram"] = ("BOOLEAN", {"default": False, "tooltip":
            "Pack Qwen3-ASR layers and reduce peak memory during speech recognition and alignment."})
        fields["keep_model_loaded"] = ("BOOLEAN", {"default": False, "tooltip":
            "Keep auxiliary models between runs. Unload Models releases them."})
        fields["save_song"] = ("BOOLEAN", {"default": DEFAULTS["save_song"], "tooltip":
            "Keep generated audio, score and settings in the local Saved songs library (8 GiB)."})
        fields["dit_caption"] = (["plan", "input"], {"default": DEFAULTS["dit_caption"], "tooltip":
            "Description for the final audio render. Input uses your original caption even if the plan "
            "changed the vocal style. Keeps the music token prompt intact. Requires auto or bundled."})
        return {"required": required, "optional": fields}

    def build(self, **values):
        return ({**DEFAULTS, **values},)


class CheckpointInput:
    @classmethod
    def IS_CHANGED(cls, options=None, plan=None, **kwargs):
        """Invalidate a cached graph output when its checkpoint is replaced."""
        name = (options or {}).get("checkpoint", "auto")
        if name == "auto" and plan:
            name = plan["model_name"]
        try:
            _, path = checkpoints.resolve(name, policy="off")
            return str(checkpoints.fingerprint(path))
        except (ValueError, OSError, RuntimeError):
            return float("nan")


class GenerateSong(CheckpointInput):
    CATEGORY = CATEGORY
    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("audio", "score_abc", "generation_info")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls):
        return inputs(generate=True)

    def generate(self, caption, lyrics, duration, seed, score_abc="", options=None, plan_yaml="", unique_id=None,
                 duration_mode="maximum"):
        mode = (options or {}).get("score_mode", "auto")
        score_abc, edited, saved_plan = edits.resolve(score_abc, caption, lyrics, mode, unique_id)
        if not plan_yaml.strip():
            plan_yaml = saved_plan
        if mode == "provided" and not score_abc.strip():
            raise ValueError("Connect or paste an ABC score in provided mode")
        run = generation.prepare(caption, lyrics, duration, plan_yaml, options, unique_id, duration_mode)
        plan = run.plan(caption, lyrics, duration, seed, score_abc, plan_yaml)
        if edited:
            plan["score_source"] = "edited"
        run.origin = "Generate Song"
        audio, data, info = run.render(plan)
        ui = {} if edited else edits.score_ui(plan)
        return {"ui": {**ui, "ace_flash_plan": [info]}, "result": (audio, data["info"]["score_abc"], info)}


class Plan(CheckpointInput):
    CATEGORY = ADVANCED_CATEGORY
    RETURN_TYPES = (PLAN, "STRING", "STRING")
    RETURN_NAMES = ("plan", "score_abc", "plan_yaml")
    FUNCTION = "plan"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return inputs()

    def plan(self, caption, lyrics, duration, seed, options=None, plan_yaml="", unique_id=None,
             duration_mode="maximum"):
        run = generation.prepare(caption, lyrics, duration, plan_yaml, options, unique_id, duration_mode)
        plan = run.plan(caption, lyrics, duration, seed, "", plan_yaml, force=True)
        run.progress.finish("Score ready")
        return plan_output(plan)


class PlanBatch(CheckpointInput):
    CATEGORY = ADVANCED_CATEGORY
    RETURN_TYPES = (PLANS, "STRING")
    RETURN_NAMES = ("plans", "scores")
    FUNCTION = "batch"

    @classmethod
    def INPUT_TYPES(cls):
        return inputs(batch=True)

    def batch(self, caption, lyrics, duration, seed, count, options=None, plan_yaml="", unique_id=None,
              duration_mode="maximum"):
        run = generation.prepare(caption, lyrics, duration, plan_yaml, options, unique_id, duration_mode)
        plans = [run.plan(caption, lyrics, duration, (seed + i) % (MAX_SEED + 1), "", plan_yaml, force=True)
                 for i in range(count)]
        run.progress.finish("Scores ready")
        return plans, "\n\n".join(f"[{i}] seed {p['lm_seed']}\n{p['score_abc']}" for i, p in enumerate(plans))


class SelectPlan:
    CATEGORY = ADVANCED_CATEGORY
    OUTPUT_NODE = True
    RETURN_TYPES = Plan.RETURN_TYPES
    RETURN_NAMES = Plan.RETURN_NAMES
    FUNCTION = "select"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plans": (PLANS,), "index": ("INT", {"default": 0, "min": 0, "max": 999})},
                "hidden": HIDDEN}

    def select(self, plans, index, unique_id=None):
        if not plans:
            raise ValueError("The plan batch is empty")
        actual = max(0, min(index, len(plans) - 1))
        if actual != index:
            announce(unique_id, [("warn", f"Using plan {actual} instead of {index}")])
        return plan_output(plans[actual])


class RenderPlan(CheckpointInput):
    CATEGORY = ADVANCED_CATEGORY
    RETURN_TYPES = ("AUDIO", LATENTS, "STRING")
    RETURN_NAMES = ("audio", "latents", "generation_info")
    FUNCTION = "render"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"plan": (PLAN,)}, "hidden": HIDDEN,
                "optional": {"score_abc": TEXT, "plan_yaml": TEXT, "options": (OPTIONS,)}}

    def render(self, plan, score_abc="", plan_yaml="", options=None, unique_id=None):
        generation.check_version(plan, "plan")
        generation.plan_data(plan_yaml)
        opts = {**plan["options"], **(options or {})}
        score_abc, _, _ = edits.resolve(score_abc, plan["caption"], plan["lyrics"],
                                     plan["options"].get("score_mode", "auto"), unique_id, rendering=True)
        run = generation.Session(opts, unique_id, plan["model_name"])
        result = run.render(plan, score_abc, plan_yaml)
        return {"ui": {"ace_flash_plan": [result[2]]}, "result": result}


class DecodeLatents:
    CATEGORY = ADVANCED_CATEGORY
    RETURN_TYPES = ("AUDIO", "STRING")
    RETURN_NAMES = ("audio", "generation_info")
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latents": (LATENTS,)}, "hidden": HIDDEN, "optional": {"options": (OPTIONS,)}}

    def decode(self, latents, unique_id=None, options=None):
        generation.check_version(latents, "latents")
        info = latents["info"]
        opts = dict(info["render_options"], backend=info["backend_used"])
        for key in ("vocals_only", "device", "keep_model_loaded", "download", "save_song"):
            if key in (options or {}):
                opts[key] = options[key]
        decoder_options = dict(opts)
        decoder_options.pop("loras", None)
        return generation.Session(decoder_options, unique_id, info["model_name"]).decode(latents)


class GenerationInfo:
    CATEGORY = ADVANCED_CATEGORY
    RETURN_TYPES = ("STRING", "INT", "STRING", "STRING", "INT", "STRING", "INT", "STRING", "STRING")
    RETURN_NAMES = ("lyrics", "seed", "caption", "model_name", "steps", "text", "sampler_seed", "score_abc", "plan_yaml")
    FUNCTION = "parse"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"generation_info": TEXT}}

    def parse(self, generation_info):
        info = json.loads(generation_info)
        generation.check_version(info, "info")
        for key in ("lm_seed", "sampler_seed", "steps"):
            if type(info.get(key)) is not int:
                raise ValueError(f"Missing or invalid {key} in generation_info")
        return (info["lyrics"], info["lm_seed"], info["caption"], info["model_name"], info["steps"],
                json.dumps(info, indent=2, ensure_ascii=False), info["sampler_seed"],
                info["score_abc"], info["plan_yaml"] or "")


NODES = (GenerateSong, Options, Plan, PlanBatch, SelectPlan, RenderPlan, DecodeLatents, GenerationInfo, WriteSong, LoadMidi,
         Transcribe, VocalsOnly, EditTrack, Service, LoRA, SaveSong, ImportAudio, LoadAbc, AudioEnhancer)
NODE_CLASS_MAPPINGS = {"AceFlash" + cls.__name__: cls for cls in NODES}
NODE_DISPLAY_NAME_MAPPINGS = dict(zip(NODE_CLASS_MAPPINGS, (
    "ACE Flash Generate Song", "ACE Flash Options", "ACE Flash Plan", "ACE Flash Plan Batch",
    "ACE Flash Select Plan", "ACE Flash Render Plan", "ACE Flash Decode Latents", "ACE Flash Generation Info",
    "ACE Flash Write Song", "ACE Flash Load MIDI", "ACE Flash Transcribe", "ACE Flash Vocals Only", "ACE Flash Edit Track",
    "ACE Flash Service", "ACE Flash LoRA", "ACE Flash Save Song", "ACE Flash Import Audio", "ACE Flash Load ABC",
    "ACE Flash Audio Enhancer",
)))
