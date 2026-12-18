"""Adapted from ComfyUI 7ab6aa1 on 2026-12-12. GPL-3.0. See NOTICE.md."""

import torch
from typing_extensions import override

import comfy.model_management
import comfy.sample
import comfy.samplers
from .ace_music_flash import FRAMES_PER_SECOND, SAMPLING_DEFAULTS
import node_helpers
from comfy_api.latest import ComfyExtension, IO

def flash_sampling_inputs(stage):
    defaults = SAMPLING_DEFAULTS[stage]
    widget = dict(optional=True, advanced=True)
    return [
        IO.Float.Input(f"{stage}_temperature", default=defaults.temperature, min=0.05, max=2.0, step=0.05, **widget),
        IO.Int.Input(f"{stage}_top_k", default=defaults.top_k, min=1, max=1000, **widget),
        IO.Float.Input(f"{stage}_top_p", default=defaults.top_p, min=0.01, max=1.0, step=0.01, **widget),
        IO.Float.Input(f"{stage}_repetition_penalty", default=defaults.repetition_penalty, min=1.0, max=2.0, step=0.005, **widget),
        IO.Int.Input(f"{stage}_penalty_window", default=defaults.penalty_window, min=0, max=100,
                     tooltip="Number of recent tokens checked for repetition. Zero disables the penalty.", **widget),
    ]


def flash_lm_inputs(*stages):
    inputs = [item for stage in stages for item in flash_sampling_inputs(stage)]
    inputs.append(IO.Int.Input("loop_depth", default=2, min=1, max=3, optional=True, advanced=True,
                               tooltip="Number of passes through the language model's shared layers for each generated token."))
    return inputs


def flash_plan_input():
    return IO.DynamicCombo.Input("plan_mode", display_name="Plan mode", optional=True, options=[
        IO.DynamicCombo.Option("generate", flash_sampling_inputs("plan")),
        IO.DynamicCombo.Option("use supplied plan", [
            IO.String.Input("plan", default="", optional=True, multiline=True, placeholder="YAML plan",
                            tooltip="Write a plan, connect the plan output of Generate ABC, or leave it empty."),
        ]),
    ])


def flash_plan_text(plan_mode, widgets):
    if plan_mode and plan_mode["plan_mode"] == "generate":
        widgets.update({key: value for key, value in plan_mode.items() if key != "plan_mode" and value is not None})
        return ""
    return (plan_mode or {}).get("plan") or ""


def flash_sampling(widgets, *stages):
    sampling = {}
    for stage in stages:
        defaults = SAMPLING_DEFAULTS[stage]
        overrides = {field: widgets[f"{stage}_{field}"] for field in defaults._fields if f"{stage}_{field}" in widgets}
        sampling[stage] = defaults._replace(**overrides)
    return sampling


class AceMusicFlashGenerateABC(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AceMusicFlashGenerateABC", display_name="ACE Music Flash Generate ABC", category="model/conditioning/ace",
            accept_all_inputs=True,
            description="Generate an ABC score and a YAML plan. Both can be edited or connected to Generate Music.",
            inputs=[
                IO.Clip.Input("clip"),
                IO.String.Input("caption", multiline=True, dynamic_prompts=True),
                IO.String.Input("lyrics", multiline=True, dynamic_prompts=True),
                IO.Float.Input("duration", default=30, min=0.08, max=600, step=0.04),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                flash_plan_input(),
                IO.Int.Input("max_abc_tokens", default=8192, min=1, max=8192, advanced=True),
                *flash_lm_inputs("abc"),
            ], outputs=[IO.String.Output(display_name="abc"), IO.String.Output(display_name="plan")])

    @classmethod
    def execute(cls, clip, caption, lyrics, duration, seed, max_abc_tokens=8192, plan_mode=None, loop_depth=2, **widgets) -> IO.NodeOutput:
        plan = flash_plan_text(plan_mode, widgets)
        sampling = flash_sampling(widgets, "abc", "plan")
        tokens = clip.tokenize(caption, lyrics=lyrics, duration=duration, seed=seed, plan=plan, sampling=sampling, loop_depth=loop_depth)
        abc = sampling["abc"]
        ids = clip.generate(tokens, max_length=max_abc_tokens, temperature=abc.temperature, top_k=abc.top_k, top_p=abc.top_p,
                            repetition_penalty=abc.repetition_penalty, seed=seed)
        plan, abc = clip.decode(ids, skip_special_tokens=False).split("</think>\n<abc>\n", 1)
        return IO.NodeOutput(abc.removesuffix("</abc>"), plan.removeprefix("<think>").strip())


class TextEncodeAceMusicFlash(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TextEncodeAceMusicFlash", display_name="ACE Music Flash Generate Music", category="model/conditioning/ace",
            accept_all_inputs=True,
            description="Generate music tokens and conditioning with ACE Music v1 Flash (https://acemusic.ai). Connect seconds to Empty ACE Music Flash Latent Audio.",
            inputs=[
                IO.Clip.Input("clip"),
                IO.String.Input("caption", multiline=True, dynamic_prompts=True),
                IO.String.Input("lyrics", multiline=True, dynamic_prompts=True),
                IO.Float.Input("duration", default=30, min=0.08, max=600, step=0.04, tooltip="Maximum duration in seconds. The song can finish earlier."),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                IO.Boolean.Input("use_abc", display_name="generate missing ABC", default=False, advanced=True,
                                 tooltip="Generate a score here if the ABC input is empty."),
                flash_plan_input(),
                IO.String.Input("abc", default="", multiline=True, optional=True,
                                tooltip="Connect Generate ABC, paste a score, or leave empty for music without a score."),
                *flash_lm_inputs("music", "abc"),
            ], outputs=[IO.Conditioning.Output(), IO.Float.Output(display_name="seconds")])

    @classmethod
    def execute(cls, clip, caption, lyrics, duration, seed, use_abc=False, plan_mode=None, abc="", loop_depth=2, **widgets) -> IO.NodeOutput:
        plan = flash_plan_text(plan_mode, widgets)
        tokens = clip.tokenize(caption, lyrics=lyrics, duration=duration, seed=seed, plan=plan, use_abc=use_abc, abc=abc,
                               sampling=flash_sampling(widgets, "music", "plan", "abc"), loop_depth=loop_depth)
        if widgets.get("splice"):
            tokens["splice"] = widgets["splice"]
        tokens["dit_caption"] = widgets.get("dit_caption", "plan")
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        if "resolved_plan" in tokens:
            conditioning[0][1]["resolved_plan"] = tokens["resolved_plan"]
        return IO.NodeOutput(conditioning, conditioning[0][1]["audio_codes"].shape[-1] / FRAMES_PER_SECOND)


class EmptyAceMusicFlashLatentAudio(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="EmptyAceMusicFlashLatentAudio", display_name="Empty ACE Music Flash Latent Audio", category="model/latent/ace",
            inputs=[IO.Float.Input("seconds", default=30, min=0.04, max=600, step=0.04),
                    IO.Int.Input("batch_size", default=1, min=1, max=4096)],
            outputs=[IO.Latent.Output()])

    @classmethod
    def execute(cls, seconds, batch_size) -> IO.NodeOutput:
        latent = torch.zeros((batch_size, 128, max(1, round(seconds * FRAMES_PER_SECOND))),
                             device=comfy.model_management.intermediate_device(), dtype=comfy.model_management.intermediate_dtype())
        return IO.NodeOutput({"samples": latent, "type": "audio", "downscale_ratio_temporal": 1920})
