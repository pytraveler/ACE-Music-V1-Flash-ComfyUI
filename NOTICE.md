# ACE Music Flash for ComfyUI

[ACE Music](https://acemusic.ai) provides the music model. The checkpoint is a
separate download subject to the [ACE Music Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
Checkpoint presets use [Comfy-Org INT8](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/tree/main/checkpoints)
and the [supermind BF16 conversion](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/tree/bac6d539d2adf88d6659a4649b078525dc561bb6).
The helper GGUFs, llama.cpp binaries and music weights are not included.

Replace word uses the [HoppouAI Flash Audio Tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer)
and [mcnameface MS2 Latent Encoder](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder).
Both weight files are separate downloads. ACE Music v1 Flash is licensed under the
ACE Music v1 Flash Community License Agreement, Copyright (c) 2026 TimeDomain, Inc.
All Rights Reserved. The pack implements token inference locally. The MS2 encoder
in ace_music_flash/vendor/ms2.py was adapted on 2026-12-18 from ms2_latent_encoder/model.py
at revision 5e03a95288047135273a99d13d5a33166d8d32f8 under the
[Apache License 2.0](licenses/Apache-2.0.txt). The adaptation uses the trunk alone,
omits the decoder and bass correction, and guards BF16 use on CUDA.

Audio Enhancer optionally uses [mcnameface Hissyfilter](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter/tree/514702c059ac71b1518a768dda3e0cf0bf7fe771).
On 2026-12-22 we adapted the [Apache-2.0](licenses/Apache-2.0.txt) inference
code in ace_music_flash/vendor/hissyfilter.py for CPU transforms, optional
CUDA inference, guarded BF16 and external chunk processing.
The model card marks the project for research and learning only.
[hissyfilter.safetensors](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter/blob/514702c059ac71b1518a768dda3e0cf0bf7fe771/hissyfilter.safetensors)
is a separate download (952,200 bytes) under the
[ACE Music v1 Flash Community License](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter/blob/514702c059ac71b1518a768dda3e0cf0bf7fe771/LICENSE-ACE-Music-v1-Flash).
ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License
Agreement, Copyright (c) 2026 TimeDomain, Inc. All Rights Reserved.
The ABC header handling follows the conventions in
[ACE Music 0.3.4](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/v0.3.4/acemusic/options.py).

This distribution uses the GNU General Public License v3 (LICENSE).
The source of the bundled Flash engine is
[ComfyUI by Comfy-Org and contributors](https://github.com/Comfy-Org/ComfyUI/tree/7ab6aa1b07c516cc8fdd8fad32b1dce1a91c3c99).
Changes on 2026-12-12 in ace_music_flash/backends/bundled include local imports,
a private loader, interruption checks and a private AB3 sampler.
On 2026-12-13 the bundled text encoder gained a stage-local KV cache for
Dynamic VRAM configurations without prefetch. The private music encoder also
supports reusing saved music codes, fixed-length token edits and plan capture.
On 2026-12-13 we also applied the
[ComfyUI low-VRAM fix](https://github.com/Comfy-Org/ComfyUI/commit/874504880f534992fd16400b208dd191b7711b37)
to the bundled Flash language model.
On 2026-12-16 the bundled loader gained support for selecting ComfyUI samplers
and noise schedules alongside the existing AB3 implementation.
On 2026-12-18 the bundled Flash and Qwen encoders gained support for
device-local KV caches on ComfyUI builds without the managed cache API.
On 2026-12-18 we added an explicit midpoint sampler and lyric language detection
to the bundled backend. The reference for the solver settings and language list
is [ACE Music v0.3.2](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/v0.3.2/acemusic).
The language classifier is provided by the separately installed py3langid package.
The bundled encoder can also use the original caption for the DiT while retaining
the generated plan for music tokens.
Local edit tools reuse the YuE2 score and timeline components. Experimental
LoRA support uses ComfyUI patchers. Check each adapter's license separately.
Automatic phrase timing for New words can download Qwen3-ForcedAligner.
If Qwen3-ASR is installed, New words also checks phrases up to 30 seconds.
Optional take evaluation uses locally installed SheetSage2 and Qwen3-ASR.
Break uses Mel-Band RoFormer. The auxiliary model terms below still apply.

| Local module | Upstream source |
| --- | --- |
| qwen35, ace_music_flash | comfy/text_encoders/qwen35.py and ace_music_flash.py |
| music_flash, music_flash_decoder | comfy/ldm/ace/music_flash.py and music_flash_decoder.py |
| flash_ops | Flash operations from comfy_extras/nodes_ace.py |
| local | Flash portions of comfy/sd.py, comfy/model_base.py, comfy/latent_formats.py, comfy/supported_models.py and comfy/k_diffusion/sampling.py |

The writer, model discovery and catalogue, writer runtime, access controls,
progress, downloads, browser controls, tests and development tooling are
adapted from [YuE2-ComfyUI by pytraveler](https://github.com/pytraveler/YuE2-ComfyUI/tree/900396a)
under Apache-2.0 (licenses/Apache-2.0.txt). Some components originated in
[MiniMax-H3 Prompt Rewriter](https://github.com/pytraveler/MiniMax-H3-Prompt-Rewriter-ComfyUI)
by the same author. Changes include ACE-specific namespaces, model selection,
checksum checks, prompts, node contracts, tests and release rules.
No YuE2 weights or music generation code are included.

The track editor, edit list and Saved songs interface use the same source revision,
with ACE recording IDs, local PCM playback and deterministic audio edits.

The song and score editors, MIDI support, ABC reconstruction, lyric placement,
music fixtures and associated tests were adapted from the same YuE2-ComfyUI
revision on 2026-12-13. Changes include ACE-specific inputs, duration, tokenizer
preview, saved score sources and YAML synchronization.

The ABC parser in ace_music_flash/vendor/yue2_music/abc_tools.py comes from
[YuE](https://github.com/multimodal-art-projection/YuE), originally
skills/yue2-music/scripts/abc_tools.py, Apache-2.0.
This pack extends its unit length check to accept triplet grids.

## Preview piano

[Salamander Grand Piano V3](https://freepats.zenvoid.org/Piano/acoustic-grand-piano.html)
by Alexander Holm, Yamaha C5, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
The thirty samples from YuE2-ComfyUI use the loudest velocity layer at three
semitone intervals from A0 to C8. The original recordings were trimmed to three
seconds, mixed to mono and encoded as Ogg Vorbis.

## abcjs

[abcjs](https://github.com/paulrosen/abcjs) 6.7.0, MIT.
Copyright (c) 2009-2026 Paul Rosen and Gregory Dyke.
The unmodified bundle and its license are in web/js/vendor.

## Transcription and vocals

The implementations in sheetsage, asr, whisper and vocals, their runtime helpers,
tests and node interfaces were adapted on 2026-12-13 from
[YuE2-ComfyUI 900396a](https://github.com/pytraveler/YuE2-ComfyUI/blob/900396a/NOTICE.md)
under Apache-2.0. Changes include model discovery, pinned downloads, the shared
ACE catalog, source duration, line timings and integration with Flash decoding.
The Mel-Band RoFormer implementation follows Wang, Lu and Won (2023) and the
architecture used by [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer).

On 2026-12-18 we adapted the Refined integration and GGUF catalog from
[YuE2-ComfyUI 0ae6834](https://github.com/pytraveler/YuE2-ComfyUI/commit/0ae6834a0ae05ca784de07c994eedcd64de3f74e)
for the Flash score choices, cache, writer import and routes.
The bundled [SheetSage2-Refined 0.5.2](https://github.com/anime-song/SheetSage2-Refined/tree/edb9e7562be134aac92d1eadf5bfe868453d9386)
inference code is copyright 2026 anime-song
([MIT](ace_music_flash/vendor/sheetsage2_refined/LICENSE)).
The YuE2 copy adds cancellation and configurable windows to transcribe.py.
Its bar_tracker.py uses in-memory Numba compilation because the import path
differs between standalone Python and ComfyUI. The weights have separate terms.

### Optional downloads

The table lists the Hugging Face repositories used for auxiliary downloads.
Sizes are approximate decimal GB including the listed side files. No weights
are distributed in this package.

| Model and revision | Files | GB | License | Destination under models |
| --- | --- | ---: | --- | --- |
| [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) + [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) | model.safetensors in each folder | 2.76 | CC BY-NC 4.0 | SheetSage2, MERT2 |
| [SheetSage2 repack](https://huggingface.co/Comfy-Org/YuE2/tree/2f76ca75e6ee094169de899cc7fc99d6887e2196/audio_encoders) | sheetsage2_bf16.safetensors | 1.39 | [CC BY-NC 4.0](https://huggingface.co/m-a-p/SheetSage2) | audio_encoders |
| [SheetSage2 Refined](https://huggingface.co/anime-song/SheetSage2-Refined/tree/5e9c494941b8c0bb322d9f17f365a6f886d5e562) | config.json, decoder, bar features, sheetsage2 and heads including optional beat-v7u | 2.96 | CC BY-NC 4.0 | audio_encoders/sheetsage2_refined |
| [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf/tree/bcd2b5b7f32b480ab5790554cfa8347f246a14f3) | model.safetensors, tokenizer.json, config.json | 4.09 | Apache-2.0 | ace_music_flash/Qwen3-ASR-1.7B |
| [Whisper](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | model.safetensors, tokenizer.json, generation_config.json | 1.62 | MIT | ace_music_flash/whisper-large-v3-turbo |
| [Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/tree/c7cbfc2048c462b0d63a45797104fc9db3ad62b7) | model.safetensors, config.json, Qwen3-ASR tokenizer.json if missing | 1.85 | Apache-2.0 | ace_music_flash/Qwen3-ForcedAligner-0.6B |
| [Mel-Band RoFormer](https://huggingface.co/KimberleyJSN/melbandroformer/tree/ac9b0614ab3cd7f77219e18ba494dfd93956c348) | MelBandRoformer.ckpt | 0.91 | MIT | ace_music_flash |
| [Default GGUF writer](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | Qwen3.5-4B-Q4_K_M.gguf | 2.74 | Apache-2.0 | LLM |

The GGUF catalog is configurable and follows each selected repository's default
branch. The speech aligner can reuse the ASR tokenizer without loading ASR.
The SheetSage2 weights are restricted to non-commercial use under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Auxiliary discovery checks registered model folders, including audio_encoders,
ace_music_flash, YuE2 and diffusion_models, local Hugging Face snapshots and
Qwen-ASR-collection and whisper collections beside an installed YuE2 checkout.
An existing local ACE_FLASH_MODELS_ROOT directory restricts the auxiliary
search to that directory. The Flash checkpoint and GGUF use their own searches.
