# Changes

## 0.11.0 - 2026-12-23

- **Edit score** can save sheet music as PNG, with a page selector for long scores. The piano roll now offers eighth and sixteenth triplets and **Swing 2:1**. Exact triplets and 2:1 swing keep their timing on MIDI import and export.
- **Audio Enhancer** adds **compare_ab**. Set **compare_start** in seconds to hear the same passage before and after filtering at matched loudness. The **audio** output still carries the full track. Workflow **14 - Audio enhancer** now has both players.
- **Edit Track** adds **Loop start** and **Loop end**. Replay up to eight seconds around either edge of the last rendered edit and switch between the original and the takes while listening.
- **Saved songs** can delete several takes at once. Click **Select**, mark recordings and check the count and audio size before confirming. A new search clears the selection. Hidden takes stay safe.
- **Service** adds **retake_duration** for **retake audio**. Use acemusic 0.3.4+ and a source made with **abc** off to change the total length, including the opening you keep. **0** preserves the previous behavior. See workflow **7 - Stream with acemusic**.

Restart ComfyUI and refresh the browser after updating. No new Python dependencies.

## 0.10.0 - 2026-12-22

- Fixed an intermittent Windows error when parallel FLAC and MP3 exports tried to claim the same take number.
- **Audio Enhancer** is an experimental filter for the metallic noise reported in [#7](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/issues/7). Try **14 - Audio enhancer** on an existing take or put the node between **Generate Song** and **Save Song**. Start at `strength=0.70` and compare with zero. Some noise may remain. Strong filtering can soften the high end.
- The default filter runs on CPU without weights. For extra vocal filtering, connect **Vocals Only** from the same recording. Optional [Hissyfilter](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) is off by default. A positive value downloads separate weights (0.95 MB, ACE Music v1 Flash Community License, research and learning only). Connect **Options** here for offline mode.
- **Save Song** adds `protect_peaks`, on by default. Before FLAC or MP3 encoding it lowers only takes above full scale, with the same gain on both channels.
- **Options** adds **ACE (midpoint)** and **Default (AB3)** buttons. They set 16 or 15 steps respectively, simple scheduling and CFG 1. Existing sampler settings stay in place until you click.
- Automatic plans for covers and generated scores now follow ABC tempo, meter and key, including `Q:3/8=120`, `M:6/8` and `K:D minor`. This can change the render at the same seed when the old plan disagreed with the score.

When updating manually from 0.9.0, install `requirements.txt` in ComfyUI's Python (SciPy 1.10+ for Audio Enhancer), restart ComfyUI and refresh the browser.

## 0.9.0 - 2026-12-21

- **Save Song** adds `audio_format`. Choose lossless FLAC (the default) or 320 kbps MP3. The audio, ABC, MIDI, lyrics and JSON share one take number. You can listen to the result on the node in supported ComfyUI versions. Try example **12 - Save a song**.
- **Load ABC** opens a UTF-8 `.abc` file from **Save Song** or the score editor. Drop it on the node and connect `score_abc` to **Generate Song** or **Render Plan**. Run once to edit notes. Edits stay in the workflow and the original file stays intact.

Thanks for the suggestions in [#6](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/issues/6). Updating from 0.8.0 requires no new dependencies. Restart ComfyUI and refresh the browser. Existing workflows keep saving FLAC.

## 0.8.0 - 2026-12-19

- Fixed **Edit Track** changing the audio after a word when its timestamps collapsed. Short edits retry on isolated vocals if the timing is uncertain. Takes where speech recognition cannot confirm the replacement show **Check words**.
- Fixed single-word edits overwriting a long intro. If the line is too long, the editor checks the vocal timing or asks for a shorter selection. The waveform highlights the actual splice after rendering.
- **Edit Track > New words** can add one short word before an imported lyric line using the singer's own voice from elsewhere in the recording. Keep **Reuse first word from this recording** checked and set **Takes** to 2 to compare matches. Each take shows the source time. Only the gap before the line changes. If no suitable word fits, Flash renders the phrase as usual.
- The search checks the vocal onset, pitch, timing and both edges of the word. It can download Mel-Band RoFormer, Qwen3-ASR and Qwen3-ForcedAligner according to **Options > download**. Clear the checkbox to use Flash directly.
- **ACE Flash Options** adds `midpoint`. Try it with `simple` and 16 steps to match the sampler settings in ACE Music v0.3.2. This takes 32 model calls, twice as many as the default `ab3` at 15 steps.
- **Options > dit_caption** lets you choose which description guides the final audio render. If the planner changes the voice or adds effects, try `input` to use your original description. The music token prompt stays unchanged. The default is `plan`. Use the `auto` or `bundled` backend for `input`.
- The **bundled** renderer now detects the vocal language locally when the plan omits it or marks it unknown. It ignores section tags and keeps explicit language codes. This can change the sound of existing songs with an unspecified language, even with the same seed.

For manual updates, install `requirements.txt` using ComfyUI's Python to include `py3langid`. Restart ComfyUI and refresh the browser. Existing workflows keep their sampler and caption defaults.

## 0.7.1 - 2026-12-18

- **ACE Flash Transcribe** now recovers from `CUFFT_INTERNAL_ERROR` when calculating the spectrogram with **SheetSage2 (BF16)** or **SheetSage2 + MERT2 (FP32)**. It retries in smaller blocks on the GPU. If the same error recurs, it calculates only the spectrogram on the CPU and continues on the selected GPU. The CPU retry can take longer and may change some notes in the score.
- Fixed a tempo estimation error on noisy recordings with no clear beat.

Update the node pack and restart ComfyUI. Existing workflows and models need no changes.

## 0.7.0 - 2026-12-18

- **ACE Flash Import Audio** brings an existing recording into **Edit Track**. Open **13 - Import audio** to get started. The node stores the original performance and its music codes in **Saved songs**. Flash generates audio only when you render an edit. Connect **Transcribe** directly to use the recording's beat grid.
- **Replace word** in **Edit Track** works with **Import Audio** or **Load Audio**. Select a sung line of 0.8 to 15 seconds, change one word and compare up to four takes with or without a score. On imported songs, **New words** can also limit the edit to one to four words in a line. These edits are experimental. Listen for changes in diction, voice and neighbouring sounds.
- **Review** in **Transcribe** checks supplied or recognised lyrics with the selected GGUF when `lyrics_auto_recognition` is on. Click a highlighted word to see up to six alternatives or enter your own. Only **Apply** saves corrections. To use them on import, run **Transcribe** separately and review the lyrics before the first import.
- **Edit Track** adds **Apply & Run**. Send the selected take to all active workflow outputs without singing it again. When comparing takes on the same timeline, the editor keeps the zoom, playback position, selection and loop.

After updating, restart ComfyUI and refresh the browser with **Ctrl+F5**. With `download=auto`, import and word edits can download the HoppouAI tokenizer and MS2 encoder (1.73 GiB combined), the Flash checkpoint and any missing alignment or score models needed for the edit. Use `download=off` for local files only.

## 0.6.0 - 2026-12-18

- **ACE Flash Save Song** saves a FLAC and up to four files with the same number. Connect `audio` and `generation_info` from **Generate Song** and choose which files to keep alongside the audio. The switches control the ABC score, MIDI, lyrics (TXT) and generation settings (JSON). Try **12 - Save a song**.
- **Transcribe** adds **SheetSage2 Refined** and **SheetSage2 Refined + HeadBeats** to `score_model`. HeadBeats builds a separate beat and bar grid from the same recording while preserving detected note times before quantization. Existing workflows keep their settings. BF16 remains the default.
- **Model list** in **Write Song** and **Transcribe** now supports favorites, search, availability filters and optional scanning of nested folders. **Use it** selects the GGUF only in the node that opened the list. Selecting a model does not download it. You can resize the window or fill the browser tab. The window remembers its size.

After updating, install the pack's requirements in ComfyUI's Python environment, restart ComfyUI and refresh the browser. Both Refined modes need PyTorch and torchaudio 2.8 or later. HeadBeats also needs `numba>=0.60`. The optional [Refined weights](https://huggingface.co/anime-song/SheetSage2-Refined/tree/5e9c494941b8c0bb322d9f17f365a6f886d5e562) (about 2.76 GiB, CC BY-NC 4.0) download on first use with `download=auto`.

## 0.5.1 - 2026-12-18

- Fixed [#5](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/issues/5). **Generate Song** could fail before loading the checkpoint with `cannot import name 'KVCacheModel'`. On ComfyUI 0.47.0 the bundled engine now allocates the KV cache directly on the device. Builds with the managed cache API keep using it.

Update the node pack, restart ComfyUI and leave **Options > backend** on `auto`. You can keep your existing checkpoint and workflow.

## 0.5.0 - 2026-12-17

- **Covers after tempo changes.** If the edited score runs longer than the recording, **Transcribe** now uses the piano roll duration plus 10% and two seconds for the ending, up to 600 seconds. Keep `seconds` connected to `duration` for this automatic limit. Lyric timings still follow the original recording.
- **Fixed song length.** In **Generate Song**, **Plan** and **Plan Batch**, select `duration_mode=fixed` and set `duration=120` for exactly two minutes. Flash generates music in 0.04-second steps. The final phrase can be cut short. Fixed mode requires a positive duration and uses the bundled engine with `backend=auto` or `bundled`.
- Existing workflows default to `maximum`, so a song can finish early. Disconnect the `duration` input to enter your own time.

Restart ComfyUI and refresh the browser after updating.

Special thanks to Alex ([@Aleks_records](https://t.me/Aleks_records)) for thorough testing, detailed bug reports and valuable suggestions for improving the project!

## 0.4.0 - 2026-12-16

- **Transcribe and Load MIDI** now remember an empty lyrics edit for the current recording. After the first run, choose **Edit lyrics > Clear lyrics > Apply** to keep section tags only. Delete the tags too for a blank output. **Reset lyrics** restores the original words on the next run. [#3](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/issues/3)
- **ACE Flash Options > checkpoint** offers INT8 (Comfy-Org, 6.92 GB) and [BF16](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui) (supermind community conversion, 10.65 GB). Both presets look for matching local files first. Missing weights download on first use with SHA-256 verification unless you set `download=off`. You can still select a specific local file. [#4](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/issues/4)
- **Sampler and scheduler** now support `euler`, `heun` and `dpmpp_2m` alongside `ab3`, with `simple`, `normal` or `beta` schedules on both backends. The defaults remain `auto` for the checkpoint and `ab3` with `simple` for sampling.

Restart ComfyUI and refresh the browser after updating.

## 0.3.1 - 2026-12-13

- Fixed a crash in the bundled Flash engine when free VRAM is low. ComfyUI could exit with `Fatal Python error: Aborted` at **Planning the cover**, even after the first song finished successfully. This includes [ComfyUI's fix for processing layers in separate groups](https://github.com/Comfy-Org/ComfyUI/pull/18385).
- Restart ComfyUI after updating the pack. If you use an older native Flash implementation, select **Options > backend > bundled** to use this fix.

## 0.3.0 - 2026-12-13

### Checkpoints on another drive

Fixed `Checkpoint is outside its configured folder` for models reached through file or directory symlinks and Windows junctions. Keep the weights on their current drive and select the relative name in **Options > checkpoint**. Existing files still undergo Flash compatibility checks. Automatic downloads refuse to write through symlinks at the target file or its `.part` file.

### Editing and saved songs

- **Saved songs** now keeps generated audio, lyrics, scores and settings locally by default. Turn off **Options > save_song** to opt out. For model edits on songs from 0.2.1, run the original workflow again with saving enabled.
- **Edit Track** adds waveform playback, cuts, gain, fades, peak normalization and WAV export for a selection. Edit buttons and a second **Render** sit below the waveform.
- **Use take as source** adjusts pending edits for cuts already rendered. If a new full mix exactly matches imported audio, Saved songs can restore its plan and music codes while keeping notes and takes.
- Click a lyric line to replace it. With no selection, ForcedAligner locates the phrase in the original vocal. For manual timing select the whole phrase, at least 0.8 seconds.
- **Style** can request female or male vocals. **Vocal octave** shifts only the vocal notes in the score. The model may interpret the voice prompt differently across takes.
- Experimental local edits also include retakes, note changes, section moves, breaks and continuations. Compare up to four takes and choose one for the next edit. Timing, words and pitch can drift.

### Models and workflows

- Added the original SheetSage2 + MERT2 FP32 option to **Transcribe** ([#1](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/issues/1)).
- Chain up to four experimental **ACE Flash LoRA** nodes. DiT and LM patching was tested with synthetic adapters on INT8 ConvRot. Supply your own adapters.
- Added examples 7 to 11. Only example 7 requires a separate local `acemusic` service for **ACE Flash Service**. Ordinary generation and local edits work without it.

## 0.2.1 - 2026-12-13

- Fixed [#2](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/issues/2). Generation could stop with `Writable weights require prefetch` when Dynamic VRAM was enabled and prefetch was unavailable. Keep Dynamic VRAM enabled and use `backend=auto` or `bundled`. In this configuration the KV cache stays on the execution device for each generation stage, which can increase VRAM use on long tracks.

## 0.2.0 - 2026-12-13

- Added song and two-part score editors with local playback, ABC and MIDI export, source-aware edits and render-time transposition.
- Added Load MIDI and a fourth example workflow for MIDI and karaoke files.
- Added Transcribe for covers, optional lyric recognition, Whisper review and line timings for manual or recognised lyrics. Write Song and Transcribe share the model list.
- Added Vocals Only for existing audio and a vocals_only option for generation and decoding. Latents retain the full mix.
- Added examples 5 and 6. The cover workflow uses SheetSage2 weights under CC BY-NC 4.0. See NOTICE.md for optional downloads.
- When a supplied score includes tempo and no YAML is supplied, Generate Song now returns a plan synchronized to the score. Existing workflows can supply their own YAML.

## 0.1.0 - 2026-12-12

Development preview. Nine nodes for local ACE Music Flash generation and GGUF songwriting.
Includes three example workflows, automatic checkpoint discovery and downloads, ABC and YAML reuse, and separate native and bundled backends.
