# Changes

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
