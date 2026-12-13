# Changes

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
