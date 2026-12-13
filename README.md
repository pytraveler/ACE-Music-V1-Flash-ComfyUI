# ACE Music Flash for ComfyUI

Generate stereo songs at 48 kHz with [ACE Music](https://acemusic.ai). [Russian](README_RU.md) / [Chinese](README_ZH.md)

## First song

1. Place this folder under ComfyUI/custom_nodes and restart ComfyUI.
2. Open **1 - Generate a song** from the example workflows. Edit the caption and lyrics, or clear the lyrics for an instrumental. Press Run. The FLAC file appears under output/ACE-Flash.
3. **Generate Song** uses the first compatible local Flash checkpoint. If missing, the first run downloads [Comfy-Org INT8](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/tree/main/checkpoints) (6.92 GB) under checkpoints. Existing external model paths work. Connect **Options** with download set to off to disable automatic transfers, including the writer.
4. For manual installation place ace_music_v1_flash_int8_convrot.safetensors under models/checkpoints. The pack uses the Python dependencies in requirements.txt and the host Torch installation.

Tested on ComfyUI 0.48.1 on Windows with an RTX 5090. The auto backend checks for native Flash support and otherwise uses a private Flash engine. Older builds must provide compatible ComfyUI model, attention, prefetch and comfy_kitchen APIs. No core patch is installed.

## Workflows

- **2 - Write and sing** connects **Write Song** to **Generate Song**. Model list opens a separate GGUF catalog. Auto prefers local Qwen3.5-4B Q4_K_M, then local catalog models and other compatible files. An empty installation downloads the writer on demand. The optional llama-cpp-python wheel can keep it loaded. The fallback runs llama.cpp as a separate process and can download a runtime. Each model has its own license.
- **Plan** produces ABC and YAML. **3 - Choose a score** uses **Plan Batch** and **Select Plan** (zero based) before **Render Plan**. **Decode Latents** reuses the rendered tensor. **Generation Info** splits the JSON into reusable values.
- Use Copy ABC, Copy YAML, .abc and .json after execution. For a repeat, supply both strings, the same caption and lyrics, duration and seeds. A nonempty caption in YAML controls the final sound. With blank YAML and a tempo in the supplied ABC, the model plans the arrangement and the pack matches the tempo, key and quarter-note meter to the score. Duration is a ceiling up to 600 seconds. Zero uses a rough estimate. Sampler seed -1 follows the main seed. Score mode none ignores ABC.

## Editing a song

Use **Edit song** on Generate Song, Plan or Plan Batch to edit the caption and lyrics in sections or as text. **Text on node** shows the fields directly. Connected inputs are edited upstream. Undo and Redo work inside the dialog. Ctrl+Enter applies the draft. The local checkpoint provides the lyric token preview. Counts exclude prompt framing.

After a run, open **Edit score** on Generate Song or Render Plan. Pick a part, drag a note to move it or pull its end to change its duration. Ctrl+click selects notes. Copy with Ctrl+C, click the destination bar and paste with Ctrl+V. Listen with the metronome or view the Notes and ABC tabs. **Save ABC** and **Save as MIDI** export the draft. **Apply** stores it in the workflow. Run again to render the entire song. The preview uses local instruments. Syllable positions are estimates.

Changing the seed keeps the edit. A different caption, lyrics or score mode suspends it. **Keep for new words** allows reuse. **Reset score** clears the override. Plain pasted ABC is independent of the words. Edits synchronize tempo, key and meter with YAML. **Options > transpose** shifts the score at render time by up to one octave.

**4 - Sing a MIDI file** connects both outputs of **Load MIDI** to Generate Song. Choose a .mid, .midi, .kar or .rmi file or drop it on the node. Choose tracks automatically or by number. Full uses a Chords track or estimates harmony. Melody omits chords. Turn off without_sections to keep markers. Run Load MIDI to inspect the score and **Edit lyrics** to supply words if the file has none. A file with section tags alone produces an instrumental. Changing the file invalidates its edits. Changing tracks or mode invalidates its score edit.

## Covers and vocals

**5 - Cover a song** uses [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) weights under **CC BY-NC 4.0**. Choose a recording you have permission to use in Load Audio. Enter a new arrangement in Generate Song. Transcribe sends the score, lyrics and source length to the generator. Duration is a ceiling. For a batch, Transcribe uses the first recording. Run it on its own to review the transcription first.

In Transcribe, `score_model` defaults to the merged BF16 file. Choose **SheetSage2 + MERT2 (FP32)** for the original weights. With `download=auto` only missing files are fetched (2.57 GiB total). For offline use put `model.safetensors` from [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) in `ComfyUI/models/SheetSage2/` and the one from [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) in `ComfyUI/models/MERT2/`. FP32 uses more memory. It can change notes and timing but cannot guarantee correct BPM or complete bars. Score edits apply only to the model that produced the score.

- Choose **full** for melody and chords or **melody** to omit chords. Change listen to one minute at a time for tempo changes. Overlapping windows can introduce irregular bars. The last eight transcription results are cached.
- **Edit lyrics** and **Edit score** save independent overrides for the recording. A score edit also belongs to the mode and listen setting. Reset either edit separately. If you already know the words, disable lyrics_auto_recognition and enter them under the section tags. Tags alone produce an instrumental.
- Example 5 enables Qwen3-ASR. Try language **en** or **ru**, or **ru,en** for a bilingual song. Check names and similar-sounding words. The GGUF from the shared Write Song catalog splits lines. With **second_hearing**, it also compares Whisper's version. Changing seed reuses the cached hearings. **align_lyrics** uses ForcedAligner independently and returns line_timings as JSON in seconds. Check lines marked uncertain. This is an estimate on the source recording.

![English cover after execution](docs/cover.jpg)

**6 - Isolate vocals** uses **Vocals Only** on a mono or stereo recording. The output preserves batch size, sample rate, channels and length. To separate after generation, enable **vocals_only** in Options for Generate Song, Render Plan or Decode Latents. The latents keep the mix. Connect Options with vocals_only off to Decode Latents to recover it.

![Vocal separation after execution](docs/vocals.jpg)

The new examples use Save Audio (Advanced). On older hosts substitute Save Audio. The auxiliary models use the host's PyTorch, torchaudio and safetensors. **low_vram** reduces speech memory usage. **device** and **keep_model_loaded** control the auxiliary models. To stay offline connect Options with download off to **each** relevant node. See [download sizes, paths and licenses](NOTICE.md#optional-downloads). Ordinary Flash generation needs none of these additional weights.

## Local settings

Use Model list > Import JSON to preview and merge a copy of writers.json. Conflicts are skipped. Writer edits persist in user/ace_music_flash/writers.json. Put GGUF files in models/LLM. ACE_FLASH_MODELS_ROOT adds a model root for GGUF discovery. ACE_FLASH_OLLAMA_MODELS selects Ollama storage. ACE_FLASH_LLAMA_BIN or user/ace_music_flash/llama_bin.txt selects a local binary. ACE_FLASH_CONSOLE_PROGRESS=0 hides the extra console bar. ACE_FLASH_ALLOW_REMOTE_EDITS=1 permits remote catalog changes and file operations. Keep it unset on shared servers.

See [NOTICE](NOTICE.md) for source credits and [the model license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) for weight terms.
