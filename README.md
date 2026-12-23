# ACE Music Flash for ComfyUI

ComfyUI nodes for [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash).
Describe the sound and write the lyrics. Flash writes a score and sings it on your computer.
You get the ABC score, the generation settings and a 48 kHz stereo track.

[Russian version](README_RU.md) | [Chinese version](README_ZH.md) | [Changelog](CHANGELOG.md)

<p align="center">
  <a href="https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/pytraveler/ACE-Music-V1-Flash-ComfyUI?display_name=tag"></a>
  <a href="LICENSE"><img alt="GNU GPL v3" src="https://img.shields.io/badge/License-GPL--3.0-blue"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white">
  <a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash"><img alt="ACE Music V1 Flash" src="https://img.shields.io/badge/%F0%9F%A4%97-ACE%20Music%20V1%20Flash-yellow"></a>
  <a href="https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/tree/main/checkpoints"><img alt="Comfy-Org INT8 checkpoint" src="https://img.shields.io/badge/%F0%9F%A4%97-Comfy--Org%20INT8-yellow"></a>
  <a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE"><img alt="ACE Music Community License" src="https://img.shields.io/badge/Weights-ACE%20Music%20Community%20License-lightgrey"></a>
</p>

![Generate Song connected to Preview Audio and the ABC score in Preview as Text](docs/generate.jpg)

*The lyrics from example 1, with `duration=0` and `seed=8`. Flash wrote 18 bars in C major at
100 BPM. Here the two previews let you listen and read the notes side by side.*

```text
caption + lyrics
       |
       v
  YAML plan + ABC score
       |
       v
  music tokens (25/s) -> DiT (AB3, 15 steps) -> VAE -> 48 kHz stereo
```

Start with **ACE Flash Generate Song**. It finds or downloads the checkpoint on the first run.
You can leave **Options** disconnected. Only example 7 needs a separate service.

```text
[Write Song]  -- caption, lyrics ----> [Generate Song] -> [Save Audio]
[Transcribe]  -- score_abc, lyrics --> [Generate Song] -> [Edit Track]
[Load MIDI]   -- score_abc, lyrics --> [Generate Song] -> [Preview Audio]
[Load ABC]    -- score_abc ---------> [Generate Song] -> [Save Song]

[Load Audio]  ----------------------> [Vocals Only]   -> [Save Audio]
```

If you run into trouble, open an
[issue](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/issues). Include the
workflow, ComfyUI version and console log. Remove private paths and lyrics first.

## Contents

- [What you need before installing](#what-you-need-before-installing)
- [Install](#install)
- [Example workflows](#example-workflows)
- [Nodes](#nodes)
  - [ACE Flash Generate Song](#ace-flash-generate-song)
  - [ACE Flash Audio Enhancer](#ace-flash-audio-enhancer)
  - [ACE Flash Save Song](#ace-flash-save-song)
  - [ACE Flash Write Song](#ace-flash-write-song)
  - [ACE Flash Transcribe](#ace-flash-transcribe)
  - [ACE Flash Load ABC](#ace-flash-load-abc)
  - [ACE Flash Load MIDI](#ace-flash-load-midi)
  - [ACE Flash Vocals Only](#ace-flash-vocals-only)
  - [ACE Flash Import Audio](#ace-flash-import-audio)
  - [ACE Flash Edit Track](#ace-flash-edit-track)
    - [Saved songs](#saved-songs)
  - [ACE Flash Service](#ace-flash-service)
  - [ACE Flash LoRA](#ace-flash-lora)
  - [ACE Flash Options](#ace-flash-options)
  - [ACE Flash Generation Info](#ace-flash-generation-info)
  - [Staged nodes](#staged-nodes)
    - [ACE Flash Plan](#ace-flash-plan)
    - [ACE Flash Plan Batch](#ace-flash-plan-batch)
    - [ACE Flash Select Plan](#ace-flash-select-plan)
    - [ACE Flash Render Plan](#ace-flash-render-plan)
    - [ACE Flash Decode Latents](#ace-flash-decode-latents)
- [Song length](#song-length)
- [Writing lyrics](#writing-lyrics)
  - [Stress and capital letters](#stress-and-capital-letters)
- [Reproducibility](#reproducibility)
- [Where the weights go](#where-the-weights-go)
  - [The INT8 build](#the-int8-build)
  - [Checkpoints on another drive](#checkpoints-on-another-drive)
  - [Environment variables](#environment-variables)
- [Notes](#notes)
- [Licence](#licence)

## What you need before installing

| Resource | Requirement |
| --- | --- |
| Python | 3.10+ in the same environment as ComfyUI |
| Packages | `requests`, `PyYAML`, `tokenizers`, `numba`, `py3langid`, `scipy>=1.10`. The pack uses the Torch that runs ComfyUI. |
| Disk | **6.92 GB** for INT8. Optional downloads depend on the workflow. |
| Saved songs | Up to 8 GiB for recordings and 128 MiB for playback cache. |

Tested on ComfyUI 0.47.0 and 0.48.1 on Windows with an RTX 5090. The auto backend checks for native Flash
support and otherwise uses a private Flash engine. Older builds must provide compatible
ComfyUI model, attention, prefetch and comfy_kitchen APIs. No core patch is installed.

On ComfyUI 0.47.0, the bundled engine allocates the KV cache directly on the device.
If an older pack reports `cannot import name 'KVCacheModel'`, update the pack, restart
ComfyUI and leave `backend=auto`. The error occurs before the checkpoint is loaded.

The minimum VRAM for Flash has not been measured. The download size tells you how much disk
space to reserve.

## Install

For a manual install, run the following from the folder that contains `ComfyUI`. You can also
unpack the
[release ZIP](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/releases/latest) into
`ComfyUI/custom_nodes/` and skip the clone.

```bash
git clone https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI.git ComfyUI/custom_nodes/ACE-Music-V1-Flash
```

Install dependencies using **one** of the commands below. For **Windows Portable**, use the
bundled interpreter.

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ACE-Music-V1-Flash\requirements.txt
```

For a regular install, activate the ComfyUI environment first.

```bash
python -m pip install -r ComfyUI/custom_nodes/ACE-Music-V1-Flash/requirements.txt
```

Restart ComfyUI and reload the browser tab. In **Workflow > Browse Templates**, open
**1 - Generate a song** and press **Run**. The first run checks for a local model, downloads
missing weights and saves a FLAC under `ComfyUI/output/ACE-Flash/`.

**Upgrading from 0.2.1?** Restart ComfyUI and reload the browser tab. Generated songs are now
saved locally by default. Turn off **Options > save_song** to opt out. For **Style**,
**New words** and other model edits, run the original workflow again with saving enabled. An
older audio file alone lacks the music codes and plan.

## Example workflows

You can also drag a JSON file from `example_workflows/` onto the canvas. Click a title below
for the corresponding node.

| No. | Template | What it does | What it needs |
| --- | --- | --- | --- |
| 1 | [Generate a song](#ace-flash-generate-song) | Sing your lyrics and save a FLAC | Flash INT8 |
| 2 | [Write and sing](#ace-flash-write-song) | Write and sing from one idea | Flash + GGUF writer |
| 3 | [Choose a score](#ace-flash-plan-batch) | Choose a plan before rendering | Flash |
| 4 | [Sing a MIDI file](#ace-flash-load-midi) | Arrange your melody | Flash + MIDI or karaoke file |
| 5 | [Cover a song](#ace-flash-transcribe) | Cover a recording | Audio, Flash, SheetSage2, Qwen3-ASR and GGUF |
| 6 | [Isolate vocals](#ace-flash-vocals-only) | Extract the voice | Audio + Mel-Band RoFormer |
| 7 | [Stream with acemusic](#ace-flash-service) | Listen during generation | Local `acemusic` service and its weights |
| 8 | [Edit a song](#ace-flash-edit-track) | Change part of a song | Flash, optional models for some edits |
| 9 | [Try a Flash LoRA](#ace-flash-lora) | Try an adapter | Flash, optional local LoRA |
| 10 | [Instrumental](#ace-flash-generate-song) | Make an instrumental | Flash |
| 11 | [Long song](#ace-flash-generate-song) | Bring the chorus back | Flash |
| 12 | [Save a song](#ace-flash-save-song) | Save the mix, score, lyrics and settings together | Flash |
| 13 | [Import audio](#ace-flash-import-audio) | Prepare a recording for Edit Track | Flash + SheetSage2 |
| 14 | [Audio enhancer](#ace-flash-audio-enhancer) | Compare a phrase before and after filtering at matched loudness | Audio, optional Hissyfilter |

## Nodes

### ACE Flash Generate Song

Describe the genre, instruments, language, tempo and voice in `caption`. Put the words under
section tags in `lyrics`. Leave the lyrics empty for an instrumental. Use `duration` to set a
time limit and `seed` to try a different performance.

| Output | What to connect |
| --- | --- |
| `audio` | **Preview Audio** to listen or **Save Audio** to write the 48 kHz stereo mix |
| `score_abc` | **Preview as Text** to read the score, or another generator to reuse it |
| `generation_info` | **ACE Flash Generation Info** to extract settings from JSON |

#### The song editor

Use **Edit song** on Generate Song, Plan or Plan Batch to edit the caption and lyrics in
sections or as text. **Text on node** shows the fields directly. Connected inputs are edited
upstream. Undo and Redo work inside the dialog. Ctrl+Enter applies the draft. The local
checkpoint provides the lyric token preview. Counts exclude prompt framing.

Use **Examples** to try a caption and the arrow to restore your own. Choose **+ Section** to
add a verse or chorus. **Apply** writes the draft to the node. **Cancel** discards it.

![Edit song with a caption, a four-line verse, a two-line chorus and lyric token boundaries](docs/editor.jpg)

*Here the words "in Russian" are part of the voice description. The separate Language field is
empty. Check **Caption text** to see what the model will read.*

#### The score editor

After a run, open **Edit score** on Generate Song or Render Plan. Pick a part, drag a note to
move it or pull its end to change its duration. Ctrl+click selects notes. Copy with Ctrl+C,
click the destination bar and paste with Ctrl+V. Listen with the metronome or view the Notes
and ABC tabs. **Save ABC**, **Save as MIDI** and **Save PNG** export the draft. **Apply** stores it in the
workflow. Run again to render the entire song. The preview uses local instruments. Syllable
positions are estimates.

**Save PNG** downloads black sheet music on a white background. For a long score, the first
page downloads immediately. Pick the next page beside the button and click **Save PNG** again.

In the piano roll, choose **Eighth triplets**, **Sixteenth triplets** or **Swing 2:1**.
Swing alternates a long eighth with a short one. Changing the grid keeps existing notes in
place. On a straight grid the editor rewrites the draft using a finer ABC unit. **Load MIDI**
and **Save as MIDI** preserve exact triplets and 2:1 swing. Other swing ratios and loose
playing may be rounded. For editing in another program, use MIDI if it cannot read the
extended ABC grid. Edit Track keeps the recording's original grid.

![The vocal piano roll with Russian syllables, chords and the chorus starting at bar seven](docs/score.jpg)

*The score has 18 bars and lasts about 43 seconds. The automatic limit is 42 seconds. Check
the fit indicator before rendering a longer verse.*

Changing the seed keeps the edit. A different caption, lyrics or score mode suspends it.
**Keep for new words** allows reuse. **Reset score** clears the override. Plain pasted ABC is
independent of the words. Edits synchronize tempo, key and meter with YAML.
**Options > transpose** shifts the score at render time by up to one octave.

For automatic plans, Flash reads the first tempo, meter and key from the supplied or generated
score. For example, `M:6/8`, `Q:3/8=120` and `K:D minor` give 180 quarter notes per minute
in D minor. This does not expand the piano roll's supported ABC syntax.

### ACE Flash Audio Enhancer

![ACE Flash Audio Enhancer](docs/enhancer.jpg)

Try **14 - Audio enhancer** on a saved recording. For a new song, connect
**Generate Song > Audio Enhancer > Save Song**. Keep `generation_info` connected directly
from Generate Song. The library keeps the original take.

In example 14 the top player plays the full filtered track from `audio`. The bottom player
uses `compare_ab`. Set `compare_start` in seconds and run the graph. Listen to eight seconds
of the original, a half-second pause and the same passage with the filter. Near the end,
the preview uses the last eight seconds or the entire clip if shorter. Only the preview
matches loudness. To compare the voice alone, connect **Vocals Only** to `audio`.

- Start with `strength=0.70`. The CPU filter targets recurring metallic noise on the 25 Hz Flash decoder grid.
- Set `hissyfilter` above zero to run [Hissyfilter](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter) first. Its author marks it for research and learning only.
  The first run downloads `hissyfilter.safetensors` (0.95 MB) to `models/ace_music_flash` and checks SHA-256.
  Connect Options here for `device` and `download=off`. See [weight terms](NOTICE.md).
- For extra vocal filtering, connect **Vocals Only** from the same mix to `vocals`.
  Listen for softened consonants or cymbals and reduce `strength` if needed.

Both controls at zero pass through the original. This experimental filter may leave audible noise.

### ACE Flash Save Song

![ACE Flash Save Song with ABC, MIDI, lyrics and JSON export enabled](docs/save.jpg)

In **12 - Save a song**, connect both `audio` and `generation_info` from the same
Generate Song node. With the default `filename_prefix` the first take goes to
`output/ACE-Flash/Song_00001.flac`. Each take gets its own number. The four switches
save an ABC score (`.abc`), MIDI (`.mid`), lyrics (`.txt`) and the original generation
record (`.json`) beside the audio with the same number.

Choose lossless **flac** (default) or **mp3** at 320 kbps with `audio_format`.
Missing data is skipped. For an unfinished score the MIDI may
contain only complete groups of bars. Connect `score_abc` or `lyrics` to override the
corresponding exports without changing the JSON. This export is independent of the
**Saved songs** library.

**protect_peaks** is on by default. If a sample exceeds full scale, Save Song lowers both
channels by the same amount to a peak of 0.99 before encoding. Quieter takes keep their level.
This cannot restore audio that was clipped earlier or guarantee the peak after MP3 decoding.

### ACE Flash Write Song

In **2 - Write and sing**, describe the song in `idea`. Wire `caption` and `lyrics` to the
matching inputs on Generate Song. Use `instructions` for details such as "two short verses".
The writer and the singer have separate seeds.

![Write Song with a short Russian song about a night tram in the rain](docs/writer.jpg)

Choose `auto` or one of 30 languages. The `length` targets are 8, 16, 24 and 32 sung lines for
`short`, `normal`, `long` and `very long`. The GGUF may vary the length. Turn on
`instrumental` to write only the caption.

#### The model list

**Model list** shows the GGUFs shared by Write Song and Transcribe. Use **Add a model** to
enter a Hugging Face repository and **Check it** to choose a file. To reuse a YuE2 catalog,
open **Import JSON** and select a copy of `writers.json`. Review new entries before
confirming. Conflicts are skipped. ACE keeps its own list in
`ComfyUI/user/ace_music_flash/writers.json`.

Open **Model list** from the node you want to change. **Use it** sets only that node's
`model`. It does not start a download. Disconnect a wired `model` input first. Search by
name, file or folder, filter by availability and star favorites. **Search nested folders**
includes subfolders. Click **Rescan folders** after moving files. A split GGUF needs all
its parts. Stars and status labels stay out of saved workflows.

![Model list with download sizes, an installed GGUF and Import JSON](docs/catalog.jpg)

#### Models you already have

Put a GGUF with a chat template in `models/LLM/`. The pack also searches Ollama and the
Hugging Face cache. `auto` tries a local Qwen3.5-4B Q4_K_M, then other local catalog entries
and compatible files. If none are available it downloads the default writer (2.74 GB, about
2.55 GiB).

With `llama-cpp-python` installed, `keep_model_loaded` can keep the writer in memory.
Otherwise the pack runs llama.cpp in a separate process and can download the runtime on first
use. Leave the switch off if Flash needs the same GPU.

### ACE Flash Transcribe

**5 - Cover a song** uses [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) weights under
**CC BY-NC 4.0**. Choose a recording you have permission to use in Load Audio. Enter a new
arrangement in Generate Song. Transcribe sends the score, lyrics and cover limit to the
generator. For a batch, Transcribe uses the first recording. Run it on its own to review the transcription.

The `seconds` output normally follows the recording. If the edited score runs longer, Transcribe
uses its piano roll length plus 10% and two seconds for the ending, up to 600 seconds. Line timings
stay on the original timeline. Disconnect `seconds -> duration` to set your own length in Generate Song.

![Cover with HeadBeats and manually entered lyrics](docs/cover.jpg)

```text
[Load Audio] -> [Transcribe] -- score_abc --> [Generate Song]
                             -- lyrics ----->   lyrics
                             -- seconds ---->   duration
```

#### Score and lyrics

In Transcribe, `score_model` defaults to the merged BF16 file. Choose
**SheetSage2 + MERT2 (FP32)** for the original weights. With `download=auto` only missing
files are fetched (2.57 GiB total). For offline use put `model.safetensors` from
[SheetSage2](https://huggingface.co/m-a-p/SheetSage2) in `ComfyUI/models/SheetSage2/` and the
one from [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) in
`ComfyUI/models/MERT2/`. FP32 uses more memory. It can change notes and timing but cannot
guarantee correct BPM or complete bars. Score edits apply only to the model that produced the
score.

Two more `score_model` choices use [SheetSage2 Refined](https://huggingface.co/anime-song/SheetSage2-Refined/tree/5e9c494941b8c0bb322d9f17f365a6f886d5e562)
(about 2.76 GiB, CC BY-NC 4.0). **SheetSage2 Refined + HeadBeats** replaces the
rhythm grid while keeping Refined's detected note times. The resulting bars and
quantized score can differ. The GGUF `model` is a separate choice for lyrics.

Both require PyTorch and torchaudio 2.8 or later. HeadBeats also needs `numba>=0.60`.
For `download=off`, copy `config.json`, `decoder.safetensors`, `bar_features.safetensors`
and the `sheetsage2/` and `heads/` folders into
`ComfyUI/models/audio_encoders/sheetsage2_refined/`. Keep the folder structure.
Only HeadBeats needs `heads/beat-v7u.safetensors`. With `download=auto`, switching
from Refined to HeadBeats adds just that file.

- Choose **full** for melody and chords or **melody** to omit chords. Change listen to one
  minute at a time for tempo changes. Overlapping windows can introduce irregular bars. The
  last eight transcription results are cached.
- **Edit lyrics** and **Edit score** save independent overrides for the recording. A score
  edit also belongs to the mode and listen setting. Reset either edit separately. If you
  already know the words, disable lyrics_auto_recognition and enter them under the section
  tags. Tags alone produce an instrumental.
- In Transcribe and Load MIDI, run the node once, then choose **Edit lyrics > Clear lyrics > Apply**
  to keep only section tags. Delete the tags too and press **Apply** for a blank lyrics output.
  **Reset lyrics** on the node restores the source lyrics on the next run.
- Example 5 enables Qwen3-ASR. Try language **en** or **ru**, or **ru,en** for a bilingual
  song. Check names and similar-sounding words. The GGUF from the shared Write Song catalog
  splits lines. With **second_hearing**, it also compares Whisper's version. Changing seed
  reuses the cached hearings. **align_lyrics** uses ForcedAligner independently and returns
  line_timings as JSON in seconds. Check lines marked uncertain. This is an estimate on the
  source recording.

#### Review lyrics

Turn on `lyrics_auto_recognition` and run **Transcribe**. The selected GGUF makes an extra
pass over the lyrics output. If you supplied `lyrics`, it checks your text against the
recognition. Otherwise it checks the recognised lines. The suggestions stay separate from
the output. **Review** works with or without Whisper.

![Review lyrics with example words and suggested replacements](docs/review.jpg)

Click **Review** and select a highlighted word. Red, amber and blue indicate high, medium
and low model confidence that the word is wrong. The model can be mistaken. It suggests
up to six alternatives per word, best guess first. Keep the original, choose a suggestion
or type your own wording. Changes appear in green and affect
only that occurrence. **Apply** saves the lyrics on this node for this recording. Run it
again to send them downstream and update any line timings. **Cancel** discards the draft.

With a wire on `lyrics`, **Disconnect & Apply** asks before disconnecting it and saving
your edited copy. The upstream text stays intact. If you change the words in **Edit lyrics**,
run Transcribe again to refresh the suggestions.

### ACE Flash Load ABC

![ACE Flash Load ABC with an eight-bar score](docs/load_abc.jpg)

Drop a UTF-8 `.abc` file from **Save Song** or **Save ABC** onto the node, click
**Choose ABC file** or select a file from `ComfyUI/input`. Connect `score_abc` to
**Generate Song** or **Render Plan**. Supply lyrics separately. Flash uses its own
two-part ABC notation. Other ABC files may not open in the piano roll.

Run once to use **Edit score**. **Apply** stores changes in the workflow and leaves
the file intact. **Reset score** restores the file on the next run. Selecting a file
with different contents makes the node ignore the previous edit.

### ACE Flash Load MIDI

**4 - Sing a MIDI file** connects both outputs of **Load MIDI** to Generate Song. Choose a
.mid, .midi, .kar or .rmi file or drop it on the node. Choose tracks automatically or by
number. Full uses a Chords track or estimates harmony. Melody omits chords. Turn off
without_sections to keep markers. Run Load MIDI to inspect the score and **Edit lyrics** to
supply words if the file has none. A file with section tags alone produces an instrumental.
Changing the file invalidates its edits. Changing tracks or mode invalidates its score edit.

```text
[Load MIDI] -- score_abc --> [Generate Song]
            -- lyrics ----->   lyrics
```

### ACE Flash Vocals Only

**6 - Isolate vocals** uses **Vocals Only** on a mono or stereo recording. The output
preserves batch size, sample rate, channels and length. To separate after generation, enable
**vocals_only** in Options for Generate Song, Render Plan or Decode Latents. The latents keep
the mix. Connect Options with vocals_only off to Decode Latents to recover it.

![Vocal separation after execution](docs/vocals.jpg)

### ACE Flash Import Audio

Open **13 - Import audio**. Connect **Load Audio** to **Import Audio**, then connect its
`audio` output to **Edit Track**. Enter the language and sound in **style** (e.g. `English pop`).
Connect **Options** to choose the Flash checkpoint and sampling settings for later edits.

- For **Retake**, the recording alone is enough. For bar and note edits, connect
  **Transcribe** to `score_abc`. The example includes this connection.
- For vocals, enable `lyrics_auto_recognition` in **Transcribe** or disconnect its lyrics
  output and type the original lines in **Import Audio** before the first run.
- To check recognised words first, run **Transcribe** on its own. Open **Review**, make
  corrections and click **Apply** before running the full workflow for the first time.
- Click **Run**, then **Edit track**. Import saves the performance and its music codes in
  **Saved songs** even with `save_song` off. Generation starts only when you render a model edit.

Use one mono or stereo recording of 1 to 600 seconds. The output is 48 kHz stereo with
silence added at the end if needed to complete a 40 ms frame. The first import may download
the Flash checkpoint and HoppouAI tokenizer. Model edits may also need the MS2 encoder.
Repeating an import reuses the codes. If automatic transcription changes, a warning
appears and the saved score and lyrics stay in place. Manual changes to the lyrics,
score, style or generation settings stop the import.

Connect **Transcribe** directly to **Import Audio** to use the recording's actual beats.
Run the whole graph again with the same recording to update an older grid. **Edit Track**
times the imported lyrics on first use if ForcedAligner is installed. On long recordings,
an installed Qwen3-ASR helps locate repeated lines. To download a missing aligner, enable
**align_lyrics** in **Edit Track**.

### ACE Flash Edit Track

![Edit Track with Edit track, Saved songs and Reset track before the first render](docs/edit.jpg)

#### The track window

[Replace word](#replace-word) | [New words](#new-words) | [Style](#style) | [Saved songs](#saved-songs)

1. Add **ACE Flash Edit Track**. In **Saved songs**, search by lyrics, caption, note or seed.
   Expand a song to preview its edits. Double-click a recording to open it and bypass the
   connected generator, even after restarting ComfyUI. To use the connected audio again, click
   the square beside **audio** in Classic or turn on **use_audio** in Nodes 2.0. Running Edit
   Track with a connected input saves one mono or stereo recording up to ten minutes long.
2. Open **Edit track**. Drag across the waveform, play or loop your selection, or choose
   **Export selected** for a PCM16 WAV. With a score, click a section, snap to bars, hold Alt
   for beats or include the pickup. Word timing is approximate. Use **align_lyrics** to run
   ForcedAligner on saved lyrics. Unchanged lossless files can match a saved original. For
   unknown recordings, select a range in seconds.
3. Choose **Cut** or open **Audio...** for gain, mute, fades and peak normalization. Changes
   go straight onto the node. **Undo last edit** removes one entry. **Render** runs the
   selected node and saves the result. Level changes run in list order before the cuts, using
   times on the original.
4. Switch between **As it was** and **Last render** to compare. **Reset track** clears the
   edits on this node. In **Saved songs**, hover over a row to play it, add a note or delete a
   take. Deleting the original also removes its edits.
5. Choose a take and click **Apply & Run** to send that recording through the whole workflow.
   If prompted, **Turn off & Run** uses the saved original and leaves the audio cable connected.
   **Keep on & Run** checks the connected audio, which may regenerate upstream. If the song
   changes, the node rejects edits from the previous recording. **Cancel** returns to the editor.
   **Close** exits without running anything.

Both run choices trigger all active outputs. Examples **8** and **13** use **Preview Audio**.
Connect **Save Audio** to the **Edit Track** output to write the edited FLAC.

After **Render**, click **Loop start** or **Loop end** to hear up to eight seconds around
either boundary of the last rendered edit. Switch between **As it was** and the takes
while the loop plays. After a cut, the player follows the corresponding boundary on each
timeline. Click the active button again to stop. **Loop selected** repeats your own range.

![Track editing and selection export](docs/track.jpg)

#### Saved songs

Generate Song, Render Plan and Decode Latents keep a local copy of each result by default.
Turn off **Options > save_song** to disable automatic saving. The library stores audio,
lyrics, scores and generation settings under `ComfyUI/user/ace_music_flash/songs`. Allow about
22 MiB per minute of 48 kHz stereo. The 8 GiB library stops accepting new songs when full.
Clearing the separate 128 MiB playback cache leaves recordings intact.

Click **Select** to mark individual takes or a whole song with all its edits. Changing the
search clears the selection. **Select all shown** skips originals with hidden takes.
Check the count and audio size before confirming **Delete selected**. If a new take arrives
under a selected original during confirmation, the library rejects the entire deletion.

![Saved songs with grouped takes and waveforms](docs/songs.jpg)

A FLAC saved by **Save Audio** is independent of the library. Export anything you want to keep
before deleting a song and its takes.

#### Local Flash edits (experimental)

Run **8 - Edit a song** once. Open **Edit track**. For **New words**, click a lyric line with
no range selected. For **Notes** and **Style**, select whole bars with **Snap to grid** on,
**Include pickup** and **Snap to lyrics** off. The edit buttons, **Seed**, **Takes** and a
second **Render** sit below the waveform. This uses the bundled engine and the original
checkpoint. Except for **Replace word**, these tools need a saved full mix with music codes
and a plan. **Import Audio** prepares both for external recordings. A direct **Load Audio**
connection and cuts support ordinary audio edits and **Replace word**. For service songs use
**Service**.

##### Replace word

Connect **Load Audio** to **Edit Track**, run it once and open **Edit track**, or open a saved
recording. Select a whole sung line (0.8 to 15 seconds). Click **Replace word** and enter
the original and new lines. Change exactly one space-separated word and include a neighbour.
Use **Style** in this dialog to describe the language and sound, e.g. `Russian ska rock`.
For better diction, paste nearby lyrics including the exact original line once on its own line.

Choose **Follow score** or **Without score**, then **Add edit** and **Render**. Compare up
to four takes. Reduce **Lead-in** if the previous word changes. The model hears up to 30 s
and blends a short region around the word. The output keeps the source length, channels
and sample rate. Listen for changes to neighbouring sounds. The new take supports further
word and audio edits. For tracks prepared with **Import Audio**, Flash updates the music codes
around the replacement so that you can use the new take as a source for **Retake**.

First use can download the HoppouAI tokenizer and MS2 encoder (1.73 GiB combined) to
`models/audio_encoders`, plus Qwen3 ForcedAligner and optionally SheetSage2.
If the word boundaries are uncertain, **Replace word** and short **New words** edits
retry on isolated vocals. This can download Mel-Band RoFormer. If the second check
also fails, select a shorter phrase on the waveform and check the original lyrics.
Set **download** to **off** for local files only. See [NOTICE](NOTICE.md) for model links.

##### Retake and Notes

**Retake** regenerates a range. **Notes** opens the piano roll. Keep changes and tied notes
inside the selection.

##### New words

To add a short word at the start of an imported line, open **13 - Import audio**.
Click a line with at least two words and type one extra word before it. For example,
change `Come back tonight` to `You come back tonight`. The word must occur elsewhere
in the lyrics and there must be a vocal rest before the line.

Leave **Reuse first word from this recording** on. Set **Takes** to 2, click **Add edit**
and **Render**. Compare the available takes with **As it was**. **Voice from** shows
the source time. Each take uses the original singing without stretching it or moving
the following music. The search may download Mel-Band RoFormer, Qwen3-ASR and
Qwen3-ForcedAligner. With **download** off it uses local files only. If the search
finds no suitable match or you clear the checkbox, Flash renders the phrase.
If the line timing is uncertain, select the whole line and the rest before it manually.

For imported songs, change one to four words in one line and leave at least one
neighbouring word unchanged. Flash preserves the performance around the change.
This needs a sung line of 0.8 to 15 seconds and the models used by **Replace word**.
If the timestamps include a long intro, the editor checks the vocal timing before
rendering. If needed, select just the sung line on the waveform. After **Render**,
the highlight shows the audio changed in the selected take.
Other edits re-sing the whole phrase unless the recorded word fits.

Click the line on the right, type the replacement and use either **Render** button.
Shift-click extends the edit across neighbouring lines. Keep the line count and rhythm. With
no selection, ForcedAligner locates the phrase in the original vocal (may download 1.71 GiB).
For manual timing, select the entire phrase on the waveform (at least 0.8 s). Alt-click
selects a timed word. **Clear** restores automatic timing. Installed Qwen3-ASR checks phrases
up to 30 seconds even with **evaluate** off. **Check words** means the recognizer could
not confirm the change. Compare the take with **As it was** before using it.

##### Style

**Style** generates a new take using your caption. Choose **Add edit**, then **Render** to
replace the selected bars. **Vocals** can follow the caption or request female or male vocals.
**Vocal octave** independently shifts just the vocal notes up or down one octave. The voice is
a prompt, so listen to the result. Keep the notes or borrow a new pitch contour over the
original rhythm. Select a whole named section to change all equal-length repeats in one pass.
Each splice blends up to 40 ms inside the selection. Audio outside is copied exactly.

##### Go on, Break and Move

**Go on** adds 1 to 120 seconds, up to 600 seconds total. Add tagged lyrics or leave the field
blank. A complete score can repeat its final phrase. Otherwise the continuation runs without
ABC. **Break** inserts 1 to 16 bars before the selection and subtracts vocals with Mel-Band
RoFormer (optional download). **Move** reorders whole sections of a complete score and their
tagged lyrics, with 5 ms fades at joins.

##### Compare takes

Compare 1 to 4 takes after **Render**. **Suggested** uses the level difference at joins and
available measurements. Enable **evaluate** to estimate pitches and words with installed
SheetSage2 and Qwen3-ASR (up to 30 seconds for speech). No downloads for evaluation. Timing,
notes, pronunciation and voice removal can vary. Switch takes during playback to compare the
same passage. On the same timeline, the zoom, selection and loop stay in place.
**Apply & Run** reuses the selected recording, even if another take is **Suggested**.
**Render** renders the edit list again. To start another model edit on the chosen recording,
click **Use take as source**.

![Comparing two local Flash takes](docs/takes.jpg)

*Select **Use take as source** on the version you want to keep. If you have already cut a
section, pending audio edits follow the new timeline.*

### ACE Flash Service

Only **ACE Flash Service** connects to
[acemusic](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md). Install
it separately on the ComfyUI computer. It needs its own models (10.55 GB for the tested BF16
LM, DiT and decoder without a drafter). A single ComfyUI Flash checkpoint works with
**Generate Song**. Leave the service off for ordinary workflows.

```bash
acemusic service start
acemusic ps
```

1. You can also start the service from the official app. For a port other than 23765, set
   **ACE_FLASH_SERVICE_PORT** before starting ComfyUI. The node connects only to 127.0.0.1 and
   waits for warmup and other songs.
2. Run **7 - Stream with acemusic**. Click **Listen** to hear incoming audio and continue into
   the final mix. **Stop listening** only stops playback. **Pause** and **Resume** control
   generation while holding this ComfyUI job. Interrupt stops the requested session. The
   **audio** output is decoded from the finished 48 kHz stereo WAV.
3. With **save_song** on, the local library keeps a copy and the service session ID. If local
   saving fails, the node still returns **audio** and the session ID. The **song_key** stays
   empty and **generation_info** includes a warning. Pick **retake audio**, double-click a
   service song in **Saved songs**, set **seconds** and change the seed. The service keeps the
   opening and regenerates the rest with the original settings. See
   **generation_info > fork > seconds** for the actual cut. The final loudness can differ.
4. For **retake score**, generate with **abc** on. Select this mode before picking the source,
   then trim **score_abc** to the header and first whole bars. This preserves the score prefix
   and regenerates all audio. **cover** uses the source score with the new caption, lyrics and
   duration. If the song has no score, the service needs its own SheetSage2.

For **retake audio**, **retake_duration** defaults to **0** and inherits the source settings.
With [acemusic 0.3.4 or newer](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/tag/v0.3.4)
and a source generated with **abc** off, you can shorten or extend the song. For example,
**seconds = 8** and **retake_duration = 32** keep the opening eight seconds and target
32 seconds in total. The target also sets the limit. The song may finish earlier.
The existing **duration** field still applies to **generate** and **cover**.

![Stream with acemusic in ComfyUI](docs/service.jpg)

Keep the original in both libraries for new takes. Deleting a local copy leaves the service
copy intact. Imported files and local edits lack the service generation state. The node never
uploads audio. To use a local recording, connect Transcribe's score to **score_abc** in
**generate** mode.

### ACE Flash LoRA

![Flash LoRA with the adapter off and separate DiT and LM strengths](docs/lora.jpg)

**9 - Try a Flash LoRA** starts with adapters off. Put local safetensors under
`models/loras/ace_music_flash`. Chain up to four **ACE Flash LoRA** nodes after Options in
application order. The experimental loader accepts matching linear `diffusion_model.*` and
`lm.*` targets with `lora_A/B.weight` or `lora_down/up.weight` pairs. Zero bypasses that
branch. Check `applied_loras` in generation info. Style can inherit the source stack, use the
connected options or disable it. Only synthetic adapters have been tested. The decoder remains
Flash 48 kHz.

```text
[Options] -> [LoRA] -> [LoRA] -> [Generate Song]
```

### ACE Flash Options

Connect `options` to each node that needs the settings. In particular, connecting it to
Generate Song alone leaves downloads enabled on Transcribe or Write Song.

![ACE Flash Options with the ACE midpoint preset](docs/options.jpg)

Click **ACE (midpoint)** for 16 steps or **Default (AB3)** for 15. Both set `simple` and CFG 1.
Edit the four fields directly for custom settings. If any of them has a link, set the values upstream.

| Setting | Default | Effect |
| --- | --- | --- |
| `checkpoint`, `download` | `auto` | Find a compatible Flash checkpoint. `download=off` requires local files. |
| `backend` | `auto` | Prefer compatible `native` support, fall back to `bundled`. |
| `score_mode` | `auto` | Use supplied ABC or write a score. `provided` requires ABC. `none` ignores it. |
| `steps`, `cfg` | `15`, `1.0` | DiT sampling steps and guidance. |
| `sampler`, `scheduler` | `ab3`, `simple` | Try `midpoint` with `simple` and 16 steps for the ACE Music v0.3.2 solver settings (32 model calls). Other choices include `euler`, `heun`, `dpmpp_2m` and the `normal` and `beta` schedules. Keep the plan and sampler seed fixed to compare renders. |
| `sampler_seed` | `-1` | Follow `seed` or set a separate sampler seed. |
| `loop_depth`, `max_abc_tokens` | `2`, `8192` | Model loop depth and ABC token budget. |
| `transpose` | `0` | Shift both parts, chords and key by -12 to +12 semitones. |
| `vocals_only` | `false` | Extract the vocal after decoding. |
| `save_song` | `true` | Keep a local copy for Edit Track. |
| `dit_caption` | `plan` | Which description guides the final audio render. Choose `input` to keep your original vocal and production instructions if the planner rewrites them. The LM still uses the same plan for music tokens. Requires `auto` or `bundled`. |

The `plan_`, `abc_` and `music_` controls apply to different stages. Each has its own
`temperature`, `top_k`, `top_p`, `repetition_penalty` and `penalty_window`. Change one group
at a time.

### ACE Flash Generation Info

Connect `generation_info` to split the JSON into reusable values. `text` keeps the full
report. Check `backend_used`, `model_name` and `effective_caption` when two runs sound
different.

![Generation Info with nine outputs including both seeds, ABC and YAML](docs/info.jpg)

### Staged nodes

```text
[Plan] ----------------------------> [Render Plan] -> audio
[Plan Batch] -> [Select Plan] -----> [Render Plan] -> latents -> [Decode Latents]
```

Under **ACE Music Flash/Advanced**, use **3 - Choose a score** to try several melodies before
rendering one.

#### ACE Flash Plan

Write a fresh ABC score and YAML plan. You can run this node on its own.

The bundled renderer follows the first vocal language code in the plan. If it is
missing or unknown, it uses `py3langid` locally on the words outside section tags.
After a manual update, reinstall `requirements.txt` in ComfyUI's Python. Without
the classifier, unspecified vocals still default to English. Instrumentals use `zxx`.

#### ACE Flash Plan Batch

Generate 1 to 16 plans with consecutive seeds. The default is three.

#### ACE Flash Select Plan

Choose an `index` starting at 0. Inspect `score_abc` and `plan_yaml` before connecting `plan`
to Render Plan.

#### ACE Flash Render Plan

Render the selected plan, optionally overriding the score or YAML. Outputs `audio`, `latents`
and `generation_info`.

#### ACE Flash Decode Latents

Decode the existing Flash latents again. You can recover the full mix after vocal separation
without sampling again.

## Song length

Generate Song, Plan and Plan Batch offer two `duration_mode` settings. In the default
`maximum` mode, `duration` is a ceiling in seconds. The default is 30. A positive value must be between 0.08
and 600. The performance can end earlier.

For a two-minute instrumental, leave `lyrics` empty, select `fixed` and set `duration=120`.
Flash generates music to the requested length, rounded to the nearest 0.04 seconds. The final
phrase may be cut short. Fixed mode requires positive seconds and backend `auto` or `bundled`.
With `auto`, the bundled engine handles fixed length.

In `maximum` mode at `duration=0`, Flash estimates the length from the supplied ABC if it can count bars and
read the meter and tempo. It adds four seconds. Otherwise it allows 12 seconds plus five per
nonempty lyric line, with a minimum of 30 seconds. Six lines give 42 seconds. Increase the
limit if the ending gets cut off.

## Writing lyrics

Give each sung line its own line. Mark the verse and chorus with tags. Write the chorus again
where you want it to return.

```text
[Verse]
On the wires above the tram
Rain is playing till the dawn

[Chorus]
Light the window, light the way
Ride with me into the day
```

A blank lyric or section tags alone request an instrumental. The caption and lyrics together
must fit 4,096 characters including formatting. DiT also limits the caption to 512 tokens and
the lyrics to 2,048, including metadata. The preview counts only the lyrics.

### Stress and capital letters

Click a letter in the editor to change its case. The lines show DiT token boundaries.
Capitalization can change tokenization. There is no dedicated stress marker. Listen to a short
take before rendering the whole song.

## Reproducibility

After a run, use **Copy ABC**, **Copy YAML**, `.abc` and `.json`. To repeat a performance,
keep the same checkpoint, backend, adapters, caption, lyrics, duration and both seeds. Supply
`score_abc` and `plan_yaml` together and keep seed control on `fixed`. Different software or
hardware can change the result.

A nonempty `caption` in YAML controls the final sound. To arrange an existing tune
differently, supply ABC with a tempo and leave YAML empty. Flash plans a new arrangement and
the pack matches the tempo, key and quarter-note meter to the score.

## Where the weights go

### The INT8 build

Ordinary generation needs only
[Comfy-Org INT8](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/tree/main/checkpoints)
(6.92 GB). `auto` prefers the standard INT8 file, then another compatible local file.
It downloads INT8 only if none is available.

To switch builds, connect **ACE Flash Options** to **Generate Song** or **Plan** and set
**checkpoint** to **INT8** or [**BF16** from supermind](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/tree/bac6d539d2adf88d6659a4649b078525dc561bb6)
(10.65 GB, community conversion). Each preset checks local files first, including renamed
files. If several match without the standard filename, select the exact filename.
With `download=auto`, missing weights download on first run with SHA-256 verification.
Use `download=off` for local files only. A specific filename never triggers a download.

```text
ComfyUI/
  models/
    checkpoints/ace_music_v1_flash_int8_convrot.safetensors
    LLM/
    loras/ace_music_flash/
    audio_encoders/sheetsage2_bf16.safetensors
    ace_music_flash/
      Qwen3-ASR-1.7B/
      Qwen3-ForcedAligner-0.6B/
      whisper-large-v3-turbo/
      MelBandRoformer.ckpt
```

The remaining entries are optional. See
[download sizes, filenames and licenses](NOTICE.md#optional-downloads) for each tool.

### Checkpoints on another drive

For manual installation, place `ace_music_v1_flash_int8_convrot.safetensors` in
`ComfyUI/models/checkpoints/`. If the file already lives elsewhere, keep it there and choose
one of these options.

- Put a symbolic link to the file in `models/checkpoints/`. Give the link a name ending in
  `.safetensors`.
- Link a directory under `models/checkpoints/` using a directory symlink or a Windows
  junction. For example, if `models/checkpoints/Flash` points to `D:\Music\Models`, select
  `Flash\ace_music_v1_flash_int8_convrot.safetensors` in **Options > checkpoint**.
- Register the external folder under `checkpoints` in `extra_model_paths.yaml` and restart ComfyUI.

Use the relative name shown by ComfyUI. Absolute paths and `..` are rejected.
`checkpoint=auto` looks for the standard filename first, then other compatible Flash files. An
explicit selection must exist. To check a local installation without downloads, connect
**Options** with `download=off` to each node that needs models.

If a link is broken, check that the drive is available and the target exists. The downloader
refuses to write through a symlink at the destination file or its `.part` file. If you see
`Invalid or incomplete ACE Music V1 Flash checkpoint`, check that the target is a complete
Flash checkpoint. Linked and ordinary files undergo the same checks.

### Environment variables

| Variable | Effect |
| --- | --- |
| `ACE_FLASH_MODELS_ROOT` | Adds a GGUF root. An existing directory restricts auxiliary model discovery to that root. Flash still uses ComfyUI checkpoints. |
| `ACE_FLASH_OLLAMA_MODELS` | Ollama model store. |
| `ACE_FLASH_LLAMA_BIN` | Local llama.cpp executable. You can also use `user/ace_music_flash/llama_bin.txt`. |
| `ACE_FLASH_SERVICE_PORT` | Local `acemusic` port, default `23765`. |
| `ACE_FLASH_CONSOLE_PROGRESS=0` | Hide the extra console progress bar. |
| `ACE_FLASH_ALLOW_REMOTE_EDITS=1` | Enable remote catalog changes and file operations. Leave unset on shared servers. |

## Notes

If an example needs **Save Audio (Advanced)** and your build lacks it, use **Save Audio**
instead. The auxiliary models use the host's PyTorch, torchaudio and safetensors. **low_vram**
reduces speech memory usage. **device** and **keep_model_loaded** control the auxiliary
models. To stay offline connect Options with download off to **each** relevant node. See
[download sizes, paths and licenses](NOTICE.md#optional-downloads). Ordinary Flash generation
needs none of these additional weights.

If the editor buttons are missing after an update, restart the ComfyUI server and reload the
tab. For a service connection error, check `acemusic ps` on the computer running ComfyUI.

## Licence

The node pack is distributed under [GNU GPL v3](LICENSE). The [ACE Music](https://acemusic.ai)
weights have their own
[Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).
See [NOTICE](NOTICE.md) for source credits, third-party licenses and optional model terms.
