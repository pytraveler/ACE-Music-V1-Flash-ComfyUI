# ACE Music Flash for ComfyUI

[ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) 的 ComfyUI 节点。输入音乐描述和歌词，Flash 就会在本机作曲、演唱，并输出 ABC 乐谱、生成参数和 48 kHz 立体声音频。

[English version](README.md) | [Русская версия](README_RU.md) | [更新日志](CHANGELOG.md)

<p align="center">
  <a href="https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/pytraveler/ACE-Music-V1-Flash-ComfyUI?display_name=tag"></a>
  <a href="LICENSE"><img alt="GNU GPL v3" src="https://img.shields.io/badge/License-GPL--3.0-blue"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white">
  <a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash"><img alt="ACE Music V1 Flash" src="https://img.shields.io/badge/%F0%9F%A4%97-ACE%20Music%20V1%20Flash-yellow"></a>
  <a href="https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/tree/main/checkpoints"><img alt="Comfy-Org INT8 checkpoint" src="https://img.shields.io/badge/%F0%9F%A4%97-Comfy--Org%20INT8-yellow"></a>
  <a href="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE"><img alt="ACE Music Community License" src="https://img.shields.io/badge/Weights-ACE%20Music%20Community%20License-lightgrey"></a>
</p>

![Generate Song 连接音频预览和 ABC 乐谱文本预览](docs/generate.jpg)

*使用示例 1 的歌词，设置 `duration=0` 和 `seed=8`。Flash 写出了 18 小节的 C 大调乐谱，速度为 100 BPM。右侧可以一边听歌一边看谱。*

```text
caption + lyrics
       |
       v
  YAML plan + ABC score
       |
       v
  music tokens (25/s) -> DiT (AB3, 15 steps) -> VAE -> 48 kHz stereo
```

先试 **ACE Flash Generate Song**。节点会在首次运行时查找或下载检查点。可以先不连接 **Options**。只有示例 7 需要单独启动服务。

```text
[Write Song]  -- caption, lyrics ----> [Generate Song] -> [Save Audio]
[Transcribe]  -- score_abc, lyrics --> [Generate Song] -> [Edit Track]
[Load MIDI]   -- score_abc, lyrics --> [Generate Song] -> [Preview Audio]
[Load ABC]    -- score_abc ---------> [Generate Song] -> [Save Song]

[Load Audio]  ----------------------> [Vocals Only]   -> [Save Audio]
```

遇到问题可以提交 [Issue](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/issues)。请附上工作流、ComfyUI 版本和控制台日志，先移除私人路径和歌词。

## 目录

- [安装前需要准备什么](#安装前需要准备什么)
- [安装](#安装)
- [示例工作流](#示例工作流)
- [节点](#节点)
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
    - [已保存的歌曲](#已保存的歌曲)
  - [ACE Flash Service](#ace-flash-service)
  - [ACE Flash LoRA](#ace-flash-lora)
  - [ACE Flash Options](#ace-flash-options)
  - [ACE Flash Generation Info](#ace-flash-generation-info)
  - [分阶段节点](#分阶段节点)
    - [ACE Flash Plan](#ace-flash-plan)
    - [ACE Flash Plan Batch](#ace-flash-plan-batch)
    - [ACE Flash Select Plan](#ace-flash-select-plan)
    - [ACE Flash Render Plan](#ace-flash-render-plan)
    - [ACE Flash Decode Latents](#ace-flash-decode-latents)
- [歌曲长度](#歌曲长度)
- [写歌词](#写歌词)
  - [重音与大写字母](#重音与大写字母)
- [可复现性](#可复现性)
- [权重都落在哪儿](#权重都落在哪儿)
  - [INT8 构建](#int8-构建)
  - [将检查点放在其他磁盘](#将检查点放在其他磁盘)
  - [环境变量](#环境变量)
- [使用说明](#使用说明)
- [许可证](#许可证)

## 安装前需要准备什么

| 资源 | 要求 |
| --- | --- |
| Python | ComfyUI 使用的 Python 3.10 或更高版本 |
| 依赖 | `requests`、`PyYAML`、`tokenizers`、`numba`、`py3langid`、`scipy>=1.10`。插件使用 ComfyUI 自带的 Torch。 |
| 磁盘 | INT8 检查点占 **6.92 GB**。其他下载取决于工作流。 |
| 曲库 | 录音最多 8 GiB，播放缓存最多 128 MiB。 |

已在 Windows、ComfyUI 0.47.0 和 0.48.1、RTX 5090 上测试。auto 优先使用完整的原生支持，否则使用内置实现。主程序文件保持不变。

在 ComfyUI 0.47.0 上，内置引擎直接在设备上分配 KV 缓存。如果旧版节点包报错 `cannot import name 'KVCacheModel'`，请更新节点包，重启 ComfyUI，并保留 `backend=auto`。此错误发生在加载检查点之前。

尚未测定 Flash 的最低显存要求。检查点大小表示磁盘空间需求。旧版 ComfyUI 仍需提供兼容的模型管理、attention、prefetch 和 comfy_kitchen 接口。

## 安装

手动安装时，请在包含 `ComfyUI` 目录的文件夹中打开终端。也可以将[发布包](https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI/releases/latest)解压到 `ComfyUI/custom_nodes/`，跳过克隆步骤。

```bash
git clone https://github.com/pytraveler/ACE-Music-V1-Flash-ComfyUI.git ComfyUI/custom_nodes/ACE-Music-V1-Flash
```

选择以下一条命令安装依赖。**Windows 便携版**请使用自带的 Python。

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ACE-Music-V1-Flash\requirements.txt
```

常规安装请先激活 ComfyUI 的 Python 环境。

```bash
python -m pip install -r ComfyUI/custom_nodes/ACE-Music-V1-Flash/requirements.txt
```

重启 ComfyUI 并刷新浏览器。在 **Workflow > Browse Templates** 中打开 **1 - Generate a song**，点击 **Run**。插件会查找本地模型，缺少时自动下载，并将 FLAC 保存到 `ComfyUI/output/ACE-Flash/`。

**从 0.2.1 升级后**，请重启 ComfyUI 并刷新浏览器页面。生成的歌曲默认保存到本地曲库，可关闭 **Options > save_song**。要用 **Style**、**New words** 等功能编辑旧歌曲，请开启保存并重新运行原工作流。单独的音频文件缺少所需的音乐编码和生成计划。

## 示例工作流

也可以把 `example_workflows/` 中的 JSON 文件拖到画布上。点击下表中的标题可跳转至对应的节点说明。

| 编号 | 模板 | 用途 | 所需资源 |
| --- | --- | --- | --- |
| 1 | [Generate a song](#ace-flash-generate-song) | 演唱歌词并保存 FLAC | Flash INT8 |
| 2 | [Write and sing](#ace-flash-write-song) | 根据一句话写歌并演唱 | Flash 和 GGUF 写歌模型 |
| 3 | [Choose a score](#ace-flash-plan-batch) | 先选乐谱再生成音频 | Flash |
| 4 | [Sing a MIDI file](#ace-flash-load-midi) | 为现有旋律编曲 | Flash 和 MIDI 或卡拉 OK 文件 |
| 5 | [Cover a song](#ace-flash-transcribe) | 翻唱录音 | 录音、Flash、SheetSage2、Qwen3-ASR 和 GGUF |
| 6 | [Isolate vocals](#ace-flash-vocals-only) | 分离人声 | 录音和 Mel-Band RoFormer |
| 7 | [Stream with acemusic](#ace-flash-service) | 边生成边试听 | 本地 `acemusic` 服务及其权重 |
| 8 | [Edit a song](#ace-flash-edit-track) | 修改歌曲片段 | Flash，部分操作需要辅助模型 |
| 9 | [Try a Flash LoRA](#ace-flash-lora) | 试用适配器 | Flash，可选本地 LoRA |
| 10 | [Instrumental](#ace-flash-generate-song) | 生成纯音乐 | Flash |
| 11 | [Long song](#ace-flash-generate-song) | 生成带重复副歌的长歌 | Flash |
| 12 | [Save a song](#ace-flash-save-song) | 一起保存音频、乐谱、歌词和生成参数 | Flash |
| 13 | [Import audio](#ace-flash-import-audio) | 为 Edit Track 准备录音 | Flash + SheetSage2 |
| 14 | [Audio enhancer](#ace-flash-audio-enhancer) | 以相同响度对比滤波前后的片段 | 音频，可选 Hissyfilter |

## 节点

### ACE Flash Generate Song

在 `caption` 中描述风格、乐器、语言、速度和音色。在 `lyrics` 中按段落标签填写歌词，纯音乐请留空。用 `duration` 限制时长，更换 `seed` 可尝试不同的演唱。

| 输出 | 连接方式 |
| --- | --- |
| `audio` | **Preview Audio** 试听或 **Save Audio** 保存 48 kHz 立体声混音 |
| `score_abc` | 连接 **Preview as Text** 查看乐谱，或连接另一个生成节点复用乐谱 |
| `generation_info` | 连接 **ACE Flash Generation Info** 提取 JSON 中的参数 |

#### 歌曲编辑器

在 Generate Song、Plan 或 Plan Batch 上点击 **Edit song** 可分段或整篇编辑描述和歌词。**Text on node** 显示输入框。已连线的输入请在上游节点编辑。支持撤销、重做和 Ctrl+Enter 应用。本地检查点提供歌词分词预览，计数不含提示词模板。

在 **Examples** 中试用预设描述，点击箭头恢复原文。用 **+ Section** 添加主歌或副歌。**Apply** 将草稿写入节点，**Cancel** 放弃修改。

![歌曲编辑器中的描述、四行主歌、两行副歌和歌词分词边界](docs/editor.jpg)

*这里的语言写在音色描述 `gentle female vocals in Russian` 中，所以 Language 一栏为空。**Caption text** 显示模型实际读取的描述。*

#### 乐谱编辑器

运行后在 Generate Song 或 Render Plan 上点击 **Edit score**。拖动音符或其边缘来改变音高、位置和时值。按住 Ctrl 点击选择音符，Ctrl+C 复制，点击目标小节后 Ctrl+V 粘贴。可用节拍器试听，也可查看五线谱和 ABC。**Save ABC**、**Save as MIDI** 和 **Save PNG** 可导出草稿。**Apply** 将修改写入工作流，重新运行会生成整首歌。试听使用本地乐器，音节位置仅供参考。

**Save PNG** 可下载白底黑色五线谱。长乐谱会先下载第一页，在按钮旁选择其他页码后再次点击 **Save PNG**。

钢琴卷帘可选八分三连音（**Eighth triplets**）、十六分三连音（**Sixteenth triplets**）或 **Swing 2:1**。摇摆节奏中每对八分音符的前一个时值是后一个的两倍。切换网格时已有音符的位置保持不变，编辑器会按需细分 ABC 草稿的时间单位。**Load MIDI** 和 **Save as MIDI** 可保留精确的三连音和 2:1 摇摆节奏。其他摇摆比例或自由演奏可能会被量化。如果其他软件无法读取扩展的 ABC 网格，请使用 MIDI。Edit Track 保留原录音的网格。

![钢琴卷帘中的人声音节和和弦，副歌从第七小节开始](docs/score.jpg)

*乐谱共 18 小节，约 43 秒，自动时长上限为 42 秒。渲染前请查看右上角能放下多少行歌词。*

更换种子会保留修改。更改描述、歌词或乐谱模式会暂停使用原修改。勾选 **Keep for new words** 可沿用，**Reset score** 可清除。手动粘贴的普通 ABC 可直接使用。编辑乐谱会同步 YAML 的速度、调性和拍号。**Options > transpose** 可在渲染时升降一个八度以内。

自动生成计划时，Flash 会读取输入或生成乐谱的初始速度、拍号和调性。例如 `M:6/8`、`Q:3/8=120`、`K:D minor` 表示每分钟 180 个四分音符，D 小调。钢琴卷帘支持的 ABC 语法范围不变。

### ACE Flash Audio Enhancer

![ACE Flash Audio Enhancer](docs/enhancer.jpg)

用 **14 - Audio enhancer** 处理已有录音。生成新歌时，连接 **Generate Song > Audio Enhancer > Save Song**。将 `generation_info` 直接从 Generate Song 接到 Save Song。曲库保留原始版本。

示例 14 的上方播放器通过 `audio` 播放完整的处理结果。下方播放器连接 `compare_ab`。将 `compare_start` 设为片段的起始秒数并运行工作流。先播放 8 秒原音，停顿半秒，再播放处理后的同一片段。接近结尾时取最后 8 秒，不足 8 秒则播放整段。只有对比试听会匹配响度。若想单独比较人声，请将 **Vocals Only** 接到 `audio` 输入。

- 建议从 `strength=0.70` 开始。CPU 滤波器减弱与 Flash 解码器 25 Hz 网格有关的周期性杂音。
- 将 `hissyfilter` 设为大于零时，先运行 [Hissyfilter](https://huggingface.co/mcnameface/ACE-Music-v1-Flash-hissyfilter)。作者标注仅供研究和学习。首次使用会将 `hissyfilter.safetensors`（0.95 MB）下载到 `models/ace_music_flash` 并校验 SHA-256。连接 Options 设置 `device` 或 `download=off`。[权重许可](NOTICE.md)。
- 需要进一步处理人声时，把同一混音的 **Vocals Only** 输出接到 `vocals`。如果辅音或镲片变闷，请降低 `strength`。

两项设为零时直接输出原音频。该功能仍在实验阶段，可能残留噪声。

### ACE Flash Save Song

![ACE Flash Save Song 已启用 ABC 乐谱、MIDI、歌词和 JSON 导出](docs/save.jpg)

在 **12 - Save a song** 中，连接同一个 Generate Song 节点的 `audio` 和 `generation_info`。使用默认的 `filename_prefix` 时，第一首保存为 `output/ACE-Flash/Song_00001.flac`。每个版本都有独立编号。四个开关分别控制是否在同一目录下用相同编号保存 ABC 乐谱（`.abc`）、MIDI（`.mid`）、歌词（`.txt`）和原始生成参数（`.json`）。

在 `audio_format` 中可选择无损 **flac**（默认）或 320 kbps 的 **mp3**。缺少数据的文件会跳过。如果乐谱中途截断，MIDI 可能只包含完整的小节组。连接 `score_abc` 或 `lyrics` 可替换导出的乐谱或歌词，原始 JSON 保持不变。此导出功能独立于 **Saved songs** 曲库。

默认开启 `protect_peaks`。如果采样值的绝对值超过 1，Save Song 会在编码前按相同比例降低两个声道的音量，使峰值达到 0.99。其他音频的音量保持不变。此功能无法恢复已削波的信号，解码 MP3 后峰值也可能改变。

### ACE Flash Write Song

在 **2 - Write and sing** 的 `idea` 中输入创意。把 `caption` 和 `lyrics` 接到 Generate Song 的同名输入。在 `instructions` 中补充要求，例如“两段短主歌”。写词和演唱各用一个种子。

![Write Song 根据雨夜电车的创意写一首俄语短歌](docs/writer.jpg)

可以选择 `auto` 或 30 种语言之一。`short`、`normal`、`long`、`very long` 的目标分别为 8、16、24、32 行歌词。实际长度因模型而异。开启 `instrumental` 时只生成音乐描述。

#### 模型列表

**Model list** 显示 Write Song 和 Transcribe 共用的 GGUF。点击 **Add a model**，填写 Hugging Face 仓库，然后点击 **Check it** 选择文件。要导入 YuE2 的目录，请点击 **Import JSON** 并选择 `writers.json` 副本。确认前可预览新增项，冲突项会跳过。ACE 的列表单独保存在 `ComfyUI/user/ace_music_flash/writers.json`。

在需要更改的节点中打开 **Model list**。**Use it** 只设置当前节点的 `model`，点击时不会下载模型。如果 `model` 已接线，请先断开。可按名称、文件或文件夹搜索，按可用状态筛选，并用星标收藏。勾选 **Search nested folders** 可搜索子目录，移动文件后点击 **Rescan folders**。分卷 GGUF 必须齐全。星标和状态不会写入工作流。

![GGUF 目录中的下载大小、已安装模型和 Import JSON 按钮](docs/catalog.jpg)

#### 复用现有模型

将带聊天模板的 GGUF 放入 `models/LLM/`。插件还会搜索 Ollama 和 Hugging Face 缓存。`auto` 优先查找本地 Qwen3.5-4B Q4_K_M，再查找列表中已安装的模型和其他兼容文件。都没有时会下载默认模型（2.74 GB，约 2.55 GiB）。

安装 `llama-cpp-python` 后可用 `keep_model_loaded` 保留写歌模型。否则插件使用独立的 llama.cpp 进程，首次使用时可下载运行程序。如果 Flash 也要使用同一张显卡，建议关闭此选项。

### ACE Flash Transcribe

**5 - Cover a song** 使用 [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) 权重，许可为 **CC BY-NC 4.0**，仅限非商业用途。在 Load Audio 中选择有权使用的录音，在 Generate Song 中描述新的编曲。Transcribe 传递乐谱、歌词和翻唱时长上限，批量输入时取第一首。也可单独运行检查结果。

`seconds` 默认采用原录音时长。如果编辑后的乐谱比录音长，Transcribe 会采用钢琴卷帘中的时长，额外增加 10% 和 2 秒作为尾奏，最多 600 秒。歌词时间仍对应原录音。若要自定义时长，请断开 `seconds → duration` 连线，在 Generate Song 中设置。

![使用 HeadBeats 和手动输入的歌词翻唱](docs/cover.jpg)

```text
[Load Audio] -> [Transcribe] -- score_abc --> [Generate Song]
                             -- lyrics ----->   lyrics
                             -- seconds ---->   duration
```

#### 乐谱与歌词

Transcribe 的 `score_model` 默认使用合并的 BF16 权重。选择 **SheetSage2 + MERT2 (FP32)** 可使用原始权重。`download=auto` 只下载缺少的文件（共 2.57 GiB）。离线使用时，将 [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) 的 `model.safetensors` 放入 `ComfyUI/models/SheetSage2/`，将 [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) 的同名文件放入 `ComfyUI/models/MERT2/`。FP32 占用更多显存，音符和节奏可能变化，仍可能出现速度错误或不完整的小节。乐谱编辑仅适用于原模型。

`score_model` 还提供两个基于 [SheetSage2 Refined](https://huggingface.co/anime-song/SheetSage2-Refined/tree/5e9c494941b8c0bb322d9f17f365a6f886d5e562) 的选项（约 2.76 GiB，CC BY-NC 4.0）。**SheetSage2 Refined + HeadBeats** 单独计算节拍和小节网格，保留 Refined 检测到的音符时间。量化后的乐谱可能不同。`model` 仍单独选择处理歌词的 GGUF。

两种模式都需要 PyTorch 和 torchaudio 2.8 或更高版本。HeadBeats 还需要 `numba>=0.60`。若设置 `download=off`，请将 `config.json`、`decoder.safetensors`、`bar_features.safetensors` 和 `sheetsage2/`、`heads/` 两个目录按原结构放入 `ComfyUI/models/audio_encoders/sheetsage2_refined/`。只有 HeadBeats 需要 `heads/beat-v7u.safetensors`。使用 `download=auto` 从 Refined 切换到 HeadBeats 时只需补下载该文件。

- **full** 保留旋律与和弦，**melody** 省略和弦。变速歌曲可选每分钟分析，窗口交界处可能出现不完整小节。缓存最近八次转录。
- **Edit lyrics** 和 **Edit score** 的修改与录音绑定，可分别重置。乐谱还与 mode 和 listen 绑定。已有歌词时可关闭 lyrics_auto_recognition，直接填入各段。仅有段落标签会生成纯音乐。
- 首次运行 Transcribe 或 Load MIDI 后，选择 **Edit lyrics → Clear lyrics → Apply** 可仅保留段落标签。若要让 lyrics 输出为空，请连同标签一起删除并点击 **Apply**。点击节点上的 **Reset lyrics**，下次运行时将恢复原始歌词。
- 示例默认使用 Qwen3-ASR。language 可填 **en**、**ru** 或 **ru,en**。请检查近音词。与 Write Song 共用的 GGUF 模型负责分行，开启 **second_hearing** 后还会比较 Whisper 的结果。修改 seed 会复用识别缓存。独立选项 **align_lyrics** 使用 ForcedAligner 对齐最终歌词，包括手动输入的歌词。line_timings 输出以秒为单位的 JSON，标记 uncertain 的行需核对。

#### 检查歌词

开启 `lyrics_auto_recognition` 并运行 **Transcribe**。所选的 GGUF 模型会额外检查一次输出歌词。如果已提供 `lyrics`，模型会将输入文本与识别结果进行比对。否则，它会检查识别出的歌词。建议单独保存。无需开启 Whisper 即可使用 **Review**。

![Review 窗口中的示例歌词和替换建议](docs/review.jpg)

点击 **Review** 并选择高亮的词。红色、黄色和蓝色分别表示模型认为该词有误的把握为高、中、低。模型也可能判断错误。每个词最多提供六个替换建议，模型认为最可能的排在前面。可以保留原词、选择建议或输入自己的版本。改动会显示为绿色，仅影响当前选中的位置。点击 **Apply** 将歌词保存到当前节点，并关联到本次录音。再次运行节点后，修改才会传给下游节点，并在启用 `align_lyrics` 时更新行时间。点击 **Cancel** 可放弃修改。

如果 `lyrics` 已连接其他节点，**Disconnect & Apply** 会先请求确认，再断开连线并保存编辑后的副本。上游文本保持不变。在 **Edit lyrics** 中手动修改后，请重新运行 Transcribe 刷新建议。

### ACE Flash Load ABC

![ACE Flash Load ABC 已加载八小节乐谱](docs/load_abc.jpg)

将 **Save Song** 或 **Save ABC** 导出的 UTF-8 `.abc` 文件拖入节点，点击 **Choose ABC file** 上传，或从 `ComfyUI/input` 中选择。把 `score_abc` 输出连接到 **Generate Song** 或 **Render Plan**。歌词需单独提供。Flash 使用双声部 ABC 格式，其他软件生成的 ABC 文件可能无法在钢琴卷帘中打开。

首次运行后点击 **Edit score** 即可编辑音符。**Apply** 把修改保存在工作流中，原文件保持不变。点击 **Reset score** 后，下次运行将恢复原始乐谱。文件内容变化时，节点会忽略之前的修改。

### ACE Flash Load MIDI

**4 - Sing a MIDI file** 将 Load MIDI 的两个输出接到 Generate Song。选择或拖入 .mid、.midi、.kar 或 .rmi 文件。可自动选择音轨或按编号指定。full 读取 Chords 音轨或推断和弦，melody 省略和弦。关闭 without_sections 可保留段落。运行 Load MIDI 后可以用 **Edit lyrics** 添加歌词。只有段落标签时会生成纯音乐。更换文件会停用原修改，更换模式或音轨会停用原乐谱修改。

```text
[Load MIDI] -- score_abc --> [Generate Song]
            -- lyrics ----->   lyrics
```

### ACE Flash Vocals Only

**6 - Isolate vocals** 使用 **Vocals Only** 从单声道或立体声中分离人声，保留批量大小、采样率、声道数和长度。Generate Song、Render Plan 和 Decode Latents 可通过 Options 的 **vocals_only** 分离人声。潜变量保留完整混音，把关闭 vocals_only 的 Options 接入 Decode Latents 即可恢复。

![人声分离结果](docs/vocals.jpg)

### ACE Flash Import Audio

打开 **13 - Import audio**。将 **Load Audio** 接入 **Import Audio**，再把 `audio` 输出接到 **Edit Track**。在 **style** 中填写语言和风格，例如 `Chinese pop`。通过 **Options** 选择后续编辑使用的 Flash 权重和采样参数。

- **Retake** 只需要录音。按小节编辑或修改音符时，请像示例一样将 **Transcribe** 接到 `score_abc`。
- 编辑人声时，请在首次运行前开启 **Transcribe** 的 `lyrics_auto_recognition`，或断开其 `lyrics` 输出并在 **Import Audio** 中输入原歌词。
- 如需先核对识别出的歌词，请单独运行 **Transcribe**。打开 **Review**，修正歌词并点击 **Apply**，然后再首次运行整个工作流。
- 点击 **Run**，再打开 **Edit track**。即使关闭了 `save_song`，录音和音乐编码也会存入 **Saved songs**。只有渲染模型编辑时才会生成音乐。

输入一段 1 至 600 秒的单声道或立体声录音。输出为 48 kHz 立体声，最后一帧不足 40 毫秒时用静音补齐。首次导入可能下载 Flash 权重和 HoppouAI 分词器。编辑时还可能需要 MS2 编码器。再次导入会复用已保存的编码。如果自动转录结果发生变化，节点会发出提示并保留原有歌词和乐谱。手动修改歌词、乐谱、风格或生成参数会停止导入。

将 **Transcribe** 直接连接到 **Import Audio**，即可按原录音的实际节拍显示网格。用同一录音重新运行整个工作流可以更新旧网格。如果已安装 ForcedAligner，**Edit Track** 首次打开导入的录音时会自动对齐歌词。对于较长的录音，已安装的 Qwen3-ASR 可帮助定位重复的歌词。若尚未安装对齐模型，可在 **Edit Track** 中开启 **align_lyrics** 下载。

### ACE Flash Edit Track

![首次渲染前的 Edit Track 节点及曲库入口](docs/edit.jpg)

#### 音轨窗口

[替换单词](#replace-word) | [替换歌词](#new-words) | [更换风格或人声](#style) | [已保存的歌曲](#已保存的歌曲)

1. 添加 **ACE Flash Edit Track**，在 **Saved songs** 中按歌词、描述、备注或种子搜索。点击箭头展开各个版本。双击录音可打开它并跳过已连接的生成器，重启 ComfyUI 后仍有效。要重新使用输入音频，在 Classic 中点击 **audio** 旁的方框，或在 Nodes 2.0 中开启 **use_audio**。使用音频输入运行 Edit Track 会保存一条最长十分钟的单声道或立体声录音。
2. 打开 **Edit track**，在波形上拖选片段，试听、循环或通过 **Export selected** 导出 PCM16 WAV。有乐谱时，点击段落即可选中，默认按小节吸附，按住 Alt 可按拍吸附，也可包含弱起。歌词时间是估计值。**align_lyrics** 使用 ForcedAligner 对齐已保存的歌词。未修改的无损文件可以匹配原曲。对于未知录音，可按秒选择片段。
3. 点击 **Cut** 剪切，或打开 **Audio…** 调整增益、静音、淡入、淡出和峰值归一化。修改直接写入节点。**Undo last edit** 撤销最后一项修改。**Render** 运行选中的节点并保存结果。时间均基于原曲，先按列表顺序调整音量，再剪切。
4. 切换 **As it was** 和 **Last render** 对比原曲与上次结果。**Reset track** 清空节点的编辑列表。在 **Saved songs** 中将鼠标悬停在录音上即可播放、添加备注或删除单个版本。删除原曲会同时删除它的所有版本。
5. 选好版本后点击 **Apply & Run**。如果音频输入已连接并启用，选择 **Turn off & Run** 会关闭输入并使用保存的原曲，连线仍保留。**Keep on & Run** 会检查上游音频，可能触发重新生成。如果歌曲已改变，节点会拒绝应用原曲的编辑。**Cancel** 返回编辑器，**Close** 只关闭窗口。

两种运行方式都会执行整个工作流和所有启用的输出节点。示例 **8** 和 **13** 使用 **Preview Audio**。要将编辑结果保存为 FLAC，请将 **Save Audio** 连接到 **Edit Track** 的输出。

点击 **Render** 后，用 **Loop start** 或 **Loop end** 循环试听上次渲染的最后一处编辑起点或终点前后最多八秒的音频。
播放时可在 **As it was** 与不同版本间切换。剪切后，播放器会按各版本的对应剪切点调整位置。
再次点击当前按钮即可停止。**Loop selected** 仍可循环播放手动选中的范围。

![音轨编辑与片段导出](docs/track.jpg)

#### 已保存的歌曲

Generate Song、Render Plan 和 Decode Latents 默认在 `ComfyUI/user/ace_music_flash/songs` 保存音频、歌词、乐谱与生成参数。可通过 **Options > save_song** 关闭自动保存。48 kHz 立体声每分钟约占 22 MiB。资料库达到 8 GiB 后停止写入。清除独立的 128 MiB 播放缓存不会删除录音。

点击 **Select** 可勾选单独的版本，或选中原曲及其全部编辑版本。更改搜索条件会清空选择。
如果搜索隐藏了部分版本，**Select all shown** 会跳过对应的原曲。确认 **Delete selected** 前请核对录音数量和音频大小。
若确认期间选中的原曲新增了版本，整个删除操作会取消。

![已保存的歌曲和各版本的波形](docs/songs.jpg)

**Save Audio** 保存的 FLAC 独立于曲库。删除歌曲和所有版本前，请先导出需要保留的录音。

#### 本地 Flash 编辑（实验性）

先运行一次 **8 - Edit a song**。打开 **Edit track**。使用 **New words** 时，取消波形选区后点击歌词行。使用 **Notes** 和 **Style** 时，开启 **Snap to grid**，关闭 **Include pickup** 和 **Snap to lyrics**，选择完整小节。操作按钮、**Seed**、**Takes** 和第二个 **Render** 按钮都在波形下方。除 **Replace word** 外，Flash 本地编辑工具需要保存了音乐编码和计划的完整混音。服务生成的歌曲请用 **Service**。

##### Replace word

**Replace word** 也适用于导入的录音。将 **Load Audio** 连接到 **Edit Track** 并运行一次，打开 **Edit track**，也可以从曲库打开录音。选择完整的一行演唱（0.8 至 15 秒），点击 **Replace word**。输入原句和新句，只替换一个词并保留至少一个相邻词。请用空格分词。**Style** 可填写语言和风格，例如 `Chinese pop`。建议在 **Nearby lyrics** 中粘贴上下文，其中原句应单独占一行，且只出现一次。

选择 **Follow score** 或 **Without score**，再点击 **Add edit** 和 **Render**。最多比较四个版本。如果前一个词受影响，请减小 **Lead-in**。Flash 使用最多 30 秒的上下文，只混入目标词附近的片段，保留原始时长、声道数和采样率。请试听相邻词。新版本支持继续替换单词和普通音频编辑。如果录音经过 **Import Audio**，Flash 会更新替换位置附近的音乐编码，新版本可继续用于 **Retake**。

首次使用可能会下载 HoppouAI 分词器和 MS2 编码器（共 1.73 GiB，存放在 `models/audio_encoders`）、Qwen3 ForcedAligner 和可选的 SheetSage2。将 **download** 设为 **off** 可仅使用本地文件。模型链接见 [NOTICE](NOTICE.md)。

如果词语的起止时间不确定，**Replace word** 和 **New words** 的短句修改会分离人声后重新定位，可能需要下载 Mel-Band RoFormer。如果仍无法定位，请在波形上选择更短的乐句并核对原歌词。**Check words** 表示语音识别未能确认替换，请通过 **As it was** 对比原唱后再使用该版本。

##### Retake 与 Notes

**Retake** 重新生成选区。**Notes** 打开钢琴卷帘，修改的音符和延音线应完整包含在选区内。

##### New words

打开 **13 - Import audio**，点击至少包含两个词的歌词行，在行首加一个短词。例如，将 `Come back tonight` 改为 `You come back tonight`。这个词需要在歌曲的其他位置唱过并出现在歌词中，原句前还要有人声停顿。此功能按空格区分词语。

保持勾选 **Reuse first word from this recording**，将 **Takes** 设为 2，点击 **Add edit** 和 **Render**。用 **As it was** 对比原唱，**Voice from** 显示人声的来源时间。插入的词保持原有时长，后面的音乐和歌词位置不变。搜索可能会下载 Mel-Band RoFormer、Qwen3-ASR 和 Qwen3-ForcedAligner。将 **download** 设为 **off** 时只使用本地文件。找不到合适的片段或取消勾选时，Flash 会重新演唱该句。

如果歌词时间不确定，请在波形上手动选中整句以及前面的停顿。

对于导入的歌曲，在一行内替换一至四个词，并至少保留一个相邻词，Flash 会保留修改片段前后的原唱。此方式适用于 0.8 至 15 秒的单行歌词，所需模型与 **Replace word** 相同。较大范围的修改会重新演唱整段选区。

如果歌词时间包含较长的前奏，编辑器会先根据人声核对起止时间。必要时请在波形上仅选中实际演唱的那一句。点击 **Render** 后，波形上会高亮显示所选版本实际修改的片段。

点击右侧歌词行，修改后点击任一 **Render**。按住 Shift 点击相邻行可扩大范围。保持行数和节奏。没有选区时，ForcedAligner 会在原唱中定位该句（可能需要下载 1.71 GiB）。手动选择时请在波形中选中整句，至少 0.8 秒。Alt 点击可选中有时间标记的词，**Clear** 恢复自动定位。即使关闭 **evaluate**，已安装的 Qwen3-ASR 也会检查最长 30 秒的片段。如果识别未能确认修改，请试听并尝试其他种子。

##### Style

**Style** 根据新描述生成参考版本。点击 **Add edit**，再点击 **Render** 替换选中的小节。**Vocals** 可沿用描述或指定女声、男声。**Vocal octave** 可单独将人声音符升高或降低一个八度。声音选择只是提示，请试听结果。可保留音符或沿用节奏并采用新旋律的音高。选择完整的命名段落可同时处理同名等长的重复段落。最多在选区内侧混合 40 毫秒，外部采样保持原样。

##### Go on、Break 和 Move

**Go on** 增加 1 至 120 秒，总长最多 600 秒。可添加带段落标签的歌词或留空。完整乐谱可以重复最后的乐句，结尾不对齐时不使用 ABC 续写。**Break** 在选区前插入 1 至 16 小节并用 Mel-Band RoFormer 减去人声，可能下载权重。**Move** 移动完整乐谱的整个段落和带标签的歌词，连接处使用 5 毫秒淡入淡出。

##### 比较版本

**Render** 后可比较 1 至 4 个版本。**Suggested** 根据接缝电平差及可用的评分推荐。启用 **evaluate** 可使用已安装的 SheetSage2 和 Qwen3-ASR 估计音符及歌词，语音片段最长 30 秒，评估不会下载模型。节奏、音高和发音可能偏移，也可能残留人声。试听后点击 **Use take as source**，下一次运行会跳过生成器并输出所选版本，可继续编辑。

播放时可切换版本。时间轴一致时，缩放、选区和循环播放都会保留。**Apply & Run** 会直接输出所选版本，即使 **Suggested** 标记在其他版本上。**Render** 会重新执行编辑列表。

![比较两个本地版本](docs/takes.jpg)

*在要保留的版本上点击 **Use take as source**。剪掉片段后，待处理的音频编辑会随新时间轴调整。*

### ACE Flash Service

只有 **ACE Flash Service** 会连接 [acemusic](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md)。请在运行 ComfyUI 的电脑上单独安装。测试所用的 BF16 语言模型、DiT 和解码器共占 10.55 GB，不含草稿模型。普通的 **Generate Song** 继续使用 ComfyUI 的 Flash 单文件权重，无需服务。

```bash
acemusic service start
acemusic ps
```

1. 也可以从官方应用启动服务。如果端口不是 23765，请在启动 ComfyUI 前设置 **ACE_FLASH_SERVICE_PORT**。节点只连接 127.0.0.1，会等待服务预热和其他任务完成。
2. 运行 **7 - Stream with acemusic**，点击 **Listen** 试听。最终混音会从当前播放位置继续。**Stop listening** 只停止播放。**Pause** 和 **Resume** 控制生成，暂停时仍占用 ComfyUI 队列。Interrupt 停止当前会话。**audio** 输出来自最终的 48 kHz 立体声 WAV。
3. 打开 **save_song** 可在本地保留音频和会话 ID。如果本地保存失败，节点仍会输出 **audio** 和会话 ID，**song_key** 为空，**generation_info** 中会显示警告。选择 **retake audio**，在 **Saved songs** 中双击服务生成的歌曲，设置 **seconds** 并更改种子。服务保留开头，按原设置重新生成后半段。实际切点见 **generation_info > fork > seconds**。最终响度可能不同。
4. 如需保留开头的乐谱，请启用 **abc** 生成原曲。先选 **retake score**，再选择原曲，在 **score_abc** 中保留原始头部和开头完整的小节。服务将重新生成全部音频。**cover** 根据原谱及新的描述、歌词和时长翻唱。无乐谱时，服务需要单独安装 SheetSage2。

在 **retake audio** 模式下，**retake_duration = 0** 沿用原曲设置。
使用 [acemusic 0.3.4 或更高版本](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/tag/v0.3.4)
时，若原曲生成时关闭了 **abc**，可以缩短或延长歌曲。例如 **seconds = 8** 和 **retake_duration = 32**
会保留开头八秒，整首歌的目标时长和上限均为 32 秒。歌曲可能提前结束。原有的 **duration** 仍用于 **generate** 和 **cover**。

![在 ComfyUI 中流式试听](docs/service.jpg)

请在两个资料库中保留原曲。删除本地副本不会删除服务中的歌曲。导入的录音和本地剪辑没有生成状态。节点不会上传音频。处理自己的录音时，可在 **generate** 模式下将 Transcribe 的乐谱接入 **score_abc**。

### ACE Flash LoRA

![Flash LoRA 默认关闭适配器，可分别设置 DiT 和 LM 强度](docs/lora.jpg)

**9 - Try a Flash LoRA** 默认关闭适配器。将 safetensors 放入 `models/loras/ace_music_flash`，在 Options 后按应用顺序连接最多四个 **ACE Flash LoRA**。实验性加载器接受与 `diffusion_model.*`、`lm.*` 线性层匹配的 `lora_A/B.weight` 或 `lora_down/up.weight` 对。强度为零会跳过该分支，生成信息中的 `applied_loras` 显示应用数量。Style 可继承原配、使用输入配置或关闭适配器。仅用合成适配器测试过。仍使用原版 Flash 48 kHz 解码器。

```text
[Options] -> [LoRA] -> [LoRA] -> [Generate Song]
```

### ACE Flash Options

请把 `options` 接到每个需要这些设置的节点。仅连接 Generate Song 时，Transcribe 和 Write Song 仍可下载模型。

![ACE Flash Options 使用 ACE midpoint 预设](docs/options.jpg)

点击 **ACE (midpoint)** 使用 16 步，点击 **Default (AB3)** 使用 15 步。两者都设置 `simple` 和 CFG 1。也可以直接更改这四个参数。如果其中有外部连线，请在上游节点设置参数。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `checkpoint`, `download` | `auto` | 查找兼容检查点。`download=off` 时只使用本地文件。 |
| `backend` | `auto` | 优先使用兼容的 `native` 实现，否则使用 `bundled`。 |
| `score_mode` | `auto` | 使用传入的 ABC 或生成乐谱。`provided` 要求提供 ABC，`none` 忽略 ABC。 |
| `steps`, `cfg` | `15`, `1.0` | DiT 采样步数与引导强度。 |
| `sampler`, `scheduler` | `ab3`, `simple` | 选择 `midpoint`、`simple` 和 16 步即可使用 ACE Music v0.3.2 的采样器设置（调用模型 32 次）。还可选择 `euler`、`heun`、`dpmpp_2m` 和 `normal`、`beta` 调度。比较时请保持计划和采样种子不变。 |
| `sampler_seed` | `-1` | 跟随 `seed` 或指定独立的采样种子。 |
| `loop_depth`, `max_abc_tokens` | `2`, `8192` | 模型循环深度和 ABC 令牌上限。 |
| `transpose` | `0` | 两个声部、和弦和调性一起移调，范围为 −12 至 +12 个半音。 |
| `vocals_only` | `false` | 解码后分离人声。 |
| `save_song` | `true` | 保存本地副本，供 Edit Track 使用。 |
| `dit_caption` | `plan` | 选择最终音频渲染使用的描述。如果规划器改写了人声或制作要求，选择 `input` 可使用原始描述。生成音乐令牌时仍使用原计划。`input` 需要 `auto` 或 `bundled` 后端。 |

计划（`plan_`）、乐谱（`abc_`）和音乐编码（`music_`）阶段各有独立的 `temperature`、`top_k`、`top_p`、`repetition_penalty` 和 `penalty_window`。建议一次只调整一组。

### ACE Flash Generation Info

接入 `generation_info`，即可把 JSON 拆成独立输出。`text` 保留完整报告。两次生成听起来不同时，可比较 `backend_used`、`model_name` 和 `effective_caption`。

![Generation Info 的九个输出，包括两个种子、ABC 和 YAML](docs/info.jpg)

### 分阶段节点

```text
[Plan] ----------------------------> [Render Plan] -> audio
[Plan Batch] -> [Select Plan] -----> [Render Plan] -> latents -> [Decode Latents]
```

**ACE Music Flash/Advanced** 中的节点可分阶段运行。在 **3 - Choose a score** 中可以先比较多份乐谱，再选择一份渲染。

#### ACE Flash Plan

生成新的 ABC 乐谱和 YAML 计划。可单独运行。

内置渲染器（`bundled`）使用计划中的第一个演唱语言代码。如果语言缺失或未知，
`py3langid` 会忽略段落标签，在本地根据歌词识别语言。手动更新后，请用 ComfyUI
的 Python 安装 `requirements.txt` 中的依赖。如果未安装分类器，未指定语言时仍使用英语。
纯音乐使用 `zxx`。

#### ACE Flash Plan Batch

使用连续种子生成 1 至 16 个计划，默认 3 个。

#### ACE Flash Select Plan

`index` 从 0 开始。将 `plan` 接入 Render Plan 前可以先检查 `score_abc` 和 `plan_yaml`。

#### ACE Flash Render Plan

渲染所选计划，也可替换 ABC 或 YAML。输出 `audio`、`latents` 和 `generation_info`。

#### ACE Flash Decode Latents

再次解码已有的 Flash 潜变量。分离人声后可以恢复完整混音，无需重新采样。

## 歌曲长度

Generate Song、Plan 和 Plan Batch 支持两种 `duration_mode`。默认模式 `maximum` 下，`duration` 是时长上限，默认为 30 秒。手动设置范围为 0.08 至 600 秒。音乐可能提前结束。

要生成恰好两分钟的纯音乐，请留空 `lyrics`，选择 `fixed` 并设置 `duration=120`。Flash 会生成指定时长的音乐，时长四舍五入到最接近的 0.04 秒。最后一句可能被截断。固定模式要求时长为正数，后端选择 `auto` 或 `bundled`。`auto` 会使用内置引擎。

设置 `duration=0` 后，如果传入的 ABC 含有可读取的小节、拍号和速度，插件会估算谱长并加 4 秒。否则按 12 秒加每行非空歌词 5 秒计算，至少 30 秒。六行歌词对应 42 秒。如果结尾被截断，请提高上限。

## 写歌词

按照演唱的断句分行，用标签标出主歌和副歌。需要重复副歌时，请在相应位置再次写出歌词。

```text
[Verse]
雨落在电车线上
一直唱到天亮

[Chorus]
窗里还有一盏灯
陪我坐车去春天
```

歌词留空或只填段落标签时会生成纯音乐。描述和歌词连同格式最多 4096 个字符。DiT 还有独立限制，描述最多 512 个令牌，歌词最多 2048 个令牌，均包含元数据。编辑器预览只计算歌词。

### 重音与大写字母

点击字母可切换大小写。短线标示 DiT 的分词边界。大小写可能改变分词方式，无法直接指定重音。建议先生成一小段试听。

## 可复现性

运行后可用 **Copy ABC**、**Copy YAML**、`.abc` 和 `.json`。复现时请使用相同的检查点、后端、适配器、描述、歌词、时长和两个种子。同时传入 `score_abc` 和 `plan_yaml`，把种子控制设为 `fixed`。软硬件差异可能影响结果。

YAML 中非空的 `caption` 决定最终音色。要为已有旋律重新编曲，请传入带速度的 ABC 并留空 YAML。模型将创建新计划并同步乐谱中的速度、调性和以四分音符为一拍的拍号。

## 权重都落在哪儿

### INT8 构建

普通生成只需 [Comfy-Org INT8](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/tree/main/checkpoints)（6.92 GB）。`auto` 优先选择标准 INT8 文件，其次选择其他兼容的本地文件。仅在未找到时下载 INT8。

将 **ACE Flash Options** 连接到 **Generate Song** 或 **Plan**，在 **checkpoint** 中选择 **INT8** 或 [supermind 转换的 **BF16**](https://huggingface.co/supermind/ACE-Music-V1-Flash-BF16-comfyui/tree/bac6d539d2adf88d6659a4649b078525dc561bb6)（10.65 GB）。优先使用本地文件，包括重命名的文件。如果有多个匹配文件且没有标准文件名，请指定文件名。`download=auto` 会在首次运行时下载缺少的权重并校验 SHA-256。`download=off` 或指定文件名时只使用本地文件。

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

其他文件只供相应工具使用。[可选模型列表](NOTICE.md#optional-downloads)列出了下载大小、文件名和许可。

### 将检查点放在其他磁盘

手动安装时可将 `ace_music_v1_flash_int8_convrot.safetensors` 放入 `ComfyUI/models/checkpoints/`。如果模型已在其他磁盘，可保留原文件并任选以下方式。

- 在 `models/checkpoints/` 下创建文件符号链接，链接名以 `.safetensors` 结尾。
- 在 `models/checkpoints/` 下创建目录符号链接或 Windows 目录联接（junction）。例如，若 `models/checkpoints/Flash` 指向 `D:\Music\Models`，请在 **Options > checkpoint** 中选择 `Flash\ace_music_v1_flash_int8_convrot.safetensors`。
- 在 `extra_model_paths.yaml` 的 `checkpoints` 项下配置外部目录并重启 ComfyUI。

请选择 ComfyUI 列表中的相对路径。绝对路径和 `..` 均不可用。`checkpoint=auto` 优先查找标准文件名，再查找其他兼容的 Flash 检查点。手动选择的文件必须存在。要离线检查安装，请给每个需要模型的节点连接 **Options** 并设置 `download=off`。

如果链接失效，请检查磁盘是否可用以及目标文件是否存在。若目标文件或临时文件 `.part` 是符号链接，下载器将拒绝写入。若出现 `Invalid or incomplete ACE Music V1 Flash checkpoint`，请确认目标文件是完整的 Flash 检查点。符号链接和普通文件采用相同的内容检查。

### 环境变量

| 变量 | 作用 |
| --- | --- |
| `ACE_FLASH_MODELS_ROOT` | 添加 GGUF 搜索根目录。若目录存在，辅助模型只在其中查找。Flash 仍使用 ComfyUI 的检查点目录。 |
| `ACE_FLASH_OLLAMA_MODELS` | Ollama 模型目录。 |
| `ACE_FLASH_LLAMA_BIN` | llama.cpp 可执行文件路径，也可以写入 `user/ace_music_flash/llama_bin.txt`。 |
| `ACE_FLASH_SERVICE_PORT` | 本机 `acemusic` 端口，默认为 `23765`。 |
| `ACE_FLASH_CONSOLE_PROGRESS=0` | 隐藏额外的控制台进度条。 |
| `ACE_FLASH_ALLOW_REMOTE_EDITS=1` | 允许远程修改目录和操作文件。共享服务器请勿设置。 |

## 使用说明

新示例使用 Save Audio (Advanced)，旧版可换成 Save Audio。辅助模型使用 ComfyUI 的 PyTorch、torchaudio 和 safetensors。**low_vram** 降低语音识别和对齐的显存需求。**device** 和 **keep_model_loaded** 控制辅助模型。离线时请给每个相关节点连接 download=off 的 Options。[下载大小、目录和许可](NOTICE.md#optional-downloads)。普通 Flash 生成无需这些辅助权重。

如果更新后编辑按钮消失，请重启 ComfyUI 服务端并刷新页面。服务连接出错时，请在运行 ComfyUI 的电脑上检查 `acemusic ps`。

## 许可证

节点包采用 [GNU GPL v3](LICENSE)。[ACE Music](https://acemusic.ai) 权重遵循单独的[社区许可证](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)。代码来源、第三方许可和辅助模型条款请参阅 [NOTICE](NOTICE.md)。
