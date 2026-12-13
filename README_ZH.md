# ACE Music Flash for ComfyUI

使用 [ACE Music](https://acemusic.ai) 在本地生成 48 kHz 立体声音乐。[English](README.md) / [Русский](README_RU.md)

将本目录放到 ComfyUI/custom_nodes，使用 ComfyUI 自带的 Torch 和 requirements.txt 列出的依赖，然后重启。打开 **1 - Generate a song**，填写 caption 和 lyrics，点击 Run。纯音乐请留空歌词。FLAC 文件保存在 output/ACE-Flash。

**Generate Song** 先在 checkpoints 目录中查找兼容模型，支持 extra_model_paths.yaml。首次运行时如果缺少模型，会自动下载 [INT8 检查点](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/tree/main/checkpoints)（6.92 GB）并验证 SHA-256。也可手动将 ace_music_v1_flash_int8_convrot.safetensors 放入 models/checkpoints。离线运行请给相关节点连接 **Options** 并设为 download=off。已在 Windows、ComfyUI 0.48.1、RTX 5090 上测试。auto 优先使用完整的原生支持，否则使用内置实现。主程序文件保持不变。

**2 - Write and sing** 将 **Write Song** 接到 **Generate Song**。可用 Model list 管理 GGUF 模型，配置保存在 user/ace_music_flash/writers.json。使用 Import JSON 可以预览并合并 writers.json 的副本，跳过冲突项。支持 models/LLM、Ollama、Hugging Face 缓存。首次使用时可下载写歌模型和 llama.cpp 运行程序。安装 llama-cpp-python 后可以保留模型。

**Plan** 生成 ABC 乐谱和 YAML 计划。**3 - Choose a score** 使用 **Plan Batch**、**Select Plan**（从 0 开始）和 **Render Plan**。**Decode Latents** 再次解码，**Generation Info** 解析参数。可以复制 ABC、YAML 或下载 .abc 和 .json 文件。复现时保留两个文本、描述、歌词、时长和种子。YAML 中的 caption 优先。duration 为时长上限，最多 600 秒，0 表示估算。sampler_seed=-1 使用主种子。

## 编辑歌曲与乐谱

在 Generate Song、Plan 或 Plan Batch 上点击 **Edit song** 可分段或整篇编辑描述和歌词。**Text on node** 显示输入框。已连线的输入请在上游节点编辑。支持撤销、重做和 Ctrl+Enter 应用。本地检查点提供歌词分词预览，计数不含提示词模板。

运行后在 Generate Song 或 Render Plan 上点击 **Edit score**。拖动音符或其边缘来改变音高、位置和时值。按住 Ctrl 点击选择音符，Ctrl+C 复制，点击目标小节后 Ctrl+V 粘贴。可用节拍器试听，也可查看五线谱和 ABC。**Save ABC** 和 **Save as MIDI** 导出草稿。**Apply** 将修改写入工作流，重新运行会生成整首歌。试听使用本地乐器，音节位置仅供参考。

更换种子会保留修改。更改描述、歌词或乐谱模式会暂停使用原修改。勾选 **Keep for new words** 可沿用，**Reset score** 可清除。手动粘贴的普通 ABC 可直接使用。编辑乐谱会同步 YAML 的速度、调性和拍号。**Options > transpose** 可在渲染时升降一个八度以内。

**4 - Sing a MIDI file** 将 Load MIDI 的两个输出接到 Generate Song。选择或拖入 .mid、.midi、.kar 或 .rmi 文件。可自动选择音轨或按编号指定。full 读取 Chords 音轨或推断和弦，melody 省略和弦。关闭 without_sections 可保留段落。运行 Load MIDI 后可以用 **Edit lyrics** 添加歌词。只有段落标签时会生成纯音乐。更换文件会停用原修改，更换模式或音轨会停用原乐谱修改。

## 翻唱与人声

**5 - Cover a song** 使用 [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) 权重，许可为 **CC BY-NC 4.0**，仅限非商业用途。在 Load Audio 中选择有权使用的录音，在 Generate Song 中描述新的编曲。Transcribe 传递乐谱、歌词和原录音时长上限，批量输入时取第一首。也可单独运行检查结果。传入带速度的 ABC 并留空 YAML 时，自动计划会同步速度、调性和以四分音符为一拍的拍号。

Transcribe 的 `score_model` 默认使用合并的 BF16 权重。选择 **SheetSage2 + MERT2 (FP32)** 可使用原始权重。`download=auto` 只下载缺少的文件（共 2.57 GiB）。离线使用时，将 [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) 的 `model.safetensors` 放入 `ComfyUI/models/SheetSage2/`，将 [MERT-v2-FullSong](https://huggingface.co/m-a-p/MERT-v2-FullSong) 的同名文件放入 `ComfyUI/models/MERT2/`。FP32 占用更多显存，音符和节奏可能变化，仍可能出现速度错误或不完整的小节。乐谱编辑仅适用于原模型。

- **full** 保留旋律与和弦，**melody** 省略和弦。变速歌曲可选每分钟分析，窗口交界处可能出现不完整小节。缓存最近八次转录。
- **Edit lyrics** 和 **Edit score** 的修改与录音绑定，可分别重置。乐谱还与 mode 和 listen 绑定。已有歌词时可关闭 lyrics_auto_recognition，直接填入各段。仅有段落标签会生成纯音乐。
- 示例默认使用 Qwen3-ASR。language 可填 **en**、**ru** 或 **ru,en**。请检查近音词。与 Write Song 共用的 GGUF 模型负责分行，开启 **second_hearing** 后还会比较 Whisper 的结果。修改 seed 会复用识别缓存。独立选项 **align_lyrics** 使用 ForcedAligner 对齐最终歌词，包括手动输入的歌词。line_timings 输出以秒为单位的 JSON，标记 uncertain 的行需核对。

![运行后的英文翻唱工作流](docs/cover.jpg)

**6 - Isolate vocals** 使用 **Vocals Only** 从单声道或立体声中分离人声，保留批量大小、采样率、声道数和长度。Generate Song、Render Plan 和 Decode Latents 可通过 Options 的 **vocals_only** 分离人声。潜变量保留完整混音，把关闭 vocals_only 的 Options 接入 Decode Latents 即可恢复。

![人声分离结果](docs/vocals.jpg)

新示例使用 Save Audio (Advanced)，旧版可换成 Save Audio。辅助模型使用 ComfyUI 的 PyTorch、torchaudio 和 safetensors。**low_vram** 降低语音识别和对齐的显存需求。**device** 和 **keep_model_loaded** 控制辅助模型。离线时请给每个相关节点连接 download=off 的 Options。[下载大小、目录和许可](NOTICE.md#optional-downloads)。普通 Flash 生成无需这些辅助权重。

环境变量见 [英文说明](README.md)。请参阅[代码来源](NOTICE.md)和[模型许可证](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)。
