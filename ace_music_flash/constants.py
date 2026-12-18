"""Widget defaults shared by direct generation and staged workflows."""

import sys

PACK = "ACE-Music-V1-Flash"
CATEGORY = "ACE Music Flash"
ADVANCED_CATEGORY = CATEGORY + "/Advanced"
MAX_SEED = 2 ** 53 - 1
REVISION = "7ab6aa1b07c516cc8fdd8fad32b1dce1a91c3c99"
TRANSPOSE_LIMIT = 12
STAGES = {
    "plan": (1.0, 30, 0.9, 1.0, 0),
    "abc": (0.7, 30, 0.9, 1.005, 100),
    "music": (1.0, 100, 0.95, 1.2, 50),
}
FIELDS = {
    "temperature": ("FLOAT", 0.05, 2.0, 0.05),
    "top_k": ("INT", 1, 1000, 1),
    "top_p": ("FLOAT", 0.01, 1.0, 0.01),
    "repetition_penalty": ("FLOAT", 1.0, 2.0, 0.005),
    "penalty_window": ("INT", 0, 100, 1),
}
SAMPLERS = ("ab3", "euler", "heun", "dpmpp_2m", "midpoint")
SCHEDULERS = ("simple", "normal", "beta")
DEFAULTS = dict(checkpoint="auto", backend="auto", score_mode="auto", steps=15, cfg=1.0,
                sampler_seed=-1, download="auto", loop_depth=2, max_abc_tokens=8192,
                sampler="ab3", scheduler="simple", transpose=0, vocals_only=False,
                device="auto", low_vram=False, keep_model_loaded=False, save_song=True, dit_caption="plan")
for stage, values in STAGES.items():
    DEFAULTS.update({f"{stage}_{key}": val for key, val in zip(FIELDS, values)})


def install_command(package):
    return f'"{sys.executable}" -m pip install {package}'

MODELS_SUBDIR = "ace_music_flash"
MAX_SECONDS = 600
WRITER_REPO = "unsloth/Qwen3.5-4B-GGUF"
WRITER_SUBDIR = "LLM"
WRITER_NAME = "Qwen3.5-4B-Q4_K_M.gguf"
WRITER_PATH = WRITER_NAME
WRITER_BYTES = 2740937888
WRITER_AUTO = "auto"
LANGUAGE_CHOICES = (
    "auto", "English", "Russian", "Chinese", "Japanese", "Korean",
    "Spanish", "French", "German", "Italian", "Portuguese",
    "Thai", "Vietnamese", "Indonesian", "Swedish", "Polish",
    "Malay", "Ukrainian", "Romanian", "Tagalog", "Hungarian",
    "Turkish", "Danish", "Czech", "Hindi", "Dutch",
    "Serbian", "Afrikaans", "Bulgarian", "Norwegian", "Greek",
)

WRITER_LENGTH_LINES = {
    "short": 8,
    "normal": 16,
    "long": 24,
    "very long": 32,
}
WRITER_LENGTH_CHOICES = tuple(WRITER_LENGTH_LINES)
WRITER_LENGTH_DEFAULT = "normal"

WRITER_LINES = WRITER_LENGTH_LINES[WRITER_LENGTH_DEFAULT]
WRITER_MIN_LINES = 2
WRITER_MAX_LINES = 40
WRITER_MAX_NEW_TOKENS = 900
WRITER_CONTEXT_MARGIN = 512

WRITER_TEMPERATURE = 0.9
WRITER_TOP_P = 0.95
WRITER_TOP_K = 40
WRITER_REPETITION_PENALTY = 1.05
DEFAULT_IDEA = "a quiet song about coming home in winter, female voice"

def length_lines(choice):
    return WRITER_LENGTH_LINES.get(str(choice or "").strip().lower(), WRITER_LINES)


def auto_seconds(lyrics):
    from .planning import duration_limit

    return duration_limit(0, lyrics, "")[0]

OPTIONS_TYPE = "ACE_FLASH_OPTIONS"
CAPTURE_MODE = "thread_local"
WEIGHTS_NAME = "model.safetensors"
CONFIG_NAME = "config.json"
REPACK_REPO = "Comfy-Org/YuE2"
AUDIO_ENCODERS_SUBDIR = "audio_encoders"
SHEET_REPO = "m-a-p/SheetSage2"
MERT_REPO = "m-a-p/MERT-v2-FullSong"
REFINED = "SheetSage2 Refined"
HEADBEATS = "SheetSage2 Refined + HeadBeats"
SCORE_MODELS = ("SheetSage2 (BF16)", "SheetSage2 + MERT2 (FP32)", REFINED, HEADBEATS)
SHEET_PARTS = ((SHEET_REPO, "SheetSage2"), (MERT_REPO, "MERT2"))
SHEETSAGE_NAME = "sheetsage2_bf16.safetensors"
SHEETSAGE_PATH = AUDIO_ENCODERS_SUBDIR + "/" + SHEETSAGE_NAME
SHEETSAGE_BYTES = 1386868122
SHEETSAGE_MARKERS = ("encoder.feature_extractor.mel_mean", "decoder.layernorm_embedding.weight",
                     "layer_weight")


ASR_REPO = "Qwen/Qwen3-ASR-1.7B-hf"
ASR_DIRNAME = "Qwen3-ASR-1.7B"
ASR_TOKENIZER_NAME = "tokenizer.json"
ASR_FILES = (WEIGHTS_NAME, ASR_TOKENIZER_NAME, CONFIG_NAME)
ASR_BYTES = 4076193080
ASR_MARKER = "model.multi_modal_projector.linear_2.weight"
ASR_MARKER_SHAPE = [2048, 1024]


WHISPER_REPO = "openai/whisper-large-v3-turbo"
WHISPER_DIRNAME = "whisper-large-v3-turbo"
WHISPER_TOKENIZER_NAME = "tokenizer.json"
WHISPER_GENERATION_NAME = "generation_config.json"
WHISPER_FILES = (WEIGHTS_NAME, WHISPER_TOKENIZER_NAME, WHISPER_GENERATION_NAME)
WHISPER_BYTES = 1617824864


ALIGNER_REPO = "Qwen/Qwen3-ForcedAligner-0.6B"
ALIGNER_DIRNAME = "Qwen3-ForcedAligner-0.6B"
ALIGNER_FILES = (WEIGHTS_NAME, CONFIG_NAME)
ALIGNER_BYTES = 1835544544
ALIGNER_KIND = "qwen3_forced_aligner"


VOCALS_REPO = "KimberleyJSN/melbandroformer"
VOCALS_REVISION = "ac9b0614ab3cd7f77219e18ba494dfd93956c348"
VOCALS_NAME = "MelBandRoformer.ckpt"
VOCALS_BYTES = 913106900
VOCALS_MARKERS = ("band_split.to_features.0.0.gamma", "mask_estimators.0.to_freqs.0.0.0.weight",
                  "layers.0.0.layers.0.0.to_gates.weight")

WORD_TOKENIZER = ("HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer", "flash-audiotok-v1.safetensors")
WORD_ENCODER = ("mcnameface/ACE-Music-v1-Flash-MS2-Latent-Encoder", "ms2_latent_encoder.safetensors")
AUX_REVISIONS = {
    WORD_TOKENIZER[0]: "55b6fe2c7d22bd53b02761a1d8e0c7f101250a30",
    WORD_ENCODER[0]: "5e03a95288047135273a99d13d5a33166d8d32f8",
    SHEET_REPO: "fc5537d158e6045d5f45b3410c831fce638ca4c1",
    MERT_REPO: "ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683",
    REPACK_REPO: "2f76ca75e6ee094169de899cc7fc99d6887e2196",
    ASR_REPO: "bcd2b5b7f32b480ab5790554cfa8347f246a14f3",
    WHISPER_REPO: "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    ALIGNER_REPO: "c7cbfc2048c462b0d63a45797104fc9db3ad62b7",
    VOCALS_REPO: VOCALS_REVISION,
}
AUX_DIGESTS = {
    WORD_TOKENIZER: "7b5db1eab8f9ce013c2a2e3c4ca09b15a4a78aad938dd3b0ddd45ee960b8c113",
    WORD_ENCODER: "24715a118e6179ac0cab85a953ea93108e142b6154a09f37158f3c6d0505a200",
    (SHEET_REPO, WEIGHTS_NAME): "b235f68091a5f5b644000f2b5acb57d1e70432aca2b34ab1b9cf27236e1f4274",
    (MERT_REPO, WEIGHTS_NAME): "e6dd2ab187d6dd62b6521cd7d8f932e237acf0c5757745a7232082e28391350d",
    (REPACK_REPO, SHEETSAGE_PATH): "5fd960ce3df281e3f3a889d174584d88f96247711480cf96377b12d7e8b6adc5",
    (ASR_REPO, WEIGHTS_NAME): "2db53c7d81bd9b8cbc6a074e89be2c968a0d373fb4ee68bb1b1e14f7042dfee1",
    (ASR_REPO, ASR_TOKENIZER_NAME): "fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05",
    (WHISPER_REPO, WEIGHTS_NAME): "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1",
    (ALIGNER_REPO, WEIGHTS_NAME): "47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7",
    (VOCALS_REPO, VOCALS_NAME): "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e",
}
