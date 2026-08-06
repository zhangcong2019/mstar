from mstar.model.bagel.bagel_model import BagelModel
from mstar.model.base import Model
from mstar.model.cosmos3.cosmos3_model import Cosmos3Model
from mstar.model.higgs_audio.higgs_audio_model import HiggsAudioModel
from mstar.model.orpheus.orpheus_model import OrpheusModel
from mstar.model.pi05.pi05_model import Pi05Model
from mstar.model.qwen3_omni.qwen3_omni_model import Qwen3OmniModel
from mstar.model.qwen3_tts.qwen3_tts_model import Qwen3TTSModel
from mstar.model.vjepa2.vjepa2_model import VJepa2ACModel, VJepa2Model
from mstar.model.whisper.whisper_model import WhisperModel

MODEL_REGISTRY: dict[str, type[Model]] = {
    "bagel": BagelModel,
    "cosmos3": Cosmos3Model,
    "cosmos3_droid": Cosmos3Model,
    "cosmos3_super": Cosmos3Model,
    "higgs_audio": HiggsAudioModel,
    "orpheus": OrpheusModel,
    "pi05": Pi05Model,
    "qwen3_omni": Qwen3OmniModel,
    "qwen3_tts": Qwen3TTSModel,
    "vjepa2": VJepa2Model,
    "vjepa2_ac": VJepa2ACModel,
    "whisper_large": WhisperModel,
}
"""Name -> model class lookup.

Model classes are imported **lazily**, on first lookup of their name. Eagerly
importing all of them here meant serving any one model dragged in every other
model's dependency stack, and a hard dependency of one family became a hard
dependency of the whole package. Concretely: Qwen3-Omni's talker does a
module-level ``import flashinfer``, and FlashInfer runs
``torch.cuda.get_device_properties(0)`` at import time — so ``mstar serve
pi05`` on a non-CUDA host died with "Torch not compiled with CUDA enabled"
before it read a single line of config.

The lazy map keeps the mapping's public shape (``in``, ``keys()``, indexing
returns the class), so callers don't change.
"""

from collections.abc import Mapping
from importlib import import_module

from mstar.model.base import Model

# name -> "module path:class name". Values are resolved on first access.
_MODEL_PATHS: dict[str, str] = {
    "bagel": "mstar.model.bagel.bagel_model:BagelModel",
    "cosmos3": "mstar.model.cosmos3.cosmos3_model:Cosmos3Model",
    "cosmos3_super": "mstar.model.cosmos3.cosmos3_model:Cosmos3Model",
    "higgs_audio": "mstar.model.higgs_audio.higgs_audio_model:HiggsAudioModel",
    "orpheus": "mstar.model.orpheus.orpheus_model:OrpheusModel",
    "pi05": "mstar.model.pi05.pi05_model:Pi05Model",
    "qwen3_omni": "mstar.model.qwen3_omni.qwen3_omni_model:Qwen3OmniModel",
    "vjepa2": "mstar.model.vjepa2.vjepa2_model:VJepa2Model",
    "vjepa2_ac": "mstar.model.vjepa2.vjepa2_model:VJepa2ACModel",
    "whisper_large": "mstar.model.whisper.whisper_model:WhisperModel",
}


class _LazyModelRegistry(Mapping):
    """Read-only ``name -> class`` mapping that imports on ``__getitem__``."""

    def __getitem__(self, name: str) -> type[Model]:
        module_path, _, class_name = _MODEL_PATHS[name].partition(":")
        return getattr(import_module(module_path), class_name)

    def __iter__(self):
        return iter(_MODEL_PATHS)

    def __len__(self) -> int:
        return len(_MODEL_PATHS)


MODEL_REGISTRY: Mapping[str, type[Model]] = _LazyModelRegistry()

HF_MODELS: dict[str, dict] = {
    "bagel": {"model_path_hf": "ByteDance-Seed/BAGEL-7B-MoT"},
    # NVIDIA Cosmos3-Nano generator (diffusers transformer/ + Wan VAE + UniPC).
    "cosmos3": {"model_path_hf": "nvidia/Cosmos3-Nano"},
    # Cosmos3-Nano-Policy-DROID — Nano-sized action-policy fine-tune for the
    # DROID robot platform (domain droid_lerobot, 10-dim raw actions). Same
    # class; the checkpoint's config disables the sound pathway (sound_gen
    # false, no sound_tokenizer/), so the model self-serves without audio.
    "cosmos3_droid": {"model_path_hf": "nvidia/Cosmos3-Nano-Policy-DROID"},
    # Cosmos3-Super (64B) — same architecture + class; dims (64 layers / 5120
    # hidden / 25600 intermediate) load from the checkpoint's config.json, so it
    # needs tensor parallelism (it does not fit on one GPU).
    "cosmos3_super": {"model_path_hf": "nvidia/Cosmos3-Super"},
    # Higgs-Audio v3 STT: Whisper-style audio tower + Qwen3-1.7B LLM.
    # (The v2 checkpoints are TTS/generation models, not ASR.)
    "higgs_audio": {"model_path_hf": "bosonai/higgs-audio-v3-stt"},
    "orpheus": {"model_path_hf": "canopylabs/orpheus-3b-0.1-ft"},
    # Pi0.5 PyTorch port published by lerobot — single safetensors blob
    # (~14 GB). mstar/model/pi05/weight_loader.py handles the lerobot->mstar
    # state-dict remap inside Pi05Model.get_submodule().
    "pi05": {"model_path_hf": "lerobot/pi05_base"},
    "qwen3_omni": {"model_path_hf": "Qwen/Qwen3-Omni-30B-A3B-Instruct"},
    "qwen3_tts": {"model_path_hf": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"},
    # V-JEPA 2 standard (encoder + masked predictor).  Default is ViT-L @ 256
    # (~300M); the same class loads vitl/h/g at 256 or 384 by reading
    # config.json.
    "vjepa2": {"model_path_hf": "facebook/vjepa2-vitl-fpc64-256"},
    # V-JEPA 2-AC (encoder + action-conditioned predictor).  HF doesn't host
    # an AC checkpoint; weights come from the public S3 mirror
    # ``https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt`` via
    # ``download_vjepa2_ac_upstream_pt`` — the ``model_path_hf`` string is
    # kept as a logical identifier but isn't resolved against HuggingFace.
    "vjepa2_ac": {"model_path_hf": "vjepa2-ac-vitg"},
    # Whisper works for any size; the registry key pins large-v3, the
    # standard ASR-benchmark checkpoint.
    "whisper_large": {"model_path_hf": "openai/whisper-large-v3"},
}


def get_model_class(name: str) -> type[Model]:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model name: {name!r}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]
