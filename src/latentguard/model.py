"""Chargement d'un modèle Hugging Face générique, en fp16/bf16 ou quantifié."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml

log = logging.getLogger(__name__)

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclass
class ModelConfig:
    name: str
    hf_id: str
    dtype: str = "float16"
    quantization: str | None = None
    batch_size: int = 16
    max_length: int = 256
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        d["chat_template_kwargs"] = d.get("chat_template_kwargs") or {}
        return cls(**d)

    @property
    def torch_dtype(self) -> torch.dtype:
        return _DTYPES[self.dtype]


def load_model(cfg: ModelConfig):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.hf_id)
    tok.padding_side = "left"      # le dernier token est toujours en position -1
    tok.truncation_side = "left"   # si on tronque, on garde la fin (le prompt de génération)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if cfg.torch_dtype == torch.bfloat16 and torch.cuda.is_available() \
            and not torch.cuda.is_bf16_supported():
        log.warning("bf16 non supporté par ce GPU : passage en float16.")
        cfg.dtype = "float16"

    # use_kernels=False : pas de kernels fusionnés téléchargés depuis le Hub (code distant,
    # Triton requis, absent sous Windows). On veut l'implémentation de référence.
    kwargs: dict[str, Any] = {"dtype": cfg.torch_dtype, "use_kernels": False}
    if torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    if cfg.quantization:
        from transformers import BitsAndBytesConfig

        if cfg.quantization == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=cfg.torch_dtype)
        elif cfg.quantization == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError(f"quantization inconnue : {cfg.quantization}")

    try:
        model = AutoModelForCausalLM.from_pretrained(cfg.hf_id, **kwargs)
    except (ValueError, KeyError) as e:
        # Modèles multimodaux (ex. Qwen4-35B-A3B) : autre classe Auto.
        from transformers import AutoModelForImageTextToText

        log.info("AutoModelForCausalLM a échoué (%s), essai AutoModelForImageTextToText", e)
        model = AutoModelForImageTextToText.from_pretrained(cfg.hf_id, **kwargs)

    model.eval()
    return model, tok


def format_prompts(tok, texts: list[str], chat_template_kwargs: dict[str, Any]) -> list[str]:
    """Enveloppe chaque prompt dans le template de chat, prêt pour la génération.

    Les activations sont donc lues à la position où le modèle s'apprête à
    répondre : c'est là que se décide (entre autres) le refus.
    """
    if not getattr(tok, "chat_template", None):
        return list(texts)
    return [
        tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                add_generation_prompt=True, **chat_template_kwargs)
        for t in texts
    ]


def input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device
