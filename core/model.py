from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    do_sample: bool = True


class TransformersModel:
    def __init__(
        self,
        model_id: str,
        hf_token: str | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        device_map: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.hf_token = hf_token
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.device_map = device_map

        self.tokenizer: Any | None = None
        self.model: Any | None = None

        if self.device.type == "cuda":
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
            except Exception:
                pass

        self.load()

    def load(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=self.hf_token)

        effective_dtype = self.dtype
        if effective_dtype is None and torch.cuda.is_available():
            # A reasonable default for speed/memory on consumer GPUs.
            effective_dtype = torch.float16

        kwargs: dict[str, Any] = {"token": self.hf_token}
        if self.device_map:
            kwargs["device_map"] = self.device_map
        if effective_dtype:
            kwargs["torch_dtype"] = effective_dtype

        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)

        if not self.device_map:
            self.model.to(self.device)

        self.model.eval()

    def generate(
        self,
        inputs: Mapping[str, torch.Tensor] | torch.Tensor,
        *,
        stream: bool = False,
        config: GenerationConfig | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        do_sample: bool | None = None,
    ):
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded")

        cfg = config or GenerationConfig()
        if max_new_tokens is not None:
            cfg = GenerationConfig(
                max_new_tokens=int(max_new_tokens),
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                repetition_penalty=cfg.repetition_penalty,
                do_sample=cfg.do_sample,
            )
        if temperature is not None:
            cfg = GenerationConfig(
                max_new_tokens=cfg.max_new_tokens,
                temperature=float(temperature),
                top_p=cfg.top_p,
                repetition_penalty=cfg.repetition_penalty,
                do_sample=cfg.do_sample,
            )
        if do_sample is not None:
            cfg = GenerationConfig(
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                repetition_penalty=cfg.repetition_penalty,
                do_sample=bool(do_sample),
            )

        if isinstance(inputs, torch.Tensor):
            model_inputs: dict[str, torch.Tensor] = {"input_ids": inputs}
        else:
            model_inputs = dict(inputs)

        device = self.model.device
        model_inputs = {k: v.to(device) for k, v in model_inputs.items()}

        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None and eos_token_id is not None:
            pad_token_id = eos_token_id

        kwargs = dict(
            **model_inputs,
            temperature=float(cfg.temperature),
            top_p=float(cfg.top_p),
            repetition_penalty=float(cfg.repetition_penalty),
            do_sample=bool(cfg.do_sample),
            use_cache=True,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

        # Avoid transformers warning about both max_new_tokens and max_length being set by using max_length only.
        input_ids_for_len = model_inputs.get("input_ids")
        if input_ids_for_len is not None:
            kwargs["max_length"] = int(input_ids_for_len.shape[-1]) + int(cfg.max_new_tokens)
        else:
            kwargs["max_new_tokens"] = int(cfg.max_new_tokens)

        if stream:
            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            kwargs["streamer"] = streamer

            def run() -> None:
                with torch.inference_mode():
                    self.model.generate(**kwargs)

            thread = threading.Thread(target=run, daemon=True)
            thread.start()

            for text in streamer:
                yield text
            return

        with torch.inference_mode():
            output = self.model.generate(**kwargs)
        input_ids = model_inputs.get("input_ids")
        if input_ids is None:
            yield self.tokenizer.decode(output[0], skip_special_tokens=True)
            return

        new_tokens = output[0, input_ids.shape[-1] :]
        yield self.tokenizer.decode(new_tokens, skip_special_tokens=True)
