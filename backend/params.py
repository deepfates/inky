"""Backend-agnostic request parameters shared by the MLX and llama.cpp engines."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SampleParams:
    n: int = 4
    max_tokens: int = 96
    temperature: float = 0.85
    top_p: float = 0.95
    min_p: float = 0.03
    top_k: int = 0
    repetition_penalty: float = 1.0
    top_logprobs: int = 10
    num_passes: int = 3
    loop_alpha: float = 0.0
    stop_strings: list[str] = field(default_factory=list)
    seed: int | None = None
    forced_first_token_id: int | None = None
    prepend_bos: bool = True
