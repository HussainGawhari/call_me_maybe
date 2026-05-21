from __future__ import annotations

from typing import Any, Optional

from llm_sdk import Small_LLM_Model


class LocalLLM:
    def __init__(
        self,
        model_name: str = "gpt2",
        device: Optional[str] = None,
        dtype: Optional[object] = None,
    ) -> None:
        self.model = Small_LLM_Model(model_name=model_name, device=device, dtype=dtype)

    def tokenize(self, text: str) -> tuple[list[str], list[int]]:
        input_tensor = self.model.encode(text)
        input_ids = input_tensor.tolist()[0]
        tokens = [self.model.decode([token]).strip() for token in input_ids]
        return tokens, input_ids

    def get_logits(self, input_ids: list[int]) -> list[float]:
        return self.model.get_logits_from_input_ids(input_ids)

    def select_next_token(self, input_ids: list[int]) -> str:
        logits = self.get_logits(input_ids)
        next_token_id = int(max(range(len(logits)), key=logits.__getitem__))
        return self.model.decode([next_token_id]).strip()
