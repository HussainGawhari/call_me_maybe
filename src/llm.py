from typing import Any, Iterator, Tuple
# from llm_sdk.llm_sdk import Small_LLM_Model

try:
    from llm_sdk.llm_sdk import Small_LLM_Model
    print("Import successful")
except Exception as e:
    print(type(e).__name__)
    print(e)


class LocalLLM:
    
    """A simple wrapper around the Small_LLM_Model from the SDK to provide tokenization and prediction utilities."""

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B", device: str | None = None) -> None:
        self.model = Small_LLM_Model(model_name=model_name, device=device)

    def tokenize(self, text: str) -> Tuple[list[str], list[int]]:
        """Tokenize text into readable tokens and matching ids."""
        token_ids = self.model.encode(text).tolist()[0]
        tokens = self.model._tokenizer.tokenize(text, add_special_tokens=False)
        return tokens, token_ids

    def predict_token(self, prompt_message: str,
                      previous_tokens: str = '',
                      skip: int = 0) -> Any:
        """ Get the next token from the original prompt + the previously
         generated tokens, as a string. """
        # Original prompt
        prompt = f"<|im_start|>user\n{prompt_message}<|im_end|>\n" + \
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{previous_tokens}"

        # Encoding to tensors
        tensors = self.model.encode(prompt)

        # Calculating text token probabilities
        probabilities = self.model.get_logits_from_input_ids(tensors.tolist()[0])

        # Sorting most probable tokens
        sorted_tokens = sorted(probabilities, reverse=True)

        # Pick the highest probability token
        # (Skipping unwanted tokens if needed)
        token = probabilities.index(sorted_tokens[skip])

        # Return the highest probability token
        return self.model.decode(token)

    def predict_multiple_tokens(
        self,
        prompt_message: str,
        previous_tokens: str = '',
        max_tokens: int = 32,
    ) -> Iterator[str]:
        """Yield tokens sequentially from the model for a prompt."""
        generated = ''
        for _ in range(max_tokens):
            token = self.predict_token(
                prompt_message=prompt_message,
                previous_tokens=previous_tokens + generated,
            )
            yield token
            if token == '':
                return
            generated += token
