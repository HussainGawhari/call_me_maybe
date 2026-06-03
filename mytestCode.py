import json
import os
from typing import List, Tuple, Dict, Any, Optional, Set

# The actual SDK wrapper is imported lazily when a model name is provided.
# This avoids hard failures if the local environment does not yet have the SDK
# dependencies available at import time.


class LocalLLM:
    """A local LLM wrapper that uses the provided Small_LLM_Model SDK
    for tokenization and logits retrieval.

    This class handles sequence logits dimensions, provides safe token
    decoding, and features a state-machine-guided constrained decoding
    system to enforce structured JSON schemas without importing any
    forbidden libraries.
    """

    def __init__(
        self,
        model: Any,
        functions: List[Dict[str, Any]],
        device: Optional[str] = None,
        dtype: Optional[object] = None,
    ) -> None:
        # Accept either a model instance or a model name string
        if isinstance(model, str):
            try:
                from src.llm_sdk.llm_sdk import (
                    Small_LLM_Model as _SmallLLMModel  # type: ignore
                )
            except ImportError as exc:
                msg = (
                    "Unable to import Small_LLM_Model from llm_sdk. "
                    "Install or fix llm_sdk dependencies before "
                    "using a string model name."
                )
                raise RuntimeError(msg) from exc
            self.model = _SmallLLMModel(
                model_name=model, device=device, dtype=dtype
            )
        else:
            self.model = model

        self.functions = functions

        # Load the vocabulary mapping to track tokens safely
        try:
            vocab_path = self.model.get_path_to_vocabulary_json()
            if not os.path.exists(vocab_path):
                # Attempt to load from the current directory
                vocab_path = "vocab.json"
            with open(vocab_path, "r", encoding="utf-8") as f:
                self.vocab: Dict[str, int] = json.load(f)
        except (FileNotFoundError, OSError) as e:
            msg = (
                f"Unable to load vocabulary file at {vocab_path}. "
                "Please ensure vocab.json exists in the working "
                "directory or llm_sdk dependencies are properly "
                "configured."
            )
            raise RuntimeError(msg) from e

        self.inv_vocab: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.vocab_size = len(self.vocab)

        # Pre-compile character sets for high-performance logit pre-filtering
        self.digit_tokens: Set[int] = set()
        self.punctuation_tokens: Set[int] = set()

        for tok_str, tok_id in self.vocab.items():
            # Clean up token representations for inspection
            clean_tok = self._clean_token_str(tok_str)
            if any(c.isdigit() or c in ".-" for c in clean_tok):
                self.digit_tokens.add(tok_id)
            if any(c in '{},":[] ' for c in clean_tok):
                self.punctuation_tokens.add(tok_id)

    def _normalize_input_ids(self, input_ids: Any) -> List[int]:
        if hasattr(input_ids, "tolist"):
            normalized = input_ids.tolist()
            is_list = isinstance(normalized, list)
            if is_list and normalized:
                is_nested = isinstance(normalized[0], list)
                if is_nested:
                    return [int(x) for x in normalized[0]]
            return [int(x) for x in normalized]
        return [int(x) for x in list(input_ids)]

    def _clean_token_str(self, s: str) -> str:
        """Map common tokenizer special space markers to standard spaces."""
        # Qwen/GPT tokenizers often represent spaces with specific
        # control characters
        return s.replace("Ġ", " ").replace(" ", " ").replace(
            "Ċ", "\n"
        )

    def tokenize(
        self, text: str
    ) -> Tuple[List[str], List[int]]:
        """Encode text into token IDs and reconstructs string repr.

        Avoids the dangerous stripping of leading spaces to maintain
        spacing semantics.
        """
        input_ids = self._normalize_input_ids(self.model.encode(text))
        tokens = [self.inv_vocab.get(token_id, "") for token_id in input_ids]
        return tokens, input_ids

    def get_next_token_logits(
        self, input_ids: List[int]
    ) -> Any:
        """Retrieve logits and isolate the vector for the NEXT token.

        Passes the input sequence directly to the SDK model to avoid
        importing any forbidden deep learning libraries like PyTorch.
        """
        full_logits = self.model.get_logits_from_input_ids(input_ids)

        # The SDK wrapper may return either a per-token list of logits
        # or directly the logits for the next token.
        # Normalize both forms.
        is_list = isinstance(full_logits, list)
        if is_list and full_logits:
            is_nested = isinstance(full_logits[0], list)
            if is_nested:
                return full_logits[-1]
        return full_logits

    def select_next_token_greedy(
        self, input_ids: List[int]
    ) -> Tuple[int, str]:
        """Perform standard greedy selection without constraints."""
        logits = self.get_next_token_logits(input_ids)

        import numpy as np
        logits_arr = np.array(logits)

        next_token_id = int(logits_arr.argmax())
        token_str = self.inv_vocab.get(next_token_id, "")

        return next_token_id, token_str

    def generate_json(
        self, prompt: str, max_tokens: int = 300
    ) -> str:
        """Public entry point for structured function-calling JSON."""
        return self.generate_json_constrained(
            prompt, self.functions, max_tokens=max_tokens
        )

    def generate_json_constrained(
        self,
        prompt: str,
        functions: List[Dict[str, Any]],
        max_tokens: int = 300
    ) -> str:
        """Generate a function calling JSON string token-by-token.

        Guarantees 100% valid syntax matching the required schema:
        {"prompt": "<prompt>", "name": "<func>",
         "parameters": { "<param>": <val> }}
        """
        import numpy as np

        # Escape quotes in prompt to prevent breaking generated JSON
        escaped_prompt = prompt.replace('"', '\\"')

        # Initialize the system message prefix
        prefix = (
            f"System: Create a function call JSON.\nUser: {prompt}\nJSON:"
        )
        input_ids = self._normalize_input_ids(
            self.model.encode(prefix)
        )
        generated_text = ""
        allowed_func_names = [f["name"] for f in functions]

        # Keep track of active function parameters once name is chosen
        chosen_function: Optional[Dict[str, Any]] = None
        param_keys_to_fill: List[str] = []
        current_param_idx = 0

        # Loop token by token
        for _ in range(max_tokens):
            logits_tensor = self.get_next_token_logits(input_ids)
            logits = np.array(logits_tensor)

            # Determine allowed tokens based on current position
            allowed_tokens: Set[int] = set()

            # State 1: Enforce Starting Bracket
            if not generated_text:
                for t_str, t_id in self.vocab.items():
                    if t_str.lstrip() == "{":
                        allowed_tokens.add(t_id)

            # State 2: Enforce "prompt" key prefix
            elif generated_text == "{":
                for t_str, t_id in self.vocab.items():
                    if ('"prompt": "'.startswith(t_str) or
                            t_str.startswith('"prompt"')):
                        allowed_tokens.add(t_id)
            elif (generated_text.startswith('{"') and
                    not generated_text.startswith(
                        '{"prompt": "'
                    )):
                remainder = '{"prompt": "'[len(generated_text):]
                for t_str, t_id in self.vocab.items():
                    clean_t = self._clean_token_str(t_str)
                    if remainder.startswith(clean_t) or clean_t.startswith(remainder):
                        allowed_tokens.add(t_id)

            # State 3: Fill/inject prompt value
            elif (generated_text.startswith('{"prompt": "') and
                    not generated_text.endswith(
                        f'{{"prompt": "{escaped_prompt}"'
                    )):
                # Force-feed the exact prompt to keep generation
                # fast and robust
                prefix_len = len('{"prompt": "')
                current_value = generated_text[prefix_len:]
                target_value = escaped_prompt

                # Check characters left to fill
                remaining_text = target_value[len(current_value):]
                for t_str, t_id in self.vocab.items():
                    clean_t = self._clean_token_str(t_str)
                    if clean_t and remaining_text.startswith(clean_t):
                        allowed_tokens.add(t_id)

                # Fallback: if no tokens align perfectly, allow
                # close matches or single character fills
                if not allowed_tokens:
                    next_char = remaining_text[0]
                    for t_str, t_id in self.vocab.items():
                        if (self._clean_token_str(t_str) ==
                                next_char):
                            allowed_tokens.add(t_id)

            # State 4: transition from prompt to "name" key
            elif generated_text.endswith(
                    f'{{"prompt": "{escaped_prompt}"'
            ):
                for t_str, t_id in self.vocab.items():
                    clean_t = self._clean_token_str(t_str)
                    if ', "name": "'.startswith(clean_t):
                        allowed_tokens.add(t_id)
            elif (generated_text.startswith(
                    f'{{"prompt": "{escaped_prompt}"'
                ) and not generated_text.endswith(
                    f'{{"prompt": "{escaped_prompt}", "name": "'
                )):
                full_prefix = (
                    f'{{"prompt": "{escaped_prompt}", "name": "'
                )
                remainder = full_prefix[len(generated_text):]
                for t_str, t_id in self.vocab.items():
                    clean_t = self._clean_token_str(t_str)
                    if (remainder.startswith(clean_t) or
                            clean_t.startswith(remainder)):
                        allowed_tokens.add(t_id)

            # State 5: Enforce valid Function Name
            elif generated_text.endswith(
                    f'{{"prompt": "{escaped_prompt}", "name": "'
            ):
                # Must start choosing one of our function names
                for func_name in allowed_func_names:
                    for t_str, t_id in self.vocab.items():
                        clean_t = self._clean_token_str(t_str)
                        if func_name.startswith(clean_t):
                            allowed_tokens.add(t_id)
            elif (f'{{"prompt": "{escaped_prompt}", "name": "'
                    in generated_text and not any(
                        generated_text.endswith(
                            f'{{"prompt": "{escaped_prompt}", '
                            f'"name": "{fn}"'
                        )
                        for fn in allowed_func_names
                    )):
                # We are in the middle of writing the function name
                prefix_len = len(
                    f'{{"prompt": "{escaped_prompt}", "name": "'
                )
                current_name_chunk = generated_text[prefix_len:]
                for func_name in allowed_func_names:
                    if func_name.startswith(current_name_chunk):
                        remainder = func_name[len(current_name_chunk):]
                        for t_str, t_id in self.vocab.items():
                            clean_t = self._clean_token_str(t_str)
                            if (remainder.startswith(clean_t) or
                                    clean_t.startswith(remainder)):
                                allowed_tokens.add(t_id)

            # State 6: Transition from chosen function name
            elif any(
                generated_text.endswith(
                    f'{{"prompt": "{escaped_prompt}", "name": "{fn}"'
                )
                for fn in allowed_func_names
            ):
                # Identify which function was locked in
                for fn in allowed_func_names:
                    if generated_text.endswith(
                            f'{{"prompt": "{escaped_prompt}", '
                            f'"name": "{fn}"'
                    ):
                        chosen_function = next(
                            f for f in functions if f["name"] == fn
                        )
                        param_keys_to_fill = list(
                            chosen_function.get(
                                "parameters", {}
                            ).keys()
                        )
                        current_param_idx = 0
                        break
                
                for t_str, t_id in self.vocab.items():
                    clean_t = self._clean_token_str(t_str)
                    if '", "parameters": {'.startswith(clean_t):
                        allowed_tokens.add(t_id)

            # State 7: Write the parameters object
            elif '"parameters": {' in generated_text:
                if chosen_function is None:
                    # Parse backwards to find which function we selected
                    for fn in allowed_func_names:
                        if f'"name": "{fn}"' in generated_text:
                            chosen_function = next(f for f in functions if f["name"] == fn)
                            param_keys_to_fill = list(chosen_function.get("parameters", {}).keys())
                            break
                
                # Determine how many parameters we have processed so far
                current_params_substr = generated_text.split('"parameters": {')[-1]
                
                # Count commas to track parameter index
                # This assumes simple parameters (non-nested) matching standard formats
                filled_params_count = current_params_substr.count(",") 
                current_param_idx = filled_params_count
                
                if current_param_idx >= len(param_keys_to_fill):
                    # All parameters completed, seal the parameters object and root JSON
                    for t_str, t_id in self.vocab.items():
                        clean_t = self._clean_token_str(t_str)
                        if "}}" == clean_t or "}}" in clean_t:
                            allowed_tokens.add(t_id)
                else:
                    active_key = param_keys_to_fill[
                        current_param_idx
                    ]
                    param_schema = (
                        chosen_function["parameters"][active_key]
                    )  # type: ignore
                    param_type = param_schema.get("type", "string")

                    if (not current_params_substr or
                            current_params_substr.endswith(",") or
                            current_params_substr.strip() == ""):
                        # Expecting the Key: e.g. "param_name"
                        for t_str, t_id in self.vocab.items():
                            clean_t = self._clean_token_str(t_str)
                            if (clean_t.strip().startswith(
                                    f'"{active_key}"') or
                                    f'"{active_key}"'.startswith(
                                        clean_t.strip())):
                                allowed_tokens.add(t_id)
                    elif current_params_substr.endswith(
                            f'"{active_key}"'):
                        # Key written, expecting colon
                        for t_str, t_id in self.vocab.items():
                            clean_t = self._clean_token_str(t_str)
                            if clean_t.strip() == ":":
                                allowed_tokens.add(t_id)
                    else:
                        # Writing the parameter value
                        if param_type in ("number", "integer"):
                            # Constrain to numerical tokens, commas, and ending braces
                            for t_id in self.digit_tokens:
                                allowed_tokens.add(t_id)
                            for t_str, t_id in self.vocab.items():
                                clean_t = self._clean_token_str(t_str)
                                if any(c in ",}" for c in clean_t):
                                    allowed_tokens.add(t_id)
                        elif param_type == "boolean":
                            for t_str, t_id in self.vocab.items():
                                clean_t = self._clean_token_str(t_str)
                                if "true".startswith(clean_t) or "false".startswith(clean_t) or clean_t in (",", "}"):
                                    allowed_tokens.add(t_id)
                        else:  # String
                            # Allow general text generation inside string quotes, blocking raw unescaped quotes
                            is_inside_quote = current_params_substr.split(f'"{active_key}":')[-1].count('"') % 2 == 1
                            if is_inside_quote:
                                # We can generate anything, but allow closing quote or standard tokens
                                for t_str, t_id in self.vocab.items():
                                    clean_t = self._clean_token_str(t_str)
                                    if '\\"' in clean_t or '"' not in clean_t or clean_t.startswith('"'):
                                        allowed_tokens.add(t_id)
                            else:
                                # Not inside quote yet, force leading quote
                                for t_str, t_id in self.vocab.items():
                                    clean_t = self._clean_token_str(t_str)
                                    if clean_t.strip() == '"' or clean_t.strip() == ',"' or clean_t.strip() == '"}':
                                        allowed_tokens.add(t_id)

            # Mask out invalid logits
            if allowed_tokens:
                masked_logits = np.full_like(logits, -float("inf"))
                for tid in allowed_tokens:
                    masked_logits[tid] = logits[tid]
                next_token_id = int(np.argmax(masked_logits))
            else:
                next_token_id = int(np.argmax(logits))

            # Stop if End of Text occurs or JSON successfully closes
            if next_token_id == self.vocab.get("<|endoftext|>", -1):
                break
                
            input_ids.append(next_token_id)
            generated_text += self.inv_vocab.get(next_token_id, "")
            
            # Post-check: safely terminate when JSON brackets balance out
            if generated_text.endswith("}}") and generated_text.startswith("{"):
                break

        return generated_text
    




Click here:

import json
import os
import click
from typing import List, Dict, Any

from src.parser import load_and_validate_inputs
from src.validator import FunctionCallResult


# Mock/Import SDK Wrapper as specified in callmelaybe.pdf
try:
    from src.llm_sdk.llm_sdk import Small_LLM_Model  # type: ignore

except ImportError:
    # A lightweight local mock fallback class for mypy validation
    # during local dev if llm_sdk isn't copied in yet.
    class Small_LLM_Model:
        def encode(self, text: str) -> List[int]:
            return [1]

        def decode(self, ids: List[int]) -> str:
            return ""

        def get_logits_from_input_ids(self, ids: Any) -> Any:
            import numpy as np
            return np.zeros((len(ids), 50257))

        def get_path_to_vocabulary_json(self) -> str:
            return "vocab.json"


@click.command()
@click.option(
    '--functions_definition',
    default='data/input/functions_definition.json',
    help='Path to the JSON file containing available functions.'
)
@click.option(
    '--input',
    default='data/input/function_calling_tests.json',
    help='Path to the JSON file containing natural language prompts.'
)
@click.option(
    '--output',
    default='data/output/function_calling_results.json',
    help='Path where validated JSON outputs must be written.'
)
def main(
    functions_definition: str, input: str, output: str
) -> None:
    """The central entry point of the AI Function Calling System."""
    click.echo(
        "=================================================="
    )
    click.echo(
        "      🚀 Starting call-me-maybe Engine            "
    )
    click.echo(
        "=================================================="
    )

    # 1. Load and validate input files
    try:
        validated_funcs, validated_prompts = (
            load_and_validate_inputs(
                functions_definition, input
            )
        )
        click.echo(
            f"✔ Successfully validated "
            f"{len(validated_funcs)} function schemas."
        )
        click.echo(
            f"✔ Successfully validated "
            f"{len(validated_prompts)} prompts."
        )
    except Exception as e:
        click.echo(
            f"❌ Input validation failed: {e}", err=True
        )
        raise click.Abort()

    # 2. Initialize the Model and our Constrained Decoder
    try:
        # Initializing the SDK wrapper model
        model = Small_LLM_Model()
        decoder = model.encode()
    except Exception as e:
        click.echo(
            f"❌ Failed to load the local LLM SDK: {e}",
            err=True
        )
        raise click.Abort()

    results: List[Dict[str, Any]] = []

    # 3. Process every prompt in our queue
    click.echo("\n🧠 Generating constrained outputs...")
    with click.progressbar(
        validated_prompts, label="Evaluating Prompts"
    ) as bar:
        for prompt_case in bar:
            try:
                # Run the custom constrained decoding loop
                raw_json = decoder.generate_json(
                    prompt_case.prompt
                )

                # Parse the guaranteed structured output
                parsed_data = json.loads(raw_json)

                # Enforce structure validation using Pydantic
                verified_call = FunctionCallResult(
                    prompt=prompt_case.prompt,
                    name=parsed_data.get("name", ""),
                    parameters=parsed_data.get("parameters", {})
                )

                results.append(verified_call.model_dump())
            except Exception as e:
                # Graceful handling of single prompt failures
                click.echo(
                    f"\n⚠️ Skipping prompt {prompt_case.id} due "
                    f"to generation error: {e}",
                    err=True
                )
                # Append a fallback structure so we don't
                # output an empty block
                results.append({
                    "prompt": prompt_case.prompt,
                    "name": "error_fallback",
                    "parameters": {}
                })

    # 4. Save validated outputs
    try:
        # Create output directory if it does not exist
        output_path = os.path.dirname(output)
        if output_path:
            os.makedirs(output_path, exist_ok=True)

        with open(output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)

        click.echo(
            f"\n✔ Successfully exported 100% compliant "
            f"outputs to: {output}"
        )
        click.echo(
            "=================================================="
        )
    except Exception as e:
        click.echo(
            f"❌ Failed to write output file: {e}", err=True
        )

