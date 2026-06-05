from typing import Any
from llm_sdk.llm_sdk import Small_LLM_Model

# try:
#     from llm_sdk.llm_sdk import Small_LLM_Model
#     print("Import successful")
# except Exception as e:
#     print(type(e).__name__)
#     print(e)


class LocalLLM(Small_LLM_Model):

    def predict_token(self, prompt_message: str,
                      previous_tokens: str = '',
                      skip: int = 0) -> Any:
        """ Get the next token from the original prompt + the previously
         generated tokens, as a string. """
        # Original prompt
        prompt = f"<|im_start|>user\n{prompt_message}<|im_end|>\n" + \
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{previous_tokens}"

        # Encoding to tensors
        tensors = self.encode(prompt)

        # Calculating text token probabilities
        probabilities = self.get_logits_from_input_ids(tensors.tolist()[0])

        # Sorting most probable tokens
        sorted_tokens = sorted(probabilities, reverse=True)

        # Pick the highest probability token
        # (Skiping unwanted tokens if needed)
        token = probabilities.index(sorted_tokens[skip])

        # Return the highest pronbability token
        return self.decode(token)

#     def _load_vocabulary_mapping(self) -> Dict[str, int]:
#         """Loads and parses the vocabulary dictionary from the SDK's tokenizer paths."""
#         try:
#             # Step 1: Attempt loading from tokenizer.json which has complete mappings
#             tokenizer_path = self.model.get_path_to_tokenizer_file()
#             with open(tokenizer_path, "r", encoding="utf-8") as f:
#                 data = json.load(f)
#                 if "model" in data and "vocab" in data["model"]:
#                     return dict(data["model"]["vocab"])
#         except Exception:
#             pass

#         try:
#             # Step 2: Fallback to vocab.json
#             vocab_path = self.model.get_path_to_vocab_file()
#             with open(vocab_path, "r", encoding="utf-8") as f:
#                 data = json.load(f)
#                 if isinstance(data, dict):
#                     return dict(data)
#         except Exception:
#             pass
    
#         raise RuntimeError("Failed to resolve or load vocabulary from the SDK tokenizer files.")

#     def clean_token(self, token_str: str) -> str:
#         """Converts raw vocabulary control characters back to standard readable string bytes."""
#         # Maps BPE-specific control representations back to spaces and carriage returns
#         return token_str.replace("Ġ", " ").replace("Ċ", "\n").replace(" ", " ")

#     def tokenize(self, text: str) -> Tuple[List[str], List[int]]:
#         """Splits input text into subword representations and matching ID arrays."""
#         # The SDK's encode returns a 2-D PyTorch tensor. We convert it to a flat list.
#         tensor_ids = self.model.encode(text)
        
#         # Safely convert the tensor to a standard Python list of integers
#         input_ids: List[int] = tensor_ids.tolist()[0]
#         tokens = [self.inv_vocab.get(tid, "") for tid in input_ids]
        
#         return tokens, input_ids

#     def decode(self, token_ids: List[int]) -> str:
#         """Translates a list of token IDs back into a readable string representation."""
#         return str(self.model.decode(token_ids))


# class ConstrainedDecoder:
#     """State-machine guided constrained decoder.
    
#     Directly manages the generation loops by masking the logits array at each step 
#     to force output formatting to strictly match the valid target schema.
#     """

#     def __init__(self, model: LocalLLM) -> None:
#         self.llm = LocalLLM()
        
#         # Pre-compile character sets for speed optimization during logit filtering
#         self.digit_tokens: Set[int] = set()
#         for tok_str, tok_id in self.llm.vocab.items():
#             clean_tok = self.llm.clean_token(tok_str)
#             if any(c.isdigit() or c in ".-" for c in clean_tok):
#                 self.digit_tokens.add(tok_id)

#     def generate_json_constrained(
#         self,
#         prompt: str,
#         allowed_funcs: List[FunctionDefinition]
#     ) -> str:
#         """Guides the generation process, modifying probabilities to ensure
#           syntactical validity."""
#         # Escape quotes in prompt to avoid breaking the surrounding JSON syntax
#         escaped_prompt = prompt.replace('"', '\\"')
        
#         # Enforce the starting deterministic template sequence directly
#         system_prefix = (
#             "System: Translate the user query into a valid function call JSON.\n"
#             f"User: {prompt}\n"
#             "JSON:"
#         )
#         forced_prefix = f'{{"prompt": "{escaped_prompt}", "name": "'
        
#         # Prepare starting IDs via the SDK encoder
#         full_prefix = system_prefix + forced_prefix
#         _, input_ids = self.llm.tokenize(full_prefix)
        
#         current_fn = ""
        
#         # ======================================================================
#         # Phase 1: Determine the Function Name
#         # ======================================================================
#         while True:
#             # Query SDK for next-step logit arrays (returns list[float])
#             logits_list = self.llm.model.get_logits_from_input_ids(input_ids)
#             logits = np.array(logits_list, dtype=np.float32)
            
#             allowed_tokens: Set[int] = set()
#             valid_candidates = [f.name for f in allowed_funcs if f.name.startswith(current_fn)]
            
#             # Allow tokens that cleanly continue any available function name matching current prefix
#             for t_str, t_id in self.llm.vocab.items():
#                 clean_t = self.llm.clean_token(t_str)
#                 test_fn = current_fn + clean_t
#                 if any(v_fn.startswith(test_fn) for v_fn in valid_candidates):
#                     allowed_tokens.add(t_id)
            
#             # Allow closure markers if the current_fn matches an existing schema exactly
#             for f in allowed_funcs:
#                 if current_fn == f.name:
#                     for t_str, t_id in self.llm.vocab.items():
#                         clean_t = self.llm.clean_token(t_str)
#                         if '", "parameters": {'.startswith(clean_t) or clean_t.startswith('",'):
#                             allowed_tokens.add(t_id)

#             # Mask out unallowed logits by overriding their score to -infinity
#             masked_logits = np.full_like(logits, -float("inf"))
#             for tid in allowed_tokens:
#                 masked_logits[tid] = logits[tid]
                
#             next_id = int(np.argmax(masked_logits))
#             next_str = self.llm.clean_token(self.llm.inv_vocab[next_id])
            
#             input_ids.append(next_id)
#             current_fn += next_str
            
#             if '", "parameters": {' in current_fn:
#                 break

#         # Extract name and fetch active schema definition
#         chosen_fn_name = current_fn.split('", "parameters": {')[0]
#         chosen_fn = next(f for f in allowed_funcs if f.name == chosen_fn_name)
        
#         # ======================================================================
#         # Phase 2: Retrieve the Parameters Sequentially
#         # ======================================================================
#         parameters_json_parts: List[str] = []
#         for i, (p_name, p_info) in enumerate(chosen_fn.parameters.items()):
#             # Inject parameter keys deterministically to eliminate hallucinations
#             param_prefix = f'"{p_name}": ' if i == 0 else f', "{p_name}": '
#             _, prefix_ids = self.llm.tokenize(param_prefix)
#             input_ids.extend(prefix_ids)
            
#             param_value_str = ""
            
#             # Enforce leading double quote block if parameter expected type is a string
#             if p_info.type == "string":
#                 for t_str, t_id in self.llm.vocab.items():
#                     clean_t = self.llm.clean_token(t_str)
#                     if clean_t.strip() == '"':
#                         input_ids.append(t_id)
#                         param_value_str += clean_t
#                         break

#             while True:
#                 logits_list = self.llm.model.get_logits_from_input_ids(input_ids)
#                 logits = np.array(logits_list, dtype=np.float32)
#                 allowed_tokens = set()

#                 if p_info.type in ("number", "integer"):
#                     # Constrain active vocabulary purely to digits, signs, points, or closing markers
#                     for t_id in self.digit_tokens:
#                         allowed_tokens.add(t_id)
#                     for t_str, t_id in self.llm.vocab.items():
#                         clean_t = self.llm.clean_token(t_str)
#                         if clean_t in (",", "}", " ", ""):
#                             allowed_tokens.add(t_id)
#                 elif p_info.type == "boolean":
#                     for t_str, t_id in self.llm.vocab.items():
#                         clean_t = self.llm.clean_token(t_str)
#                         if "true".startswith(clean_t) or "false".startswith(clean_t) or clean_t in (",", "}"):
#                             allowed_tokens.add(t_id)
#                 else:  # string values
#                     is_terminated = param_value_str.endswith('"') and len(param_value_str) > 1
#                     if not is_terminated:
#                         for t_str, t_id in self.llm.vocab.items():
#                             clean_t = self.llm.clean_token(t_str)
#                             if '"' not in clean_t or clean_t.startswith('"'):
#                                 allowed_tokens.add(t_id)
#                     else:
#                         for t_str, t_id in self.llm.vocab.items():
#                             clean_t = self.llm.clean_token(t_str)
#                             if clean_t in (",", "}", " ", ""):
#                                 allowed_tokens.add(t_id)

#                 masked_logits = np.full_like(logits, -float("inf"))
#                 for tid in allowed_tokens:
#                     masked_logits[tid] = logits[tid]
                    
#                 next_id = int(np.argmax(masked_logits))
#                 next_str = self.llm.clean_token(self.llm.inv_vocab[next_id])
                
#                 input_ids.append(next_id)
#                 param_value_str += next_str
                
#                 # Check termination triggers depending on value type
#                 if p_info.type in ("number", "integer", "boolean"):
#                     if any(c in next_str for c in ",}\n "):
#                         param_value_str = "".join(c for c in param_value_str if c not in ",}\n ")
#                         break
#                 elif p_info.type == "string":
#                     if param_value_str.endswith('"') and len(param_value_str) > 1:
#                         break

#             parameters_json_parts.append(f'"{p_name}": {param_value_str}')
            
#         # Compile everything together cleanly into our final output format
#         final_json = f'{{"prompt": "{escaped_prompt}", "name": "{chosen_fn.name}", "parameters": {{{", ".join(parameters_json_parts)}}}}}'
#         return final_json
