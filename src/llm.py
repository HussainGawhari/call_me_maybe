from typing import Any, Iterator, Tuple, Dict, List
from src.validator import FunctionDefinition, SingleTestPrompt
import re
# from llm_sdk.llm_sdk import Small_LLM_Model

try:
    from llm_sdk.llm_sdk import Small_LLM_Model
    print("Import successful")
except Exception as e:
    print(type(e).__name__)
    print(e)


class LocalLLM:

    """
    A simple wrapper around the Small_LLM_Model from the SDK to provide
      tokenization and prediction utilities.
    """
    def __init__(
            self, model_name: str = "Qwen/Qwen3-0.6B",
            device: str | None = None
            ) -> None:
        self.model = Small_LLM_Model(model_name=model_name, device=device)

    def tokenize(self, text: str) -> Tuple[list[str], list[int]]:
        """Tokenize text into readable tokens and matching ids."""
        token_ids = self.model.encode(text).tolist()[0]
        # 2. Decode each individual ID back into its string token piece
        # (Checking if the SDK provides self.model.decode)
        tokens = [self.model.decode([t_id]) for t_id in token_ids]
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
        probabilities = self.model.get_logits_from_input_ids(
            tensors.tolist()[0]
            )

        # Sorting most probable tokens
        sorted_tokens = sorted(probabilities, reverse=True)

        # Pick the highest probability token
        # (Skipping unwanted tokens if needed)
        token = probabilities.index(sorted_tokens[skip])

        # Return the highest probability token
        return self.model.decode([token])

    def predict_multiple_tokens(
        self,
        prompt_message: str,
        previous_tokens: str = '',
        max_tokens: int = 32,
    ) -> Iterator[str]:
        """ Generate tokens sequentially from the model for a prompt."""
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


class ConstrainedDecoding:
    """ Object specialized in prompts processing """
    def __init__(self,
                 prompts: list[SingleTestPrompt],
                 functions_definition: list[FunctionDefinition],
                 llm: LocalLLM):
        self.__prompts = prompts
        self.__functions_definition = functions_definition
        self.__llm = llm
        self.nb_prompts = len(prompts)

    def process(self) -> List[Any]:
        """Process the list of prompts

        Returns:
            List[Any]: list of outputs for each process
        """
        output = []

        for prompt in self.__prompts:
            prompt_output: Dict[Any, Any] = {}

            # Prompt
            prompt_output['prompt'] = prompt.prompt

            # Name
            fn_name = self.generate_fn_name(prompt)
            prompt_output['name'] = fn_name

            # Parameters
            params = self.generate_parameters(prompt, fn_name)
            prompt_output['parameters'] = params

            output.append(prompt_output)

            print(prompt_output)

        return output

    def get_available_functions(self) -> List[Any]:
        """ Returns the list of available functions """
        available_functions = []
        for function in self.__functions_definition:
            available_functions.append(
                {'name': function.name,
                 'description': function.description})

        return available_functions

    def generate_fn_name(self, prompt: SingleTestPrompt) -> Any:
        """ Given a prompt, returns the most useful
         function of the PromptProcessor's functions
          to solve the prompt
        """
        available_functions = self.get_available_functions()

        function_progress = ''
        max_iterations = 32
        iterations = 0

        while iterations < max_iterations:
            iterations += 1
            # Prompt creation
            prompt_message = f"""
            Available functions:
            {available_functions}
            User request:
            {prompt.prompt}
            Output ONLY the name of the best function to solve the request.
            Do not explain.
            Do not output arguments.
            Output only one function name.
            """
            # Token generator
            matched_any = False
            for generation in self.__llm.predict_multiple_tokens(
                prompt_message=prompt_message,
                    previous_tokens=function_progress):

                # Processing current token
                remaining_functions = []
                for function in available_functions:
                    if function['name'].startswith(function_progress
                                                   + generation):
                        remaining_functions.append(function)
                if (len(remaining_functions) == 1):
                    return remaining_functions[0]['name']
                elif len(remaining_functions) > 1 and generation != '':
                    function_progress = function_progress + generation
                    available_functions = remaining_functions
                    matched_any = True
                    break

            # If no progress was made, return the first available function
            if not matched_any or len(available_functions) == 0:
                return self.get_available_functions()[0]['name']

        # Fallback if max iterations reached
        return self.get_available_functions()[0]['name']

    def generate_parameters(self, prompt_message: SingleTestPrompt,
                            function_name: str) -> Dict[Any, Any]:
        """
        Given a prompt and the function for this prompt,
         returns the arguments to execute correctly the function.
        """
        # Getting the function definition from its name
        for function_def in self.__functions_definition:
            if (function_def.name == function_name):
                definition = function_def

        # Getting parameters
        output: Dict[str, Any] = {}
        previous_gen = ''
        for param in definition.parameters:
            previous_gen = ''
            for arg in output.keys():
                previous_gen = previous_gen + arg +\
                    '=' + str(output[arg]) + '\n'
            previous_gen = previous_gen + param + '='
            param_type = definition.parameters[param].type
            if param_type == 'string':
                output[param] = self.generate_str_parameter(
                    prompt_message, definition, previous_gen)

            elif param_type == 'number' or param_type == 'integer':
                output[param] = self.generate_int_parameter(
                    prompt_message, definition, previous_gen)

        return output

    def generate_int_parameter(
            self, prompt_message: SingleTestPrompt,
            function: FunctionDefinition,
            previous_gen: str) -> float | int:

        """
        Generate a float or integer parameter from a given
          function and its parameters.
        """
        prompt = (
            f"Context: {prompt_message}\n"
            f"Target Function: {function.full_definition}\n"
            f"Task: Extract and output ONLY the single numerical value \
            for the next parameter. "
            f"No prose, no explanation, no labels."
        )

        # 1. Gather tokens from a SINGLE continuous stream invocation
        generated_text = ""
        token_stream = self.__llm.predict_multiple_tokens(
            prompt_message=prompt,
            previous_tokens=previous_gen
        )

        for generation in token_stream:
            if not generation:
                continue
            generated_text += generation

            # Stop early if the LLM emits a newline signaling it is done
            if '\n' in generation:
                break
        """
         2. Extract the float or integer using Regex post-generation
         This regex looks for optional negative sign, digits, optional dot,
        and optional digits
        """
        match = re.search(r"[-+]?\d*\.\d+|\d+", generated_text)
        if match:
            try:
                val = float(match.group(0))
                # 3. Check if it's a whole number (5.0 -> True, 5.5 -> False)
                return val
            except ValueError:
                return 0

        return 0

    def generate_str_parameter(self, prompt_message: SingleTestPrompt,
                               function: FunctionDefinition,
                               previous_gen: str) -> Any:
        """
        Generate a string parameter, from a given function
        and its parameters.

        Args:
            prompt_message (Prompt): original prompt
            function (FunctionDefinition): function definiton
            previous_gen (str): previous arguments generated

        Returns:
            str: string generated
        """

        prompt = f"""
        User request:
        {prompt_message}

        Function:
        {function.full_definition}

        TASK:
        Extract ONLY the exact argument value for the next parameter.

        STRICT RULES:
        - Copy text EXACTLY as it appears in the user request.
        - Do NOT change capitalization (john must stay john).
        - Do NOT add or remove quotes.
        - Do NOT paraphrase or interpret meaning.
        - Do NOT normalize numbers or text.
        - Do NOT guess or “improve” values.
        - Output ONLY the raw value (no JSON, no labels, no explanation).

        If the value is a quoted string in the prompt, remove the outer quotes
        but keep inner content unchanged.
        """.strip()
        argument_progress = ''
        max_tokens = 64
        token_count = 0

        while '\n' not in argument_progress and token_count < max_tokens:
            token_count += 1
            generation = self.__llm.predict_token(
                prompt_message=prompt,
                previous_tokens=previous_gen + argument_progress
            )
            if not generation:
                break

            argument_progress = argument_progress + generation
            result = argument_progress.strip()
            result = argument_progress.strip()

        if len(result) >= 2:
            if result[0] == result[-1] and result[0] in ("'", '"'):
                result = result[1:-1]

        return result

    def get_prompts(self) -> List[SingleTestPrompt]:
        """ Getter function for the PromptProcessor.__prompts """
        return self.__prompts
