import json
import unittest

from src.llm.constrained_decoder import ConstrainedDecoder
from src.models.function_definitions import FunctionDefinitions
from src.models.output_schema import FunctionCall


class StubLLM:
    def encode(self, text: str) -> list[int]:
        return [ord(char) % 256 for char in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(token_id) for token_id in token_ids)

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        return [0.0] * 256


class TestConstrainedDecoder(unittest.TestCase):
    def setUp(self) -> None:
        raw = [
            {
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"}
                    },
                    "required": ["city"],
                },
            }
        ]
        self.functions = FunctionDefinitions.from_json(raw)
        self.decoder = ConstrainedDecoder(StubLLM(), self.functions)

    def test_extract_function_call_with_stubbed_generation(self):
        self.decoder._generate_function_name = lambda prompt: "get_weather"
        self.decoder._generate_parameter_value = lambda prompt, name, typ: "Tokyo"

        result = self.decoder.extract_function_call("What's the weather like?")
        self.assertEqual(result.name, "get_weather")
        self.assertEqual(result.arguments, {"city": "Tokyo"})

    def test_valid_json_prefix(self):
        self.assertTrue(self.decoder._is_valid_json_prefix('"Hello'))
        self.assertTrue(self.decoder._is_valid_json_prefix("123"))
        self.assertFalse(self.decoder._is_valid_json_prefix("Hello"))

    def test_complete_json_value(self):
        self.assertTrue(self.decoder._is_complete_json_value('"Hello"', "string"))
        self.assertTrue(self.decoder._is_complete_json_value("42", "integer"))
        self.assertFalse(self.decoder._is_complete_json_value("[1, 2", "array"))
