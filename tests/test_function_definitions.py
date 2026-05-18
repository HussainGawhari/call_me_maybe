import unittest

from src.models.function_definitions import FunctionDefinitions


class TestFunctionDefinitions(unittest.TestCase):
    def test_from_json_and_lookup(self):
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

        definitions = FunctionDefinitions.from_json(raw)
        self.assertEqual(definitions.function_names, ["get_weather"])
        self.assertIsNotNone(definitions.get_function("get_weather"))
        self.assertIsNone(definitions.get_function("unknown_function"))
