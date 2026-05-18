import unittest

from src.engine.argument_extractor import ArgumentExtractor
from src.models.function_definitions import FunctionDefinitions
from src.models.output_schema import FunctionCall
from src.utils.errors import ValidationError


class TestArgumentExtractor(unittest.TestCase):
    def setUp(self) -> None:
        raw = [
            {
                "name": "add_numbers",
                "description": "Add two integers",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "integer"},
                    },
                    "required": ["a", "b"],
                },
            }
        ]
        self.functions = FunctionDefinitions.from_json(raw)
        self.extractor = ArgumentExtractor(self.functions)

    def test_validate_and_extract_success(self):
        call = FunctionCall(name="add_numbers", arguments={"a": 15, "b": 27})
        validated = self.extractor.validate_and_extract(call)
        self.assertEqual(validated.arguments, {"a": 15, "b": 27})

    def test_missing_required_parameter(self):
        call = FunctionCall(name="add_numbers", arguments={"a": 15})
        with self.assertRaises(ValidationError):
            self.extractor.validate_and_extract(call)

    def test_wrong_type_parameter(self):
        call = FunctionCall(name="add_numbers", arguments={"a": "15", "b": 27})
        with self.assertRaises(ValidationError):
            self.extractor.validate_and_extract(call)
