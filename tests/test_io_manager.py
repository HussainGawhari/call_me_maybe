import json
import tempfile
import unittest
from pathlib import Path

from src.io_manager import IOManager
from src.models.function_definitions import FunctionDefinitions
from src.models.output_schema import FunctionCall, FunctionCallResult, FunctionCallResults
from src.models.prompt_request import PromptRequests


class TestIOManager(unittest.TestCase):
    def setUp(self) -> None:
        self.io_manager = IOManager()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_load_and_save_json(self):
        input_data = [{"prompt": "Test prompt"}]
        input_file = self.base_path / "input.json"
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump(input_data, f)

        loaded = self.io_manager.load_prompt_requests(input_file)
        self.assertIsInstance(loaded, PromptRequests)
        self.assertEqual(loaded.requests[0].prompt, "Test prompt")

        results = FunctionCallResults(results=[FunctionCallResult(prompt="Test prompt", function_call=FunctionCall(name="dummy", arguments={}))])
        output_file = self.base_path / "output.json"
        self.io_manager.save_results(results, output_file)

        with open(output_file, "r", encoding="utf-8") as f:
            saved = json.load(f)
        self.assertEqual(saved[0]["prompt"], "Test prompt")
