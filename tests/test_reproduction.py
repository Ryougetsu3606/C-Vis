from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from src.answers import majority, matches
from src.evaluation import benchmark_case, benchmark_matches
from src.synthesis import render_code


class ScoringTest(TestCase):
    def test_mmstar_accepts_choice_text_without_separator(self):
        row = {
            "question": "What is visible?\nOptions: A: A park bench., B: The sea, C: A forest, D: A bridge",
            "answer": "A",
        }
        case, _ = benchmark_case("mmstar", row, {})
        self.assertTrue(benchmark_matches("<answer>A park bench.</answer>", case))
        self.assertTrue(benchmark_matches("<answer>A</answer>", case))
        self.assertFalse(benchmark_matches("<answer>The sea</answer>", case))

    def test_vote_and_reward_treat_percent_as_fraction(self):
        solution = {"answer": "50%"}
        self.assertTrue(matches("<answer>0.5</answer>", solution))
        self.assertFalse(matches("<answer>50</answer>", solution))
        responses = ["<answer>50%</answer>", r"<answer>50\%</answer>", "<answer>0.5</answer>", "<answer>50</answer>"]
        self.assertEqual(majority(responses, 0.3), "50%")


class RendererTest(TestCase):
    def test_render_uses_local_python_with_filtered_environment(self):
        code = """
import os
from PIL import Image
assert os.environ["MPLBACKEND"] == "Agg"
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert "HF_TOKEN" not in os.environ
Image.new("RGB", (32, 32), "white").save(os.environ["OUTPUT_IMAGE"])
"""
        with TemporaryDirectory() as root, patch.dict("os.environ", {"HF_TOKEN": "test"}):
            directory = Path(root) / "attempt"
            self.assertIsNone(render_code(self.fenced(code), directory, {"render_timeout": 5}))
            with Image.open(directory / "image.png") as image:
                self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))

    def test_runtime_error_returns_diagnostics(self):
        with TemporaryDirectory() as root:
            code = 'import sys\nprint("x" * 8192, file=sys.stderr)\nraise ValueError("bad plot")'
            error = render_code(self.fenced(code), Path(root), {"render_timeout": 5})
            self.assertIn("ValueError: bad plot", error)
            self.assertLessEqual(len(error), 4096)

    def test_timeout_stops_renderer(self):
        with TemporaryDirectory() as root:
            code = "import time\ntime.sleep(10)"
            error = render_code(self.fenced(code), Path(root), {"render_timeout": 1})
            self.assertEqual(error, "Renderer timed out after 1 seconds.")

    @staticmethod
    def fenced(code):
        fence = chr(96) * 3
        return f"{fence}python\n{code}\n{fence}"
