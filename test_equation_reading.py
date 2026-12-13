"""Check the speech adapter without loading OCR models or reading any PDF."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch


def converter():
    modules = ("fitz", "easyocr", "PIL", "numpy", "pix2tex", "pix2tex.cli",
               "image_to_text", "num2words")
    spec = importlib.util.spec_from_file_location(
        "equation_to_text", Path(__file__).with_name("equation_to_text.py"))
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: MagicMock() for name in modules}):
        spec.loader.exec_module(module)
    return module.MathToSpeech()


class EquationTests(unittest.TestCase):
    def test_original_reader_without_package(self):
        with patch.dict(sys.modules, {"mathphrase": None}):
            self.assertEqual(converter().process_latex_equation(r"\alpha"), "alpha")

    @unittest.skipUnless(importlib.util.find_spec("mathphrase"), "install Mathphrase for adapter tests")
    def test_exponent_boundary(self):
        reader = converter()
        self.assertEqual(reader.process_latex_equation("x^2+y"), "x squared plus y")
        self.assertEqual(reader.process_latex_equation("x^{2+y}"), "x to the power of 2 plus y end power")

    @unittest.skipUnless(importlib.util.find_spec("mathphrase"), "install Mathphrase for adapter tests")
    def test_unknown_command_uses_original_vocabulary(self):
        self.assertEqual(converter().process_latex_equation(r"\sin x"), "sine of x")
