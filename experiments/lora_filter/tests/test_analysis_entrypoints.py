import importlib
import unittest


class AnalysisEntrypointTests(unittest.TestCase):
    def test_analysis_modules_import_without_ml_dependencies(self):
        for module_name in [
            "lora_filter.merge_lora",
            "lora_filter.eval_generate",
            "lora_filter.analyze_spectrum",
            "lora_filter.analyze_subspace",
        ]:
            module = importlib.import_module(module_name)
            self.assertTrue(callable(module.main))


if __name__ == "__main__":
    unittest.main()
