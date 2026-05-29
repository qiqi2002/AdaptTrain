import importlib
import unittest


class TrainEntrypointTests(unittest.TestCase):
    def test_train_entrypoint_imports_without_ml_dependencies(self):
        module = importlib.import_module("lora_filter.train_sft")

        self.assertTrue(callable(module.main))


if __name__ == "__main__":
    unittest.main()
