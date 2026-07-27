"""Smoke tests for the project bootstrap."""

import importlib
import unittest


class BootstrapImportTest(unittest.TestCase):
    """Confirm that the pretest package is importable."""

    def test_pretest_package_imports(self) -> None:
        module = importlib.import_module("experiments_lab.pretest")

        self.assertEqual(module.__name__, "experiments_lab.pretest")


if __name__ == "__main__":
    unittest.main()
