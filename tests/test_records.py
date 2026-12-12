import copy
import unittest

from retrieval.report import ROOT, load, render, validate


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.plan = load(ROOT / "evidence/raw")

    def test_published_table(self):
        self.assertEqual(render(self.records, self.plan).encode(),
                         (ROOT / "evidence/RESULTS.md").read_bytes())

    def test_dropped_pair(self):
        trial = copy.deepcopy(self.records["base"][0])
        trial["samples"].pop()
        with self.assertRaisesRegex(ValueError, "duplicate batches"):
            validate(trial)

    def test_altered_score(self):
        trial = copy.deepcopy(self.records["base"][0])
        trial["rankings"]["certified"][0][0][1] += 1
        with self.assertRaisesRegex(ValueError, "incorrect exact"):
            validate(trial)
