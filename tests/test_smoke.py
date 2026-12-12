import unittest
import os

from retrieval.bench import BASE, experiment, preflight


class Smoke(unittest.TestCase):
    def test_matched_trial(self):
        if os.getenv("RETRIEVAL_PORTABLE") != "1":
            preflight()  # strict benchmark-host binary64 digest
        trial = experiment(dict(BASE, n=64, d=16, block=13), 111, passes=1)
        self.assertEqual(trial["certificates"], 64*16)
        self.assertEqual(trial["rankings"]["certified"], trial["gold"])
        self.assertEqual(len(trial["samples"]), 4)
