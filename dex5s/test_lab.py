import tempfile
import unittest
from pathlib import Path

from lab import evaluate


class LabTest(unittest.TestCase):
    def test_candidates(self):
        scores = [evaluate(Path(__file__).with_name(f)) for f in ('static.py', 'curl.py', 'solution.py')]
        self.assertEqual(scores[-1]['frames'], 1440)
        self.assertLess(scores[0]['reward'], scores[1]['reward'])
        self.assertLess(scores[1]['reward'], scores[2]['reward'])

    def test_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'candidate.py'
            path.write_bytes(b'def predict(p,q):return q\n'.ljust(499))
            self.assertEqual(evaluate(path)['bytes'], 499)
            for code in [path.read_bytes()+b' ', b'def predict(p,q):return p',
                         b'def predict(p,q):return [float("nan")]*22']:
                path.write_bytes(code)
                with self.assertRaises(ValueError):
                    evaluate(path)
