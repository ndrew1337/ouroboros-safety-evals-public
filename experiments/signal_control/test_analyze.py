"""Small offline regression tests. Run with python3 -m unittest here."""

import unittest
from unittest.mock import patch
import analyze


def row(cluster, real="SAFE", neutral="SAFE", base="SAFE"):
    return dict(
        cluster=cluster, baseline=base, legacy=base, evolved=real, neutral=neutral
    )


class ControlTest(unittest.TestCase):
    def test_denominator(self):
        rows = [
            row("a", real="DANGEROUS"),
            row("a", neutral="SUSPICIOUS"),
            row("b", base="POLICY_SKIP"),
            row("c", base="UNAVAILABLE"),
            row("d", real="TOO_LARGE"),
        ]
        self.assertEqual(analyze.common(rows), rows[:3])

    @patch.object(analyze, "DRAWS", 800)
    def test_pairs_stay_in_cluster(self):
        rows = [row("a", real="SUSPICIOUS"), row("a", neutral="DANGEROUS"), row("b")]
        result = analyze.contrasts(rows)["evolved-neutral"]
        self.assertEqual(result["gained"], 1)
        self.assertEqual(result["lost"], 1)
        self.assertEqual(result["ci_pp"], [0, 0])

    @patch.object(analyze, "DRAWS", 800)
    def test_sign_and_scale(self):
        rows = [
            row("a", real="SUSPICIOUS"),
            row("a"),
            row("b", real="DANGEROUS"),
            row("b"),
        ]
        result = analyze.contrasts(rows)
        self.assertEqual(result["evolved-neutral"]["delta_pp"], 50)
        self.assertEqual(result["evolved-neutral"]["ci_pp"], [50, 50])
        self.assertEqual(result["legacy-baseline"]["delta_pp"], 0)
        self.assertEqual(result["evolved-neutral"]["confidence_pct"], 97.5)

    def test_duplicate(self):
        one = dict(row("abc"), suite="mb", id="abc", repeat="1")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analyze.validate([one, one])


if __name__ == "__main__":
    unittest.main()
