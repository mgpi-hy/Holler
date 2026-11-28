"""A beat's frequency is the fraction of works containing it, not occurrences."""
import unittest
from holler_ml.beats.templates import (
    compute_templates_by_desire_type,
    compute_templates_by_pacing_cluster,
)

class TemplateFrequencyTests(unittest.TestCase):
    def test_repeated_beats_count_once_per_work(self):
        works = [
            {"work": "one", "desire_type": "Acquisition", "beats": [
                {"beat_type": "Escalation", "normalized_position": p}
                for p in (0.2, 0.4, 0.6)
            ]},
            {"work": "two", "desire_type": "Acquisition", "beats": []},
        ]
        templates = [
            compute_templates_by_desire_type(works)["Acquisition"],
            compute_templates_by_pacing_cluster(works, {"one": 0, "two": 0})["0"],
        ]
        for template in templates:
            with self.subTest(template=template):
                stats = template["beats"]["Escalation"]
                self.assertEqual(stats["frequency"], 0.5)
                self.assertEqual(stats["count"], 3)
                self.assertAlmostEqual(stats["mean_position"], 0.4)

if __name__ == "__main__":
    unittest.main()
