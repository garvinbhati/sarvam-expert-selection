import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean

import selector
import results


class SelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layers = selector.load_layers()

    def test_reference_reproduction(self):
        self.assertEqual(selector.verify(), 496)

    def test_exact_budget_and_ids(self):
        for domain in selector.RECIPES:
            for rows in self.layers.values():
                chosen, changes = selector.select(rows, domain)
                self.assertEqual(sorted(set(chosen)), chosen)
                self.assertEqual(len(chosen), 80)
                self.assertLessEqual(len(changes), 6)
                self.assertTrue(set(chosen) <= set(rows))

    def test_guard_swaps(self):
        for d, expected in (("math", 78), ("code", 84)):
            count = sum(len(selector.select(row, d)[1]) for row in self.layers.values())
            self.assertEqual(count, expected)

    def test_full_width(self):
        self.assertEqual(selector.select(self.layers[1], "code", 128), (list(range(128)), []))

    def test_impossible_budget(self):
        for n in (0, 23, 129):
            with self.assertRaises(ValueError):
                selector.select(self.layers[1], "math", n)

    def test_bad_input(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"bad.csv"
            row = "1,0," + ",".join("0" for _ in selector.FIELDS)
            header = "layer,expert," + ",".join(selector.FIELDS)
            for content in ("layer,expert\n", header+"\n"+row+"\n"+row,
                            header+"\n"+row[:-1]+"nan"):
                p.write_text(content)
                with self.assertRaises(ValueError):
                    selector.load_layers(p)

    def test_replayed_caps(self):
        rows = [r for r in results.records("generation") if r["dataset"] == "aime25"]
        self.assertEqual(len(rows), 120)
        self.assertEqual(len(results.by_problem(rows)), 30)
        for cap, num in [(16384, 80), (32768, 102), (65536, 108)]:
            self.assertAlmostEqual(mean(results.by_problem(rows, cap)), num/120)
        with self.assertRaises(ValueError):
            results.by_problem(rows+rows[:1])

    def test_baseline_and_protected_disagree(self):
        for d in selector.RECIPES:
            self.assertNotEqual(selector.build(self.layers,d,80),selector.build(self.layers,d,80,False))


if __name__ == "__main__":
    unittest.main()
