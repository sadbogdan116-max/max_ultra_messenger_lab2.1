# МТ-202
# Кравченко Андрей — проверил порядок выдачи при равных оценках.
# Давлатов Мансур — проверил расчёт Hit@5 и MRR@5 на примерах.

"""Проверка ранжирования и метрик на небольших примерах."""

import unittest

import pandas as pd

import lab2


class RuleTests(unittest.TestCase):
    def test_baseline_distinct_words_and_ties(self):
        docs = pd.DataFrame([
            ["x3", "арфа", "струнные", "струны арфа"],
            ["x1", "арфа", "струнные", "педаль"],
            ["x2", "арфа", "струнные", "педаль звук"],
        ], columns=lab2.SCHEMAS["documents"][1])
        found = lab2.WordSearch(docs).search("Арфа арфа педаль!")
        self.assertEqual(found, [("x1", 2), ("x2", 2), ("x3", 1)])

    def test_metric_cutoff_and_unlabelled_queries(self):
        class Example:
            def search(self, text):
                return {"one": [("x", 1)], "five": [(k, 1) for k in "abcdx"], "miss": []}[text]

        questions = {"1": "one", "2": "five", "3": "miss", "4": "hidden"}
        dev = pd.DataFrame({"query_id": ["1", "2", "3"], "relevant_document_id": ["x"] * 3})
        hit, mrr, ranks = lab2.evaluate(Example(), questions, dev)
        self.assertEqual(ranks, {"1": 1, "2": 5, "3": 0})
        self.assertAlmostEqual(hit, 2/3)
        self.assertAlmostEqual(mrr, 0.4)


if __name__ == "__main__":
    unittest.main()
