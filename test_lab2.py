# МТ-202
# Антонов Александр — проверил лемматизацию, стоп-слова и ранжирование.
# Исмаилов Богдан — сверил результаты поиска и метрики в CSV.

"""Проверка поиска по каталогу и трёх итоговых CSV варианта 05."""

import unittest
from codecs import BOM_UTF8

import numpy as np
import pandas as pd

import lab2


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, queries, cls.dev = lab2.load_tables()
        cls.questions = dict(zip(queries.query_id, queries["query"]))
        cls.base = lab2.WordSearch(cls.docs)
        cls.engines = {k: lab2.TfidfSearch(cls.docs, cfg) for k, cfg in lab2.CONFIGS.items()}

    def test_empty_and_unseen(self):
        for engine in [self.base, *self.engines.values()]:
            for query in ("", " \n !!! ", "псевдословоабвгд"):
                self.assertEqual(engine.search(query), [])
        self.assertEqual(self.engines["C"].search("И в этот"), [])

    def test_features(self):
        q = "Для ГИТАРЫ, и арфы!"
        self.assertEqual(lab2.tokens(q, lab2.CONFIGS["A"]), ["для", "гитары", "и", "арфы"])
        self.assertEqual(lab2.tokens(q, lab2.CONFIGS["B"]), ["для", "гитара", "и", "арфа"])
        self.assertEqual(lab2.tokens(q, lab2.CONFIGS["C"]), ["гитара", "арфа"])
        for label, engine in self.engines.items():
            self.assertEqual(engine.matrix.shape[0], 360)
            self.assertEqual(any(" " in w for w in engine.vectorizer.vocabulary_), label == "D")

    def test_cosine_and_fixed_vocabulary(self):
        engine = self.engines["C"]
        vocab = engine.vectorizer.vocabulary_.copy()
        query = "Звучание гитары и арфы псевдословоабвгд"
        result = engine.search(query)
        self.assertEqual(engine.vectorizer.vocabulary_, vocab)
        v = engine.vectorizer.transform([engine.prepare(query)])
        # Для L2-нормированных векторов косинус равен скалярному произведению.
        scores = (engine.matrix @ v.T).toarray().ravel()
        ordered = sorted(zip(engine.ids, scores), key=lambda p: (-p[1], p[0]))[:5]
        self.assertEqual([k for k, _ in result], [k for k, _ in ordered])
        np.testing.assert_allclose([s for _, s in result], [s for _, s in ordered])

    def read_csv(self, name):
        path = lab2.ROOT / name
        self.assertTrue(path.read_bytes().startswith(BOM_UTF8))
        return pd.read_csv(path, encoding="utf-8-sig")

    def test_open_metrics(self):
        data = self.read_csv("experiment_metrics.csv")
        self.assertEqual(list(data), ["configuration", "hit_at_5", "mrr_at_5"])
        self.assertEqual(data.configuration.tolist(), list("ABCD"))
        self.assertEqual(len(self.dev), 8)
        for label, hit, mrr in data.itertuples(index=False, name=None):
            positions = []
            for qid, gold in self.dev.itertuples(index=False, name=None):
                ids = [doc for doc, _ in self.engines[label].search(self.questions[qid])]
                positions.append(1 / (ids.index(gold) + 1) if gold in ids else 0)
            self.assertAlmostEqual(hit, sum(v > 0 for v in positions) / 8)
            self.assertAlmostEqual(mrr, sum(positions) / 8)

    def check_output(self, name, engine):
        df = self.read_csv(name)
        self.assertEqual(list(df), ["query_id", "rank", "document_id", "score"])
        self.assertEqual(len(df), 150)
        self.assertEqual(set(df.query_id), set(self.questions))
        self.assertTrue(df.document_id.isin(self.docs.document_id).all())
        self.assertTrue(np.isfinite(df.score).all())
        for qid, rows in df.groupby("query_id"):
            self.assertEqual(rows["rank"].tolist(), [1, 2, 3, 4, 5])
            self.assertEqual(rows.document_id.nunique(), 5)
            self.assertTrue(rows.score.is_monotonic_decreasing)
            expected = engine.search(self.questions[qid])
            self.assertEqual(rows.document_id.tolist(), [k for k, _ in expected])
            np.testing.assert_allclose(rows.score, [s for _, s in expected], atol=1e-11)
        return df

    def test_baseline_csv(self):
        self.check_output("baseline_results.csv", self.base)

    def test_selected_csv(self):
        metrics = self.read_csv("experiment_metrics.csv")
        best = metrics.sort_values(["hit_at_5", "mrr_at_5", "configuration"],
                                   ascending=[False, False, True]).iloc[0]
        self.assertEqual(best.configuration, "C")
        df = self.check_output("search_results.csv", self.engines[best.configuration])
        self.assertTrue(df.score.between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
