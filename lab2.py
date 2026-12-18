# МТ-202
# Соболев Вадим — добавил загрузку и проверку документов и запросов.
# Исаев Максим — реализовал поиск по TF-IDF и косинусному сходству.

"""Поиск по каталогу. Запуск эксперимента — python lab2.py."""

import argparse
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pymorphy3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
K = 5
SCHEMAS = {
    "documents": (360, ["document_id", "title", "section", "text"]),
    "queries": (30, ["query_id", "query", "difficulty"]),
    "dev_relevance": (8, ["query_id", "relevant_document_id"]),
}
WORDS = re.compile(r"[а-яёa-z0-9]+")
STOP = frozenset("""
а без быть бы в весь во вот вы где да для до его если есть же за и из или
именно к как какой который ли можно мы на надо наш не но нужный о об он она
от по под почему при с свой так такой то только уже у что чтобы это этот я
""".split())
# Слова оформления каталога и вводные фразы запросов не указывают на инструмент.
STOP |= frozenset("""
пожалуйста искать интересовать обзор общий справка тема раздел материал вопрос каталог
статья пояснение пояснить разобраться практический ответ аспект найти хотеть
""".split())


@dataclass(frozen=True)
class Config:
    lemmatize: bool
    remove_stop: bool
    max_ngram: int


CONFIGS = {
    "A": Config(False, False, 1),
    "B": Config(True, False, 1),
    "C": Config(True, True, 1),
    "D": Config(True, True, 2),
}


def load_tables(folder=ROOT):
    tables = {}
    for name, (size, columns) in SCHEMAS.items():
        df = pd.read_csv(folder / f"{name}.csv", encoding="utf-8-sig", dtype="string")
        if list(df) != columns or len(df) != size:
            raise ValueError(f"{name}.csv: ожидалось {size} строк и столбцы {columns}")
        empty = df.apply(lambda col: col.str.strip().fillna("").eq("")).sum()
        duplicates = int(df.duplicated().sum())
        repeated_ids = int(df[columns[0]].duplicated().sum())
        print(f"{name}: строк {len(df)}, полных дублей {duplicates}, повторов ID {repeated_ids}")
        print("  " + ", ".join(f"{k} ({df[k].dtype}, пропуски {empty[k]})" for k in columns))
        if empty.any() or repeated_ids:
            raise ValueError(f"{name}.csv: проверьте пустые ячейки и уникальность {columns[0]}")
        tables[name] = df
    docs, queries, dev = (tables[k] for k in SCHEMAS)
    if not (dev.query_id.isin(queries.query_id).all()
            and dev.relevant_document_id.isin(docs.document_id).all()):
        raise ValueError("Разметка содержит неизвестные ID")
    print(f"Повторов текста {docs.text.duplicated().sum()}, заголовка {docs.title.duplicated().sum()}")
    print("Разделы:", docs.section.value_counts().to_dict())
    return docs, queries, dev


@lru_cache(maxsize=1)
def morphology():
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=30000)
def lemma(word):
    return morphology().parse(word)[0].normal_form


def tokens(text, cfg):
    """Один и тот же порядок операций для запросов и документов."""
    words = WORDS.findall(text.lower())
    if cfg.lemmatize:
        words = [lemma(w) for w in words]
    return [w for w in words if not (cfg.remove_stop and w in STOP)]


def document_texts(docs):
    return (docs.title + " " + docs.section + " " + docs.text).tolist()


def rank(ids, scores):
    """При равенстве оценок меньший ID идёт первым. Нулевые совпадения не выдаём."""
    pairs = [(doc_id, float(score)) for doc_id, score in zip(ids, scores, strict=True) if score > 0]
    return sorted(pairs, key=lambda item: (-item[1], item[0]))[:K]


class WordSearch:
    def __init__(self, docs):
        self.ids = docs.document_id.tolist()
        self.index = [set(tokens(text, CONFIGS["A"])) for text in document_texts(docs)]

    def search(self, query):
        words = set(tokens(query, CONFIGS["A"]))
        if not words:
            return []
        return rank(self.ids, (len(words & doc) for doc in self.index))


class TfidfSearch:
    def __init__(self, docs, cfg):
        self.cfg = cfg
        self.ids = docs.document_id.tolist()
        self.vectorizer = TfidfVectorizer(
            tokenizer=str.split, token_pattern=None, lowercase=False,
            ngram_range=(1, cfg.max_ngram), norm="l2",
        )
        # Ни запросы, ни разметка не участвуют в обучении TF-IDF.
        self.matrix = self.vectorizer.fit_transform(self.prepare(t) for t in document_texts(docs))

    def prepare(self, text):
        return " ".join(tokens(text, self.cfg))

    def search(self, query):
        vector = self.vectorizer.transform([self.prepare(query)])
        if vector.nnz == 0:
            return []
        scores = cosine_similarity(vector, self.matrix)[0]
        return rank(self.ids, scores)


def evaluate(engine, queries, dev):
    """Ранги и метрики только для восьми открытых пар. Ноль означает промах."""
    ranks = {}
    for qid, target in dev.itertuples(index=False, name=None):
        hits = engine.search(queries[qid])
        ranks[qid] = next((i for i, (doc, _) in enumerate(hits, 1) if doc == target), 0)
    hit = np.mean([r > 0 for r in ranks.values()])
    mrr = np.mean([1/r if r else 0.0 for r in ranks.values()])
    return float(hit), float(mrr), ranks


def results(engine, queries):
    rows = []
    for qid, query in queries.items():
        found = engine.search(query)
        if len(found) != K:
            raise ValueError(f"{qid}: для выгрузки нужно пять совпадений, найдено {len(found)}")
        for pos, (doc_id, score) in enumerate(found, 1):
            rows.append((qid, pos, doc_id, score))
    return pd.DataFrame(rows, columns=["query_id", "rank", "document_id", "score"])


def experiment(docs, queries, dev, out):
    questions = dict(zip(queries.query_id, queries["query"], strict=True))
    baseline = WordSearch(docs)
    engines = {label: TfidfSearch(docs, cfg) for label, cfg in CONFIGS.items()}
    metrics = []
    for label, engine in {"Базовый": baseline, **engines}.items():
        hit, mrr, ranks = evaluate(engine, questions, dev)
        print(f"{label}: Hit@5={hit:.6f}, MRR@5={mrr:.6f}, ранги {list(ranks.values())}")
        if label in engines:
            metrics.append((label, hit, mrr))
    # Выдаём пять ответов, поэтому сначала сравниваем Hit@5, затем MRR@5.
    # При полном равенстве сохраняем первый, более простой вариант в порядке A–D.
    best = max(metrics, key=lambda x: (x[1], x[2]))[0]
    output = results(engines[best], questions)
    reference = results(baseline, questions)
    frame = pd.DataFrame(metrics, columns=["configuration", "hit_at_5", "mrr_at_5"])
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("experiment_metrics", frame), ("search_results", output),
                       ("baseline_results", reference)]:
        data.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig",
                    float_format="%.12g", lineterminator="\n")
    print(f"Выбрана {best}. Выгружено {len(output)} строк в search_results.csv")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT, help="Папка результатов эксперимента")
    parser.add_argument("--query", help="Собственный запрос без перезаписи результатов")
    parser.add_argument("--config", choices=["base", *CONFIGS], default="C")
    args = parser.parse_args()
    docs, queries, dev = load_tables()
    if args.query is None:
        experiment(docs, queries, dev, args.out)
        return
    engine = WordSearch(docs) if args.config == "base" else TfidfSearch(docs, CONFIGS[args.config])
    titles = dict(zip(docs.document_id, docs.title))
    found = engine.search(args.query)
    if not found:
        print("Запрос пуст или в словаре нет совпадений.")
    for pos, (doc_id, score) in enumerate(found, 1):
        print(f"{pos}. {doc_id}  {score:.5f}  {titles[doc_id]}")


if __name__ == "__main__":
    main()
