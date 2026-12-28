"""Information-retrieval evaluation runner for BaliExploreSearch.

Computes Precision@K, Recall@K, F1@K, Mean Reciprocal Rank (MRR),
and Mean Average Precision (MAP) against a ground-truth query set.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from ir_engine import BaliExploreSearch, PROJECT_DIR


DEFAULT_QUERIES_PATH = PROJECT_DIR / "eval_queries.json"


@dataclass(frozen=True)
class EvalQuery:
    query_id: str
    query: str
    category: str
    relevant_docs: tuple[str, ...]


@dataclass(frozen=True)
class QueryMetrics:
    query_id: str
    query: str
    relevant_docs: list[str]
    retrieved_top_k: list[str]
    hits_at_k: int
    precision_at_k: float
    recall_at_k: float
    f1_at_k: float
    reciprocal_rank: float
    average_precision: float


@dataclass(frozen=True)
class EvaluationSummary:
    k: int
    total_queries: int
    total_documents: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mean_f1_at_k: float
    mrr: float
    map_score: float
    per_query: list[QueryMetrics]


def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(items))


def load_eval_queries(path: Path) -> list[EvalQuery]:
    try:
        raw_items = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Gagal membaca file query evaluasi {path}: {exc}") from exc

    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(
            f"File {path} harus berisi daftar query evaluasi yang tidak kosong."
        )

    queries: list[EvalQuery] = []
    for index, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            raise ValueError(
                f"Entri ke-{index} pada {path} harus berupa objek JSON."
            )
        query_id = item.get("query_id")
        query_text = item.get("query")
        if not isinstance(query_id, str) or not query_id.strip():
            raise ValueError(
                f"Entri ke-{index} wajib memiliki query_id berupa string non-kosong."
            )
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError(
                f"Query {query_id} wajib memiliki field query berupa string non-kosong."
            )
        relevant = item.get("relevant_docs")
        if (
            not isinstance(relevant, list)
            or not relevant
            or not all(isinstance(doc_id, str) and doc_id.strip() for doc_id in relevant)
        ):
            raise ValueError(
                f"Query {query_id} wajib memiliki relevant_docs berisi daftar doc_id non-kosong."
            )
        category = item.get("category", "")
        if not isinstance(category, str):
            raise ValueError(f"Query {query_id} memiliki category yang tidak valid.")
        queries.append(
            EvalQuery(
                query_id=query_id.strip(),
                query=query_text.strip(),
                category=category.strip(),
                relevant_docs=tuple(doc_id.strip() for doc_id in relevant),
            )
        )
    return queries


def compute_precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / k


def compute_recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    top_k = _dedupe_preserve_order(retrieved)[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant)
    return hits / len(relevant)


def compute_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def compute_reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(_dedupe_preserve_order(retrieved), start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def compute_average_precision(retrieved: Sequence[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(_dedupe_preserve_order(retrieved), start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / len(relevant)


def evaluate_engine(
    engine: BaliExploreSearch,
    queries: Sequence[EvalQuery],
    k: int = 5,
) -> EvaluationSummary:
    if k <= 0:
        raise ValueError("Nilai k harus lebih besar dari 0.")
    if not queries:
        raise ValueError("Daftar query evaluasi tidak boleh kosong.")

    known_doc_ids = {doc.doc_id for doc in engine.documents}
    per_query: list[QueryMetrics] = []

    for eval_query in queries:
        unknown = [
            doc_id for doc_id in eval_query.relevant_docs if doc_id not in known_doc_ids
        ]
        if unknown:
            raise ValueError(
                f"Query {eval_query.query_id} merujuk doc_id yang tidak ada di korpus: {unknown}"
            )

        relevant_set = set(eval_query.relevant_docs)
        results = engine.search(eval_query.query)
        ranked_ids = [result.document.doc_id for result in results]
        top_k = ranked_ids[:k]
        hits_at_k = sum(1 for doc_id in top_k if doc_id in relevant_set)

        p_at_k = compute_precision_at_k(ranked_ids, relevant_set, k)
        r_at_k = compute_recall_at_k(ranked_ids, relevant_set, k)
        f1_at_k = compute_f1(p_at_k, r_at_k)
        rr = compute_reciprocal_rank(ranked_ids, relevant_set)
        ap = compute_average_precision(ranked_ids, relevant_set)

        per_query.append(
            QueryMetrics(
                query_id=eval_query.query_id,
                query=eval_query.query,
                relevant_docs=list(eval_query.relevant_docs),
                retrieved_top_k=top_k,
                hits_at_k=hits_at_k,
                precision_at_k=p_at_k,
                recall_at_k=r_at_k,
                f1_at_k=f1_at_k,
                reciprocal_rank=rr,
                average_precision=ap,
            )
        )

    total = len(per_query)
    return EvaluationSummary(
        k=k,
        total_queries=total,
        total_documents=len(engine.documents),
        mean_precision_at_k=sum(m.precision_at_k for m in per_query) / total,
        mean_recall_at_k=sum(m.recall_at_k for m in per_query) / total,
        mean_f1_at_k=sum(m.f1_at_k for m in per_query) / total,
        mrr=sum(m.reciprocal_rank for m in per_query) / total,
        map_score=sum(m.average_precision for m in per_query) / total,
        per_query=per_query,
    )


def format_report(summary: EvaluationSummary) -> str:
    lines = [
        f"Evaluasi BaliExplore IR (K={summary.k}, {summary.total_queries} query, {summary.total_documents} dokumen)",
        "",
        f"| ID  | Query | Relevan | Top-{summary.k} | P@{summary.k} | R@{summary.k} | F1@{summary.k} | RR | AP |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary.per_query:
        safe_query = item.query.replace("|", r"\|")
        rel_str = ", ".join(item.relevant_docs)
        top_str = ", ".join(item.retrieved_top_k) if item.retrieved_top_k else "-"
        lines.append(
            f"| {item.query_id} | {safe_query} | {rel_str} | {top_str} "
            f"| {item.precision_at_k:.3f} | {item.recall_at_k:.3f} "
            f"| {item.f1_at_k:.3f} | {item.reciprocal_rank:.3f} | {item.average_precision:.3f} |"
        )
    lines.extend(
        [
            "",
            "Ringkasan Rata-rata:",
            f"- Precision@{summary.k}: {summary.mean_precision_at_k:.4f}",
            f"- Recall@{summary.k}:    {summary.mean_recall_at_k:.4f}",
            f"- F1@{summary.k}:        {summary.mean_f1_at_k:.4f}",
            f"- MRR:         {summary.mrr:.4f}",
            f"- MAP:         {summary.map_score:.4f}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluasi kualitas pencarian BaliExplore (Precision@K, Recall@K, F1@K, MRR, MAP)."
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Cutoff ranking K untuk Precision@K, Recall@K, dan F1@K (default: 3).",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=DEFAULT_QUERIES_PATH,
        help="Path ke file JSON berisi query uji dan relevant_docs.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Opsional: simpan hasil evaluasi lengkap ke file JSON.",
    )
    args = parser.parse_args()

    queries = load_eval_queries(args.queries)
    engine = BaliExploreSearch()
    summary = evaluate_engine(engine, queries, k=args.k)
    print(format_report(summary))

    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps(asdict(summary), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nHasil JSON tersimpan di: {args.json_out}")


if __name__ == "__main__":
    main()
