from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import log2


@dataclass(frozen=True, slots=True)
class RetrievalMetricResult:
    k: int
    retrieved_count: int
    relevant_count: int
    relevant_retrieved: int
    precision: float
    recall: float
    hit_rate: float
    mrr: float
    ndcg: float


class RetrievalMetrics:
    @staticmethod
    def validate_k(k: int) -> None:
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer.")

    @staticmethod
    def validate_relevance(
        relevance: Mapping[str, int],
    ) -> None:
        for evidence_id, grade in relevance.items():
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise ValueError("Evidence IDs must be non-empty strings.")

            if type(grade) is not int or not 0 <= grade <= 3:
                raise ValueError("Relevance grades must be integers from 0 to 3.")

    @staticmethod
    def ranked_grades(
        retrieved_ids: Sequence[str],
        relevance: Mapping[str, int],
        k: int,
    ) -> list[int]:
        seen: set[str] = set()
        grades: list[int] = []

        for evidence_id in retrieved_ids[:k]:
            if evidence_id in seen:
                grades.append(0)
                continue

            seen.add(evidence_id)
            grades.append(relevance.get(evidence_id, 0))

        return grades

    @staticmethod
    def discounted_cumulative_gain(
        grades: Sequence[int],
    ) -> float:
        return sum(
            (2**grade - 1) / log2(rank + 1)
            for rank, grade in enumerate(grades, start=1)
        )

    @classmethod
    def evaluate(
        cls,
        retrieved_ids: Sequence[str],
        relevance: Mapping[str, int],
        k: int,
    ) -> RetrievalMetricResult:
        cls.validate_k(k)
        cls.validate_relevance(relevance)

        if isinstance(retrieved_ids, (str, bytes)):
            raise TypeError("Retrieved IDs must be a sequence of IDs.")

        for evidence_id in retrieved_ids:
            if not isinstance(evidence_id, str) or not evidence_id.strip():
                raise ValueError("Retrieved IDs must be non-empty strings.")

        grades = cls.ranked_grades(
            retrieved_ids,
            relevance,
            k,
        )

        relevant_count = sum(grade > 0 for grade in relevance.values())

        relevant_retrieved = sum(grade > 0 for grade in grades)

        precision = relevant_retrieved / k

        recall = relevant_retrieved / relevant_count if relevant_count else 0.0

        hit_rate = float(relevant_retrieved > 0)

        mrr = next(
            (1.0 / rank for rank, grade in enumerate(grades, start=1) if grade > 0),
            0.0,
        )

        dcg = cls.discounted_cumulative_gain(grades)

        ideal_grades = sorted(
            relevance.values(),
            reverse=True,
        )[:k]

        idcg = cls.discounted_cumulative_gain(ideal_grades)

        ndcg = dcg / idcg if idcg else 0.0

        return RetrievalMetricResult(
            k=k,
            retrieved_count=len(grades),
            relevant_count=relevant_count,
            relevant_retrieved=relevant_retrieved,
            precision=precision,
            recall=recall,
            hit_rate=hit_rate,
            mrr=mrr,
            ndcg=ndcg,
        )
