import re
import unicodedata
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AnswerMetricResult:
    exact_match: float
    token_precision: float
    token_recall: float
    token_f1: float


class AnswerMetrics:
    @staticmethod
    def normalize(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("\u00ad", "").casefold()
        return " ".join(text.split())

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        return re.findall(
            r"[^\W_]+(?:[.,][0-9]+)?",
            cls.normalize(text),
        )

    @classmethod
    def exact_match(
        cls,
        answer: str,
        reference: str,
    ) -> float:
        return float(cls.normalize(answer) == cls.normalize(reference))

    @classmethod
    def evaluate(
        cls,
        answer: str,
        reference: str,
    ) -> AnswerMetricResult:
        predicted = cls.tokenize(answer)
        expected = cls.tokenize(reference)

        overlap = sum((Counter(predicted) & Counter(expected)).values())

        precision = overlap / len(predicted) if predicted else 0.0

        recall = overlap / len(expected) if expected else 0.0

        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

        return AnswerMetricResult(
            exact_match=cls.exact_match(answer, reference),
            token_precision=precision,
            token_recall=recall,
            token_f1=f1,
        )
