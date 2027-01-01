from dataclasses import asdict
from statistics import mean
from time import perf_counter

from app.evaluation.answer_evaluator import AnswerEvaluator
from app.evaluation.dataset_models import EvaluationDataset
from app.models.rag import RAGRequest
from app.services.rag_service import RAGService

DEFAULT_CASE_IDS = (
    "TXT-001",
    "TXT-006",
    "TXT-009",
    "TXT-011",
    "TXT-015",
    "TXT-016",
)


class AnswerBenchmarkRunner:
    def __init__(self, rag_service=None):
        self.service = rag_service if rag_service is not None else RAGService()

    def run(
        self,
        dataset: EvaluationDataset,
        case_ids=DEFAULT_CASE_IDS,
        retrieval_strategy="reranked",
        top_k=5,
        max_requests=6,
    ) -> dict:
        case_ids = tuple(case_ids)

        if type(max_requests) is not int or max_requests < 1:
            raise ValueError("Invalid request budget.")

        if not case_ids:
            raise ValueError("At least one case is required.")

        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Duplicate case IDs.")

        if len(case_ids) > max_requests:
            raise ValueError("Request budget exceeded.")

        case_map = {
            case.case_id: case
            for case in dataset.cases
            if case.task.value == "text" and case.expected_outcome.value == "answer"
        }

        if any(case_id not in case_map for case_id in case_ids):
            raise ValueError("Unknown or unsupported case ID.")

        requests = [
            RAGRequest(
                query=case_map[case_id].question,
                document_ids=case_map[case_id].document_ids,
                retrieval_strategy=retrieval_strategy,
                top_k=top_k,
            )
            for case_id in case_ids
        ]

        results = []
        started = perf_counter()

        for case_id, request in zip(case_ids, requests, strict=True):
            case = case_map[case_id]

            query_started = perf_counter()
            response = self.service.ask(request)
            wall_time_ms = (perf_counter() - query_started) * 1000

            if response.question != case.question:
                raise ValueError("Response question mismatch.")

            if any(
                source.document_id not in case.document_ids
                for source in response.sources
            ):
                raise ValueError("Source document scope violation.")

            evaluation = AnswerEvaluator.evaluate(
                case,
                response.answer,
                response.status,
            )

            results.append(
                {
                    "case_id": case_id,
                    "question": case.question,
                    "reference_answer": case.reference_answer,
                    "expected_claims": [
                        claim.model_dump(mode="json") for claim in case.expected_claims
                    ],
                    "ground_truth_evidence": [
                        item.model_dump(mode="json") for item in case.evidence
                    ],
                    "response": response.model_dump(mode="json"),
                    "evaluation": asdict(evaluation),
                    "wall_time_ms": wall_time_ms,
                    "manual_review": {
                        "status": "pending",
                        "correctness": None,
                        "notes": None,
                    },
                }
            )

        evaluations = [result["evaluation"] for result in results]

        summary = {
            "evaluated_questions": len(results),
            "outcome_accuracy": mean(
                float(item["outcome_correct"]) for item in evaluations
            ),
            "mean_exact_match": mean(
                item["answer_metrics"]["exact_match"] for item in evaluations
            ),
            "mean_token_f1": mean(
                item["answer_metrics"]["token_f1"] for item in evaluations
            ),
            "mean_claim_coverage": mean(
                item["claim_metrics"]["claim_coverage"] for item in evaluations
            ),
            "mean_required_claim_coverage": mean(
                item["claim_metrics"]["required_claim_coverage"] for item in evaluations
            ),
            "forbidden_claim_cases": sum(
                bool(item["claim_metrics"]["forbidden_claim_matches"])
                for item in evaluations
            ),
            "mean_latency_ms": mean(result["wall_time_ms"] for result in results),
            "total_input_tokens": sum(
                result["response"]["usage"]["input_tokens"] for result in results
            ),
            "total_output_tokens": sum(
                result["response"]["usage"]["output_tokens"] for result in results
            ),
            "total_tokens": sum(
                result["response"]["usage"]["total_tokens"] for result in results
            ),
            "manual_reviews_pending": len(results),
        }

        return {
            "dataset_name": dataset.dataset_name,
            "dataset_version": dataset.dataset_version,
            "retrieval_strategy": retrieval_strategy,
            "top_k": top_k,
            "request_budget": max_requests,
            "rag_requests": len(results),
            "total_time_ms": (perf_counter() - started) * 1000,
            "summary": summary,
            "results": results,
        }
