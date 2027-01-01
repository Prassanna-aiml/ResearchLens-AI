import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"

sys.path.insert(0, str(BACKEND))

from app.evaluation.dataset_models import EvaluationDataset
from app.multimodal.asset_store import VisualAssetStore

TRANSFORMER = "bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697"

TPA = "f411822f67707b62a14694477f4da5210b982da33810d1f3aea9537741b354f2"

PAPERS = [
    {
        "document_id": TRANSFORMER,
        "arxiv_id": "1706.03762v7",
        "title": "Attention Is All You Need",
        "filename": "1706.03762v7.pdf",
        "page_count": 15,
    },
    {
        "document_id": TPA,
        "arxiv_id": "2501.06425v7",
        "title": "Tensor Product Attention Is All You Need",
        "filename": "2501.06425v7.pdf",
        "page_count": 46,
    },
]

CASES = []
PAGE_TEXT = {}
VISUAL_ASSETS = {}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")
    return re.sub(r"\s+", " ", text).strip().casefold()


def load_reference_material():
    store = VisualAssetStore(root_dir=BACKEND / "storage" / "visuals")

    for paper in PAPERS:
        document_id = paper["document_id"]
        path = BACKEND / "storage" / "uploads" / f"{document_id}.pdf"

        if hashlib.sha256(path.read_bytes()).hexdigest() != document_id:
            raise ValueError("PDF identity mismatch.")

        with pymupdf.open(path) as pdf:
            if len(pdf) != paper["page_count"]:
                raise ValueError("PDF page count mismatch.")

            PAGE_TEXT[document_id] = {
                page.number + 1: normalize(page.get_text(sort=True)) for page in pdf
            }

        manifest = store.load_manifest(document_id)
        VISUAL_ASSETS[document_id] = manifest.visuals

        print(
            paper["arxiv_id"],
            "pages:",
            len(PAGE_TEXT[document_id]),
            "visual assets:",
            len(manifest.visuals),
        )


def text_evidence(
    evidence_id,
    document_id,
    reference_text,
    grade=3,
    page_number=None,
):
    target = normalize(reference_text)

    if not target:
        raise ValueError("Empty reference evidence.")

    matches = [page for page, text in PAGE_TEXT[document_id].items() if target in text]

    if page_number is not None:
        if page_number not in matches:
            raise ValueError(
                f"{evidence_id}: reference not found "
                f"on selected page {page_number}. "
                f"Matching pages: {matches}"
            )
    else:
        if len(matches) != 1:
            raise ValueError(
                f"{evidence_id}: expected one matching page, found {matches}"
            )

        page_number = matches[0]

    return {
        "evidence_id": evidence_id,
        "document_id": document_id,
        "page_number": page_number,
        "modality": "text",
        "reference_text": reference_text,
        "relevance_grade": grade,
    }


def visual_evidence(
    evidence_id,
    document_id,
    label,
    reference_text,
    grade=3,
):
    matches = [
        item.asset
        for item in VISUAL_ASSETS[document_id]
        if normalize(item.asset.label) == normalize(label)
    ]

    if len(matches) != 1:
        raise ValueError(f"{evidence_id}: ambiguous or missing visual label.")

    asset = matches[0]

    if normalize(reference_text) not in normalize(asset.caption):
        raise ValueError(f"{evidence_id}: reference text not found in caption.")

    return {
        "evidence_id": evidence_id,
        "document_id": document_id,
        "page_number": asset.page_number,
        "modality": asset.visual_type.value,
        "reference_text": reference_text,
        "visual_label": asset.label,
        "relevance_grade": grade,
    }


def claim(claim_id, statement, evidence_ids):
    return {
        "claim_id": claim_id,
        "statement": statement,
        "evidence_ids": evidence_ids,
    }


def add_case(
    case_id,
    task,
    difficulty,
    question,
    document_ids,
    reference_answer=None,
    evidence=None,
    expected_claims=None,
    expected_outcome="answer",
    expected_tool=None,
    comparison_dimensions=None,
    forbidden_claims=None,
    tags=None,
):
    CASES.append(
        {
            "case_id": case_id,
            "task": task,
            "difficulty": difficulty,
            "question": question,
            "document_ids": document_ids,
            "expected_outcome": expected_outcome,
            "reference_answer": reference_answer,
            "evidence": evidence or [],
            "expected_claims": expected_claims or [],
            "expected_tool": expected_tool,
            "comparison_dimensions": comparison_dimensions or [],
            "forbidden_claims": forbidden_claims or [],
            "tags": tags or [],
        }
    )


def save_dataset():
    dataset = EvaluationDataset.model_validate(
        {
            "schema_version": 1,
            "dataset_name": "ResearchLens AI Research Benchmark",
            "dataset_version": "1.0.0",
            "description": (
                "Development benchmark grounded in two versioned research papers."
            ),
            "papers": PAPERS,
            "cases": CASES,
        }
    )

    path = ROOT / "evaluation" / "datasets" / "research_benchmark_v1.json"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dataset.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )

    print("Dataset saved:", path)
    print("Total cases:", len(dataset.cases))


def main():
    import sys
    from collections import Counter

    from evaluation_abstention_cases import populate_abstention_cases
    from evaluation_agentic_cases import populate_agentic_cases
    from evaluation_comparison_cases import populate_comparison_cases
    from evaluation_text_cases import populate_text_cases
    from evaluation_visual_cases import populate_visual_cases

    CASES.clear()
    PAGE_TEXT.clear()
    VISUAL_ASSETS.clear()

    load_reference_material()

    builder = sys.modules[__name__]

    populate_text_cases(builder)
    populate_visual_cases(builder)
    populate_agentic_cases(builder)
    populate_comparison_cases(builder)
    populate_abstention_cases(builder)

    expected = {
        "text": 20,
        "multimodal": 12,
        "agentic": 6,
        "comparison": 6,
        "abstention": 6,
    }

    actual = Counter(case["task"] for case in CASES)

    if actual != expected:
        raise ValueError(f"Unexpected task distribution: {actual}")

    save_dataset()

    print("Task distribution:", dict(actual))
    print("Benchmark generation: PASS")


if __name__ == "__main__":
    main()
