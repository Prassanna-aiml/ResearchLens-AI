import pytest

from app.ingestion.section_classifier import (
    SECTION_ALIASES,
    SectionClassifier,
    SectionType,
)


@pytest.fixture
def classifier():
    return SectionClassifier()


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Abstract", SectionType.ABSTRACT),
        ("Summary", SectionType.ABSTRACT),
        ("Introduction", SectionType.INTRODUCTION),
        ("Motivation", SectionType.INTRODUCTION),
        ("Background", SectionType.RELATED_WORK),
        ("Literature Review", SectionType.RELATED_WORK),
        ("Related Works", SectionType.RELATED_WORK),
        ("Methodology", SectionType.METHODOLOGY),
        ("Materials and Methods", SectionType.METHODOLOGY),
        ("Model Architecture", SectionType.METHODOLOGY),
        ("Proposed Framework", SectionType.METHODOLOGY),
        ("Training", SectionType.EXPERIMENTS),
        ("Experimental Setup", SectionType.EXPERIMENTS),
        ("Datasets", SectionType.EXPERIMENTS),
        ("Results", SectionType.RESULTS),
        ("Results and Discussion", SectionType.RESULTS),
        ("Ablation Study", SectionType.RESULTS),
        ("Discussion", SectionType.DISCUSSION),
        ("Error Analysis", SectionType.DISCUSSION),
        ("Limitations", SectionType.LIMITATIONS),
        ("Threats to Validity", SectionType.LIMITATIONS),
        ("Conclusion", SectionType.CONCLUSION),
        ("Future Work", SectionType.CONCLUSION),
        ("Acknowledgements", SectionType.ACKNOWLEDGEMENTS),
        ("Acknowledgments", SectionType.ACKNOWLEDGEMENTS),
        ("References", SectionType.REFERENCES),
        ("Bibliography", SectionType.REFERENCES),
        ("Appendix", SectionType.APPENDIX),
        ("Supplementary Material", SectionType.APPENDIX),
    ],
)
def test_scientific_heading_classification(
    classifier,
    title,
    expected,
):
    assert classifier.classify(title) == expected


@pytest.mark.parametrize(
    "title",
    [
        "INTRODUCTION",
        "introduction",
        "InTrOdUcTiOn",
        "  Introduction  ",
        "Introduction:",
        "Introduction.",
        "1 Introduction",
        "1. Introduction",
        "2.1 Introduction",
        "2.1.3 Introduction",
        "Ｉｎｔｒｏｄｕｃｔｉｏｎ",
    ],
)
def test_heading_normalization(classifier, title):
    assert classifier.classify(title) == (
        SectionType.INTRODUCTION
    )


def test_multiple_whitespace_normalization(classifier):
    assert classifier.classify(
        "  Related    Work  "
    ) == SectionType.RELATED_WORK


@pytest.mark.parametrize(
    "title",
    [
        "Appendix A",
        "Appendix B",
        "Appendix 1",
        "Appendix A: Additional Experiments",
        "Appendix B - Implementation Details",
        "APPENDIX C",
    ],
)
def test_appendix_variants(classifier, title):
    assert classifier.classify(title) == (
        SectionType.APPENDIX
    )


@pytest.mark.parametrize(
    "title",
    [
        "Positional Encoding",
        "Multi-Head Attention",
        "Why Self-Attention",
        "Attention Visualizations",
        "Unrecognized Scientific Heading",
        "Introduction to Quantum Mechanics",
        "Results from Previous Studies",
    ],
)
def test_unknown_heading(classifier, title):
    assert classifier.classify(title) == (
        SectionType.UNKNOWN
    )


@pytest.mark.parametrize(
    "title",
    ["", " ", "\n\t", ":", "..."],
)
def test_empty_heading(classifier, title):
    assert classifier.classify(title) == (
        SectionType.UNKNOWN
    )


@pytest.mark.parametrize(
    ("title", "parent_type"),
    [
        ("Positional Encoding", SectionType.METHODOLOGY),
        ("Multi-Head Attention", SectionType.METHODOLOGY),
        ("Optimizer", SectionType.EXPERIMENTS),
        ("Regularization", SectionType.EXPERIMENTS),
        ("Machine Translation", SectionType.RESULTS),
        ("Additional Figures", SectionType.APPENDIX),
        ("Unrecognized Heading", SectionType.UNKNOWN),
    ],
)
def test_parent_category_inheritance(
    classifier,
    title,
    parent_type,
):
    assert classifier.classify(
        title,
        parent_type=parent_type,
    ) == parent_type


def test_numbered_subsection_inherits_parent(classifier):
    assert classifier.classify(
        "3.5 Positional Encoding",
        parent_type=SectionType.METHODOLOGY,
    ) == SectionType.METHODOLOGY


def test_explicit_category_overrides_parent(classifier):
    assert classifier.classify(
        "Limitations",
        parent_type=SectionType.METHODOLOGY,
    ) == SectionType.LIMITATIONS


def test_appendix_overrides_parent(classifier):
    assert classifier.classify(
        "Appendix A",
        parent_type=SectionType.RESULTS,
    ) == SectionType.APPENDIX


def test_empty_heading_does_not_inherit_parent(classifier):
    assert classifier.classify(
        "",
        parent_type=SectionType.METHODOLOGY,
    ) == SectionType.UNKNOWN


def test_classifier_is_stateless(classifier):
    assert classifier.classify(
        "Optimizer",
        parent_type=SectionType.EXPERIMENTS,
    ) == SectionType.EXPERIMENTS

    assert classifier.classify(
        "Optimizer"
    ) == SectionType.UNKNOWN


def test_all_aliases_map_to_declared_category(classifier):
    for section_type, aliases in SECTION_ALIASES.items():
        for alias in aliases:
            assert classifier.classify(alias) == section_type


def test_aliases_are_unique_across_categories():
    seen = set()

    for aliases in SECTION_ALIASES.values():
        assert seen.isdisjoint(aliases)
        seen.update(aliases)


def test_all_known_categories_have_aliases():
    assert set(SECTION_ALIASES) == (
        set(SectionType) - {SectionType.UNKNOWN}
    )


def test_enum_serializable_values():
    assert SectionType.METHODOLOGY.value == "methodology"
    assert SectionType.RELATED_WORK.value == "related_work"
    assert SectionType.UNKNOWN.value == "unknown"
