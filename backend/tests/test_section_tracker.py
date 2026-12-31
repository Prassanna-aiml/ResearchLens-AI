from dataclasses import FrozenInstanceError, replace

import pytest

from app.ingestion.section_classifier import SectionType
from app.ingestion.section_detector import DetectedHeading
from app.ingestion.section_tracker import SectionTracker


@pytest.fixture
def tracker():
    return SectionTracker()


def make_heading(
    title="Introduction",
    level=1,
    page_number=1,
    start_char=0,
    end_char=None,
    number=None,
    detection_method="outline",
):
    return DetectedHeading(
        title=title,
        number=number,
        level=level,
        page_number=page_number,
        start_char=start_char,
        end_char=(
            start_char + len(title)
            if end_char is None
            else end_char
        ),
        detection_method=detection_method,
    )


def heading_in_text(
    text,
    title,
    level=1,
    page_number=1,
    number=None,
):
    start = text.index(title)

    return make_heading(
        title=title,
        level=level,
        page_number=page_number,
        start_char=start,
        number=number,
    )


def assert_exact_partition(segments, text, page_number):
    cursor = 0

    for segment in segments:
        assert segment.page_number == page_number
        assert segment.start_char == cursor
        assert segment.end_char > segment.start_char

        assert segment.text == text[
            segment.start_char:segment.end_char
        ]

        cursor = segment.end_char

    assert cursor == len(text)
    assert "".join(s.text for s in segments) == text


def test_initial_state(tracker):
    assert tracker.current_section is None
    assert tracker.section_path == ()


def test_push_root_heading(tracker):
    context = tracker.push_heading(
        make_heading(number="1")
    )

    assert context.title == "Introduction"
    assert context.number == "1"
    assert context.level == 1
    assert context.section_type == SectionType.INTRODUCTION
    assert context.path == ("Introduction",)
    assert context.start_page == 1
    assert context.detection_method == "outline"
    assert tracker.current_section == context


def test_nested_hierarchy(tracker):
    tracker.push_heading(
        make_heading("Model Architecture", level=1)
    )

    tracker.push_heading(
        make_heading("Attention", level=2)
    )

    context = tracker.push_heading(
        make_heading("Multi-Head Attention", level=3)
    )

    assert context.path == (
        "Model Architecture",
        "Attention",
        "Multi-Head Attention",
    )

    assert tracker.section_path == context.path


def test_unknown_child_inherits_parent_type(tracker):
    tracker.push_heading(
        make_heading("Model Architecture")
    )

    context = tracker.push_heading(
        make_heading("Positional Encoding", level=2)
    )

    assert context.section_type == SectionType.METHODOLOGY


def test_explicit_child_type_overrides_parent(tracker):
    tracker.push_heading(
        make_heading("Model Architecture")
    )

    context = tracker.push_heading(
        make_heading("Limitations", level=2)
    )

    assert context.section_type == SectionType.LIMITATIONS


def test_sibling_replaces_previous_child(tracker):
    tracker.push_heading(
        make_heading("Model Architecture")
    )

    tracker.push_heading(
        make_heading("Attention", level=2)
    )

    context = tracker.push_heading(
        make_heading("Positional Encoding", level=2)
    )

    assert context.path == (
        "Model Architecture",
        "Positional Encoding",
    )


def test_shallower_heading_pops_multiple_levels(tracker):
    tracker.push_heading(
        make_heading("Model Architecture")
    )

    tracker.push_heading(
        make_heading("Attention", level=2)
    )

    tracker.push_heading(
        make_heading("Multi-Head Attention", level=3)
    )

    context = tracker.push_heading(
        make_heading("Positional Encoding", level=2)
    )

    assert context.path == (
        "Model Architecture",
        "Positional Encoding",
    )


def test_new_root_replaces_entire_hierarchy(tracker):
    tracker.push_heading(
        make_heading("Model Architecture")
    )

    tracker.push_heading(
        make_heading("Attention", level=2)
    )

    context = tracker.push_heading(
        make_heading("Training", level=1)
    )

    assert context.path == ("Training",)
    assert context.section_type == SectionType.EXPERIMENTS


def test_unknown_root_does_not_inherit_previous_root(tracker):
    tracker.push_heading(
        make_heading("Model Architecture")
    )

    context = tracker.push_heading(
        make_heading("Why Self-Attention")
    )

    assert context.section_type == SectionType.UNKNOWN
    assert context.path == ("Why Self-Attention",)


def test_skipped_hierarchy_levels(tracker):
    tracker.push_heading(
        make_heading("Model Architecture", level=1)
    )

    context = tracker.push_heading(
        make_heading("Attention Mechanism", level=3)
    )

    assert context.level == 3
    assert context.path == (
        "Model Architecture",
        "Attention Mechanism",
    )


def test_context_is_immutable(tracker):
    context = tracker.push_heading(make_heading())

    with pytest.raises(FrozenInstanceError):
        context.title = "Changed"


def test_previous_context_remains_unchanged(tracker):
    first = tracker.push_heading(make_heading())

    tracker.push_heading(
        make_heading("Results")
    )

    assert first.title == "Introduction"
    assert first.path == ("Introduction",)
    assert first.section_type == SectionType.INTRODUCTION


def test_heading_free_first_page(tracker):
    text = "Ordinary text without any scientific heading."

    segments = tracker.segment_page(1, text, [])

    assert len(segments) == 1
    assert segments[0].section is None
    assert_exact_partition(segments, text, 1)


def test_heading_at_start_of_page(tracker):
    text = "Introduction\nResearch body text."

    segments = tracker.segment_page(
        1,
        text,
        [heading_in_text(text, "Introduction")],
    )

    assert len(segments) == 1
    assert segments[0].section.title == "Introduction"
    assert_exact_partition(segments, text, 1)


def test_text_before_first_heading_is_unassigned(tracker):
    text = "Paper title\nAuthors\nAbstract\nResearch summary."

    segments = tracker.segment_page(
        1,
        text,
        [heading_in_text(text, "Abstract")],
    )

    assert len(segments) == 2
    assert segments[0].section is None
    assert segments[0].text == "Paper title\nAuthors\n"
    assert segments[1].section.title == "Abstract"

    assert_exact_partition(segments, text, 1)


def test_multiple_headings_on_same_page(tracker):
    text = (
        "Introduction\nResearch background.\n"
        "Methods\nExperimental methodology.\n"
        "Results\nObserved performance."
    )

    headings = [
        heading_in_text(text, "Introduction"),
        heading_in_text(text, "Methods"),
        heading_in_text(text, "Results"),
    ]

    segments = tracker.segment_page(1, text, headings)

    assert len(segments) == 3

    assert [s.section.section_type for s in segments] == [
        SectionType.INTRODUCTION,
        SectionType.METHODOLOGY,
        SectionType.RESULTS,
    ]

    assert_exact_partition(segments, text, 1)


def test_unsorted_headings_are_sorted(tracker):
    text = "Introduction\nBody.\nResults\nFindings."

    headings = [
        heading_in_text(text, "Results"),
        heading_in_text(text, "Introduction"),
    ]

    segments = tracker.segment_page(1, text, headings)

    assert [s.section.title for s in segments] == [
        "Introduction",
        "Results",
    ]

    assert_exact_partition(segments, text, 1)


def test_cross_page_section_continuity(tracker):
    text1 = "Methods\nInitial methodology."

    first = tracker.segment_page(
        1,
        text1,
        [heading_in_text(text1, "Methods")],
    )

    text2 = "Continuation of the methodology."

    second = tracker.segment_page(2, text2, [])

    assert len(second) == 1
    assert second[0].section == first[0].section
    assert second[0].section.start_page == 1

    assert_exact_partition(second, text2, 2)


def test_new_heading_midway_through_next_page(tracker):
    text1 = "Methods\nInitial methodology."

    tracker.segment_page(
        1,
        text1,
        [heading_in_text(text1, "Methods")],
    )

    text2 = "Continued methodology.\nResults\nFindings."

    segments = tracker.segment_page(
        2,
        text2,
        [heading_in_text(text2, "Results", page_number=2)],
    )

    assert len(segments) == 2
    assert segments[0].section.title == "Methods"
    assert segments[0].section.start_page == 1

    assert segments[1].section.title == "Results"
    assert segments[1].section.start_page == 2

    assert_exact_partition(segments, text2, 2)


def test_hierarchy_continues_across_pages(tracker):
    text1 = "Model Architecture\nArchitecture description."

    tracker.segment_page(
        1,
        text1,
        [heading_in_text(text1, "Model Architecture")],
    )

    text2 = "Attention\nAttention mechanism."

    segments = tracker.segment_page(
        2,
        text2,
        [
            heading_in_text(
                text2,
                "Attention",
                level=2,
                page_number=2,
            )
        ],
    )

    assert segments[0].section.path == (
        "Model Architecture",
        "Attention",
    )

    assert (
        segments[0].section.section_type
        == SectionType.METHODOLOGY
    )


def test_blank_page_preserves_active_section(tracker):
    text = "Methods\nBody."

    tracker.segment_page(
        1,
        text,
        [heading_in_text(text, "Methods")],
    )

    previous = tracker.current_section

    assert tracker.segment_page(2, "", []) == []
    assert tracker.current_section == previous

    segments = tracker.segment_page(
        3,
        "Continued body.",
        [],
    )

    assert segments[0].section == previous


def test_whitespace_only_page(tracker):
    text = " \n\t "

    segments = tracker.segment_page(1, text, [])

    assert len(segments) == 1
    assert_exact_partition(segments, text, 1)


def test_heading_only_page(tracker):
    text = "Results"

    segments = tracker.segment_page(
        1,
        text,
        [heading_in_text(text, "Results")],
    )

    assert len(segments) == 1
    assert segments[0].section.title == "Results"
    assert_exact_partition(segments, text, 1)


def test_adjacent_heading_boundaries(tracker):
    text = "Methods\nResults"

    segments = tracker.segment_page(
        1,
        text,
        [
            heading_in_text(text, "Methods"),
            heading_in_text(text, "Results"),
        ],
    )

    assert len(segments) == 2
    assert segments[0].text == "Methods\n"
    assert segments[1].text == "Results"

    assert_exact_partition(segments, text, 1)


def test_unicode_text_preserved(tracker):
    text = (
        "Introduction\n"
        "α + β = γ\n"
        "Research results: café, 日本語.\n"
        "Results\nAccuracy improved."
    )

    segments = tracker.segment_page(
        1,
        text,
        [
            heading_in_text(text, "Introduction"),
            heading_in_text(text, "Results"),
        ],
    )

    assert_exact_partition(segments, text, 1)


def test_inline_heading_preserves_body(tracker):
    text = "Acknowledgements    We thank the reviewers."

    heading = make_heading(
        title="Acknowledgements",
        end_char=len("Acknowledgements    "),
        detection_method="inline_heading",
    )

    segments = tracker.segment_page(1, text, [heading])

    assert len(segments) == 1
    assert segments[0].text == text

    assert (
        segments[0].section.detection_method
        == "inline_heading"
    )

    assert_exact_partition(segments, text, 1)


@pytest.mark.parametrize("page_number", [0, -1])
def test_invalid_initial_page_number(tracker, page_number):
    with pytest.raises(ValueError, match="increasing order"):
        tracker.segment_page(page_number, "Body.", [])


@pytest.mark.parametrize("page_number", [1, 2])
def test_repeated_or_out_of_order_page(tracker, page_number):
    tracker.segment_page(2, "Body.", [])

    with pytest.raises(ValueError, match="increasing order"):
        tracker.segment_page(page_number, "More body.", [])


def test_skipped_page_numbers_are_allowed(tracker):
    tracker.segment_page(1, "First page.", [])

    segments = tracker.segment_page(3, "Third page.", [])

    assert_exact_partition(segments, "Third page.", 3)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (-1, 5),
        (0, 0),
        (5, 3),
        (0, 100),
        (100, 101),
    ],
)
def test_invalid_heading_offsets(tracker, start, end):
    heading = make_heading(
        start_char=start,
        end_char=end,
    )

    with pytest.raises(ValueError, match="Invalid heading offsets"):
        tracker.segment_page(
            1,
            "Introduction\nBody.",
            [heading],
        )


def test_heading_belongs_to_another_page(tracker):
    heading = make_heading(page_number=2)

    with pytest.raises(ValueError, match="another page"):
        tracker.segment_page(
            1,
            "Introduction\nBody.",
            [heading],
        )


def test_overlapping_heading_boundaries(tracker):
    text = "Introduction\nMethods\nBody."

    headings = [
        make_heading(start_char=0, end_char=15),
        heading_in_text(text, "Methods"),
    ]

    with pytest.raises(ValueError, match="Overlapping"):
        tracker.segment_page(1, text, headings)


@pytest.mark.parametrize("level", [0, -1])
def test_invalid_segment_heading_level(tracker, level):
    heading = make_heading(level=level)

    with pytest.raises(ValueError, match="Invalid heading level"):
        tracker.segment_page(
            1,
            "Introduction\nBody.",
            [heading],
        )


@pytest.mark.parametrize("title", ["", " ", "\t"])
def test_empty_segment_heading_title(tracker, title):
    heading = make_heading(
        title=title,
        end_char=1,
    )

    with pytest.raises(ValueError, match="Empty heading title"):
        tracker.segment_page(1, "Body.", [heading])


@pytest.mark.parametrize("level", [0, -1])
def test_push_rejects_invalid_level(tracker, level):
    with pytest.raises(ValueError, match="level must be positive"):
        tracker.push_heading(make_heading(level=level))


@pytest.mark.parametrize("page_number", [0, -1])
def test_push_rejects_invalid_page(tracker, page_number):
    with pytest.raises(ValueError, match="Page number"):
        tracker.push_heading(
            make_heading(page_number=page_number)
        )


@pytest.mark.parametrize("title", ["", " "])
def test_push_rejects_empty_title(tracker, title):
    with pytest.raises(ValueError, match="cannot be empty"):
        tracker.push_heading(make_heading(title=title))


def test_invalid_page_does_not_modify_state(tracker):
    text1 = "Methods\nBody."

    tracker.segment_page(
        1,
        text1,
        [heading_in_text(text1, "Methods")],
    )

    previous = tracker.current_section

    text2 = "Results\nFindings.\nConclusion\nSummary."

    valid = heading_in_text(
        text2,
        "Results",
        page_number=2,
    )

    invalid = heading_in_text(
        text2,
        "Conclusion",
        page_number=2,
    )

    invalid = replace(
        invalid,
        end_char=len(text2) + 100,
    )

    with pytest.raises(ValueError):
        tracker.segment_page(
            2,
            text2,
            [valid, invalid],
        )

    assert tracker.current_section == previous
    assert tracker.section_path == ("Methods",)

    # A corrected retry of page 2 must succeed.
    segments = tracker.segment_page(
        2,
        text2,
        [valid],
    )

    assert segments[0].section.title == "Results"
    assert_exact_partition(segments, text2, 2)


def test_reset_clears_hierarchy_and_page_state(tracker):
    text = "Introduction\nBody."

    tracker.segment_page(
        1,
        text,
        [heading_in_text(text, "Introduction")],
    )

    tracker.reset()

    assert tracker.current_section is None
    assert tracker.section_path == ()

    segments = tracker.segment_page(
        1,
        "New document.",
        [],
    )

    assert segments[0].section is None


def test_independent_tracker_instances():
    first = SectionTracker()
    second = SectionTracker()

    first.push_heading(make_heading())

    assert second.current_section is None
    assert second.section_path == ()


def test_custom_classifier_injection():
    class CustomClassifier:
        def classify(self, title, parent_type=None):
            return SectionType.DISCUSSION

    classifier = CustomClassifier()

    tracker = SectionTracker(classifier=classifier)

    context = tracker.push_heading(make_heading())

    assert tracker.classifier is classifier
    assert context.section_type == SectionType.DISCUSSION


def test_deterministic_segmentation():
    text = "Introduction\nBody.\nMethods\nMethod details."

    headings = [
        heading_in_text(text, "Introduction"),
        heading_in_text(text, "Methods"),
    ]

    first = SectionTracker().segment_page(
        1, text, headings
    )

    second = SectionTracker().segment_page(
        1, text, headings
    )

    assert first == second
