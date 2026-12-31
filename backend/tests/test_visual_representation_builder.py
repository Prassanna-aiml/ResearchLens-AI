import re

import pytest

from app.core.config import settings
from app.models.table import (
    TableDetectionStrategy,
    TableStructure,
)
from app.models.visual import (
    VisualExtractionMethod,
    VisualType,
)
from app.models.visual_manifest import (
    StoredVisual,
    VisualManifest,
)
from app.models.visual_retrieval import (
    VisualRepresentationType,
)
from app.multimodal.representation_builder import (
    VisualRepresentationBuilder,
)


class WhitespaceTokenizer:
    def __call__(
        self,
        text,
        return_offsets_mapping=False,
        **kwargs,
    ):
        matches = list(re.finditer(r"\S+", text))

        result = {
            "input_ids": list(range(len(matches)))
        }

        if return_offsets_mapping:
            result["offset_mapping"] = [
                match.span() for match in matches
            ]

        return result


@pytest.fixture
def tokenizer():
    return WhitespaceTokenizer()


@pytest.fixture
def builder(tokenizer):
    return VisualRepresentationBuilder(
        max_tokens=20,
        tokenizer=tokenizer,
    )


@pytest.fixture
def table_factory(visual_asset_factory):
    def create(region_text="", number=1):
        asset = visual_asset_factory(
            number=number,
            visual_type=VisualType.TABLE,
            label=f"Table {number}",
            caption="Experimental results",
            extraction_method=(
                VisualExtractionMethod.TABLE_REGION
            ),
        )

        structure = TableStructure(
            strategy=TableDetectionStrategy.LINES_STRICT,
            row_count=2,
            column_count=2,
            headers=["Model", "Score"],
            rows=[
                ["Baseline", "80"],
                ["Transformer", "95"],
            ],
            region_text=region_text,
            populated_cell_density=1.0,
            multiline_cell_count=0,
            missing_cell_count=0,
        )

        return StoredVisual(
            asset=asset,
            table_structure=structure,
        )

    return create


def make_manifest(visuals):
    return VisualManifest(
        document_id="d" * 64,
        filename="research.pdf",
        total_assets=len(visuals),
        total_image_bytes=sum(
            item.asset.size_bytes for item in visuals
        ),
        visuals=visuals,
    )


@pytest.mark.parametrize(
    "budget",
    [0, -1, True, False, 1.5, "20"],
)
def test_invalid_token_budget(budget, tokenizer):
    with pytest.raises(
        ValueError,
        match="Token budget must be a positive integer",
    ):
        VisualRepresentationBuilder(
            max_tokens=budget,
            tokenizer=tokenizer,
        )


def test_default_token_budget(tokenizer):
    builder = VisualRepresentationBuilder(
        tokenizer=tokenizer
    )

    assert builder.max_tokens == settings.CHUNK_SIZE


def test_count_tokens(builder):
    assert builder.count_tokens("one two three") == 3
    assert builder.count_tokens("") == 0


def test_metadata_preserved(
    builder,
    visual_asset_factory,
):
    asset = visual_asset_factory()

    metadata = builder.build_metadata(asset)

    assert "Visual type: figure" in metadata
    assert f"Label: {asset.label}" in metadata
    assert f"Caption: {asset.caption}" in metadata


def test_blank_optional_metadata_omitted(
    builder,
    visual_asset_factory,
):
    asset = visual_asset_factory(
        label=" ",
        caption=" ",
    )

    assert builder.build_metadata(asset) == (
        "Visual type: figure"
    )


def test_section_path_preserved(
    builder,
    visual_asset_factory,
):
    asset = visual_asset_factory(
        section={
            "title": "Results",
            "level": 2,
            "section_type": "results",
            "path": ["Experiments", "Results"],
            "start_page": 1,
            "detection_method": "numbered",
        }
    )

    assert (
        "Physical section: Experiments > Results"
        in builder.build_metadata(asset)
    )


def test_content_prefix(
    builder,
    table_factory,
):
    asset = table_factory().asset

    assert builder.build_content_prefix(asset) == (
        "Visual type: table\n"
        "Label: Table 1\n"
        "Table content:"
    )


def test_content_prefix_without_label(
    builder,
    visual_asset_factory,
):
    asset = visual_asset_factory(label="")

    assert builder.build_content_prefix(asset) == (
        "Visual type: figure\nTable content:"
    )


@pytest.mark.parametrize(
    "prefix,content,expected",
    [
        ("", "content", "content"),
        ("prefix", "content", "prefix\ncontent"),
    ],
)
def test_join_prefix(
    builder,
    prefix,
    content,
    expected,
):
    assert builder.join_prefix(
        prefix, content
    ) == expected


@pytest.mark.parametrize(
    "text",
    ["", " ", "\n\t"],
)
def test_blank_text_returns_no_segments(
    builder,
    text,
):
    assert builder.split_text(text) == []


def test_short_text_preserved(builder):
    text = "Model architecture\nExperimental results"

    assert builder.split_text(text) == [text]


def test_blank_lines_ignored(builder):
    assert builder.split_text(
        "first\n\n  \nsecond"
    ) == ["first\nsecond"]


def test_exact_token_budget(tokenizer):
    builder = VisualRepresentationBuilder(
        max_tokens=3,
        tokenizer=tokenizer,
    )

    assert builder.split_text(
        "one two three"
    ) == ["one two three"]


def test_line_aware_segmentation(tokenizer):
    builder = VisualRepresentationBuilder(
        max_tokens=4,
        tokenizer=tokenizer,
    )

    assert builder.split_text(
        "one two three\nfour five six"
    ) == [
        "one two three",
        "four five six",
    ]


def test_long_line_segmentation(tokenizer):
    builder = VisualRepresentationBuilder(
        max_tokens=3,
        tokenizer=tokenizer,
    )

    assert builder.split_text(
        "one two three four five six seven"
    ) == [
        "one two three",
        "four five six",
        "seven",
    ]


def test_prefix_repeated_in_every_segment(
    tokenizer,
):
    builder = VisualRepresentationBuilder(
        max_tokens=4,
        tokenizer=tokenizer,
    )

    result = builder.split_text(
        "one two three four five",
        prefix="table content",
    )

    assert result == [
        "table content\none two",
        "table content\nthree four",
        "table content\nfive",
    ]

    assert all(
        builder.count_tokens(item) <= 4
        for item in result
    )


def test_prefix_exhausts_budget(tokenizer):
    builder = VisualRepresentationBuilder(
        max_tokens=2,
        tokenizer=tokenizer,
    )

    with pytest.raises(
        ValueError,
        match="Visual prefix exhausts token budget",
    ):
        builder.split_text(
            "content",
            prefix="table content",
        )


def test_empty_offsets_rejected(builder):
    with pytest.raises(
        ValueError,
        match="Unable to tokenize oversized visual text",
    ):
        builder.split_long_line(" ")


def test_impossible_prefix_rejected(tokenizer):
    builder = VisualRepresentationBuilder(
        max_tokens=1,
        tokenizer=tokenizer,
    )

    with pytest.raises(
        ValueError,
        match="Token budget cannot fit visual content",
    ):
        builder.split_long_line(
            "word",
            prefix="prefix",
        )


def test_representation_id_deterministic(
    builder,
    visual_asset_factory,
):
    asset = visual_asset_factory()

    args = (
        asset.asset_id,
        VisualRepresentationType.COMBINED,
        0,
        "Scientific evidence",
    )

    first = builder.generate_representation_id(*args)
    second = builder.generate_representation_id(*args)

    assert first == second
    assert re.fullmatch(r"[a-f0-9]{64}", first)


def test_representation_identity_changes(builder):
    generate = builder.generate_representation_id

    baseline = generate(
        "a" * 64,
        VisualRepresentationType.COMBINED,
        0,
        "original",
    )

    alternatives = [
        generate(
            "b" * 64,
            VisualRepresentationType.COMBINED,
            0,
            "original",
        ),
        generate(
            "a" * 64,
            VisualRepresentationType.METADATA,
            0,
            "original",
        ),
        generate(
            "a" * 64,
            VisualRepresentationType.COMBINED,
            1,
            "original",
        ),
        generate(
            "a" * 64,
            VisualRepresentationType.COMBINED,
            0,
            "changed",
        ),
    ]

    assert len({baseline, *alternatives}) == 5


@pytest.mark.parametrize(
    "text",
    ["", " ", "word " * 21],
)
def test_invalid_representation_token_count(
    builder,
    visual_asset_factory,
    text,
):
    with pytest.raises(
        ValueError,
        match="Invalid visual representation token count",
    ):
        builder.create_representation(
            visual_asset_factory(),
            VisualRepresentationType.COMBINED,
            0,
            text,
        )


def test_short_figure_combined(
    builder,
    visual_asset_factory,
):
    asset = visual_asset_factory()

    results = builder.build_visual(
        StoredVisual(asset=asset)
    )

    assert len(results) == 1
    assert results[0].asset == asset
    assert results[0].segment_index == 0

    assert results[0].representation_type == (
        VisualRepresentationType.COMBINED
    )


def test_short_table_combined(
    builder,
    table_factory,
):
    results = builder.build_visual(
        table_factory("Model Score\nBase 80")
    )

    assert len(results) == 1

    assert results[0].representation_type == (
        VisualRepresentationType.COMBINED
    )

    assert "Table content:" in results[0].text
    assert "Base 80" in results[0].text


def test_empty_table_region_text(
    builder,
    table_factory,
):
    results = builder.build_visual(
        table_factory(" ")
    )

    assert len(results) == 1
    assert "Table content:" not in results[0].text


def test_long_figure_metadata_segmented(
    builder,
    visual_asset_factory,
):
    asset = visual_asset_factory(
        caption=" ".join(
            f"word{i}" for i in range(100)
        )
    )

    results = builder.build_visual(
        StoredVisual(asset=asset)
    )

    assert len(results) > 1

    assert all(
        item.representation_type
        == VisualRepresentationType.METADATA
        for item in results
    )

    assert all(
        item.token_count <= builder.max_tokens
        for item in results
    )

    assert [
        item.segment_index for item in results
    ] == list(range(len(results)))


def test_long_table_content_preserved(
    builder,
    table_factory,
):
    content = "\n".join(
        f"Model{i} Score{i}"
        for i in range(50)
    )

    visual = table_factory(content)

    results = builder.build_visual(visual)

    metadata = [
        item for item in results
        if item.representation_type
        == VisualRepresentationType.METADATA
    ]

    table_segments = [
        item for item in results
        if item.representation_type
        == VisualRepresentationType.TABLE_CONTENT
    ]

    assert metadata
    assert len(table_segments) > 1

    prefix = builder.build_content_prefix(
        visual.asset
    ) + "\n"

    reconstructed = []

    for item in table_segments:
        assert item.text.startswith(prefix)

        reconstructed.extend(
            item.text.removeprefix(prefix).split()
        )

    assert reconstructed == content.split()

    assert all(
        item.asset == visual.asset
        for item in results
    )

    assert all(
        item.token_count <= builder.max_tokens
        for item in results
    )

    assert [
        item.segment_index for item in results
    ] == list(range(len(results)))


def test_empty_manifest(builder):
    result = builder.build(make_manifest([]))

    assert result.total_assets == 0
    assert result.total_representations == 0
    assert result.representations == []


def test_manifest_ordering(
    builder,
    visual_asset_factory,
):
    visuals = [
        StoredVisual(
            asset=visual_asset_factory(
                number=number,
                page_number=page,
            )
        )
        for number, page in [
            (3, 2),
            (2, 1),
            (1, 1),
        ]
    ]

    result = builder.build(make_manifest(visuals))

    assert [
        item.asset.asset_id
        for item in result.representations
    ] == [
        f"{number:064x}"
        for number in [1, 2, 3]
    ]


def test_repeat_build_is_deterministic(
    builder,
    table_factory,
):
    manifest = make_manifest([
        table_factory("word " * 100)
    ])

    assert builder.build(manifest) == (
        builder.build(manifest)
    )


def test_manifest_not_mutated(
    builder,
    table_factory,
):
    manifest = make_manifest([
        table_factory("word " * 100)
    ])

    original = manifest.model_dump()

    builder.build(manifest)

    assert manifest.model_dump() == original
