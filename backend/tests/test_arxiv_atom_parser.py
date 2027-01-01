import pytest

from app.discovery.atom_parser import (
    ArxivAtomParser,
    ArxivParseError,
)
from app.models.discovery import ResearchSearchRequest

ENTRY = """
<entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <title> Attention Is
        All You Need </title>
    <summary> A research paper
        about attention mechanisms. </summary>
    <published>2017-06-12T17:57:34Z</published>
    <updated>2023-08-02T12:00:00Z</updated>
    <author>
        <name>Ashish Vaswani</name>
        <arxiv:affiliation>Research Lab</arxiv:affiliation>
    </author>
    <author>
        <name>Noam Shazeer</name>
    </author>
    <category term="cs.CL"/>
    <category term="cs.LG"/>
    <arxiv:primary_category term="cs.CL"/>
    <arxiv:doi>10.1234/example</arxiv:doi>
    <arxiv:journal_ref>Example Journal</arxiv:journal_ref>
    <arxiv:comment>15 pages</arxiv:comment>
    <link
        href="https://arxiv.org/pdf/1706.03762v7"
        title="pdf"
        type="application/pdf"
    />
</entry>
"""


def make_feed(
    entries=ENTRY,
    total=100,
    start=0,
):
    return f"""
    <feed
        xmlns="http://www.w3.org/2005/Atom"
        xmlns:arxiv="http://arxiv.org/schemas/atom"
        xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
    >
        <opensearch:totalResults>
            {total}
        </opensearch:totalResults>
        <opensearch:startIndex>
            {start}
        </opensearch:startIndex>
        <opensearch:itemsPerPage>
            10
        </opensearch:itemsPerPage>
        {entries}
    </feed>
    """.encode()


def parse(content=None, **request_options):
    request = ResearchSearchRequest(
        query="attention",
        **request_options,
    )

    return ArxivAtomParser.parse(
        make_feed() if content is None else content,
        request,
        search_time_ms=50.0,
    )


def test_valid_feed():
    response = parse()

    assert response.query == "attention"
    assert response.total_results == 100
    assert response.returned_results == 1
    assert response.search_time_ms == 50.0
    assert response.cached is False
    assert response.has_more is True


def test_paper_metadata():
    paper = parse().papers[0]

    assert paper.arxiv_id == "1706.03762v7"
    assert paper.title == "Attention Is All You Need"
    assert paper.abstract == ("A research paper about attention mechanisms.")
    assert paper.categories == ["cs.CL", "cs.LG"]
    assert paper.primary_category == "cs.CL"
    assert paper.doi == "10.1234/example"
    assert paper.journal_reference == "Example Journal"
    assert paper.comment == "15 pages"


def test_author_metadata():
    authors = parse().papers[0].authors

    assert len(authors) == 2
    assert authors[0].name == "Ashish Vaswani"
    assert authors[0].affiliations == ["Research Lab"]
    assert authors[1].name == "Noam Shazeer"
    assert authors[1].affiliations == []


def test_canonical_urls():
    paper = parse().papers[0]

    assert str(paper.abstract_url) == ("https://arxiv.org/abs/1706.03762v7")

    assert str(paper.pdf_url) == ("https://arxiv.org/pdf/1706.03762v7")


def test_timestamps():
    paper = parse().papers[0]

    assert paper.published_at.year == 2017
    assert paper.updated_at.year == 2023
    assert paper.published_at.utcoffset() is not None


def test_empty_search_results():
    response = parse(make_feed(entries="", total=0))

    assert response.papers == []
    assert response.returned_results == 0
    assert response.has_more is False


def test_multiple_papers():
    second = ENTRY.replace(
        "1706.03762v7",
        "2103.00112v3",
    )

    response = parse(make_feed(entries=ENTRY + second))

    assert response.returned_results == 2


def test_pagination():
    response = parse(
        make_feed(start=20),
        start=20,
    )

    assert response.start == 20


def test_pagination_mismatch():
    with pytest.raises(
        ArxivParseError,
        match="pagination",
    ):
        parse(make_feed(start=20))


def test_last_page():
    response = parse(
        make_feed(total=21, start=20),
        start=20,
    )

    assert response.has_more is False


def test_optional_metadata_missing():
    entry = ENTRY

    for tag, value in [
        ("doi", "10.1234/example"),
        ("journal_ref", "Example Journal"),
        ("comment", "15 pages"),
    ]:
        entry = entry.replace(
            f"<arxiv:{tag}>{value}</arxiv:{tag}>",
            "",
        )

    entry = entry.replace(
        '<arxiv:primary_category term="cs.CL"/>',
        "",
    )

    paper = parse(make_feed(entries=entry)).papers[0]

    assert paper.doi is None
    assert paper.journal_reference is None
    assert paper.comment is None
    assert paper.primary_category is None


def test_duplicate_categories():
    entry = ENTRY.replace(
        '<category term="cs.CL"/>',
        '<category term="cs.CL"/><category term="cs.CL"/><category term=""/>',
    )

    paper = parse(make_feed(entries=entry)).papers[0]

    assert paper.categories == ["cs.CL", "cs.LG"]


def test_duplicate_affiliations():
    entry = ENTRY.replace(
        "<arxiv:affiliation>Research Lab</arxiv:affiliation>",
        "<arxiv:affiliation>Research Lab</arxiv:affiliation>"
        "<arxiv:affiliation>Research Lab</arxiv:affiliation>"
        "<arxiv:affiliation> </arxiv:affiliation>",
    )

    paper = parse(make_feed(entries=entry)).papers[0]

    assert paper.authors[0].affiliations == ["Research Lab"]


def test_untrusted_pdf_link_ignored():
    entry = ENTRY.replace(
        "https://arxiv.org/pdf/1706.03762v7",
        "https://malicious.example/paper.pdf",
    )

    paper = parse(make_feed(entries=entry)).papers[0]

    assert str(paper.pdf_url) == ("https://arxiv.org/pdf/1706.03762v7")


def test_untrusted_identifier_rejected():
    entry = ENTRY.replace(
        "http://arxiv.org/abs/1706.03762v7",
        "https://malicious.example/abs/1706.03762v7",
    )

    with pytest.raises(ArxivParseError):
        parse(make_feed(entries=entry))


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b" ",
        b"<feed>",
        b"<html>Service unavailable</html>",
        b'{"error":"unavailable"}',
        b"<feed/>",
    ],
)
def test_invalid_xml(content):
    with pytest.raises(ArxivParseError):
        parse(content)


@pytest.mark.parametrize(
    "content",
    [
        b"<!DOCTYPE feed><feed/>",
        (b'<!DOCTYPE feed [<!ENTITY test "expanded">]><feed>&test;</feed>'),
        (
            b"<!DOCTYPE feed ["
            b'<!ENTITY test SYSTEM "file:///etc/passwd">]>'
            b"<feed>&test;</feed>"
        ),
    ],
)
def test_unsafe_xml_rejected(content):
    with pytest.raises(
        ArxivParseError,
        match="unsafe",
    ):
        parse(content)


def test_oversized_response():
    content = b"x" * (ArxivAtomParser.MAX_RESPONSE_BYTES + 1)

    with pytest.raises(
        ArxivParseError,
        match="size limit",
    ):
        parse(content)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (
            "<id>http://arxiv.org/abs/1706.03762v7</id>",
            "",
        ),
        ("<name>Ashish Vaswani</name>", ""),
        (
            "<published>2017-06-12T17:57:34Z</published>",
            "",
        ),
        (
            "<updated>2023-08-02T12:00:00Z</updated>",
            "<updated>invalid-date</updated>",
        ),
        (
            "<updated>2023-08-02T12:00:00Z</updated>",
            "<updated>2010-01-01T00:00:00Z</updated>",
        ),
    ],
)
def test_invalid_paper_metadata(old, new):
    entry = ENTRY.replace(old, new)

    with pytest.raises(ArxivParseError):
        parse(make_feed(entries=entry))


def test_duplicate_paper_identifiers():
    with pytest.raises(ArxivParseError):
        parse(make_feed(entries=ENTRY + ENTRY))


def test_invalid_total_results():
    with pytest.raises(ArxivParseError):
        parse(make_feed(total="invalid"))


def test_negative_total_results():
    with pytest.raises(ArxivParseError):
        parse(make_feed(total=-1))


def test_total_results_inconsistent():
    with pytest.raises(ArxivParseError):
        parse(make_feed(total=0))


def test_response_exceeds_requested_limit():
    second = ENTRY.replace(
        "1706.03762v7",
        "2103.00112v3",
    )

    with pytest.raises(
        ArxivParseError,
        match="Too many entries",
    ):
        parse(
            make_feed(entries=ENTRY + second),
            max_results=1,
        )
