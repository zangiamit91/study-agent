import json

import pytest

from study_agent.material import MAX_CHARS, MaterialError, load
from study_agent.store import Store
from tests.fakes import FakeLLM


def test_markdown_keeps_heading_and_paragraph():
    m = load("notes.md", b"# One\n\nFirst.\n\n# Two\n\nSecond.")
    assert [(c.where, c.text) for c in m.chunks] == [("One, paragraph 1", "First."), ("Two, paragraph 1", "Second.")]


def test_long_text_is_cut_without_losing_words():
    text = " ".join(f"word{i}." for i in range(900))
    chunks = load("a.txt", text.encode()).chunks
    assert len(chunks) > 1 and all(len(c.text) <= MAX_CHARS for c in chunks)
    assert " ".join(c.text for c in chunks).split() == text.split()


def test_text_without_spaces_does_not_loop():
    assert "".join(c.text for c in load("a.txt", b"x" * 5000).chunks) == "x" * 5000


def test_research_agent_video_links_to_the_second():
    doc = {"source": {"title": "Talk", "url": "https://www.youtube.com/watch?v=abc"},
           "transcript": [{"start_s": 3725, "speech": "שלום לכולם"}]}
    chunk = load("01.json", json.dumps(doc).encode()).chunks[0]
    assert (chunk.where, chunk.url) == ("1:02:05", "https://www.youtube.com/watch?v=abc&t=3725s")


def test_research_agent_page_and_unsafe_link():
    doc = {"source": {"title": "P", "url": "javascript:alert(1)"},
           "blocks": [{"loc": "P001", "heading": "Intro", "text": "Hello"}]}
    chunk = load("01.json", json.dumps(doc).encode()).chunks[0]
    assert (chunk.where, chunk.url) == ("Intro, P001", "")


@pytest.mark.parametrize("name,data", [
    ("a.exe", b"x"), ("a.md", b"  "), ("a.json", b"{}"), ("a.json", b"[]"), ("a.json", b"no"), ("a.pdf", b"no"),
    ("a.txt", "שלום".encode("cp1255")), ("a.txt", "hello".encode("utf-16"))])
def test_bad_files_give_a_clear_error(name, data):
    with pytest.raises(MaterialError):
        load(name, data)


def test_a_joined_chunk_names_its_whole_range():
    text = load("a.md", b"# One\n\nFirst.\n\nSecond.\n\nThird.").chunks[0]
    assert text.where == "One, paragraph 1 to paragraph 3"
    doc = {"source": {"title": "T", "url": ""}, "transcript": [{"start_s": s, "speech": "Hi"} for s in (0, 45, 90, 750)]}
    # The link opens at the start, so speech that is far away gets its own chunk.
    assert [c.where for c in load("a.json", json.dumps(doc).encode()).chunks] == ["00:00 to 01:30", "12:30"]
    blocks = [{"loc": "P001", "heading": "Intro", "text": "a"}, {"loc": "P009", "heading": "Results", "text": "b"}]
    doc = {"source": {"title": "T", "url": ""}, "blocks": blocks}
    assert load("a.json", json.dumps(doc).encode()).chunks[0].where == "Intro, P001 to Results, P009"


def test_a_link_cannot_break_out_of_its_brackets():
    def url(value):
        doc = {"source": {"title": "T", "url": value}, "blocks": [{"loc": "P1", "text": "a"}]}
        return load("a.json", json.dumps(doc).encode()).chunks[0].url
    assert url("https://a.example/)![t](https://b.example/p.png") == ""
    assert url("https://en.wikipedia.org/wiki/Agent_(AI)") == "https://en.wikipedia.org/wiki/Agent_%28AI%29"


def pdf(*pages):
    """The smallest PDF with one line of text on every page."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = ["<</Type/Catalog/Pages 2 0 R>>", f"<</Type/Pages/Kids[{kids}]/Count {len(pages)}>>",
               "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET"
        page = "<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Resources<</Font<</F1 3 0 R>>>>/Contents"
        objects += [f"{page} {5 + 2 * i} 0 R>>", f"<</Length {len(stream)}>>stream\n{stream}\nendstream"]
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj{body}endobj\n"
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    return (f"{out}xref\n0 {size}\n0000000000 65535 f \n{table}trailer<</Size {size}/Root 1 0 R>>\n"
            f"startxref\n{len(out)}\n%%EOF").encode()


def test_pdf_keeps_the_page_number():
    chunks = load("a.pdf", pdf("First page text", "Second page text")).chunks
    assert [(c.where, c.text) for c in chunks] == [("page 1", "First page text"), ("page 2", "Second page text")]


@pytest.mark.parametrize("url,expected", [
    ("https://youtu.be/abc", "https://youtu.be/abc?t=7s"),
    ("https://y.example/watch?v=abc#top", "https://y.example/watch?v=abc&t=7s"),
    ("https://y.example/watch?t=90&v=abc", "https://y.example/watch?v=abc&t=7s"),
    ("https://y.example/watch?v=abc&t=90s", "https://y.example/watch?v=abc&t=7s")])
def test_a_video_link_has_only_our_time(url, expected):
    doc = {"source": {"title": "T", "url": url}, "transcript": [{"start_s": 7, "speech": "Hi"}],
           "blocks": [{"loc": "P1", "text": "a"}]}
    chunks = load("a.json", json.dumps(doc).encode()).chunks
    assert chunks[0].url == expected
    assert len(chunks) == 2 and chunks[1].url == url  # speech and page text are never joined


def test_headings_need_no_blank_line_and_code_has_no_headings():
    text = b"# One\nFirst.\n## Two\nSecond.\n```\n# a comment\nx = 1\n```"
    assert [(c.where, c.text) for c in load("a.md", text).chunks] == [
        ("One, paragraph 1", "First."), ("Two, paragraph 1", "Second.\n```\n# a comment\nx = 1\n```")]


@pytest.mark.parametrize("data", [
    b'{"source": {"title": "T"}, "transcript": [{"start_s": 1e999, "speech": "a"}]}',
    b'{"source": {"title": "T"}, "blocks": [{"loc": "P1", "text": "\\ud800"}]}',
    b'{"source": ' + b"[" * 100_000 + b"]" * 100_000 + b"}"])
def test_hostile_json_gives_a_clear_error(data):
    with pytest.raises(MaterialError):
        load("a.json", data)


def test_any_failure_inside_the_pdf_reader_gives_a_clear_error(monkeypatch):
    def broken(_):
        raise AssertionError("inside pypdf")
    monkeypatch.setattr("pypdf.PdfReader", broken)
    with pytest.raises(MaterialError):
        load("a.pdf", b"x")


def test_a_corrected_link_is_new_material(tmp_path):
    def material(url):
        doc = {"source": {"title": "T", "url": url}, "blocks": [{"loc": "P1", "text": "a"}]}
        return load("a.json", json.dumps(doc).encode())
    store, first = Store(tmp_path / "t.db"), material("https://a.example/1")
    store.add_material(first, FakeLLM().embed(["a"]))
    assert store.find_material(first) == 1
    assert store.find_material(material("https://a.example/2")) is None
