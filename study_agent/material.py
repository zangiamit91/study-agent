"""Step 1 of RAG: turn a file into small pieces of text, each with the exact place it came from."""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 1200  # about 200-250 words: one idea fits, and a citation still points to a small place
MAX_SECONDS = 90  # a link to a video opens at the start of the chunk, so the quote must be close to it


class MaterialError(ValueError):
    """The file cannot be used. The message is shown to the learner."""


@dataclass
class Chunk:
    where: str  # "12:34", "page 3", "Overfitting, paragraph 2"
    text: str
    url: str = ""
    second: int = 0  # the time in a video


@dataclass
class Material:
    title: str
    url: str
    chunks: list[Chunk]


def load(name: str, data: bytes) -> Material:
    suffix = Path(name).suffix.lower()
    if suffix == ".json":
        material = _from_research_agent(data)
    elif suffix == ".pdf":
        material = _from_pdf(name, data)
    elif suffix in (".md", ".txt"):
        material = _from_text(name, data)
    else:
        raise MaterialError(f"{suffix or 'This file type'} is not supported. Use PDF, Markdown, text or Research Agent JSON.")
    if not material.chunks:
        raise MaterialError("No text was found in this file. A scanned PDF needs OCR first.")
    return material


def _merge(parts: list[Chunk]) -> list[Chunk]:
    """Join short neighbours and cut long ones. A joined chunk names the first and the last place in it."""
    out: list[Chunk] = []
    first = ""
    for part in parts:
        for piece in _split_long(part.text.strip()):
            fits = out and len(out[-1].text) + len(piece) + 1 <= MAX_CHARS
            if fits and part.second - out[-1].second <= MAX_SECONDS:
                out[-1].text += "\n" + piece
                out[-1].where = _range(first, part.where)
            else:
                first = part.where
                out.append(Chunk(part.where, piece, part.url, part.second))
    return out


def _range(first: str, last: str) -> str:
    """("Intro, paragraph 1", "Intro, paragraph 3") -> "Intro, paragraph 1 to paragraph 3"."""
    if first == last:
        return first
    heading = first.rpartition(", ")[0]
    return f"{first} to {last.removeprefix(heading + ', ') if heading else last}"


def _split_long(text: str) -> list[str]:
    pieces = []
    while len(text) > MAX_CHARS:
        cut = max(text.rfind(end, 0, MAX_CHARS) for end in (". ", "? ", "! ", "\n"))
        if cut < MAX_CHARS // 3:  # no sentence end in a useful place: cut between words
            cut = text.rfind(" ", 0, MAX_CHARS)
        cut = cut + 1 if cut > 0 else MAX_CHARS
        pieces.append(text[:cut].strip())
        text = text[cut:].strip()
    return pieces + [text] if text else pieces


def _from_text(name: str, data: bytes) -> Material:
    try:
        text = data.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeDecodeError as error:
        raise MaterialError("This text file is not UTF-8. Save it again with UTF-8 encoding.") from error
    sections: list[list[Chunk]] = [[]]
    heading, lines, in_code = "", [], False

    def end_paragraph() -> None:
        if lines:
            place = f"paragraph {len(sections[-1]) + 1}"
            sections[-1].append(Chunk(f"{heading}, {place}" if heading else place, "\n".join(lines).strip()))
            lines.clear()

    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        match = None if in_code else re.match(r"#{1,6}\s+(.+)", line)  # in code, # starts a comment
        if match or not line.strip():
            end_paragraph()
        else:
            lines.append(line)
        if match:
            heading = match.group(1).strip()
            sections.append([])
    end_paragraph()
    # Merged per section, so a chunk never mixes two headings.
    return Material(Path(name).stem, "", [chunk for section in sections for chunk in _merge(section)])


def _from_pdf(name: str, data: bytes) -> Material:
    from pypdf import PdfReader

    try:
        pages = [(page.extract_text() or "").encode("utf-8", "replace").decode() for page in PdfReader(io.BytesIO(data)).pages]
    except Exception as error:  # a damaged PDF can raise almost anything inside pypdf
        raise MaterialError(f"This PDF could not be read: {error}") from error
    chunks = [c for number, text in enumerate(pages, 1) for c in _merge([Chunk(f"page {number}", text)])]
    return Material(Path(name).stem, "", chunks)


def _from_research_agent(data: bytes) -> Material:
    """Read one `_work/extract/*.json` file of Research Agent. We use the original text, not the AI summary."""
    try:
        doc = json.loads(data.decode("utf-8-sig"))
        json.dumps(doc, ensure_ascii=False).encode()  # broken characters fail here and not in the database
        source = doc["source"]
        url = source.get("url") or ""
        if not re.fullmatch(r"https?://[^\s<>\[\]]+", url):
            url = ""
        url = url.replace("(", "%28").replace(")", "%29")  # a bracket would end the link on the screen
        base = re.sub(r"(?<=[?&])t=[^&]*&?", "", url.partition("#")[0]).rstrip("?&")  # we add our own time
        speech, blocks = [], []
        for line in doc.get("transcript") or []:
            seconds = int(line["start_s"])
            hours, rest = divmod(seconds, 3600)
            clock = f"{hours}:{rest // 60:02}:{rest % 60:02}" if hours else f"{rest // 60:02}:{rest % 60:02}"
            link = f"{base}{'&' if '?' in base else '?'}t={seconds}s" if url else ""
            speech.append(Chunk(clock, str(line.get("speech") or ""), link, seconds))
        for block in doc.get("blocks") or []:
            blocks.append(Chunk(f"{block.get('heading') or 'text'}, {block['loc']}", str(block.get("text") or ""), url))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError) as error:
        raise MaterialError("This JSON is not a Research Agent source file (_work/extract/*.json).") from error
    return Material(str(source.get("title") or "Untitled"), url, _merge(speech) + _merge(blocks))
