"""Loading QASPER and aligning its gold evidence with our chunks.

QASPER (Dasigi et al., 2021) has questions about NLP papers. Each question has
one or more annotations; each annotation either marks the question
unanswerable or gives an answer plus the evidence paragraphs that support it.

The raw JSON release (v0.3) is used instead of the Hugging Face loader, which
relies on a dataset script that newer `datasets` versions no longer run.
"""

from __future__ import annotations

import io
import json
import random
import re
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from rag.ingestion import CHUNKERS, DEFAULT_CHUNK_WORDS, DEFAULT_OVERLAP_WORDS, TextUnit

DOWNLOAD_URLS = [
    "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
    "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
]
SPLITS = ("train", "dev", "test")

# Evidence strings that point at a figure/table caption instead of a paragraph.
FLOAT_PREFIX = "FLOAT SELECTED"

# A chunk counts as containing an evidence paragraph if it covers at least this
# share of it (needed because fixed-size windows can cut paragraphs).
MIN_EVIDENCE_COVERAGE = 0.5


# --------------------------------------------------------------------------
# Download and load
# --------------------------------------------------------------------------

def download(data_dir: Path) -> None:
    """Download and extract the QASPER v0.3 JSON files into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for url in DOWNLOAD_URLS:
        print(f"Downloading {url.rsplit('/', 1)[-1]} ...")
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            for member in archive.getmembers():
                if member.isfile() and member.name.endswith(".json"):
                    target = data_dir / Path(member.name).name
                    target.write_bytes(archive.extractfile(member).read())
                    print(f"  saved {target}")


def split_file(data_dir: Path, split: str) -> Path:
    matches = sorted(p for p in data_dir.glob("*.json") if f"-{split}-" in p.name or f"_{split}" in p.name)
    if not matches:
        raise FileNotFoundError(
            f"No QASPER {split} file in {data_dir}. Run with --download, or put "
            f"qasper-{split}-v0.3.json there."
        )
    return matches[0]


def load_split(data_dir: Path, split: str) -> dict[str, dict]:
    """Return ``{paper_id: paper}`` for one split."""
    with open(split_file(data_dir, split), encoding="utf-8") as f:
        return json.load(f)


def sample_papers(papers: dict[str, dict], n: int | None, seed: int) -> dict[str, dict]:
    """Fixed-seed sample of ``n`` papers that have at least one question."""
    ids = sorted(pid for pid, paper in papers.items() if paper.get("qas"))
    if n is not None and n < len(ids):
        ids = sorted(random.Random(seed).sample(ids, n))
    return {pid: papers[pid] for pid in ids}


# --------------------------------------------------------------------------
# Papers -> documents
# --------------------------------------------------------------------------

def normalize(text: str) -> str:
    return " ".join(text.split())


def paper_units(paper: dict) -> list[TextUnit]:
    """Abstract + sections as TextUnits (section heading, then its paragraphs)."""
    units = []
    abstract = normalize(paper.get("abstract") or "")
    if abstract:
        units.append(TextUnit(f"Abstract\n\n{abstract}", section="Abstract"))
    for section in paper.get("full_text") or []:
        name = normalize(section.get("section_name") or "")
        paragraphs = [normalize(p) for p in section.get("paragraphs") or [] if p and p.strip()]
        if not paragraphs:
            continue
        units.append(TextUnit("\n\n".join(([name] if name else []) + paragraphs), section=name or None))
    return units


def doc_id_for(paper_id: str) -> str:
    return "qasper-" + re.sub(r"[^a-z0-9._-]+", "-", paper_id.lower())


@dataclass
class PaperDoc:
    paper_id: str
    doc_id: str
    title: str
    text: str                      # whole paper, whitespace-normalised
    chunks: dict[str, list[dict]]  # strategy -> chunk dicts
    spans: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)  # strategy -> id -> span


def build_doc(paper_id: str, paper: dict, strategies=("fixed", "paragraph"),
              chunk_words: int = DEFAULT_CHUNK_WORDS, overlap_words: int = DEFAULT_OVERLAP_WORDS) -> PaperDoc:
    """Chunk one paper with each strategy and record each chunk's character span."""
    units = paper_units(paper)
    text = " ".join(normalize(u.text) for u in units)
    doc_id = doc_id_for(paper_id)
    doc = PaperDoc(paper_id, doc_id, paper.get("title") or paper_id, text, {})

    for strategy in strategies:
        raw = CHUNKERS[strategy](units, chunk_words, overlap_words)
        chunks, spans, cursor = [], {}, 0
        for index, chunk in enumerate(raw):
            chunk_text = normalize(chunk["text"])
            chunk.update(
                id=f"{doc_id}:{strategy}:{index:04d}",
                doc_id=doc_id,
                source=doc.title,
                chunk_index=index,
                strategy=strategy,
            )
            start = text.find(chunk_text, cursor)
            if start == -1:  # should not happen; fall back to a full search
                start = text.find(chunk_text)
            if start != -1:
                spans[chunk["id"]] = (start, start + len(chunk_text))
                cursor = start + 1
            chunks.append(chunk)
        doc.chunks[strategy] = chunks
        doc.spans[strategy] = spans
    return doc


# --------------------------------------------------------------------------
# Questions, labels and evidence
# --------------------------------------------------------------------------

@dataclass
class Question:
    question_id: str
    paper_id: str
    text: str
    unanswerable: bool
    evidence: list[str]           # gold evidence paragraphs (answerable annotations)
    references: list[str]         # reference answer strings (answerable annotations)
    n_annotations: int


def reference_answer(answer: dict) -> str | None:
    """Reference string for one annotation, following the official QASPER scorer."""
    if answer.get("unanswerable"):
        return None
    if answer.get("extractive_spans"):
        return ", ".join(answer["extractive_spans"])
    if answer.get("free_form_answer"):
        return answer["free_form_answer"]
    if answer.get("yes_no") is not None:
        return "Yes" if answer["yes_no"] else "No"
    return None


def paper_questions(paper_id: str, paper: dict) -> tuple[list[Question], int]:
    """Questions with a majority label. Returns (questions, number skipped as ties)."""
    questions, ties = [], 0
    for qa in paper.get("qas") or []:
        answers = [a["answer"] for a in qa.get("answers") or []]
        if not answers:
            continue
        n_unans = sum(bool(a.get("unanswerable")) for a in answers)
        if n_unans * 2 == len(answers):
            ties += 1
            continue
        unanswerable = n_unans * 2 > len(answers)
        answerable = [a for a in answers if not a.get("unanswerable")]
        evidence = []
        for a in answerable:
            for ev in a.get("evidence") or []:
                ev = normalize(ev)
                if ev and ev not in evidence:
                    evidence.append(ev)
        references = [r for r in (reference_answer(a) for a in answerable) if r]
        questions.append(Question(qa["question_id"], paper_id, normalize(qa["question"]),
                                  unanswerable, evidence, references, len(answers)))
    return questions, ties


def relevant_chunk_ids(question: Question, doc: PaperDoc, strategy: str) -> tuple[set[str], int, int]:
    """IDs of chunks containing gold evidence.

    Returns (relevant ids, aligned evidence count, unaligned evidence count).
    Figure/table evidence and evidence text not found in the paper are counted
    as unaligned and excluded, as planned in the proposal.
    """
    relevant, aligned, unaligned = set(), 0, 0
    for ev in question.evidence:
        if ev.startswith(FLOAT_PREFIX):
            unaligned += 1
            continue
        start = doc.text.find(ev)
        if start == -1:
            unaligned += 1
            continue
        aligned += 1
        end = start + len(ev)
        for chunk_id, (c_start, c_end) in doc.spans[strategy].items():
            overlap = min(end, c_end) - max(start, c_start)
            # Covers most of the evidence, or (for evidence longer than a
            # chunk) the chunk is mostly evidence.
            needed = MIN_EVIDENCE_COVERAGE * min(len(ev), c_end - c_start)
            if overlap > 0 and overlap >= needed:
                relevant.add(chunk_id)
    return relevant, aligned, unaligned
