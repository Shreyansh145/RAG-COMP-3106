import json
import random

import pytest

from evaluation import metrics as M
from evaluation.qasper import build_doc, paper_questions, relevant_chunk_ids

TOPICS = ["translation", "parsing", "sentiment", "summarization", "retrieval", "tagging",
          "dialogue", "speech", "vision", "graphs", "entities", "coreference"]


def make_paper(i, rng):
    topic, other = TOPICS[i % len(TOPICS)], TOPICS[(i + 5) % len(TOPICS)]
    filler = lambda n: " ".join(rng.choice(["model", "data", "results", "method", "baseline", "task"]) for _ in range(n))
    evidence = f"We train the {topic} model on the {topic}corpus{i} dataset with {i + 3} layers and dropout."
    long_par = f"{filler(300)} {topic} details."
    return {
        "title": f"A study of {topic}",
        "abstract": f"This paper studies {topic}. {filler(30)}",
        "full_text": [
            {"section_name": "Introduction", "paragraphs": [f"{topic} is important. {filler(80)}", filler(60)]},
            {"section_name": "Experiments", "paragraphs": [evidence, long_par, filler(120)]},
            {"section_name": None, "paragraphs": ["", filler(40)]},
        ],
        "qas": [
            {"question": f"What dataset is used for {topic}?", "question_id": f"q{i}a",
             "answers": [{"answer": {"unanswerable": False, "extractive_spans": [f"{topic}corpus{i}"],
                                     "yes_no": None, "free_form_answer": "", "evidence": [evidence],
                                     "highlighted_evidence": []}},
                         {"answer": {"unanswerable": False, "extractive_spans": [], "yes_no": None,
                                     "free_form_answer": f"the {topic}corpus{i} dataset",
                                     "evidence": ["FLOAT SELECTED: Table 1"], "highlighted_evidence": []}}]},
            {"question": f"How does {other} relate to quantum chemistry funding?", "question_id": f"q{i}b",
             "answers": [{"answer": {"unanswerable": True, "extractive_spans": [], "yes_no": None,
                                     "free_form_answer": "", "evidence": [], "highlighted_evidence": []}}]},
            {"question": "Is it good?", "question_id": f"q{i}c",
             "answers": [{"answer": {"unanswerable": True}},
                         {"answer": {"unanswerable": False, "yes_no": True, "evidence": []}}]},
        ],
    }


@pytest.fixture
def qasper_dir(tmp_path):
    rng = random.Random(0)
    for split, offset in (("train", 0), ("dev", 100), ("test", 200)):
        papers = {f"{offset + i:04d}.{i:05d}": make_paper(offset + i, rng) for i in range(8)}
        (tmp_path / f"qasper-{split}-v0.3.json").write_text(json.dumps(papers))
    return tmp_path


def test_labels_ties_and_references(qasper_dir):
    papers = json.loads((qasper_dir / "qasper-test-v0.3.json").read_text())
    pid, paper = next(iter(papers.items()))
    questions, ties = paper_questions(pid, paper)

    assert ties == 1                                  # the 1-vs-1 question is skipped
    answerable, unanswerable = questions
    assert not answerable.unanswerable and unanswerable.unanswerable
    assert answerable.references[0].endswith(f"corpus{int(pid[:4])}")
    assert any(e.startswith("FLOAT SELECTED") for e in answerable.evidence)


@pytest.mark.parametrize("strategy", ["fixed", "paragraph"])
def test_evidence_maps_to_chunks_and_floats_are_unaligned(qasper_dir, strategy):
    papers = json.loads((qasper_dir / "qasper-test-v0.3.json").read_text())
    pid, paper = next(iter(papers.items()))
    doc = build_doc(pid, paper)
    q = paper_questions(pid, paper)[0][0]

    relevant, aligned, unaligned = relevant_chunk_ids(q, doc, strategy)

    assert (aligned, unaligned) == (1, 1)
    assert relevant
    evidence = q.evidence[0]
    assert all(evidence[:40] in next(c["text"] for c in doc.chunks[strategy] if c["id"] == cid)
               or strategy == "fixed" for cid in relevant)
    assert len(doc.spans[strategy]) == len(doc.chunks[strategy])   # every chunk located


def test_metrics():
    assert M.recall_at_k([1, 3, None, 2], 2) == 0.5
    assert M.mrr([1, 2, None, 4]) == pytest.approx((1 + 0.5 + 0.25) / 4)
    assert M.auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert M.auroc([0.5, 0.5], [1, 0]) == 0.5
    assert M.token_f1("The corpus [1].", "corpus") == 1.0
    assert M.best_f1("a big dataset", ["small dataset", "big dataset"]) == 1.0
    t = M.best_threshold([0.9, 0.8, 0.2, 0.1], [False, False, True, True])
    assert 0.2 < t < 0.8
    points = M.risk_coverage([0.9, 0.1], [False, True])
    assert points == [(0.5, 0.0), (1.0, 0.5)]


def test_full_run_with_generation(qasper_dir, tmp_path, monkeypatch):
    from unittest.mock import patch

    from evaluation import run_eval
    from test_retriever import HashingEmbedder

    def fake_llm(system_prompt, user_prompt):
        question = user_prompt.rsplit("Question", 1)[-1]
        if "dataset" in question and "corpus" in user_prompt:
            word = next(w for w in user_prompt.split() if "corpus" in w)
            return f"They use the {word.strip('.,')} dataset [1]."
        return "I cannot find that information in the documents."

    out = tmp_path / "results"
    with patch("rag.pipeline.call_llm", side_effect=fake_llm), patch("rag.llm.call_llm", side_effect=fake_llm):
        info = run_eval.main(
            ["--data-dir", str(qasper_dir), "--out-dir", str(out), "--test-papers", "6",
             "--dev-papers", "6", "--train-papers", "8", "--generate", "8", "--baselines", "--rpm", "0"],
            embedder=HashingEmbedder())

    for name in ("summary.md", "metrics.json", "retrieval_per_question.csv", "abstention_per_question.csv",
                 "examples.md", "generation.csv", "faithfulness_sheet.csv", "risk_coverage.png"):
        assert (out / name).exists(), name
    assert info["stats"]["test"]["questions"] == 12 and info["stats"]["test"]["tied_skipped"] == 6
    assert set(info["retrieval"]["test"]) == {(s, m) for s in ("fixed", "paragraph") for m in ("bm25", "dense", "hybrid")}
    assert all(r["n"] == 6 for r in info["retrieval"]["test"].values())
    assert info["retrieval"]["test"][("paragraph", "bm25")]["R@1"] > 0.5
    assert set(info["generation"]) == {"rag_top3", "rag_top1", "no_retrieval"}
    assert info["generation"]["rag_top3"]["answer_f1_when_answered"] > 0.3
    assert info["generation"]["rag_top3"]["llm_abstains_on_unanswerable"] == 1.0
    assert "Retrieval (test)" in (out / "summary.md").read_text()
    numbers = (out / "report_numbers.tex").read_text()
    for key in ("ret/test/paragraph/bm25/R3", "abs/dense/auroc", "abs/lr/f1", "aurc/random",
                "stats/test/questions", "config/strategy", "gen/rag_top3/f1ans", "lat/dense"):
        assert f"res@{key}" in numbers, key
    assert "res@abs/none/threshold" not in numbers      # -inf threshold is left out, not printed
