"""QASPER evaluation for AskMyDocs (proposal section 4).

    python -m evaluation.run_eval --download                 # retrieval + abstention
    python -m evaluation.run_eval --generate 100 --baselines # + Gemini answers

What it measures, all on fixed-seed paper samples (seed 3106):
  1. Retrieval: Recall@1/3/5 and MRR@10 of gold evidence for BM25, dense and
     hybrid search, with fixed and paragraph chunking. The best configuration
     is picked on the validation (dev) split by Recall@3.
  2. Abstention from retrieval confidence: a threshold on the top dense score
     and a logistic-regression classifier (fit on train). Thresholds are chosen
     on dev; everything is reported on test: precision/recall/F1 for detecting
     unanswerable questions, AUROC, false abstentions, unsupported answers and
     risk-coverage curves.
  3. Optional (--generate N): Gemini answers for N test questions through the
     real pipeline (rag.pipeline.generate_answer): token F1, prompt-only vs
     combined abstention, and with --baselines a no-retrieval and a 1-passage
     baseline. Also writes a sheet for the two-person faithfulness check.

Outputs go to results/ (summary.md is the one to read).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation import metrics as M  # noqa: E402
from evaluation.qasper import (  # noqa: E402
    build_doc,
    download,
    load_split,
    paper_questions,
    relevant_chunk_ids,
    sample_papers,
)
from rag.retriever import Retriever, SentenceTransformerEmbedder  # noqa: E402

STRATEGIES = ("fixed", "paragraph")
METHODS = ("bm25", "dense", "hybrid")
KS = (1, 3, 5)
TOP_N = 10          # ranks searched for MRR@10
SUPPORT_K = 3       # passages given to the generator; "supported" = evidence in top 3
FEATURES = ("top_dense", "dense_gap", "mean_top3_dense", "top_bm25")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def log(msg: str) -> None:
    print(msg, flush=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def num(x: float, digits: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


# --------------------------------------------------------------------------
# indexing
# --------------------------------------------------------------------------

def index_split(retriever, papers, label):
    docs, questions, ties, times = {}, [], 0, []
    for i, (pid, paper) in enumerate(papers.items(), start=1):
        t0 = time.perf_counter()
        doc = build_doc(pid, paper, STRATEGIES)
        for strategy in STRATEGIES:
            retriever.add_chunks(doc.chunks[strategy])
        times.append(time.perf_counter() - t0)
        docs[pid] = doc
        qs, t = paper_questions(pid, paper)
        questions.extend(qs)
        ties += t
        if i % 10 == 0 or i == len(papers):
            log(f"  [{label}] indexed {i}/{len(papers)} papers")
    return docs, questions, ties, times


def split_stats(docs, questions, ties, times):
    aligned = unaligned = 0
    for q in questions:
        if not q.unanswerable:
            _, a, u = relevant_chunk_ids(q, docs[q.paper_id], "paragraph")
            aligned += a
            unaligned += u
    return {
        "papers": len(docs),
        "questions": len(questions),
        "answerable": sum(not q.unanswerable for q in questions),
        "unanswerable": sum(q.unanswerable for q in questions),
        "tied_skipped": ties,
        "evidence_aligned": aligned,
        "evidence_unaligned": unaligned,
        "words_per_paper": statistics.mean(len(d.text.split()) for d in docs.values()),
        "chunks_per_paper": {s: statistics.mean(len(d.chunks[s]) for d in docs.values()) for s in STRATEGIES},
        "index_seconds_per_paper": statistics.mean(times),
    }


# --------------------------------------------------------------------------
# 1. retrieval
# --------------------------------------------------------------------------

def retrieval_grid(retriever, docs, questions, split, latencies):
    rows, results = [], {}
    for strategy in STRATEGIES:
        scored = []
        for q in questions:
            if q.unanswerable:
                continue
            relevant, aligned, _ = relevant_chunk_ids(q, docs[q.paper_id], strategy)
            if aligned and relevant:
                scored.append((q, relevant))
        for method in METHODS:
            ranks = []
            for q, relevant in scored:
                t0 = time.perf_counter()
                hits = retriever.search(q.text, k=TOP_N, doc_id=docs[q.paper_id].doc_id,
                                        strategy=strategy, method=method)
                latencies.setdefault(method, []).append(time.perf_counter() - t0)
                rank = M.first_relevant_rank([h["id"] for h in hits], relevant)
                ranks.append(rank)
                rows.append({"split": split, "strategy": strategy, "method": method,
                             "question_id": q.question_id, "rank": rank or "",
                             "n_relevant_chunks": len(relevant)})
            results[(strategy, method)] = {
                "n": len(ranks),
                **{f"R@{k}": M.recall_at_k(ranks, k) for k in KS},
                "MRR@10": M.mrr(ranks),
            }
        log(f"  [{split}] retrieval done for {strategy} chunks ({len(scored)} questions)")
    return results, rows


# --------------------------------------------------------------------------
# 2. abstention
# --------------------------------------------------------------------------

def abstention_features(retriever, docs, questions, config):
    strategy, method = config
    rows = []
    for q in questions:
        doc = docs[q.paper_id]
        dense = retriever.search(q.text, k=3, doc_id=doc.doc_id, strategy=strategy, method="dense")
        bm25 = retriever.search(q.text, k=1, doc_id=doc.doc_id, strategy=strategy, method="bm25")
        scores = [h["score"] for h in dense]
        row = {
            "question_id": q.question_id,
            "unanswerable": q.unanswerable,
            "top_dense": scores[0] if scores else 0.0,
            "dense_gap": scores[0] - scores[1] if len(scores) > 1 else 0.0,
            "mean_top3_dense": statistics.mean(scores) if scores else 0.0,
            "top_bm25": bm25[0]["score"] if bm25 else 0.0,
            "evidence_known": True,
            "supported": False,
        }
        if not q.unanswerable:
            relevant, aligned, _ = relevant_chunk_ids(q, doc, strategy)
            if aligned and relevant:
                hits = retriever.search(q.text, k=SUPPORT_K, doc_id=doc.doc_id,
                                        strategy=strategy, method=method)
                row["supported"] = any(h["id"] in relevant for h in hits)
            else:
                row["evidence_known"] = False
        rows.append(row)
    return rows


def fit_classifier(train_rows):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = [[r[f] for f in FEATURES] for r in train_rows]
    y = [int(r["unanswerable"]) for r in train_rows]
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(X, y)
    return model


def classifier_confidence(model, rows):
    """Confidence that the question is answerable (1 - P(unanswerable))."""
    probs = model.predict_proba([[r[f] for f in FEATURES] for r in rows])[:, 1]
    return [1.0 - float(p) for p in probs]


def abstention_report(conf, rows, threshold):
    """Metrics on test for 'abstain if conf < threshold'."""
    unans = [r["unanswerable"] for r in rows]
    abstain = [c < threshold for c in conf]
    scores = M.binary_scores(abstain, unans)
    n_ans = sum(not u for u in unans)
    answered = [not a for a in abstain]
    known = [r["unanswerable"] or r["evidence_known"] for r in rows]
    unsupported = [r["unanswerable"] or not r["supported"] for r in rows]
    answered_known = [i for i, (a, k) in enumerate(zip(answered, known)) if a and k]
    return {
        "threshold": threshold,
        "abstain_rate": sum(abstain) / len(abstain),
        "precision": scores["precision"], "recall": scores["recall"], "f1": scores["f1"],
        "auroc": M.auroc([-c for c in conf], [int(u) for u in unans]),
        "false_abstentions": sum(a and not u for a, u in zip(abstain, unans)),
        "false_abstention_rate": sum(a and not u for a, u in zip(abstain, unans)) / n_ans if n_ans else float("nan"),
        "unanswerable_answered": sum(not a and u for a, u in zip(abstain, unans)),
        "unsupported_answer_rate": (sum(unsupported[i] for i in answered_known) / len(answered_known)
                                    if answered_known else float("nan")),
    }


def risk_curves(conf_by_name, rows):
    keep = [i for i, r in enumerate(rows) if r["unanswerable"] or r["evidence_known"]]
    unsupported = [rows[i]["unanswerable"] or not rows[i]["supported"] for i in keep]
    curves = {}
    for name, conf in conf_by_name.items():
        points = M.risk_coverage([conf[i] for i in keep], unsupported)
        curves[name] = {"points": points, "aurc": M.area_under_risk_coverage(points)}
    base = sum(unsupported) / len(unsupported) if unsupported else float("nan")
    curves["random (no signal)"] = {"points": [(c, base) for c, _ in curves[next(iter(curves))]["points"]],
                                    "aurc": base}
    return curves


def plot_risk_coverage(curves, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("  matplotlib not installed; skipping risk-coverage plot")
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    styles = {"random (no signal)": dict(color="#888888", linestyle="--", linewidth=1.2)}
    for name, curve in curves.items():
        xs, ys = zip(*curve["points"])
        ax.plot(xs, ys, label=f"{name} (AURC {curve['aurc']:.3f})", **styles.get(name, dict(linewidth=1.6)))
    ax.set_xlabel("Coverage (share of questions answered)")
    ax.set_ylabel("Risk (share of answers unsupported)")
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. generation (optional)
# --------------------------------------------------------------------------

CLOSED_BOOK_PROMPT = """You answer questions about an NLP research paper you cannot see.
Answer briefly. If you do not know, say: "I cannot find that information in the documents."
"""


def call_with_retry(fn, attempts=5):
    for attempt in range(1, attempts + 1):
        try:
            return fn(), None
        except Exception as exc:  # rate limits, timeouts, 5xx
            if attempt == attempts:
                return None, f"{type(exc).__name__}: {exc}"[:300]
            time.sleep(min(60, 10 * attempt))


def run_generation(retriever, docs, questions, config, n, seed, baselines, rpm, cache_path, threshold, conf_by_qid):
    from rag.llm import call_llm
    from rag.pipeline import FALLBACK_ANSWER, generate_answer

    strategy, method = config
    pool = [q for q in questions
            if q.unanswerable or relevant_chunk_ids(q, docs[q.paper_id], strategy)[0]]
    sample = random.Random(seed).sample(pool, min(n, len(pool)))

    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            cache[(entry["question_id"], entry["variant"])] = entry
    delay = 60.0 / rpm if rpm else 0.0

    def run(q, variant, fn):
        key = (q.question_id, variant)
        if key in cache and not cache[key].get("error"):
            return cache[key]
        t0 = time.perf_counter()
        out, error = call_with_retry(fn)
        entry = {"question_id": q.question_id, "variant": variant, "error": error,
                 "latency_s": time.perf_counter() - t0, **(out or {})}
        cache[key] = entry
        with open(cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        time.sleep(delay)
        return entry

    variants = [("rag_top3", SUPPORT_K)] + ([("rag_top1", 1)] if baselines else [])
    rows = []
    for i, q in enumerate(sample, start=1):
        doc = docs[q.paper_id]
        relevant = relevant_chunk_ids(q, doc, strategy)[0] if not q.unanswerable else set()
        for variant, k in variants:
            hits = retriever.search(q.text, k=k, doc_id=doc.doc_id, strategy=strategy, method=method)

            def fn(hits=hits):
                result = generate_answer(q.text, hits)
                return {"answer": result["answer"], "cited": [s["id"] for s in result["sources"]],
                        "retrieved_ids": [h["id"] for h in hits]}

            entry = run(q, variant, fn)
            rows.append(_generation_row(q, variant, entry, relevant, FALLBACK_ANSWER, threshold, conf_by_qid))
        if baselines:
            def closed(q=q, title=doc.title):
                text = call_llm(CLOSED_BOOK_PROMPT, f"Paper title: {title}\nQuestion: {q.text}")
                return {"answer": text, "cited": [], "retrieved_ids": []}

            entry = run(q, "no_retrieval", closed)
            rows.append(_generation_row(q, "no_retrieval", entry, relevant, FALLBACK_ANSWER, threshold, conf_by_qid))
        log(f"  generated answers for {i}/{len(sample)} questions")
    return rows, sample


def _generation_row(q, variant, entry, relevant, fallback, threshold, conf_by_qid):
    answer = entry.get("answer") or ""
    abstained = (not entry.get("error")) and (
        answer.strip() == fallback or "cannot find that information" in answer.lower()
    )
    gate_abstain = conf_by_qid.get(q.question_id, 1.0) < threshold
    retrieved = entry.get("retrieved_ids") or []
    cited = [retrieved[i - 1] for i in entry.get("cited") or [] if 0 < i <= len(retrieved)]
    return {
        "question_id": q.question_id,
        "variant": variant,
        "unanswerable": q.unanswerable,
        "error": entry.get("error") or "",
        "llm_abstained": abstained,
        "combined_abstained": abstained or (variant != "no_retrieval" and gate_abstain),
        "f1": 0.0 if (abstained or q.unanswerable) else M.best_f1(answer, q.references),
        "evidence_retrieved": bool(relevant & set(retrieved)),
        "evidence_cited": bool(relevant & set(cited)),
        "latency_s": entry.get("latency_s", ""),
        "answer": answer,
    }


def generation_summary(rows):
    out = {}
    for variant in sorted({r["variant"] for r in rows}):
        rs = [r for r in rows if r["variant"] == variant and not r["error"]]
        ans = [r for r in rs if not r["unanswerable"]]
        una = [r for r in rs if r["unanswerable"]]
        answered = [r for r in ans if not r["llm_abstained"]]
        out[variant] = {
            "n": len(rs), "errors": sum(1 for r in rows if r["variant"] == variant and r["error"]),
            "answer_f1_all_answerable": statistics.mean(r["f1"] for r in ans) if ans else float("nan"),
            "answer_f1_when_answered": statistics.mean(r["f1"] for r in answered) if answered else float("nan"),
            "llm_false_abstention_rate": sum(r["llm_abstained"] for r in ans) / len(ans) if ans else float("nan"),
            "llm_abstains_on_unanswerable": sum(r["llm_abstained"] for r in una) / len(una) if una else float("nan"),
            "combined_false_abstention_rate": sum(r["combined_abstained"] for r in ans) / len(ans) if ans else float("nan"),
            "combined_abstains_on_unanswerable": sum(r["combined_abstained"] for r in una) / len(una) if una else float("nan"),
            "evidence_retrieved_but_f1_below_0.2": sum(
                r["evidence_retrieved"] and not r["llm_abstained"] and r["f1"] < 0.2 for r in ans),
            "median_latency_s": statistics.median(float(r["latency_s"]) for r in rs) if rs else float("nan"),
        }
    return out


def faithfulness_sheet(gen_rows, docs_by_qid, retriever_chunks, path, n=50, seed=3106):
    """CSV for two people to judge whether answers are supported by their citations."""
    candidates = [r for r in gen_rows if r["variant"] == "rag_top3" and not r["llm_abstained"] and not r["error"]]
    sample = random.Random(seed).sample(candidates, min(n, len(candidates)))
    rows = []
    for r in sample:
        rows.append({
            "question_id": r["question_id"],
            "question": docs_by_qid[r["question_id"]],
            "answer": r["answer"],
            "cited_passages": retriever_chunks.get(r["question_id"], ""),
            "judge_1_supported (yes/no)": "",
            "judge_2_supported (yes/no)": "",
        })
    write_csv(path, rows)
    return len(rows)


# --------------------------------------------------------------------------
# qualitative examples
# --------------------------------------------------------------------------

def examples_markdown(retriever, docs, questions, config, abst_rows, threshold, seed):
    strategy, method = config
    rng = random.Random(seed)
    conf = {r["question_id"]: r["top_dense"] for r in abst_rows}
    hits_cache = {}

    def top(q, k=1):
        key = (q.question_id, k)
        if key not in hits_cache:
            hits_cache[key] = retriever.search(q.text, k=k, doc_id=docs[q.paper_id].doc_id,
                                               strategy=strategy, method=method)
        return hits_cache[key]

    found, missed = [], []
    for q in questions:
        if q.unanswerable:
            continue
        relevant = relevant_chunk_ids(q, docs[q.paper_id], strategy)[0]
        if not relevant:
            continue
        hits = top(q, TOP_N)
        rank = M.first_relevant_rank([h["id"] for h in hits], relevant)
        (found if rank == 1 else missed if rank is None else []).append(q)

    def snippet(text, n=45):
        words = text.split()
        return " ".join(words[:n]) + (" ..." if len(words) > n else "")

    lines = [f"# Qualitative examples (test split, {strategy} chunks + {method} search)\n"]
    for title, pool in (("Evidence ranked first", found), ("Evidence not in top 10", missed)):
        lines.append(f"## {title}\n")
        for q in rng.sample(pool, min(3, len(pool))):
            lines.append(f"**Q:** {q.text}  \n**Gold evidence:** {snippet(q.evidence[0])}  \n"
                         f"**Top retrieved:** {snippet(top(q, TOP_N)[0]['text'])}\n")
    una = [q for q in questions if q.unanswerable]
    ans = [q for q in questions if not q.unanswerable]
    groups = (
        ("Unanswerable, correctly abstained", [q for q in una if conf[q.question_id] < threshold]),
        ("Unanswerable, but answered (high retrieval score)", [q for q in una if conf[q.question_id] >= threshold]),
        ("Answerable, but wrongly abstained", [q for q in ans if conf[q.question_id] < threshold]),
    )
    for title, pool in groups:
        lines.append(f"## {title}\n")
        for q in rng.sample(pool, min(3, len(pool))):
            lines.append(f"**Q:** {q.text} (top dense score {conf[q.question_id]:.3f}, threshold {threshold:.3f})  \n"
                         f"**Top retrieved:** {snippet(top(q, 1)[0]['text'])}\n")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------

def summary_markdown(info):
    L = ["# AskMyDocs QASPER evaluation\n"]
    L.append(f"Seed {info['seed']} · embedder `{info['embedder']}` · chunk 250 words, overlap 50 · "
             f"run {info['started']} · {info['minutes']:.1f} min\n")
    L.append("## Data\n")
    L.append("| split | papers | questions | answerable | unanswerable | ties skipped | evidence aligned | unaligned | words/paper | fixed chunks/paper | paragraph chunks/paper |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for split, s in info["stats"].items():
        L.append(f"| {split} | {s['papers']} | {s['questions']} | {s['answerable']} | {s['unanswerable']} | "
                 f"{s['tied_skipped']} | {s['evidence_aligned']} | {s['evidence_unaligned']} | "
                 f"{s['words_per_paper']:.0f} | {s['chunks_per_paper']['fixed']:.1f} | "
                 f"{s['chunks_per_paper']['paragraph']:.1f} |")
    for split in ("dev", "test"):
        L.append(f"\n## Retrieval ({split})\n")
        L.append("| chunking | method | n | R@1 | R@3 | R@5 | MRR@10 |")
        L.append("|---|---|---|---|---|---|---|")
        for (strategy, method), r in info["retrieval"][split].items():
            L.append(f"| {strategy} | {method} | {r['n']} | {pct(r['R@1'])} | {pct(r['R@3'])} | "
                     f"{pct(r['R@5'])} | {num(r['MRR@10'])} |")
    L.append(f"\nSelected on dev (best R@3): **{info['config'][0]} chunks + {info['config'][1]} search**\n")
    L.append("## Abstention (test)\n")
    L.append("Positive class = unanswerable. Thresholds chosen on dev (max F1).\n")
    L.append("| rule | threshold | abstain rate | precision | recall | F1 | AUROC | false abstentions | unanswerable answered | unsupported answer rate |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, a in info["abstention"].items():
        L.append(f"| {name} | {num(a['threshold'])} | {pct(a['abstain_rate'])} | {pct(a['precision'])} | "
                 f"{pct(a['recall'])} | {pct(a['f1'])} | {num(a['auroc'])} | {a['false_abstentions']} "
                 f"({pct(a['false_abstention_rate'])}) | {a['unanswerable_answered']} | "
                 f"{pct(a['unsupported_answer_rate'])} |")
    L.append("\nRisk-coverage (lower AURC is better): " + ", ".join(
        f"{k} {v['aurc']:.3f}" for k, v in info["curves"].items()) + "  \nPlot: `risk_coverage.png`\n")
    if info.get("classifier_coefficients"):
        L.append("Logistic-regression coefficients (standardised features, + = more likely unanswerable): "
                 + ", ".join(f"{k} {v:+.2f}" for k, v in info["classifier_coefficients"].items()) + "\n")
    L.append("## Efficiency\n")
    L.append(f"Model load {info['model_load_s']:.1f}s · indexing {info['stats']['test']['index_seconds_per_paper']:.2f}s/paper "
             "(both chunkings) · median search latency: "
             + ", ".join(f"{m} {1000 * v:.0f} ms" for m, v in info["latency"].items()) + "\n")
    if info.get("generation"):
        L.append(f"## Answer generation (test sample of {info['generation_n']} questions, model `{info['llm_model']}`)\n")
        L.append("| variant | n | errors | F1 (all answerable) | F1 (when answered) | LLM false abstention | LLM abstains on unanswerable | combined false abstention | combined abstains on unanswerable | evidence retrieved but F1<0.2 | median latency |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for v, g in info["generation"].items():
            L.append(f"| {v} | {g['n']} | {g['errors']} | {num(g['answer_f1_all_answerable'])} | "
                     f"{num(g['answer_f1_when_answered'])} | {pct(g['llm_false_abstention_rate'])} | "
                     f"{pct(g['llm_abstains_on_unanswerable'])} | {pct(g['combined_false_abstention_rate'])} | "
                     f"{pct(g['combined_abstains_on_unanswerable'])} | "
                     f"{g['evidence_retrieved_but_f1_below_0.2']} | {num(g['median_latency_s'], 2)}s |")
        L.append("\n`combined` = abstain if the retrieval threshold fires OR the LLM declines.\n")
    return "\n".join(L)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv=None, embedder=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "qasper")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    p.add_argument("--download", action="store_true", help="download QASPER v0.3 first")
    p.add_argument("--test-papers", type=int, default=100)
    p.add_argument("--dev-papers", type=int, default=100)
    p.add_argument("--train-papers", type=int, default=150)
    p.add_argument("--seed", type=int, default=3106)
    p.add_argument("--generate", type=int, default=0, help="number of test questions to answer with Gemini")
    p.add_argument("--baselines", action="store_true", help="also run no-retrieval and 1-passage baselines")
    p.add_argument("--rpm", type=float, default=12, help="max Gemini requests per minute")
    args = p.parse_args(argv)

    started = time.strftime("%Y-%m-%d %H:%M")
    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.download:
        download(args.data_dir)

    embedder = embedder or SentenceTransformerEmbedder()
    t0 = time.perf_counter()
    embedder.embed_query("warm up")
    model_load_s = time.perf_counter() - t0
    retriever = Retriever(persist_dir=None, collection_name=f"qasper-{uuid.uuid4().hex[:12]}", embedder=embedder)

    sizes = {"train": args.train_papers, "dev": args.dev_papers, "test": args.test_papers}
    docs, questions, stats = {}, {}, {}
    for split in ("test", "dev", "train"):
        log(f"Loading and indexing {split} ...")
        papers = sample_papers(load_split(args.data_dir, split), sizes[split], args.seed)
        d, q, ties, times = index_split(retriever, papers, split)
        docs[split], questions[split] = d, q
        stats[split] = split_stats(d, q, ties, times)

    log("Retrieval experiments ...")
    latency, retrieval, retrieval_rows = {}, {}, []
    for split in ("dev", "test"):
        retrieval[split], rows = retrieval_grid(retriever, docs[split], questions[split], split, latency)
        retrieval_rows += rows
    config = max(retrieval["dev"], key=lambda c: (retrieval["dev"][c]["R@3"], retrieval["dev"][c]["MRR@10"]))
    log(f"  selected on dev: {config}")

    log("Abstention experiments ...")
    feats = {s: abstention_features(retriever, docs[s], questions[s], config) for s in ("train", "dev", "test")}
    dense_thr = M.best_threshold([r["top_dense"] for r in feats["dev"]], [r["unanswerable"] for r in feats["dev"]])
    model = fit_classifier(feats["train"])
    lr_dev = classifier_confidence(model, feats["dev"])
    lr_thr = M.best_threshold(lr_dev, [r["unanswerable"] for r in feats["dev"]])
    test_dense = [r["top_dense"] for r in feats["test"]]
    test_lr = classifier_confidence(model, feats["test"])
    abstention = {
        "no abstention": abstention_report(test_dense, feats["test"], float("-inf")),
        "dense-score threshold": abstention_report(test_dense, feats["test"], dense_thr),
        "logistic regression": abstention_report(test_lr, feats["test"], lr_thr),
    }
    abstention["no abstention"]["auroc"] = float("nan")
    curves = risk_curves({"dense-score threshold": test_dense, "logistic regression": test_lr}, feats["test"])
    plot_risk_coverage(curves, args.out_dir / "risk_coverage.png")
    coefs = dict(zip(FEATURES, (float(c) for c in model[-1].coef_[0])))
    abst_rows = [{**r, "lr_confidence": c} for r, c in zip(feats["test"], test_lr)]

    info = {
        "seed": args.seed, "embedder": getattr(embedder, "model_name", type(embedder).__name__),
        "started": started, "stats": stats, "retrieval": retrieval, "config": config,
        "abstention": abstention, "curves": curves, "classifier_coefficients": coefs,
        "thresholds": {"dense": dense_thr, "logistic_regression": lr_thr},
        "model_load_s": model_load_s,
        "latency": {m: statistics.median(v) for m, v in latency.items()},
    }

    if args.generate:
        from rag.config import MODEL_NAME

        log(f"Generating answers with Gemini for {args.generate} test questions ...")
        conf_by_qid = {r["question_id"]: r["top_dense"] for r in feats["test"]}
        gen_rows, sample = run_generation(
            retriever, docs["test"], questions["test"], config, args.generate, args.seed,
            args.baselines, args.rpm, args.out_dir / "generation_cache.jsonl", dense_thr, conf_by_qid)
        write_csv(args.out_dir / "generation.csv", gen_rows)
        info["generation"] = generation_summary(gen_rows)
        info["generation_n"] = len(sample)
        info["llm_model"] = MODEL_NAME
        qtext = {q.question_id: q.text for q in sample}
        cited_text = {}
        cache = {}
        for line in (args.out_dir / "generation_cache.jsonl").read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            if e["variant"] == "rag_top3" and not e.get("error"):
                cache[e["question_id"]] = e
        chunk_text = {c["id"]: c["text"] for d in docs["test"].values() for s in STRATEGIES for c in d.chunks[s]}
        for qid, e in cache.items():
            ids = [e["retrieved_ids"][i - 1] for i in e.get("cited", []) if 0 < i <= len(e["retrieved_ids"])]
            cited_text[qid] = "\n---\n".join(chunk_text.get(i, "") for i in ids)
        info["faithfulness_sheet_rows"] = faithfulness_sheet(
            gen_rows, qtext, cited_text, args.out_dir / "faithfulness_sheet.csv")

    log("Writing results ...")
    info["minutes"] = (time.perf_counter() - t_start) / 60
    write_csv(args.out_dir / "retrieval_per_question.csv", retrieval_rows)
    write_csv(args.out_dir / "abstention_per_question.csv", abst_rows)
    (args.out_dir / "examples.md").write_text(
        examples_markdown(retriever, docs["test"], questions["test"], config, feats["test"], dense_thr, args.seed),
        encoding="utf-8")
    serial = {**info,
              "retrieval": {s: {f"{k[0]}/{k[1]}": v for k, v in r.items()} for s, r in retrieval.items()},
              "curves": {k: {"aurc": v["aurc"]} for k, v in curves.items()}}
    (args.out_dir / "metrics.json").write_text(json.dumps(serial, indent=2, default=str), encoding="utf-8")
    (args.out_dir / "summary.md").write_text(summary_markdown(info), encoding="utf-8")
    from evaluation import report_numbers
    report_numbers.main(["--metrics", str(args.out_dir / "metrics.json"),
                         "--out", str(args.out_dir / "report_numbers.tex")])
    log(f"\nDone in {info['minutes']:.1f} min. Read {args.out_dir / 'summary.md'}")
    return info


if __name__ == "__main__":
    main()
