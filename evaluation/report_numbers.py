"""Turn results/metrics.json into LaTeX values for report/report.tex.

    python -m evaluation.report_numbers            # writes results/report_numbers.tex

The report reads each value with \\res{<key>}, e.g. \\res{ret/test/paragraph/bm25/R3}.
Keys that are missing render as a red ?? so nothing is ever filled in by hand.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RULES = {"no abstention": "none", "dense-score threshold": "dense", "logistic regression": "lr"}
CURVES = {"dense-score threshold": "dense", "logistic regression": "lr", "random (no signal)": "random"}


def _fmt(value, kind):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if kind == "pct":
        return f"{100 * value:.1f}"
    if kind == "int":
        return f"{int(value)}"
    if kind == "f3":
        return f"{value:.3f}"
    if kind == "f2":
        return f"{value:.2f}"
    if kind == "f1":
        return f"{value:.1f}"
    if kind == "f0":
        return f"{value:.0f}"
    if kind == "ms":
        return f"{1000 * value:.0f}"
    if kind == "signed":
        return f"{value:+.2f}"
    return str(value)


def _tex_escape(text: str) -> str:
    return (text.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#"))


def build(metrics: dict) -> dict[str, str]:
    out: dict[str, str] = {}

    def put(key, value, kind="raw"):
        text = _fmt(value, kind)
        if text is not None:
            out[key] = text

    for split, s in metrics.get("stats", {}).items():
        for field in ("papers", "questions", "answerable", "unanswerable", "tied_skipped",
                      "evidence_aligned", "evidence_unaligned"):
            put(f"stats/{split}/{field}", s.get(field), "int")
        put(f"stats/{split}/words", s.get("words_per_paper"), "f0")
        for strategy, n in (s.get("chunks_per_paper") or {}).items():
            put(f"stats/{split}/chunks/{strategy}", n, "f1")
        put(f"stats/{split}/index_s", s.get("index_seconds_per_paper"), "f2")
        if s.get("questions"):
            put(f"stats/{split}/unans_pct", s["unanswerable"] / s["questions"], "pct")

    for split, configs in metrics.get("retrieval", {}).items():
        for name, r in configs.items():
            strategy, method = name.split("/")
            base = f"ret/{split}/{strategy}/{method}"
            put(f"{base}/n", r.get("n"), "int")
            put(f"{base}/R1", r.get("R@1"), "pct")
            put(f"{base}/R3", r.get("R@3"), "pct")
            put(f"{base}/R5", r.get("R@5"), "pct")
            put(f"{base}/MRR", r.get("MRR@10"), "f3")

    config = metrics.get("config")
    if config:
        out["config/strategy"], out["config/method"] = config[0], config[1]

    for name, a in metrics.get("abstention", {}).items():
        base = f"abs/{RULES.get(name, name)}"
        put(f"{base}/threshold", a.get("threshold") if a.get("threshold") not in (None, float("-inf")) else None, "f3")
        put(f"{base}/abstain", a.get("abstain_rate"), "pct")
        put(f"{base}/precision", a.get("precision"), "pct")
        put(f"{base}/recall", a.get("recall"), "pct")
        put(f"{base}/f1", a.get("f1"), "pct")
        put(f"{base}/auroc", a.get("auroc"), "f3")
        put(f"{base}/fa", a.get("false_abstentions"), "int")
        put(f"{base}/far", a.get("false_abstention_rate"), "pct")
        put(f"{base}/ua", a.get("unanswerable_answered"), "int")
        put(f"{base}/usr", a.get("unsupported_answer_rate"), "pct")

    for name, c in metrics.get("curves", {}).items():
        put(f"aurc/{CURVES.get(name, name)}", c.get("aurc"), "f3")
    for feature, coef in (metrics.get("classifier_coefficients") or {}).items():
        put(f"coef/{feature}", coef, "signed")
    for method, seconds in (metrics.get("latency") or {}).items():
        put(f"lat/{method}", seconds, "ms")
    put("model_load_s", metrics.get("model_load_s"), "f1")
    put("minutes", metrics.get("minutes"), "f1")

    if metrics.get("generation"):
        put("gen/n", metrics.get("generation_n"), "int")
        if metrics.get("llm_model"):
            out["gen/model"] = _tex_escape(str(metrics["llm_model"]))
        for variant, g in metrics["generation"].items():
            base = f"gen/{variant}"
            put(f"{base}/n", g.get("n"), "int")
            put(f"{base}/errors", g.get("errors"), "int")
            put(f"{base}/f1all", g.get("answer_f1_all_answerable"), "f3")
            put(f"{base}/f1ans", g.get("answer_f1_when_answered"), "f3")
            put(f"{base}/llmfar", g.get("llm_false_abstention_rate"), "pct")
            put(f"{base}/llmabs", g.get("llm_abstains_on_unanswerable"), "pct")
            put(f"{base}/combfar", g.get("combined_false_abstention_rate"), "pct")
            put(f"{base}/combabs", g.get("combined_abstains_on_unanswerable"), "pct")
            put(f"{base}/ewrong", g.get("evidence_retrieved_but_f1_below_0.2"), "int")
            put(f"{base}/lat", g.get("median_latency_s"), "f2")
    return out


def to_tex(values: dict[str, str]) -> str:
    lines = ["% Generated by `python -m evaluation.report_numbers` from results/metrics.json.",
             "% Do not edit by hand: re-run the evaluation and this script instead."]
    for key in sorted(values):
        lines.append(f"\\expandafter\\def\\csname res@{key}\\endcsname{{{values[key]}}}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metrics", type=Path, default=ROOT / "results" / "metrics.json")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "report_numbers.tex")
    args = p.parse_args(argv)
    if not args.metrics.exists():
        sys.exit(f"{args.metrics} not found: run `python -m evaluation.run_eval` first.")
    values = build(json.loads(args.metrics.read_text(encoding="utf-8")))
    args.out.write_text(to_tex(values), encoding="utf-8")
    print(f"Wrote {len(values)} values to {args.out}")
    return args.out


if __name__ == "__main__":
    main()
