"""Standardized phase runner for the GraphRAG dissection project.

Loads the fixed 20-question golden set, runs specified routes, computes
Recall@K / MRR (retrieval) and LLM-judge accuracy (generation) sliced by
question_type, then prints a scorecard and saves results to eval/results/.

Usage:
    python eval/run_phase.py --phase 0-baseline --routes plain,graphrag_global,graphrag_local
    python eval/run_phase.py --phase 1-best-plain-rag --routes plain,graphrag_global,graphrag_local
    python eval/run_phase.py --phase 2-community-level --community-level 0 --routes graphrag_global,graphrag_local
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GOLDEN_SET = ROOT / "eval" / "golden_set.json"
RESULTS_DIR = ROOT / "eval" / "results"

JUDGE_SYSTEM = (
    "You are a strict grader for a question-answering system. You are given a "
    "QUESTION, the GOLD answer, and a CANDIDATE answer. Reply with a single word: "
    "CORRECT or WRONG.\n"
    "- If the GOLD answer is 'Insufficient information.', the CANDIDATE is CORRECT "
    "only if it declines to answer or says it lacks enough information; otherwise "
    "WRONG (it hallucinated).\n"
    "- Otherwise CANDIDATE is CORRECT if it conveys the same factual answer as "
    "GOLD, even if phrased differently or with extra detail."
)


def recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    if not gold:
        return float("nan")
    topk = set(retrieved[:k])
    return len(topk & set(gold)) / len(gold)


def mrr(retrieved: list[str], gold: list[str]) -> float:
    goldset = set(gold)
    for i, d in enumerate(retrieved, 1):
        if d in goldset:
            return 1.0 / i
    return 0.0


def judge(client, question: str, gold: str, candidate: str) -> bool:
    from common import CHAT_MODEL
    msg = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": f"QUESTION: {question}\nGOLD: {gold}\nCANDIDATE: {candidate}"},
    ]
    resp = client.chat.completions.create(model=CHAT_MODEL, messages=msg, temperature=0.0)
    return resp.choices[0].message.content.strip().upper().startswith("CORRECT")


def _mean(xs: list[float]) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    return round(sum(xs) / len(xs), 3) if xs else float("nan")


def run(phase: str, routes: list[str], k: int, community_level: int | None) -> dict:
    from common import get_openai_client
    from harness.ab import run_route

    if community_level is not None:
        import graphrag_app.query as gq
        gq.COMMUNITY_LEVEL = community_level

    golden = json.loads(GOLDEN_SET.read_text())
    client = get_openai_client()

    acc: dict = {r: defaultdict(list) for r in routes}

    for i, q in enumerate(golden, 1):
        qtype = q["question_type"]
        gold_docs = q.get("evidence_doc_ids", [])
        print(f"[{i:02d}/20] ({qtype[:3]}) {q['question'][:65]}...")

        for route in routes:
            out = run_route(route, q["question"])
            if out.error:
                print(f"    {route}: ERROR — {out.error}")
                continue
            is_correct = judge(client, q["question"], q["answer"], out.response)
            rec = {
                f"recall@{k}": recall_at_k(out.retrieved_doc_ids, gold_docs, k),
                "mrr": mrr(out.retrieved_doc_ids, gold_docs),
                "correct": is_correct,
            }
            acc[route][qtype].append(rec)
            mark = "✓" if is_correct else "✗"
            print(f"    {route:<22} {mark}")

    summary = _summarize(acc, k)
    _print_scorecard(phase, summary, k, community_level)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_path = RESULTS_DIR / f"phase-{phase}-{stamp}.json"
    out_path.write_text(json.dumps({"phase": phase, "k": k, "n": 20, "summary": summary}, indent=2))
    print(f"\nsaved → {out_path.relative_to(ROOT)}")
    return summary


def _summarize(acc: dict, k: int) -> dict:
    summary: dict = {}
    for route, by_type in acc.items():
        summary[route] = {}
        all_recall, all_mrr, all_correct = [], [], []
        for qtype, recs in by_type.items():
            recalls   = [r[f"recall@{k}"] for r in recs]
            mrrs      = [r["mrr"] for r in recs]
            corrects  = [1.0 if r["correct"] else 0.0 for r in recs]
            summary[route][qtype] = {
                "n": len(recs),
                f"recall@{k}": _mean(recalls),
                "mrr": _mean(mrrs),
                "accuracy": _mean(corrects),
            }
            all_recall  += recalls
            all_mrr     += mrrs
            all_correct += corrects
        summary[route]["ALL"] = {
            "n": len(all_correct),
            f"recall@{k}": _mean(all_recall),
            "mrr": _mean(all_mrr),
            "accuracy": _mean(all_correct),
        }
    return summary


def _print_scorecard(phase: str, summary: dict, k: int, community_level: int | None) -> None:
    level_note = f" / community_level={community_level}" if community_level is not None else ""
    print(f"\n{'=' * 65}")
    print(f"  Phase {phase}{level_note}")
    print(f"{'=' * 65}")

    TYPES = ["inference_query", "comparison_query", "temporal_query", "null_query", "ALL"]
    SHORT = {"inference_query": "inference", "comparison_query": "comparison",
             "temporal_query": "temporal", "null_query": "null", "ALL": "ALL"}

    for route, by_type in summary.items():
        print(f"\n  [{route}]")
        print(f"  {'type':<12}  {'n':>3}  {'R@'+str(k):>6}  {'MRR':>6}  {'acc':>6}")
        print(f"  {'-'*12}  {'-'*3}  {'-'*6}  {'-'*6}  {'-'*6}")
        for qt in TYPES:
            if qt not in by_type:
                continue
            m = by_type[qt]
            r = m.get(f"recall@{k}", float("nan"))
            r_str = f"{r:.3f}" if r == r else "  n/a"
            print(f"  {SHORT[qt]:<12}  {m['n']:>3}  {r_str:>6}  {m['mrr']:>6.3f}  {m['accuracy']:>6.3f}")

    print(f"\n  SUMMARY ROW (for FINDINGS.md master scorecard):")
    row_parts = []
    for route, by_type in summary.items():
        m = by_type.get("ALL", {})
        rk = m.get(f"recall@{k}", float("nan"))
        rk_s = f"{rk:.3f}" if rk == rk else "n/a"
        row_parts.append(f"{route} acc={m.get('accuracy','?'):.3f} R@{k}={rk_s}")
    print("  | " + " | ".join(row_parts) + " |")
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", required=True, help="e.g. 0-baseline")
    p.add_argument("--routes", default="plain,graphrag_global,graphrag_local")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--community-level", type=int, default=None,
                   help="Override COMMUNITY_LEVEL in graphrag_app/query.py")
    args = p.parse_args()
    run(args.phase, args.routes.split(","), args.k, args.community_level)
