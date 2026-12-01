from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .core import evaluate, load_jsonl

ROOT = Path(__file__).resolve().parent.parent


def render(result: dict, ks=(1, 3, 5), show_misses: bool = True) -> str:
    cols = [f"recall@{k}" for k in ks] + ["mrr"]
    lines = ["| retriever | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, r in result.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |")
    if show_misses:
        for name, r in result.items():
            misses = [p for p in r["questions"] if p["recall@3"] < 1]
            lines.append(f"\n{name}: {len(misses)} question(s) without the answer in the top 3")
            for p in misses:
                lines.append(f"  - {p['q']}  expected={p['expected']} got={p['top3']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="rag-eval-lite", description=__doc__)
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.jsonl"))
    ap.add_argument("--golden", default=str(ROOT / "data" / "golden.jsonl"))
    ap.add_argument("--json", help="write full results to this file")
    ap.add_argument("--no-misses", action="store_true")
    a = ap.parse_args(argv)
    try:
        docs = {d["id"]: d["text"] for d in load_jsonl(a.corpus)}
        golden = load_jsonl(a.golden)
        result = evaluate(docs, golden)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"{len(docs)} documents, {len(golden)} questions\n")
    print(render(result, show_misses=not a.no_misses))
    if a.json:
        Path(a.json).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
