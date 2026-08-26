#!/usr/bin/env python3
"""Score the robot's *answers*, not just its retrieval.

Retrieval precision@3 measured 100% on labelled questions while the answers
were still wrong, so retrieval metrics alone cannot tell us when this is
fixed. This asks the running server each question and checks whether the reply
actually contains the fact.

Usage:
    scripts/answer_eval.py expected.tsv [--host http://localhost:8080]

`expected.tsv` is tab-separated, one question per line:

    question <TAB> chunk_id_substring <TAB> answer_must_contain[|alt|alt...]

The third column is optional per row; rows without it are still asked, and
reported as retrieval-only. Alternatives separated by `|` all count as
correct, which matters in Indonesian where a figure may be written "925",
"925 santri" or spelled out.

Dev-time only, and read-only apart from the conversation rows the chat
endpoint creates.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def ask(host: str, question: str, timeout: int) -> dict:
    body = json.dumps({"message": question}).encode()
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    data["_elapsed"] = time.monotonic() - started
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("expected")
    ap.add_argument("--host", default="http://localhost:8080")
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    rows = []
    for line in open(args.expected, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        rows.append(
            (parts[0].strip(), parts[1].strip() if len(parts) > 1 else "",
             parts[2].strip() if len(parts) > 2 else "")
        )

    try:
        with urllib.request.urlopen(f"{args.host}/api/config", timeout=10) as r:
            cfg = json.load(r)
        model = cfg.get("llm_model_path", "?").split("/")[-1]
        print(f"model: {model}   backend: {cfg.get('llm_backend')}   "
              f"top_k: {cfg.get('rag_chunk_top_k')}   ctx_mode: {cfg.get('rag_context_mode')}")
    except urllib.error.URLError as e:
        print(f"cannot reach {args.host}: {e}", file=sys.stderr)
        return 2
    print()

    scored = correct = retrieved_ok = 0
    total_s = 0.0
    for question, want_chunk, want_answer in rows:
        try:
            res = ask(args.host, question, args.timeout)
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"Q: {question}\n   REQUEST FAILED: {e}\n")
            continue
        answer = (res.get("message") or "").strip()
        used_rag = res.get("used_rag")
        sources = [s.get("chunk_id", "") for s in res.get("sources", [])]
        total_s += res["_elapsed"]

        got_chunk = bool(want_chunk) and any(want_chunk in c for c in sources)
        if want_chunk:
            retrieved_ok += int(got_chunk)

        verdict = ""
        if want_answer:
            scored += 1
            alts = [a.strip().lower() for a in want_answer.split("|") if a.strip()]
            hit = any(a in answer.lower() for a in alts)
            correct += int(hit)
            verdict = "  ANSWER OK" if hit else f"  ANSWER WRONG (wanted {want_answer!r})"

        print(f"Q: {question}   [{res['_elapsed']:.1f}s]")
        print(f"   used_rag={used_rag} retrieved={'yes' if got_chunk else 'no'} "
              f"sources={[c[:8] for c in sources]}")
        print(f"   A: {answer[:180]}{verdict}")
        print()

    print("== summary ==")
    if rows:
        print(f"  questions asked      : {len(rows)}")
    if any(r[1] for r in rows):
        labelled = sum(1 for r in rows if r[1])
        print(f"  correct chunk retrieved: {retrieved_ok}/{labelled}"
              f"  ({retrieved_ok / labelled * 100:.0f}%)")
    if scored:
        print(f"  ANSWER CORRECT         : {correct}/{scored}"
              f"  ({correct / scored * 100:.0f}%)   <- the metric that matters")
    if rows:
        print(f"  mean latency           : {total_s / len(rows):.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
