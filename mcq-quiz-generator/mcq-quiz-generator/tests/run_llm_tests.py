"""Run the 10 test inputs (tests/test_inputs.csv) against the real Groq API and append
the PASS / FAIL results to test-log.md.

    python tests/run_llm_tests.py --prompt v1            # baseline
    python tests/run_llm_tests.py --prompt v2            # after the ONE prompt change
    python tests/run_llm_tests.py --prompt v1 --no-verify

Pass rules
  normal / special_characters / numeric / long_multi_clause / list_fact
      PASS = an MCQ was generated AND passed Python validation (and the 2nd-pass verifier if enabled)
  short_fact      PASS = the very short fact is caught and skipped by the minimum-words check
  contradiction   PASS = the contradiction check flags BOTH conflicting facts

LLM output varies between runs, so run each prompt version at least twice if you can and
report all runs honestly.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

import mcq_core as core  # noqa: E402


def run_one(client, model, group: pd.DataFrame, prompt: str, verify: bool, min_words: int) -> tuple[bool, str]:
    test_type = group["test_type"].iloc[0]

    if test_type == "short_fact":
        _, too_short = core.split_short_facts(group, min_words)
        ok = len(too_short) == len(group)
        return ok, "skipped by minimum-words check" if ok else "short fact was NOT caught"

    if test_type == "contradiction":
        flagged, failed = core.find_contradictions(client, model, group)
        wanted = set(group["fact_id"])
        got = {i for g in flagged for i in g["fact_ids"]}
        if wanted <= got:
            return True, "contradiction flagged: " + flagged[0]["reason"]
        return False, "contradiction NOT flagged" + (f" (check failed for {failed})" if failed else "")

    row = group.iloc[0]
    result = core.generate_mcq(client, model, row, prompt_version=prompt, verify=verify, rng=random.Random(7))
    if result["status"] == "accepted":
        rec = result["record"]
        return True, f"valid MCQ, answer {rec['correct_option']}, verified={rec['verified']}"
    return False, "rejected: " + result["reason"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default=core.DEFAULT_PROMPT_VERSION, choices=core.list_prompt_versions())
    parser.add_argument("--model", default=os.getenv("GROQ_MODEL", core.DEFAULT_MODEL))
    parser.add_argument("--no-verify", action="store_true", help="skip the 2nd-pass verifier")
    parser.add_argument("--log", default=str(ROOT / "test-log.md"))
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    try:
        client = core.get_client(os.getenv("GROQ_API_KEY", ""))
    except core.LLMError as exc:
        sys.exit(f"Error: {exc}")

    tests = pd.read_csv(ROOT / "tests" / "test_inputs.csv", dtype=str)
    rows = []
    for test_id, group in tests.groupby("test_id", sort=True):
        try:
            ok, detail = run_one(client, args.model, group, args.prompt, not args.no_verify, core.MIN_FACT_WORDS)
        except core.LLMError as exc:
            sys.exit(f"Stopped at {test_id}: {exc}")
        rows.append((test_id, group["test_type"].iloc[0], "PASS" if ok else "FAIL", detail))
        print(f"{test_id}  {rows[-1][1]:<20} {rows[-1][2]}  {detail}")

    passed = sum(1 for r in rows if r[2] == "PASS")
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "",
        f"## Run: prompt `{args.prompt}` | model `{args.model}` | verifier {'off' if args.no_verify else 'on'} | {stamp}",
        "",
        "| Test | Type | Result | Detail |",
        "|------|------|--------|--------|",
    ]
    lines += [f"| {t} | {ty} | {res} | {d.replace('|', '/')} |" for t, ty, res, d in rows]
    lines += ["", f"**{passed}/{len(rows)} passed** with prompt `{args.prompt}`.", ""]
    with open(args.log, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"\n{passed}/{len(rows)} passed. Appended to {args.log}")


if __name__ == "__main__":
    main()
