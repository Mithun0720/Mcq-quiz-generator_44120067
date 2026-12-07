# Test Log - MCQ Quiz Generator (AI-30)

> **Status:** the offline tests below were actually run. The live Groq runs have **not** been
> run yet - they need your API key. Run the commands in section 2 and the results are appended
> to the bottom of this file automatically. Do not edit results by hand.

## 1. Offline tests (no API key needed)

Command: `python -m unittest discover -s tests -v`

| Area | What is checked | Result |
|------|-----------------|--------|
| CSV validation | sample CSV valid (>= 80 rows, unique ids); empty file; wrong columns; headers only; bad rows dropped with warnings | PASS |
| Filtering | subject / topic / difficulty filters with pandas; short-fact split | PASS |
| MCQ validation | valid MCQ; duplicate options; missing answer; answer not in options; wrong option count; empty option; "all of the above"; multi-line explanation; non-object JSON | PASS |
| Shuffling | correct answer still correct after shuffle (30 seeds) | PASS |
| Pipeline (fake LLM) | accepted flow; invalid JSON retried then rejected; verifier rejects unsupported answer and ambiguous distractor; auth error shown clearly; only needed columns sent | PASS |
| Contradiction check (fake LLM) | flags only real ids, skips single-fact topics | PASS |

32 tests, 32 passed. These tests use a fake LLM, so they prove the **validation and error handling code**
works - they say nothing about how good the real model's questions are. That is what section 2 measures.

## 2. Live tests (10 inputs, real Groq API)

Inputs are in `tests/test_inputs.csv`:

| Test | Type | Fact (short) | Pass rule |
|------|------|--------------|-----------|
| T01 | normal | Primary key | valid MCQ accepted |
| T02 | normal | Thrashing | valid MCQ accepted |
| T03 | normal | OSPF / Dijkstra (Hard) | valid MCQ accepted |
| T04 | normal | Method overriding | valid MCQ accepted |
| T05 | special_characters | `{}` vs `set()` in Python | valid MCQ accepted |
| T06 | numeric | /26 subnet = 62 usable hosts | valid MCQ accepted |
| T07 | long_multi_clause | full ACID sentence | valid MCQ accepted |
| T08 | **edge: very short fact** | `ACID.` | caught and skipped by minimum-words check |
| T09 | **edge: contradicting facts** | TCP connection-oriented vs connectionless | contradiction check flags both facts |
| T10 | list_fact | four deadlock conditions | valid MCQ accepted |

Commands:

```bash
python tests/run_llm_tests.py --prompt v1     # baseline
python tests/run_llm_tests.py --prompt v2     # after the ONE prompt change
```

LLM output varies from run to run, so run each version at least twice and keep every run in this file.

## 3. Improvement and re-test (fill in after running)

- **The one change:** prompt `v1` -> `v2` (`prompts/mcq_generation_v1.txt` vs `_v2.txt`). v2 adds explicit
  distractor rules (plausible but clearly false against the fact, no partly-true options, no
  "all/none of the above"), tells the model to use only the fact, and wraps the fact in `<fact>` tags
  so it is treated as data.
- **v1 result:** _TODO (x/10 passed, rejected question count, rejection reasons)_
- **v2 result:** _TODO_
- **Did it help?** _TODO - state honestly, including "no change" or "worse" if that is what you saw._

---

# Live run results (auto-appended below)
