# 📝 MCQ Quiz Generator from Question Bank

**T.I.M.E. Generative AI · Mini-Project AI-30** · Streamlit · Groq API · pandas

Trainers upload short facts per topic and get a ready quiz: one multiple-choice question per fact with
4 options, one correct answer, a one-line explanation and a difficulty tag. Every question is validated
in Python before it is shown, and the app reports how many were rejected.

**Live app:** _TODO: paste your Streamlit Community Cloud link here_

---

## 1. Problem and dataset source

Writing good MCQs by hand is slow, and AI-written MCQs are risky: options can repeat, the answer key can
be wrong, or two options can both be correct. This app generates questions from a trusted fact bank and
**rejects anything that fails validation**.

| | |
|---|---|
| File | `data/topic_facts.csv` |
| Rows | 91 (minimum required: 80) |
| Source | **Synthetic** - written for this project from standard textbook definitions (DBMS, OS, Computer Networks, OOP). No personal or confidential data. |
| Columns | `fact_id`, `subject`, `topic`, `fact`, `difficulty` (Easy / Medium / Hard) |
| Mix | DBMS 25 · OS 24 · Computer Networks 24 · OOP 18 · Easy 30 · Medium 40 · Hard 21 |

> The sample facts were written by the project author. Have a subject expert re-check them before you
> treat them as verified (see Responsible AI below).

## 2. AI workflow and prompts

```
CSV upload ─► validate columns (pandas) ─► filter by subject/topic/difficulty (pandas)
        ─► skip facts that are too short (pandas word count)
        ─► [optional] contradiction check per topic (LLM, only id+fact of that topic)
        ─► for each chosen fact:
              1. LLM generates ONE MCQ as JSON            (prompts/mcq_generation_*.txt)
              2. Python validates the JSON                 (reject on any failure)
              3. Python shuffles the options               (removes answer-letter bias)
              4. [optional] 2nd LLM pass verifies the key  (prompts/verifier.txt)
        ─► accepted → preview / take quiz / CSV download;  rejected → logged with the reason
```

**Critical AI rule (enforced in `mcq_core.validate_mcq`).** A question is rejected unless it has:
a real question text · exactly 4 options labelled A-D · all options non-empty and **unique**
(case/punctuation-insensitive) · no "all/none of the above" · a `correct_answer` that is exactly one of the
options · a single-line explanation. With the verifier on, it is also rejected if the fact does not
support the answer **or** if another option is also consistent with the fact.

**Where the AI is and is not used**

| Done by pandas / Python | Done by the LLM |
|---|---|
| All counts, totals, averages, filters, sampling | Writing the question, options and explanation |
| JSON structure validation, duplicate check | Verifying the answer key against the fact (2nd pass) |
| Shuffling options, quiz scoring, rejection rate | Spotting contradictions between facts |

**Data minimisation.** The whole CSV is never sent to the model: generation sends only
`subject, topic, difficulty, fact` of one row; verification sends that fact plus the question; the
contradiction check sends `fact_id: fact` lines of one topic.

All prompts are in [`prompts/`](prompts/).

## 3. Model used

Default: **`llama-3.3-70b-versatile`** via the Groq API (JSON mode, temperature 0.4 for generation,
0 for verification). Change it in the sidebar or with the `GROQ_MODEL` environment variable if Groq
retires or renames the model - see <https://console.groq.com/docs/models>.

## 4. Features

- Upload CSV with `st.file_uploader`, preview with `st.dataframe`; clear errors for an empty file, wrong columns or no data rows
- Filter by subject, topic and difficulty; choose how many questions (max 40 per run)
- Quiz preview with per-question and global **answer reveal**
- **Take the quiz** mode with score, percentage and score by difficulty, plus per-question review
- **Download questions as CSV** for an LMS (`question`, `option_a-d`, `correct_option`, `explanation`, `difficulty`, ...)
- **Rejection report**: attempted / accepted / rejected / rejection rate / reasons, plus downloadable rejected log
- **Expert review sheet**: downloads 10 sampled questions with blank verdict columns for the subject-expert check
- Handles: missing API key, bad key, rate limit, no connection, invalid AI output, empty filter result

## 5. Run locally

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                                   # then edit .env and add your GROQ_API_KEY
streamlit run app.py
```

Click **"Use the bundled sample CSV"** in tab 1 to run end-to-end on `data/topic_facts.csv`.

The key is read from `st.secrets["GROQ_API_KEY"]` first, then from the environment / `.env`.
It is never hardcoded, and `.env` / `.streamlit/secrets.toml` are in `.gitignore`.

## 6. Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (make sure `.env` is **not** committed).
2. On <https://share.streamlit.io> choose **New app** → pick the repo, branch `main`, main file `app.py`.
3. Open **Advanced settings → Secrets** and paste: `GROQ_API_KEY = "your_key"`
4. Deploy, open the app, click the sample-CSV button and generate a quiz to confirm it runs end-to-end.
5. Paste the live link at the top of this README.

## 7. Testing

```bash
python -m unittest discover -s tests -v      # 32 offline tests, no API key
python tests/run_llm_tests.py --prompt v1    # 10 live tests, appends PASS/FAIL to test-log.md
python tests/run_llm_tests.py --prompt v2    # re-test after the prompt change
```

Full details, pass rules and results: **[test-log.md](test-log.md)**.

### Test results (pass / fail)

| Suite | Result |
|---|---|
| Offline unit tests (validation, CSV handling, pipeline with a fake LLM) | 32 / 32 passed (run during development) |
| Live tests, prompt v1 (10 inputs incl. very short fact + contradicting facts) | _TODO: x / 10_ |
| Live tests, prompt v2 | _TODO: x / 10_ |

### Improvement and re-test

**One change made:** prompt `v1` → `v2` - explicit distractor rules (same category, plausible but
clearly false against the fact, never partly true, no "all/none of the above"), "use only the fact",
and the fact wrapped in `<fact>` tags as data.

- Before (v1): _TODO - pass count, rejection rate, main rejection reasons_
- After (v2): _TODO_
- **Did it help?** _TODO - report honestly, including if it made no difference or made things worse. If v2 is not better, set `DEFAULT_PROMPT_VERSION = "v1"` in `mcq_core.py`._

## 8. Responsible AI checks

| Check | How it is handled |
|---|---|
| Wrong or ambiguous answer key | Python structure checks + optional 2nd-pass verifier; failing questions are rejected, never shown |
| Rejection rate reported | Export tab shows attempted / accepted / rejected / rate / reasons; record your numbers below |
| Subject-expert review of 10 questions | Export tab → "expert review sheet" (10 sampled questions with verdict columns). Record results below |
| Contradicting facts | Optional per-topic contradiction check; flagged facts can be excluded. Limitation: facts in different topics are not compared |
| Very short facts | Facts under 5 words are skipped before any API call |
| Prompt injection inside a fact | Fact is passed as delimited data (v2) and every output is validated; the model cannot change the app's behaviour |
| Privacy | Synthetic dataset only. Upload no real personal or confidential data. Only the needed fields are sent to Groq |
| Secrets | API key only in `st.secrets` / `.env`; `.env.example` has a placeholder only |

**Your results (fill in after running the app):**

| Item | Value |
|---|---|
| Questions generated / rejected / rejection rate | _TODO_ |
| Top rejection reasons | _TODO_ |
| Questions verified by a subject expert | _TODO / 10 correct_ (expert name, date) |

**Known limitations:** an LLM can still produce a question that passes every automatic check but is
subtly wrong or too easy, so a human review step is required before using questions in a real assessment.
The 2nd-pass verifier judges against the *fact only*, so it cannot catch a fact that is itself wrong.

## 9. Project structure

```
app.py                 Streamlit UI
mcq_core.py            CSV validation, prompts, Groq calls, MCQ validation, stats (no Streamlit)
requirements.txt
.env.example           placeholder only - no secrets
.streamlit/secrets.toml.example
data/topic_facts.csv   91-row sample dataset
prompts/               every prompt used (+ README)
tests/                 unit tests, 10 live test inputs, live test runner, bad-file samples
test-log.md            test evidence
```

Bad-file samples for manual UI testing: `tests/empty.csv`, `tests/bad_columns.csv`, `tests/headers_only.csv`.

## 10. Suggested commit history

```
feat: add sample dataset (91 facts) and CSV validation
feat: add prompt files and Groq JSON generation
feat: strict MCQ validation and rejection tracking
feat: Streamlit UI - upload, filter, generate
feat: quiz preview, take-quiz mode, scoring
feat: LMS CSV export, rejection report, expert review sheet
test: offline unit tests and live test runner
docs: README, test log
```
