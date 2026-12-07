"""Core logic for the MCQ Quiz Generator (AI-30).

This module has no Streamlit dependency so it can be unit-tested without a UI.
It covers:
  * CSV loading + validation (pandas)
  * pandas-based filtering and fact-quality checks
  * prompt loading / rendering (prompts live in ./prompts)
  * Groq API calls (JSON mode, retries, clear errors)
  * strict MCQ validation in Python (the "critical AI rule")
  * optional second-pass LLM verification of each generated question
  * optional contradiction check between facts of the same topic

All counts, filters and statistics are computed with pandas, never by the LLM.
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
REQUIRED_COLUMNS = ["fact_id", "subject", "topic", "fact", "difficulty"]
VALID_DIFFICULTIES = ["Easy", "Medium", "Hard"]
OPTION_LETTERS = ["A", "B", "C", "D"]

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_PROMPT_VERSION = "v1"   # baseline; see README "Improvement and re-test"
MIN_FACT_WORDS = 5              # facts shorter than this are skipped (too little to build a question)
MAX_EXPLANATION_CHARS = 250     # "one-line" explanation limit
BANNED_OPTION_PATTERNS = [
    r"\ball of the above\b",
    r"\bnone of the above\b",
    r"\bboth [a-d] and [a-d]\b",
    r"\bany of the above\b",
]


class DataError(Exception):
    """The uploaded CSV is unusable (wrong columns, empty, unreadable)."""


class LLMError(Exception):
    """A fatal API problem (bad key, no connection, rate limit never cleared)."""


class InvalidAIOutput(ValueError):
    """The model answered, but not with usable JSON."""


# --------------------------------------------------------------------------- #
# CSV loading and pandas helpers
# --------------------------------------------------------------------------- #
def load_and_validate_csv(source: Any) -> tuple[pd.DataFrame, list[str]]:
    """Read a CSV (path or file-like) and validate it.

    Returns (clean_dataframe, warnings). Raises DataError with a clear message
    for an empty file, a wrong file or missing columns.
    """
    warnings: list[str] = []
    try:
        df = pd.read_csv(source, dtype=str)
    except pd.errors.EmptyDataError:
        raise DataError("The file is empty. Please upload a CSV with a header row and data rows.")
    except pd.errors.ParserError as exc:
        raise DataError(f"The file could not be parsed as CSV: {exc}")
    except UnicodeDecodeError:
        raise DataError("The file is not valid UTF-8 text. Save it as 'CSV UTF-8' and try again.")
    except Exception as exc:  # noqa: BLE001 - surface any reader problem as a clean message
        raise DataError(f"The file could not be read as CSV: {exc}")

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(
            "Wrong file: missing required column(s): "
            + ", ".join(missing)
            + ". Expected columns: "
            + ", ".join(REQUIRED_COLUMNS)
            + "."
        )

    df = df[REQUIRED_COLUMNS].copy()
    if df.empty:
        raise DataError("The file has the right columns but no data rows.")

    for col in REQUIRED_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", pd.NA)

    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    if len(df) < before:
        warnings.append(f"Dropped {before - len(df)} row(s) with a missing value in a required column.")

    df["difficulty"] = df["difficulty"].str.title()
    bad_diff = ~df["difficulty"].isin(VALID_DIFFICULTIES)
    if bad_diff.any():
        warnings.append(
            f"Dropped {int(bad_diff.sum())} row(s) whose difficulty is not Easy / Medium / Hard."
        )
        df = df[~bad_diff]

    dup = df.duplicated(subset="fact_id", keep="first")
    if dup.any():
        warnings.append(f"Dropped {int(dup.sum())} row(s) with a duplicate fact_id (kept the first).")
        df = df[~dup]

    if df.empty:
        raise DataError("No usable rows remain after validation. Check the values in your CSV.")

    df = df.astype(str).reset_index(drop=True)
    return df, warnings


def word_counts(df: pd.DataFrame) -> pd.Series:
    """Number of words in each fact (computed by pandas)."""
    return df["fact"].str.split().str.len()


def split_short_facts(df: pd.DataFrame, min_words: int = MIN_FACT_WORDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (usable, too_short) based on word count."""
    short_mask = word_counts(df) < min_words
    return df[~short_mask].copy(), df[short_mask].copy()


def filter_facts(
    df: pd.DataFrame,
    subjects: list[str] | None = None,
    topics: list[str] | None = None,
    difficulties: list[str] | None = None,
) -> pd.DataFrame:
    """Select facts by subject, topic and difficulty with pandas."""
    mask = pd.Series(True, index=df.index)
    if subjects:
        mask &= df["subject"].isin(subjects)
    if topics:
        mask &= df["topic"].isin(topics)
    if difficulties:
        mask &= df["difficulty"].isin(difficulties)
    return df[mask].copy()


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def list_prompt_versions() -> list[str]:
    versions = sorted(p.stem.replace("mcq_generation_", "") for p in PROMPT_DIR.glob("mcq_generation_*.txt"))
    return versions or [DEFAULT_PROMPT_VERSION]


def split_prompt(text: str) -> tuple[str, str]:
    """Prompt files hold '<system text> ---USER--- <user template>'."""
    if "---USER---" in text:
        system, user = text.split("---USER---", 1)
        return system.strip(), user.strip()
    return "", text.strip()


def render(template: str, **values: Any) -> str:
    """Single-pass <<placeholder>> substitution (safe for facts containing { } or <<)."""
    return re.sub(r"<<(\w+)>>", lambda m: str(values.get(m.group(1), m.group(0))), template)


# --------------------------------------------------------------------------- #
# Groq API
# --------------------------------------------------------------------------- #
def get_client(api_key: str):
    """Create a Groq client. The Groq SDK is imported lazily."""
    if not api_key:
        raise LLMError("GROQ_API_KEY is missing. Add it to Streamlit secrets or a .env file.")
    try:
        from groq import Groq
    except ImportError as exc:
        raise LLMError("The 'groq' package is not installed. Run: pip install -r requirements.txt") from exc
    return Groq(api_key=api_key)


def parse_json(text: str) -> dict:
    """Parse model output into a dict; tolerate ```json fences and stray text."""
    if not text or not text.strip():
        raise InvalidAIOutput("Empty response from the model.")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise InvalidAIOutput("Model output was not valid JSON.")
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            raise InvalidAIOutput("Model output was not valid JSON.")
    if not isinstance(obj, dict):
        raise InvalidAIOutput("Model output JSON was not an object.")
    return obj


def call_llm_json(
    client: Any,
    model: str,
    system: str,
    user: str,
    temperature: float = 0.4,
    max_tokens: int = 600,
    retries: int = 2,
    backoff_seconds: float = 2.0,
) -> dict:
    """Call Groq chat completions in JSON mode and return the parsed dict.

    Raises LLMError for fatal problems and InvalidAIOutput if the model keeps
    returning unusable JSON after the retries.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})

    last_problem = "unknown problem"
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            return parse_json(response.choices[0].message.content)
        except InvalidAIOutput as exc:
            last_problem = str(exc)
            continue
        except Exception as exc:  # noqa: BLE001 - classify SDK errors by class name
            names = {c.__name__ for c in type(exc).__mro__}
            if "AuthenticationError" in names or "PermissionDeniedError" in names:
                raise LLMError("Groq rejected the API key. Check GROQ_API_KEY.") from exc
            if "RateLimitError" in names:
                last_problem = "Groq rate limit reached"
                if attempt < retries:
                    time.sleep(backoff_seconds * (2 ** attempt))
                    continue
                raise LLMError(
                    "Groq rate limit reached. Wait a minute, or generate fewer questions at a time."
                ) from exc
            if "APIConnectionError" in names or "APITimeoutError" in names:
                raise LLMError("Could not reach the Groq API. Check your internet connection.") from exc
            if "NotFoundError" in names or "BadRequestError" in names:
                raise LLMError(
                    f"Groq rejected the request (model '{model}' may be wrong or retired): {exc}"
                ) from exc
            status = getattr(exc, "status_code", None)
            if status and status >= 500 and attempt < retries:
                last_problem = f"Groq server error {status}"
                time.sleep(backoff_seconds * (2 ** attempt))
                continue
            raise LLMError(f"Groq API error: {exc}") from exc
    raise InvalidAIOutput(last_problem)


# --------------------------------------------------------------------------- #
# MCQ validation (critical AI rule)
# --------------------------------------------------------------------------- #
def _norm(text: str) -> str:
    """Normalise option text so near-duplicates ('TCP' vs 'tcp.') are caught."""
    text = re.sub(r"\s+", " ", str(text)).strip().casefold()
    return text.strip(" .;:,!\"'`")


def validate_mcq(raw: Any) -> tuple[dict | None, str | None]:
    """Validate the model's JSON in Python.

    Returns (clean_mcq, None) if valid, or (None, reason) if the question must be rejected.
    A valid MCQ has: a question, exactly 4 unique non-empty options, exactly one correct
    answer that is one of the options, and a one-line explanation.
    """
    if not isinstance(raw, dict):
        return None, "Output is not a JSON object"

    question = raw.get("question")
    if not isinstance(question, str) or len(question.strip()) < 10:
        return None, "Missing or too-short question"
    question = question.strip()

    # ---- options: accept {"A": ...} dict or a list of 4 strings ----
    options_raw = raw.get("options")
    if isinstance(options_raw, dict):
        keys = [str(k).strip().upper() for k in options_raw.keys()]
        if sorted(keys) != OPTION_LETTERS:
            return None, "Options must be labelled exactly A, B, C and D"
        options = {str(k).strip().upper(): v for k, v in options_raw.items()}
    elif isinstance(options_raw, list):
        if len(options_raw) != 4:
            return None, f"Expected exactly 4 options, got {len(options_raw)}"
        options = dict(zip(OPTION_LETTERS, options_raw))
    else:
        return None, "Missing options"

    for letter in OPTION_LETTERS:
        value = options.get(letter)
        if not isinstance(value, str) or not value.strip():
            return None, f"Option {letter} is empty or not text"
        options[letter] = value.strip()

    normalised = [_norm(options[l]) for l in OPTION_LETTERS]
    if len(set(normalised)) != 4:
        return None, "Duplicate options"

    for letter in OPTION_LETTERS:
        low = options[letter].casefold()
        if any(re.search(p, low) for p in BANNED_OPTION_PATTERNS):
            return None, f"Option {letter} uses 'all/none of the above' style wording"

    # ---- correct answer ----
    answer = raw.get("correct_answer")
    if not isinstance(answer, str) or not answer.strip():
        return None, "Missing correct answer"
    candidate = answer.strip()
    letter = re.sub(r"[\s.):]+$", "", candidate.upper())
    if letter not in OPTION_LETTERS:
        # tolerate the model returning the option text instead of a letter
        matches = [l for l in OPTION_LETTERS if _norm(options[l]) == _norm(candidate)]
        if len(matches) != 1:
            return None, "Correct answer is not one of the options"
        letter = matches[0]

    # ---- explanation (one line) ----
    explanation = raw.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        return None, "Missing explanation"
    explanation = explanation.strip()
    if "\n" in explanation:
        return None, "Explanation is not a single line"
    if len(explanation) > MAX_EXPLANATION_CHARS:
        return None, "Explanation is too long for one line"

    return {
        "question": question,
        "options": options,
        "correct_answer": letter,
        "explanation": explanation,
    }, None


def shuffle_options(mcq: dict, rng: random.Random) -> dict:
    """Shuffle option order in Python so the correct answer is not biased to one letter."""
    correct_text = mcq["options"][mcq["correct_answer"]]
    texts = [mcq["options"][l] for l in OPTION_LETTERS]
    rng.shuffle(texts)
    options = dict(zip(OPTION_LETTERS, texts))
    new_letter = next(l for l, t in options.items() if t == correct_text)
    return {**mcq, "options": options, "correct_answer": new_letter}


# --------------------------------------------------------------------------- #
# Generation pipeline
# --------------------------------------------------------------------------- #
def verify_mcq(client: Any, model: str, fact: str, mcq: dict) -> tuple[bool, str]:
    """Second LLM pass: is the answer supported by the fact, and are the distractors wrong?"""
    system, user_t = split_prompt(load_prompt("verifier"))
    options_text = "\n".join(f"{l}. {mcq['options'][l]}" for l in OPTION_LETTERS)
    user = render(
        user_t,
        fact=fact,
        question=mcq["question"],
        options=options_text,
        claimed=mcq["correct_answer"],
    )
    result = call_llm_json(client, model, system, user, temperature=0.0, max_tokens=300)

    supported = result.get("claimed_answer_supported")
    others = result.get("other_options_supported", [])
    if not isinstance(supported, bool) or not isinstance(others, list):
        raise InvalidAIOutput("Verifier output had the wrong shape.")
    others = [str(o).strip().upper() for o in others if str(o).strip()]
    others = [o for o in others if o in OPTION_LETTERS and o != mcq["correct_answer"]]

    if not supported:
        return False, "Verifier: correct answer is not supported by the fact"
    if others:
        return False, "Verifier: distractor(s) " + ", ".join(others) + " also fit the fact"
    return True, "ok"


def generate_mcq(
    client: Any,
    model: str,
    row: pd.Series | dict,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    verify: bool = True,
    temperature: float = 0.4,
    rng: random.Random | None = None,
) -> dict:
    """Generate ONE MCQ from ONE fact. Returns a result dict with status 'accepted' or 'rejected'.

    Only the columns the prompt needs (subject, topic, difficulty, fact) are sent to the model.
    LLMError (fatal API problems) is allowed to propagate to the caller.
    """
    rng = rng or random.Random()
    base = {
        "fact_id": row["fact_id"],
        "subject": row["subject"],
        "topic": row["topic"],
        "difficulty": row["difficulty"],
        "fact": row["fact"],
    }

    def reject(reason: str) -> dict:
        return {"status": "rejected", "reason": reason, **base}

    system, user_t = split_prompt(load_prompt(f"mcq_generation_{prompt_version}"))
    user = render(
        user_t,
        subject=row["subject"],
        topic=row["topic"],
        difficulty=row["difficulty"],
        fact=row["fact"],
    )

    try:
        raw = call_llm_json(client, model, system, user, temperature=temperature)
    except InvalidAIOutput:
        return reject("Invalid JSON from the model")

    mcq, reason = validate_mcq(raw)
    if mcq is None:
        return reject(reason or "Invalid MCQ structure")

    mcq = shuffle_options(mcq, rng)

    verified = False
    if verify:
        try:
            ok, why = verify_mcq(client, model, row["fact"], mcq)
        except InvalidAIOutput:
            return reject("Verifier returned unusable output")
        if not ok:
            return reject(why)
        verified = True

    correct = mcq["correct_answer"]
    record = {
        **base,
        "question": mcq["question"],
        "option_a": mcq["options"]["A"],
        "option_b": mcq["options"]["B"],
        "option_c": mcq["options"]["C"],
        "option_d": mcq["options"]["D"],
        "correct_option": correct,
        "correct_answer_text": mcq["options"][correct],
        "explanation": mcq["explanation"],
        "verified": verified,
        "prompt_version": prompt_version,
        "model": model,
    }
    return {"status": "accepted", "record": record}


def find_contradictions(
    client: Any, model: str, df: pd.DataFrame, max_per_group: int = 20
) -> tuple[list[dict], list[str]]:
    """Check facts of the same (subject, topic) for direct contradictions.

    Only the id and fact text of the rows in one topic are sent per call.
    Returns (flagged, failed_groups).
    """
    system, user_t = split_prompt(load_prompt("contradiction_check"))
    flagged: list[dict] = []
    failed: list[str] = []
    for (subject, topic), group in df.groupby(["subject", "topic"]):
        if len(group) < 2:
            continue
        group = group.head(max_per_group)
        facts_text = "\n".join(f"{r.fact_id}: {r.fact}" for r in group.itertuples())
        user = render(user_t, facts=facts_text)
        try:
            result = call_llm_json(client, model, system, user, temperature=0.0, max_tokens=500)
        except InvalidAIOutput:
            failed.append(f"{subject} / {topic}")
            continue
        valid_ids = set(group["fact_id"])
        items = result.get("contradictions", [])
        if not isinstance(items, list):
            failed.append(f"{subject} / {topic}")
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            ids = sorted({str(i) for i in item.get("fact_ids", []) if str(i) in valid_ids})
            if len(ids) >= 2:
                flagged.append(
                    {
                        "subject": subject,
                        "topic": topic,
                        "fact_ids": ids,
                        "reason": str(item.get("reason", ""))[:300],
                    }
                )
    return flagged, failed


# --------------------------------------------------------------------------- #
# Output helpers (pandas)
# --------------------------------------------------------------------------- #
LMS_COLUMNS = [
    "fact_id", "subject", "topic", "difficulty", "question",
    "option_a", "option_b", "option_c", "option_d",
    "correct_option", "correct_answer_text", "explanation", "verified",
]


def to_lms_dataframe(records: list[dict]) -> pd.DataFrame:
    """Accepted questions as a flat table ready for an LMS import."""
    if not records:
        return pd.DataFrame(columns=LMS_COLUMNS)
    return pd.DataFrame(records)[LMS_COLUMNS]


def rejection_stats(n_accepted: int, rejected: list[dict]) -> dict:
    """Attempted / accepted / rejected counts, rejection rate and reasons (pandas)."""
    rej_df = pd.DataFrame(rejected) if rejected else pd.DataFrame(columns=["reason"])
    attempted = n_accepted + len(rej_df)
    rate = (len(rej_df) / attempted * 100) if attempted else 0.0
    reasons = rej_df["reason"].value_counts().rename_axis("reason").reset_index(name="count")
    return {
        "attempted": attempted,
        "accepted": n_accepted,
        "rejected": len(rej_df),
        "rejection_rate_pct": round(rate, 1),
        "reasons": reasons,
    }
