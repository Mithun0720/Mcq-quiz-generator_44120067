"""MCQ Quiz Generator from Question Bank  (T.I.M.E. Generative AI | AI-30)

Run locally:   streamlit run app.py
API key:       GROQ_API_KEY in .streamlit/secrets.toml (or Streamlit Cloud Secrets) or in a .env file.
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import mcq_core as core

load_dotenv()
key = os.getenv("GROQ_API_KEY")
print("groq key detected:",
bool(key))
SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "topic_facts.csv"
LETTERS = core.OPTION_LETTERS

st.set_page_config(page_title="MCQ Quiz Generator", page_icon="📝", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def get_api_key() -> str:
    """Read GROQ_API_KEY from st.secrets first, then the environment / .env. Never hardcoded."""
    try:
        key = st.secrets["GROQ_API_KEY"]
        if key:
            return str(key)
    except Exception:  # no secrets file or key not set
        pass
    return os.getenv("GROQ_API_KEY", "")


def init_state() -> None:
    defaults = {
        "use_sample": False,
        "accepted": [],       # list of accepted question records
        "rejected": [],       # list of rejected question dicts (with reason)
        "flagged": [],        # contradiction groups found
        "flagged_ids": set(),
        "quiz_run": 0,        # bump to reset quiz widgets
        "quiz_result": None,
        "last_run": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def option_label(q: dict, letter: str) -> str:
    return f"{letter}. {q['option_' + letter.lower()]}"


init_state()
api_key = get_api_key()

# --------------------------------------------------------------------------- #
# Sidebar settings
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")
    if api_key:
        st.success("Groq API key found")
    else:
        st.error("GROQ_API_KEY not found. Add it to Streamlit secrets or a .env file.")

    model = st.text_input("Groq model", value=os.getenv("GROQ_MODEL", core.DEFAULT_MODEL))
    versions = core.list_prompt_versions()
    default_idx = versions.index(core.DEFAULT_PROMPT_VERSION) if core.DEFAULT_PROMPT_VERSION in versions else 0
    prompt_version = st.selectbox("Prompt version", versions, index=default_idx)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.4, 0.1)
    verify = st.toggle(
        "Verify each question with a 2nd AI pass",
        value=True,
        help="Re-checks that the answer is supported by the fact and the distractors are wrong. "
        "Uses one extra API call per question but lowers the chance of a wrong answer key.",
    )
    min_words = st.number_input(
        "Minimum words in a fact", min_value=1, max_value=30, value=core.MIN_FACT_WORDS,
        help="Facts shorter than this are skipped: they give the model too little to build a safe question.",
    )
    st.caption("Counts, filters and scores are computed by pandas/Python, never by the AI.")

st.title("📝 MCQ Quiz Generator from Question Bank")
st.caption("Upload topic-wise facts → get a validated quiz with answers, explanations and difficulty tags.")

tab_data, tab_generate, tab_preview, tab_take, tab_export = st.tabs(
    ["1 · Upload & Explore", "2 · Generate", "3 · Quiz Preview", "4 · Take Quiz", "5 · Export & Report"]
)

# --------------------------------------------------------------------------- #
# Tab 1 - Upload, validate, preview
# --------------------------------------------------------------------------- #
df: pd.DataFrame | None = None
with tab_data:
    st.subheader("Upload the facts CSV")
    st.write("Required columns: `fact_id, subject, topic, fact, difficulty` (difficulty = Easy / Medium / Hard).")
    uploaded = st.file_uploader("topic_facts.csv", type=["csv"])
    if st.button("Use the bundled sample CSV (data/topic_facts.csv)"):
        st.session_state.use_sample = True
    if uploaded is not None:
        st.session_state.use_sample = False

    source = None
    if uploaded is not None:
        uploaded.seek(0)
        source = uploaded
    elif st.session_state.use_sample:
        source = SAMPLE_PATH

    if source is None:
        st.info("Upload a CSV or click the sample button to begin.")
    else:
        try:
            df, load_warnings = core.load_and_validate_csv(source)
            for w in load_warnings:
                st.warning(w)
            if len(df) < 80:
                st.info(f"The file has {len(df)} usable rows (the assignment dataset should have at least 80).")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Facts", len(df))
            c2.metric("Subjects", df["subject"].nunique())
            c3.metric("Topics", df["topic"].nunique())
            c4.metric("Avg words / fact", round(core.word_counts(df).mean(), 1))

            left, right = st.columns(2)
            with left:
                st.write("**Facts per subject**")
                st.bar_chart(df["subject"].value_counts())
            with right:
                st.write("**Facts per difficulty**")
                st.bar_chart(df["difficulty"].value_counts().reindex(core.VALID_DIFFICULTIES).fillna(0))

            st.write("**Preview**")
            st.dataframe(df, hide_index=True)
        except core.DataError as exc:
            df = None
            st.error(str(exc))

# --------------------------------------------------------------------------- #
# Tab 2 - Filter and generate
# --------------------------------------------------------------------------- #
with tab_generate:
    if df is None:
        st.info("Load a valid CSV in tab 1 first.")
    else:
        st.subheader("Choose the facts")
        f1, f2, f3 = st.columns(3)
        subjects = f1.multiselect("Subject", sorted(df["subject"].unique()))
        topic_options = sorted(df[df["subject"].isin(subjects)]["topic"].unique() if subjects else df["topic"].unique())
        topics = f2.multiselect("Topic", topic_options)
        difficulties = f3.multiselect("Difficulty", core.VALID_DIFFICULTIES)
        st.caption("Leave a filter empty to include everything.")

        pool = core.filter_facts(df, subjects, topics, difficulties)
        pool, too_short = core.split_short_facts(pool, int(min_words))
        if len(too_short):
            st.warning(
                f"{len(too_short)} fact(s) skipped because they have fewer than {int(min_words)} words: "
                + ", ".join(too_short["fact_id"].head(10))
            )

        # ---- optional contradiction check ----
        with st.expander("Check selected facts for contradictions (optional)"):
            st.write(
                "Sends only the `fact_id` and `fact` text of each topic to the AI and flags facts that "
                "cannot both be true. Facts in different topics are not compared."
            )
            if st.button("Run contradiction check", disabled=pool.empty or not api_key):
                try:
                    client = core.get_client(api_key)
                    with st.spinner("Checking facts..."):
                        flagged, failed = core.find_contradictions(client, model, pool)
                    st.session_state.flagged = flagged
                    st.session_state.flagged_ids = {i for g in flagged for i in g["fact_ids"]}
                    if failed:
                        st.warning("Could not check: " + "; ".join(failed))
                    if not flagged:
                        st.success("No contradictions found in the selected facts.")
                except core.LLMError as exc:
                    st.error(str(exc))
            if st.session_state.flagged:
                st.error(f"{len(st.session_state.flagged)} contradiction group(s) found:")
                for g in st.session_state.flagged:
                    st.write(f"• **{', '.join(g['fact_ids'])}** ({g['topic']}): {g['reason']}")
            exclude_flagged = st.checkbox("Exclude flagged facts from generation", value=True)

        if exclude_flagged and st.session_state.flagged_ids:
            pool = pool[~pool["fact_id"].isin(st.session_state.flagged_ids)]

        st.write(f"**{len(pool)} fact(s) available** after filters.")

        if pool.empty:
            st.warning("No facts match the current filters. Change the filters above.")
        else:
            max_q = min(len(pool), 40)
            n_questions = st.slider(
                "How many questions (one per fact)?", 1, max_q, min(10, max_q),
                help="Capped at 40 per run to respect Groq rate limits.",
            ) if max_q > 1 else 1
            seed = st.number_input("Random seed (same seed = same facts picked)", value=42, step=1)
            delay = st.number_input("Pause between API calls (seconds)", 0.0, 5.0, 0.3, 0.1)

            if st.button("🚀 Generate quiz", type="primary", disabled=not api_key):
                chosen = pool.sample(n=n_questions, random_state=int(seed)) if n_questions < len(pool) else pool
                rng = random.Random(int(seed))
                accepted: list[dict] = []
                rejected: list[dict] = []
                fatal: str | None = None
                try:
                    client = core.get_client(api_key)
                    bar = st.progress(0.0, text="Starting...")
                    for i, (_, row) in enumerate(chosen.iterrows(), start=1):
                        result = core.generate_mcq(
                            client, model, row, prompt_version=prompt_version,
                            verify=verify, temperature=temperature, rng=rng,
                        )
                        if result["status"] == "accepted":
                            accepted.append(result["record"])
                        else:
                            rejected.append(result)
                        bar.progress(i / len(chosen), text=f"Processed {i}/{len(chosen)} facts")
                        time.sleep(float(delay))
                    bar.empty()
                except core.LLMError as exc:
                    fatal = str(exc)

                st.session_state.accepted = accepted
                st.session_state.rejected = rejected
                st.session_state.quiz_run += 1
                st.session_state.quiz_result = None
                st.session_state.last_run = {
                    "model": model, "prompt_version": prompt_version, "verify": verify,
                    "facts_selected": int(len(chosen)),
                }
                if fatal:
                    st.error(f"Generation stopped early: {fatal} Questions finished before the error were kept.")
                stats = core.rejection_stats(len(accepted), rejected)
                if accepted:
                    st.success(
                        f"{stats['accepted']} question(s) accepted, {stats['rejected']} rejected "
                        f"({stats['rejection_rate_pct']}% rejection rate). Open the next tabs to preview or take the quiz."
                    )
                elif not fatal:
                    st.error("Every generated question was rejected. See the Export & Report tab for the reasons.")

# --------------------------------------------------------------------------- #
# Tab 3 - Preview with answer reveal
# --------------------------------------------------------------------------- #
with tab_preview:
    questions = st.session_state.accepted
    if not questions:
        st.info("No questions yet. Generate a quiz in tab 2.")
    else:
        st.subheader(f"Quiz preview ({len(questions)} questions)")
        reveal_all = st.checkbox("Reveal all answers")
        run = st.session_state.quiz_run
        for i, q in enumerate(questions):
            with st.container(border=True):
                st.markdown(f"**Q{i + 1}. {q['question']}**")
                st.caption(f"{q['subject']} · {q['topic']} · 🏷️ {q['difficulty']} · source fact {q['fact_id']}")
                for letter in LETTERS:
                    st.write(option_label(q, letter))
                if reveal_all or st.toggle("Reveal answer", key=f"reveal_{run}_{i}"):
                    st.success(f"✅ Correct answer: {option_label(q, q['correct_option'])}")
                    st.write(f"💡 {q['explanation']}")
                    st.caption(f"Source fact: {q['fact']}")

# --------------------------------------------------------------------------- #
# Tab 4 - Take the quiz
# --------------------------------------------------------------------------- #
with tab_take:
    questions = st.session_state.accepted
    if not questions:
        st.info("No questions yet. Generate a quiz in tab 2.")
    else:
        run = st.session_state.quiz_run
        st.subheader("Take the quiz")
        with st.form(f"quiz_form_{run}"):
            for i, q in enumerate(questions):
                st.markdown(f"**Q{i + 1}. {q['question']}**  ·  _{q['difficulty']}_")
                st.radio(
                    f"Answer for Q{i + 1}", [option_label(q, l) for l in LETTERS],
                    index=None, key=f"quiz_{run}_{i}", label_visibility="collapsed",
                )
            submitted = st.form_submit_button("Submit quiz", type="primary")

        if submitted:
            rows = []
            for i, q in enumerate(questions):
                picked = st.session_state.get(f"quiz_{run}_{i}")
                chosen_letter = picked[0] if picked else None
                rows.append({
                    "no": i + 1, "difficulty": q["difficulty"], "question": q["question"],
                    "your_answer": chosen_letter, "correct": q["correct_option"],
                    "is_correct": chosen_letter == q["correct_option"], "explanation": q["explanation"],
                })
            st.session_state.quiz_result = pd.DataFrame(rows)

        result = st.session_state.quiz_result
        if result is not None and len(result) == len(questions):
            score = int(result["is_correct"].sum())
            total = len(result)
            unanswered = int(result["your_answer"].isna().sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Score", f"{score} / {total}")
            m2.metric("Percentage", f"{score / total * 100:.0f}%")
            m3.metric("Unanswered", unanswered)
            by_diff = (
                result.groupby("difficulty")["is_correct"].agg(correct="sum", total="count")
                .reindex(core.VALID_DIFFICULTIES).dropna().astype(int)
            )
            st.write("**Score by difficulty**")
            st.dataframe(by_diff)
            st.write("**Review**")
            for r in result.itertuples():
                icon = "✅" if r.is_correct else "❌"
                with st.expander(f"{icon} Q{r.no}. {r.question}"):
                    st.write(f"Your answer: **{r.your_answer or 'not answered'}** · Correct: **{r.correct}**")
                    st.write(f"💡 {r.explanation}")
            if st.button("Retake quiz"):
                st.session_state.quiz_run += 1
                st.session_state.quiz_result = None
                st.rerun()

# --------------------------------------------------------------------------- #
# Tab 5 - Export + rejection report + expert review sheet
# --------------------------------------------------------------------------- #
with tab_export:
    accepted = st.session_state.accepted
    rejected = st.session_state.rejected
    if not accepted and not rejected:
        st.info("Nothing to export yet. Generate a quiz in tab 2.")
    else:
        stats = core.rejection_stats(len(accepted), rejected)
        st.subheader("Rejection report")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Attempted", stats["attempted"])
        r2.metric("Accepted", stats["accepted"])
        r3.metric("Rejected", stats["rejected"])
        r4.metric("Rejection rate", f"{stats['rejection_rate_pct']}%")
        if st.session_state.last_run:
            lr = st.session_state.last_run
            st.caption(f"Model: {lr['model']} · prompt {lr['prompt_version']} · 2nd-pass verify: {lr['verify']}")
        if rejected:
            st.write("**Why questions were rejected**")
            st.dataframe(stats["reasons"], hide_index=True)
            rej_df = pd.DataFrame(rejected)[["fact_id", "subject", "topic", "difficulty", "reason", "fact"]]
            with st.expander("Rejected questions (details)"):
                st.dataframe(rej_df, hide_index=True)
            st.download_button(
                "⬇️ Download rejected log (CSV)", rej_df.to_csv(index=False).encode("utf-8"),
                file_name="rejected_questions.csv", mime="text/csv",
            )

        st.subheader("Download for LMS")
        if accepted:
            lms = core.to_lms_dataframe(accepted)
            st.dataframe(lms, hide_index=True)
            st.download_button(
                "⬇️ Download questions as CSV", lms.to_csv(index=False).encode("utf-8"),
                file_name="mcq_quiz.csv", mime="text/csv", type="primary",
            )

            st.subheader("Subject-expert verification sheet")
            st.write(
                "Responsible-AI check: have a subject expert review 10 questions. "
                "This sheet samples up to 10 accepted questions with blank verdict columns."
            )
            sample_n = min(10, len(lms))
            sheet = lms.sample(n=sample_n, random_state=1)[
                ["fact_id", "question", "option_a", "option_b", "option_c", "option_d", "correct_option"]
            ].copy()
            source_facts = pd.DataFrame(accepted).set_index("fact_id")["fact"]
            sheet["source_fact"] = sheet["fact_id"].map(source_facts)
            sheet["expert_verdict"] = ""   # Correct / Incorrect / Ambiguous
            sheet["expert_comment"] = ""
            st.download_button(
                "⬇️ Download expert review sheet (CSV)", sheet.to_csv(index=False).encode("utf-8"),
                file_name="expert_review_sheet.csv", mime="text/csv",
            )
