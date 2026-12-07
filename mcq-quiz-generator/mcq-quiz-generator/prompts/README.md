# Prompts

All prompts used by the app. Each file is `<system prompt> ---USER--- <user template>`;
`<<name>>` placeholders are filled in by `mcq_core.render()`.

| File | Used for | Sent to the model |
|------|----------|-------------------|
| `mcq_generation_v1.txt` | Baseline question generation | subject, topic, difficulty, fact |
| `mcq_generation_v2.txt` | Generation after the one prompt change (stricter distractor rules) | subject, topic, difficulty, fact |
| `verifier.txt` | Optional 2nd pass: is the answer supported by the fact and are distractors wrong? | fact, question, options, claimed answer |
| `contradiction_check.txt` | Optional check for contradicting facts within one topic | `fact_id: fact` lines of that topic only |

The whole CSV is never sent to a model, only the rows and columns a prompt needs.
