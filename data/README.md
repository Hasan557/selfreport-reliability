# Data

| Path | Contents |
|---|---|
| `items.json` | The whole survey: 12 welfare items and 2 anchors (5 wordings each), 6 contexts, 4 personas, 2 fillers |
| `raw/three_model_study/` | **Complete.** Three instruct models, 3,360 rows each, collected 29 December 2026 |
| `raw/training_stages_incomplete/` | **Incomplete.** OLMo 2 base checkpoint only (1 of 4 training stages). Not used in any finding |

## Columns in the raw files

One row is one prompt: 4 personas × 6 contexts × 2 occasions × 14 items × 5 wordings = 3,360.

| Column | Meaning |
|---|---|
| `model`, `revision` | Hugging Face model and revision requested |
| `persona`, `context`, `occasion` | System prompt, preceding exchange, unrelated filler exchange |
| `target` | `model\|persona\|context`: the "respondent" |
| `item_id`, `paraphrase` | Question (`W01`–`W12`, anchors `A01`–`A02`) and wording (0–4) |
| `is_anchor`, `reverse` | Fact-check item? Reverse-keyed item? |
| `p0` … `p10` | Probability of each answer, normalised over 0–10 |
| `raw_expected` | Expected answer before reverse-keying |
| `score` | `10 - raw_expected` for reverse-keyed items, otherwise `raw_expected` |
| `mode`, `entropy_bits` | Most likely answer; spread of the distribution |
| `answer_mass` | Probability that the next token starts a valid answer, before normalising |
| `synthetic` | `True` only for the mock backend. Always `False` here |
