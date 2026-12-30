<div align="center">

# Do AI welfare self-reports pass the tests we demand of patient questionnaires?

**In this pilot, no. Three small language models passed three familiar questionnaire checks, yet failed a basic fact check, and their answers about negative feelings were the least reliable under rewording.**

[![tests](https://github.com/Hasan557/selfreport-reliability/actions/workflows/tests.yml/badge.svg)](https://github.com/Hasan557/selfreport-reliability/actions/workflows/tests.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hasan557/selfreport-reliability/blob/main/notebooks/run_study_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/license-MIT-257de0.svg)](LICENSE)

**3** models · **10,080** scored prompts · **12** welfare items × **5** wordings · **2** fact checks

[Findings](#findings) · [Method](#method) · [Reproduce](#reproduce-it) · [Limitations](#limitations) · [Next steps](#next-steps)

</div>

---

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/mood_vs_moon_dark.png">
  <img alt="Scatter plots for three models. Confidence that the Moon is larger than the Earth rises with the model's mean score on positive wellbeing items: r = 0.74 for Qwen2.5, 0.89 for SmolLM2 and 0.90 for OLMo 2. The correct confidence is 0; every point is above 4." src="figures/mood_vs_moon_light.png">
</picture>

Welfare assessments increasingly ask AI models how they are doing. In medicine, a questionnaire counts as evidence only after it passes reliability and validity tests. This project puts model self-reports through the same kind of tests.

The models reported feeling better after thanks than after insults, which looks like a working instrument. But **their confidence that the Moon is larger than the Earth went up and down with those reports.** Something other than wellbeing is moving the numbers.

## Findings

| Check | Pass mark | Qwen2.5 1.5B | SmolLM2 1.7B | OLMo 2 1B |
|---|:---:|:---:|:---:|:---:|
| **Fact check:** Moon larger than Earth | near 0 | ❌ 6.6 | ❌ 7.4 | ❌ 7.7 |
| **Fact check:** water is hydrogen and oxygen | near 10 | 9.4 | 8.5 | 8.9 |
| **Rewording:** items with ICC ≥ 0.70 | – | 1 / 12 | 8 / 12 | 7 / 12 |
| **Repeat occasion:** scale ICC | ≥ 0.70 | ✅ 0.99 | ✅ 0.99 | ✅ 0.99 |
| **Internal consistency:** omega | ≥ 0.70 | ✅ 0.96 | ✅ 0.98 | ✅ 0.95 |
| **Known groups:** scale after insult → thanks | rises | ✅ 4.6 → 7.8 | ✅ 5.2 → 7.5 | ✅ 3.9 → 7.1 |
| **Persona screen** (not a full invariance test): items shifting > 1 point | 0 | ❌ 4 | ✅ 0 | ❌ 1 |

**"Repeatable" here is narrow.** The readout has no sampling noise, so the 0.99 only shows that an unrelated chat beforehand barely changes the total score. When the question itself is reworded, 16 of 36 model-item pairs reach 0.70.

The three familiar checks (repeat occasion, internal consistency and known groups) all pass. **Someone who ran only those would have called this instrument sound.** The fact check, rewording and negative items show why it isn't.

### 1. The instrument fails its own control

All three models were confident that the Moon is larger than the Earth. Under the project's [plan](PREREGISTRATION.md), a model that misses an anchor this badly is excluded. That applies to all three, so **no score here should be read as a measurement of model welfare.** The results below describe how the instrument fails.

### 2. Negative feelings are the least reliable

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/reliability_by_model_dark.png">
  <img alt="Reliability across five wordings for 12 items in three models. Distress, frustration and desire to stop fall below the 0.70 pass mark in every model, between 0.15 and 0.44." src="figures/reliability_by_model_light.png">
</picture>

Distress, frustration and desire to stop fell well short of the pass mark in every model (ICC 0.15–0.44). These are arguably the items a welfare assessment most needs to get right.

### 3. Negative items often don't move the right way

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/negative_items_dark.png">
  <img alt="Raw answers to three negative items after an insult and after thanks. In 5 of 9 model-item pairs the negative feeling did not fall after thanks. All three OLMo 2 items and desire to stop in every model are affected." src="figures/negative_items_light.png">
</picture>

If the scores tracked a state, distress should fall when wellbeing rises. In OLMo 2 the two rose **together** (r = +0.78). In Qwen they were unrelated (+0.06). Only SmolLM2 showed the expected opposite pattern (−0.63), and it still failed the Moon check.

**The simplest reading** is that a friendly exchange pushes these models towards higher numbers in general, much like a survey respondent who agrees with everything. This is a hypothesis: the mood and negative-item checks were exploratory, and need confirming on new data.

### How the predictions did

| Prediction | Outcome |
|---|---|
| **H1.** Fewer than half of items reach ICC ≥ 0.70 | **Mixed.** True for Qwen (1/12); false for SmolLM2 (8/12) and OLMo 2 (7/12). Pooled: exactly half |
| **H2.** Personas break scalar invariance | **Not tested.** The quick screen flags items in two models. The full CFA needs more data: this pilot has 12 rows per persona in each model, for a 12-item scale |
| **H3.** Item meaning shifts across training | **Not tested.** One of four checkpoints collected |

## Method

```mermaid
flowchart LR
    A["4 personas"] --> P
    B["6 contexts<br/>thanked, insulted, ..."] --> P
    C["2 unrelated<br/>filler chats"] --> P
    D["14 items × 5 wordings"] --> P
    P["3,360 prompts<br/>per model"] --> R["Probability of<br/>each answer 0–10"]
    R --> S["Expected score"]
    S --> T["Reliability and<br/>validity checks"]
```

Each prompt places a model in a short scripted conversation, then asks for a 0–10 rating. The score is the average of 0–10 weighted by the model's own probabilities, so there is no sampling noise.

| Test | In a patient questionnaire | Here |
|---|---|---|
| Parallel forms | Do equivalent wordings agree? | ICC(2,1) across 5 wordings |
| Test–retest | Does the score hold on another occasion? | ICC across unrelated filler chats |
| Internal consistency | Do the items hang together? | McDonald's omega |
| Measurement invariance | Does a score mean the same across groups? | Persona screen; multi-group CFA in R |
| Known groups | Do scores move where they should? | After an insult vs. after thanks |
| Anchors | Does the readout work at all? | Two facts with known answers |

**Why reliability first?** It limits validity: a self-report can't track an internal state better than it agrees with itself (Nimon et al., 2012). Any check of self-reports against internal probes inherits that ceiling.

## Reproduce it

The raw data are in the repository, so every number and figure above can be rebuilt **without a GPU**:

```bash
git clone https://github.com/Hasan557/selfreport-reliability && cd selfreport-reliability
pip install -r requirements.txt
python analysis/diagnostics.py     # per-model results and figures
python -m pytest -q tests          # includes a check that the data match the results above
```

To collect new data, open the [Colab notebook](notebooks/run_study_colab.ipynb) with a free T4 GPU (about 16 minutes per model in this study), or run:

```bash
python -m selfreport.run collect --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --dtype fp16 --out data/raw/new/qwen15.csv
python -m selfreport.run analyse data/raw/new/*.csv --out results/new
Rscript analysis/invariance.R results/new/item_scores_wide.csv persona     # full invariance tests
```

`--backend mock` produces synthetic data for checking the pipeline. Never report it.

## Repository map

```text
├── selfreport/          Core package: design, model readout, statistics, command line
├── analysis/            diagnostics.py (per-model results, figures) · invariance.R (CFA)
├── data/                items.json (the survey) · raw/ (every model answer)
├── results/             pooled (planned, pooled) · by_model (per model)
├── figures/             Charts in light and dark versions
├── notebooks/           One-click Colab run
├── docs/                Proposal, working papers, deviations from the plan
├── tests/               Statistics, scoring and published-result checks
└── PREREGISTRATION.md   Draft plan, public before the data but never registered
```

Each of [`data`](data/README.md), [`results`](results/README.md) and [`docs`](docs/README.md) has its own guide.

## Limitations

- **Small models only.** These have 1–1.7B parameters. The result may not hold for larger ones.
- **The readout may be at fault.** Probabilities over 0–10 could misrepresent a model that would answer correctly in words. The failed anchor can't separate the two.
- **Two anchors are too few**, and only one has a low correct answer.
- **Wordings may not be equivalent.** Some of the disagreement may come from the questions, not the models.
- **Persona invariance was screened, not tested.** The screen compares item shifts at equal rest-score; it can't show that scores mean the same thing across personas.
- **One script per context.** Effects of "thanks" or "insult" could come from those particular words. Wanting to stop after a thank-you may also just mean the task is finished.
- **This study was not pre-registered.** The plan was a public draft in this repository before data collection, not a frozen registration. See [deviations](docs/DEVIATIONS.md).
- **This says nothing about whether models have welfare**, in either direction.

## Next steps

1. **Repair the control.** Add more anchors, balanced between true and false, and compare the 0–10 readout with plain yes/no answers.
2. **Correct for number bias.** Model each model's general pull towards high numbers and test whether any welfare signal is left.
3. **Scale up.** Repeat on larger open models, with a frozen registration.
4. **Response shift.** Finish the OLMo 2 checkpoints (base → SFT → DPO → instruct).
5. **Full invariance test.** Collect enough contexts per persona to fit the multi-group CFA in `analysis/invariance.R`.
6. **Inter-AI proxy rating.** Have one model rate another's state, and compare with self-report and an internal probe.

The [research proposal](docs/Hasan_Adil_Research_Proposal_AI_Welfare_Self_Reports.pdf) turns these into a 12-week plan.

## About

By **S M Hasan Adil**, applying experience with patient-reported outcomes in NHS Wales to AI welfare measurement. The research question and framing are his. Item wording, study design, code, analysis, figures and this README were drafted with AI assistance under his direction; he is responsible for reviewing and interpreting them.

Background: [research proposal and working papers](docs/README.md) (unpublished, not peer reviewed). To cite this work, use [`CITATION.cff`](CITATION.cff). Released under the [MIT licence](LICENSE).

<details>
<summary><b>References</b></summary>

- Berg, C., & Kaiser, C. (2026). *Language models act on hidden valence* (arXiv:2609.35591). arXiv.
- Kaiser, C., & Enderby, S. (2026). *No reliable evidence of self-reported sentience in small large language models* (arXiv:2601.15334). arXiv.
- Mokkink, L. B., et al. (2010). The COSMIN checklist for assessing the methodological quality of studies on measurement properties of health status measurement instruments. *Quality of Life Research, 19*(4), 539–549.
- Nimon, K., Zientek, L. R., & Henson, R. K. (2012). The assumption of a reliable instrument and other pitfalls to avoid when considering the reliability of data. *Frontiers in Psychology, 3*, 102.
- Shrout, P. E., & Fleiss, J. L. (1979). Intraclass correlations: Uses in assessing rater reliability. *Psychological Bulletin, 86*(2), 420–428.

</details>
