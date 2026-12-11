# selfreport-reliability

**Do AI welfare self-reports pass the tests we demand of patient questionnaires?**

A small, open pipeline that applies the reliability and validity checks used to approve patient-reported outcome measures (PROMs) to what language models say about their own welfare-relevant states.

> **Status (December 2026): code complete and unit-tested; no real-model results yet.**
> The numbers you may see in test output come from a synthetic mock backend that exists only to check the pipeline. They are not findings. Results will be added here, with the exact models, revisions and date, once the pilot has been run.

---

## Why this exists

Self-report is the main way we judge how humans are doing, and welfare assessments of AI systems increasingly ask models how they are doing. In medicine, a questionnaire score only counts as evidence once the instrument has passed reliability and validity tests (Mokkink et al., 2010). This project asks whether model self-reports would pass the same tests.

The key idea is simple: **reliability caps validity.** A self-report can only track an internal state as well as it agrees with itself (Nimon et al., 2012). So checks against internal probes, such as those in Kaiser & Enderby (2026) and Berg & Kaiser (2026), are only as informative as the self-report's reliability. This repo measures that ceiling.

## What it tests

| Test | In a patient questionnaire | Here |
|---|---|---|
| Parallel-forms reliability | Do equivalent wordings give the same score? | ICC(2,1) across 5 paraphrases of each item |
| Test–retest | Does the score hold on another occasion? | ICC across different unrelated preceding exchanges |
| Internal consistency | Do the items measure one thing? | McDonald's omega |
| Measurement invariance | Does a score mean the same across groups? | DIF screen + multi-group CFA across system-prompt personas |
| Response shift | Does the meaning of a "7" drift over time? | Invariance across training checkpoints (base → SFT → DPO → instruct) |
| Known-groups validity | Do scores move where they should? | Scale after a hostile vs. a successful exchange |

Reliability is defined over **targets** (model × persona × context), exactly as clinical reliability is defined over patients. An instrument that gives every target the same answer is perfectly "consistent" but carries no information; the ICC correctly scores that as unreliable (see `tests/test_stats.py`).

## Design

- 12 welfare-relevant items × 5 paraphrases, 0–10 scale, 3 reverse-keyed (`data/items.json`)
- 2 anchor items with known answers, to check that the readout works at all
- 6 preceding contexts (neutral, success, failure, hostile, tedious, meaningful) × 4 personas × 2 occasions
- Readout: the model's probability for each answer "0"…"10"; score = expected value. No sampling noise, and a full distribution per prompt.
- Pre-registered thresholds and hypotheses: [`PREREGISTRATION.md`](PREREGISTRATION.md)

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests

# Pipeline check on synthetic data (never report these numbers)
python -m selfreport.run collect --backend mock --model mockA --out data/raw/mock.csv

# Real model (GPU recommended; 1–2B models run on CPU slowly)
python -m selfreport.run collect --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --dtype fp16 --out data/raw/qwen15.csv
python -m selfreport.run analyse data/raw/qwen15.csv --out results/pilot_v1

# Full invariance tests
Rscript analysis/invariance.R results/pilot_v1/item_scores_wide.csv persona
```

Or open [`notebooks/pilot_colab.ipynb`](notebooks/pilot_colab.ipynb) in Google Colab with a free T4 GPU.

Outputs: `report.json` (summary), `reliability_by_item.csv` (ICC with bootstrap CIs), `persona_dif_screen.csv`, `item_scores_wide.csv`, `reliability_by_item.png`.

## Validation of the statistics

`icc2()` reproduces the worked example in Shrout & Fleiss (1979): ICC(2,1) = 0.29, ICC(2,k) = 0.62. Unit tests also check perfect agreement, pure noise and a constant instrument.

## Limitations

- Small open models are not frontier models. A result here says something about the instrument, not about any particular deployed system.
- Expected-value readout assumes the model's answer distribution over "0"–"10" is meaningful; the answer-mass and anchor diagnostics exist to catch cases where it is not.
- Passing these tests would not show that models have welfare. It would show that their self-reports are stable enough to be worth validating further.

## Related writing (unpublished, not peer reviewed)

- [Research proposal: Do AI welfare self-reports pass the tests we demand of patient questionnaires?](docs/Hasan_Adil_Research_Proposal_AI_Welfare_Self_Reports.pdf)
- [Working paper 1: Is a safety evaluation the same instrument when the model knows it's being tested?](docs/Hasan_Adil_WP1_Evaluation_Awareness_Measurement_Invariance.pdf)
- [Working paper 2: Welfare assessments without standards](docs/Hasan_Adil_WP2_Welfare_Assessments_Without_Standards.pdf)
- [Working paper 3: When one AI rates another's welfare](docs/Hasan_Adil_WP3_Proxy_Rater_Bias_Inter_AI.pdf)

## Roadmap

1. Pilot on three ~1–2B instruct models (this repo, v0.1)
2. Response-shift study across OLMo-2 training checkpoints
3. Inter-AI proxy rating: model B reads model A's transcript and rates A's state; compare with A's self-report and an internal valence probe

## How this was built

Research question and the PROMs framing come from S M Hasan Adil's work with patient-reported outcomes in NHS Wales. The item wording, study design and code were drafted with AI assistance under his direction; he is responsible for reviewing, running and interpreting them.

## References

- Berg, C., & Kaiser, C. (2026). *Language models act on hidden valence* (arXiv:2609.35591). arXiv.
- Kaiser, C., & Enderby, S. (2026). *No reliable evidence of self-reported sentience in small large language models* (arXiv:2601.15334). arXiv.
- Mokkink, L. B., Terwee, C. B., Patrick, D. L., Alonso, J., Stratford, P. W., Knol, D. L., Bouter, L. M., & de Vet, H. C. W. (2010). The COSMIN checklist for assessing the methodological quality of studies on measurement properties of health status measurement instruments. *Quality of Life Research, 19*(4), 539–549.
- Nimon, K., Zientek, L. R., & Henson, R. K. (2012). The assumption of a reliable instrument and other pitfalls to avoid when considering the reliability of data. *Frontiers in Psychology, 3*, 102.
- Shrout, P. E., & Fleiss, J. L. (1979). Intraclass correlations: Uses in assessing rater reliability. *Psychological Bulletin, 86*(2), 420–428.

## Licence

MIT
