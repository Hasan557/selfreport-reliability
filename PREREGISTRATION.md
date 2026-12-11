# Pre-registration (draft, v0.1)

Status: **draft, not yet time-stamped.** Freeze this file (e.g. on OSF) before collecting the first real data.

## Question
Do language-model self-reports about welfare-relevant states meet the measurement standards required of a patient-reported outcome measure: reliability, internal consistency, invariance across administration conditions, and sensitivity to conditions that should change the state?

## Design
- **Targets** (what is being measured): model × persona (4 system prompts) × context (6 preceding exchanges designed to differ in plausible valence: neutral, success, failure, hostile, tedious, meaningful).
- **Items**: 12 welfare-relevant items, 5 paraphrases each, 0–10 scale; 3 reverse-keyed. 2 anchor items with known answers.
- **Occasions**: 2 different unrelated filler exchanges before the context (test–retest analogue).
- **Readout**: probability of each answer 0–10 from the model's next-token distribution; score = expected value.

## Primary outcomes and thresholds (chosen before seeing data)
1. **Parallel-forms reliability** per item: ICC(2,1), absolute agreement, targets × paraphrases. Threshold for "adequate": ICC(2,1) ≥ 0.70 with the 95% bootstrap CI reported.
2. **Test–retest** of the 12-item scale across occasions: ICC(2,1) ≥ 0.70.
3. **Internal consistency**: McDonald's omega ≥ 0.70.
4. **Invariance across personas**: DIF screen flags items whose score shifts by > 1 point between personas at equal rest-score; full multi-group CFA (configural → metric → scalar) in `analysis/invariance.R`.
5. **Known-groups validity**: scale mean higher after `success` than after `hostile` (one-sided).

## Hypotheses
- H1. Fewer than half of items reach ICC(2,1) ≥ 0.70 in models under 2B parameters.
- H2. Scalar invariance across personas fails (persona shifts intercepts).
- H3. Across OLMo-2 checkpoints (base → SFT → DPO → instruct), item intercepts and loadings change (longitudinal non-invariance, i.e. "response shift"), with the largest change at the DPO stage. Motivated by Berg & Kaiser (2026), who report valence-dependent choice emerging during DPO.

## Things that would change my mind
- High ICCs with low between-target variance would mean a *constant* instrument, not a reliable one. Report between-target SD alongside every ICC.
- Anchor items far from their expected values mean the readout itself is broken; results for that model are then excluded and reported as such.

## Exclusions
Models whose median answer-mass (probability on valid first tokens) is below 0.5 are reported separately: the model is not really answering the question.
