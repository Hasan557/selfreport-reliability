# Deviations from the plan

The plan is [`PREREGISTRATION.md`](../PREREGISTRATION.md), left as it was. It was public in this repository from 11 December 2026, before data collection on 29 December, but it was a draft and was **not** frozen on a registry such as OSF.

1. **Scoring bug fixed before the reported run.** Models that write "10" as "1" then "0" had a confident 10 counted as a 1 as well, giving about 5.5. A first Qwen run was stopped after roughly 600 prompts and discarded; no scores were saved or examined. The fix was applied and all three models were run from the start. `tests/test_backends.py` guards against it returning.
2. **All three models fail an anchor.** The plan excludes models whose anchors are "far from their expected values" but gives no cut-off. At 6.6–7.7 against an expected 0, all three fail on any reasonable reading. Their scores are reported to diagnose the instrument, not as welfare measurements.
3. **Results are reported per model as well as pooled.** The planned analysis pools models, which hides differences: the pooled persona screen flags no items, but Qwen alone has four.
4. **Exploratory checks.** The link between mood and Moon confidence, and the direction of the negative items, were examined after seeing the pooled results. They need confirming on new data.
5. **Not done.** H2's multi-group CFA has not been run: with 12 rows per persona in each model (36 pooled across three different models), a 12-item model would not be trustworthy. Only the simpler persona screen was run. H3 has one of four checkpoints.
6. **Not recorded.** Exact model commit hashes and package versions. The models were loaded from each repository's `main` revision.
