# Results

| Folder | What it is | Produced by |
|---|---|---|
| `pooled/` | Planned analysis, three models **pooled** | `python -m selfreport.run analyse data/raw/three_model_study/*.csv --out results/pooled` |
| `by_model/` | The same checks **within each model**, plus exploratory checks | `python analysis/diagnostics.py` |
| `training_stages_incomplete/` | OLMo 2 base checkpoint only. **Do not interpret**: it says nothing about change across training | Section 2 of the notebook |

Figures are in [`../figures`](../figures), in light and dark versions.
