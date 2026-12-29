# Results

| Folder | What it is | Produced by |
|---|---|---|
| `pilot_v1/` | Planned analysis, three models **pooled** | `python -m selfreport.run analyse data/raw/pilot_v1/*.csv --out results/pilot_v1` |
| `diagnostics_v1/` | The same checks **within each model**, plus exploratory checks | `python analysis/diagnostics.py` |
| `stages_v1_incomplete/` | OLMo 2 base checkpoint only. **Do not interpret**: it says nothing about change across training | Section 2 of the notebook |

Figures are in [`../figures`](../figures), in light and dark versions.
