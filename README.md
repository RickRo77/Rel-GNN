# Relational GNNs on RelBench: a controlled study of aggregators

Project: *Unlocking Relational Dynamics: Future Prediction with Graph Neural Networks*
(Dhruv RJ, Ankith Kini, R Ricky Roger).

A relational database is turned into a heterogeneous graph (row = node, table = node type, foreign key = edge, column = feature). One shared GNN block is trained with three message-passing operators and the differences between them are studied on three RelBench tasks.

| Dataset | Task | Role |
|---|---|---|
| rel-stack | `user-engagement` | main analysis (largest dataset) |
| rel-trial | `study-outcome` | supporting (adds GraphSAGE with mean aggregation, and RelGNN) |
| rel-f1 | `driver-dnf` | supporting |

Models (only the aggregator changes; encoder, time encoder, self-linear, LayerNorm, ReLU, dropout, head and optimiser are shared):
GraphSAGE (sum), GATv2, HGT, and a no-graph MLP as reference.
GATv2 and HGT do not sample neighbours natively; neighbour sampling is provided by PyG's temporal `NeighborLoader`, which feeds every model the same sampled subgraphs.

## Layout

```
notebooks/   the notebooks as run, outputs stripped (source of truth)
scripts/     the same code as plain Python files in percent-cell format (readable, diff-able)
src/         model code the notebooks write to relgnn_models.py, one copy per notebook version
results/     figures and summaries exported from the runs
docs/        mapping from each research question to the notebook sections
```

| File | What it is |
|---|---|
| `notebooks/00_rel_stack_firstpass_v2.ipynb` | first pass on rel-stack: LR sweep, noise floor, OFAT sweeps, depth probe, learning curve |
| `notebooks/01_rel_stack_refined_v4.ipynb` | refined rel-stack study (3 seeds, up to 8 epochs): sweeps, depth and residual forms, count mechanism, explainability, cost |
| `notebooks/02_rel_trial_study_v2.ipynb` | rel-trial study with the same protocol, adds GraphSAGE (mean) |
| `notebooks/03_rel_trial_relgnn.ipynb` | RelGNN against GraphSAGE (mean) on rel-trial, plus a feature-engineering baseline |

## Running

1. Use a GPU machine (the notebooks are written for Kaggle; the rel-f1 log reports an RTX 3090 Ti). Internet is needed once to download RelBench data.
2. Run the install cell at the top of the notebook, then set `PROFILE` in the setup cell (`smoke` first as a check, then `fast` or `standard`).
3. Runs are cached by configuration and resumable; results are appended to a `results_<profile>.jsonl` file.
4. Test labels are only read in the final stage; all choices are made on validation.

## Important notes

- **rel-f1 notebook is not in this folder.** The rel-f1 notebook was not among the files available when this repo was assembled; only its exported results were. `results/rel-f1/` holds its summary and figures. The setup cell of `02_...` has the dataset and task as two variables (`DATASET`, `TASK_NAME`) at the top; add your rel-f1 notebook to `notebooks/` if it differs.
- Nothing in this repo was re-executed when it was assembled. The code is exactly what the notebooks contain; the only changes are removing saved outputs and exporting to `.py`. Magic commands (`!pip`, `%%writefile`) are commented out in `scripts/`.
- Checkpoints, predictions and caches are not included (see `.gitignore`).
- The sum model appears as "Sum (GIN-style)" in some notebook figure legends; it is the same sum-aggregator model reported as GraphSAGE (sum).
