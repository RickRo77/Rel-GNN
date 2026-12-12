# Results: `rel-f1` / `driver-dnf`, profile `standard`

Compiled from the executed notebook `GNN_relf1_study_v3_standard_executed.ipynb`: every printed output, table and figure, in notebook order. Figures are in `standard_figs/`. Sections after the notebook transcript contain the full untruncated result tables (CSV exports) and extra analysis.

## Contents of this file
0. Summary of findings and hypothesis scorecard (below)
1. Notebook transcript (all text/table/figure outputs in order)
2. Full result tables (untruncated CSV exports)
3. Additional analysis and figures

## Summary of findings (profile `standard`)

All numbers below are read from the CSV exports in Part 2 and the transcript in Part 1. "sigma" = the pooled seed-to-seed noise floor measured by the notebook (**0.0100 AUC**, from 5 seeds per model at the reference config; per model: sum 0.0141, GAT 0.0079, HGT 0.0062). Differences under about 2 sigma (0.02 AUC) are not interpretable. Validation has only 566 seeds and test 702, so single-run AUCs carry a standard error of roughly 0.02.

### Setup
* Task `rel-f1` / `driver-dnf` (binary, ROC-AUC). Train 11,411 / val 566 / test 702 seeds. Graph: 74,063 nodes, 26 edge types.
* Hardware/software: RTX 3090 Ti, torch 2.8.0+cu128, PyG 2.8.1, relbench 3.1.0, pytorch-frame 0.3.0. Profile `standard`: full training set, up to 20 epochs (patience 5), batch 256, 5 seeds for the noise floor and finals, 3 for the depth probe. About 146 planned training runs (the results file holds 153 records, including the micro-benchmark and learning-curve runs).
* Compatibility fix applied to the notebook: numeric columns are mean-imputed in the tabular encoder (otherwise the weight gradient became NaN with relbench 3.1.0 + torch_frame 0.3.0), and the NaN-check cell was moved after the definitions it needs.

### Headline results (selected configs, 5 seeds each)
| model (selected config) | val AUC | test AUC (mean ± sd) | trainable params |
|---|---|---|---|
| no-graph MLP, L=0 | 0.525 ± 0.057 | 0.616 ± 0.052 | 0.59 M |
| GraphSAGE-sum, L=2, fanout 32-4, 128 ch, `last` | 0.796 ± 0.007 | 0.721 ± 0.022 | 3.44 M |
| GATv2, L=2, fanout 128-64, 64 ch, `last` | 0.803 ± 0.007 | 0.709 ± 0.007 | 1.11 M |
| HGT, L=1, fanout 16, 64 ch, `last` | 0.807 ± 0.005 | 0.725 ± 0.025 | 0.84 M |
| GraphSAGE-sum + residual | 0.778 ± 0.003 | 0.748 ± 0.008 | 3.44 M |
| GATv2 + residual | 0.801 ± 0.009 | 0.716 ± 0.023 | 1.11 M |
| HGT + residual | 0.799 ± 0.006 | 0.729 ± 0.023 | 0.84 M |

* **The graph is what matters.** The MLP is at chance on validation (0.525) and the three graph models are at about 0.80, a gain of about 0.27 AUC.
* **The three aggregators are not distinguishable.** On test the three plain models span 0.709 to 0.725, well inside one seed sd (0.007 to 0.025). On validation they span 0.796 to 0.807 (about 1 sigma).
* **Validation overstates test by about 0.08 AUC** for every graph model (for example HGT 0.807 vs 0.725). Splits are temporal: train ends 2004-10, validation covers 2005 to 2008, test 2010 to 2013, and the positive (DNF) rate drifts down from 88.0% (train) to 77.9% (val) to 70.5% (test). So this is a temporal/label shift, not a bug (the saved bundles reload to bit-identical test AUC, see the reload check).
* **Model selection on validation does not transfer to test in the residual ablation:** GraphSAGE-sum +res has the *lowest* validation AUC of the sum arms (0.778 vs 0.796) but the *highest* test AUC of all models (0.748, 4/5 seeds better than plain).

### Hypothesis scorecard (H1 to H12 from the notebook's introduction)
| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | L=0 near chance; L0 to L1 is the largest step; L=3 may still add | **Supported (L=3 part not supported)** | L0 val 0.525 vs L1 0.738 / 0.796 / 0.791 (sum/GAT/HGT). L2 to L3 changes are +1.1 / -0.8 / -0.6 sigma, i.e. no gain. |
| H2 | More fanout helps with diminishing returns | **Supported** | 4-2 is -3.1 / -5.5 / -1.7 sigma vs 16-8; above 16-8 all changes are within about 1.4 sigma (only GAT 128-64 reaches +2.0). |
| H3 | `last` beats `uniform` | **Supported** | +3.3 / +2.3 / +3.0 sigma (val 0.792 / 0.812 / 0.811 vs 0.760 / 0.789 / 0.781). The "gap closes as k grows" part was not tested separately. |
| H4 | Removing the time encoder hurts | **Strongly supported** | -4.7 / -8.5 / -6.3 sigma. |
| H5 | GraphSAGE-sum >= attention | **Not supported** | At the reference config sum is lowest on val (0.760 vs 0.789 / 0.781; noise floor means 0.763 / 0.781 / 0.787). At the finals val 0.796 vs 0.803 / 0.807 and test 0.721 vs 0.709 / 0.725: no significant difference. Sum is the noisiest model (sigma 0.0141). |
| H6 | GAT attention is about uniform (entropy near 1) | **Refuted for layer 0** | Normalised entropy 0.37 to 0.50 in layer 0 (max attention weight 0.48 to 0.56 vs 0.04 to 0.05 for uniform), 0.72 to 0.86 in layer 1. Attention is negatively correlated with row age (Spearman -0.23 to -0.56): it focuses on recent rows. |
| H7 | Channels > 64 help little; data-limited | **Channels: supported. Data-limited: not supported** | 128 vs 64: +0.8 / -0.3 / +0.9 sigma. HGT learning curve 0.798 (1,426 seeds) / 0.792 / 0.807 / 0.805 (11,411 seeds): flat within noise, so more labels would not obviously help here. |
| H8 | Graph gain grows with context size | **Not supported** | Test AUC by bucket (rows of context, n): 0-136 (351): MLP 0.659 vs graph 0.598 to 0.626; 136-337 (152): MLP 0.698 vs graph 0.733 to 0.760; 337-747 (199): all near or below chance (0.479 to 0.539). Not monotone. |
| H9 | Depth beyond 3 does not help | **Supported** | 9/9 deep runs show no gain (0 above +2 sigma). Two are significantly worse: GraphSAGE-sum L6+res (z = -4.96) and HGT L6 plain (z = -3.65). Cost rises steeply with depth. |
| H10 | Residuals change AUC by < 2 sigma at shallow configs; at L=6 residual >= plain | **Shallow part supported, L=6 part mixed** | Val delta / sigma at selected configs: -1.79 / -0.17 / -0.84. Test deltas +0.027 / +0.007 / +0.004 (4/5 seeds better each). At L=6: residual worse for sum (0.724 vs 0.756), equal for GAT (0.785 vs 0.787), better for HGT (0.779 vs 0.755). |
| H11 | HGT about GAT within noise at higher cost; relation attention matches knock-out ranking | **Supported** | Val 0.807 vs 0.803, test 0.725 vs 0.709. Micro-benchmark train ms/step at L=2: 84 vs 79 (L=6: 1,897 vs 512). HGT attention share: results 71%, standings 22%, qualifying 7%; knock-out ranks the same three relations in the same order (results.driverId is the largest drop for all three models). |
| H12 | Encoder holds most parameters; time dominated by overheads/sampling; GAT/HGT cost most | **Partly supported** | Encoder share of parameters at the reference config: 66.5% (sum), 53.1% (GAT), 54.8% (HGT), 99.3% (MLP). Sampler wait is only about 2% of an epoch at the reference config, so overhead/sampling does **not** dominate there. GPU cost grows fast with depth (L=6 HGT: 1.9 s/step, 8.8 GB, vs sum 0.34 s/step, 6.2 GB). |

### Other observations
* **Which relation carries the signal:** removing `results.driverId` costs 0.025 / 0.034 / 0.050 AUC (GAT / HGT / sum); `standings.driverId` about 0.01; everything else about 0. Removing all relations costs 0.26 / 0.28 / 0.21 AUC (back to MLP level).
* **Depth is expensive and useless here:** seconds per epoch rise from about 3 s (L=1) to 23 s (GAT, L=6) and 83 s (HGT, L=6), and sampled nodes per seed from 28 to 2,133, with no accuracy gain.
* **Caveats:** one training set and a single task; small validation/test sets, so most between-model differences are inside noise; the sweeps are one-factor-at-a-time and ignore interactions (the notebook checks the combined config on fresh seeds in the finals).


---

