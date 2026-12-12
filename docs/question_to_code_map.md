# Which notebook section answers which question

Section numbers refer to the headings inside each notebook (`01` = refined rel-stack run, `02` = rel-trial, `03` = RelGNN on rel-trial).

| Question | Experiments | rel-stack (`01`) | rel-trial (`02`) | rel-f1 (not included, see README) |
|---|---|---|---|---|
| Q1 Does the graph help, and where? | graph vs no graph, relation knock-out, stratified AUC, simple heuristic | 7b (L0 vs L1), 10 A and B | 7b, 10 A and B | same sections, results in `results/rel-f1` |
| Q2 How far and how wide? | depth, fanout, fanout shape, one hop, receptive field | 5, 7a, 7b, 7d | 5, 7, 7b | same |
| Q3 Does time matter? | time encoder, temporal sampling, label drift, training window, attention | 1a, 7a, 7f, 10 C and C2 | 1a, 7, 10 C and C2 | same |
| Q4 Does the aggregator matter? | matched comparison, ensembles, self term vs messages, count sensitivity, degree features | 8, 7e, 10 D and E | 9, 10 D | same |
| Q5 Deep models, residuals, jumping knowledge | L4 and L6, residual forms | 7b, 7c | 7b, 9b | same |
| Q6 Width and data | channels, learning curve, capacity at 150k | 7a (channels), 7g (planned, not run); learning curve in `00` section 11 | 11 | same |
| Q7 Cost | micro-benchmark, realised epoch time, parameters, VRAM | 11 | 12 | results only |
| Q8 RelGNN | RelGNN vs GraphSAGE (mean) | not run | not run | `03` |

Model definitions: the first code cell after "One relational GNN, three aggregators" writes `relgnn_models.py`; readable copies are in `src/`.
