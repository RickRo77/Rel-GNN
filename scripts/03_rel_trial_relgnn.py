# %% [markdown]
# # rel-trial / study-outcome: RelGNN and a feature-engineering baseline vs the hetero-GNN
# 
# **Task:** predict whether a clinical trial (a row of `studies`) achieves its primary outcome (binary, ROC-AUC).
# 
# This notebook runs only three things, with no hyper-parameter search:
# 
# | Model | What it is | Config |
# |---|---|---|
# | **Hetero-GNN (baseline)** | Your best model from the rel-trial study (read from that run's `manifest.csv`; falls back to GraphSAGE-mean at the reference config) | exactly as before |
# | **RelGNN** (Chen, Kanatsoulis & Leskovec, ICML 2025) | Composite message passing along **atomic routes** | same encoder, head, sampled subgraph, channels, LR, epochs and seeds as the baseline |
# | **Feature engineering + MLP** | Hand-written temporal joins and aggregations flattened into one table, then a plain MLP | fixed small MLP |
# 
# ### RelGNN in one paragraph
# A table with **one** foreign key gives a direct route (child <-> parent), handled with attention. A table with **two or more** foreign keys (here the bridge tables `conditions_studies`, `facilities_studies`, `sponsors_studies`, `interventions_studies`, and `outcome_analyses`) is a *fact* row that connects two entities. RelGNN sends a message from one endpoint **through the fact row to the other endpoint in a single step**:
# `m(dst <- mid <- src) = W_proj h_dst + sum over facts attention(h_dst, FUSE) * W_V FUSE`, with `FUSE = W1 h_mid + W2 h_src` (paper Eq. 3-5); each route has its own weights and routes are summed (Eq. 7). A standard hetero-GNN needs two layers to get from a trial to a condition and back and mixes everything at the bridge row on the way; RelGNN does it in one step and keeps the bridge row's own features in the message.
# The paper reports on this task: Hetero-GNN 68.60, LightGBM 70.09, **RelGNN 71.24** test AUC (their settings, not ours).
# 
# ### Implementation choices (stated, not tuned)
# * Same `HeteroEncoder`, time encoder, prediction head, sampled subgraph (fanout, temporal strategy), channels, LR, dropout, epochs, early stopping and seeds as the baseline. Only the message passing differs.
# * 4 attention heads (as in the GAT/HGT models), a per-node-type LayerNorm + ReLU + dropout after each layer (as in the reference RelGNN code), node types that receive no message keep their embedding.
# * Fact rows of multi-key tables are also updated from the rows they reference, so they carry context into the next layer.
# * All layers run on the full sampled subgraph (no per-layer trimming): a composite step consumes two sampled hops, so trimming by hop does not apply.
# 
# ### The feature-engineering baseline
# For each (trial, seed time): the trial's own columns; for every table that references the trial, **row counts, numeric means/maxes, category counts and days since the last row, using only rows dated before the seed time**; for bridge tables, the **popularity** of each linked condition / facility / sponsor / intervention (how many trials it had before the seed time). Then a 2-hidden-layer MLP. The notebook prints how many joins, features and manual decisions it took. It is a reasonable first attempt, not an exhaustive one. In RelBench, a tuned LightGBM on engineered features is competitive on this task, so this baseline may do well; if it does, report it honestly.
# 
# ### Run
# GPU on, Internet on. `PROFILE = "smoke"` first, then `"standard"` (5 seeds; roughly 45-75 min on a T4). Resumable: finished runs are stored in `results_relgnn_trial_<profile>.jsonl`.

# %% [markdown]
# ## 0. Setup

# %%
# Kaggle: enable GPU + Internet in the notebook settings first.
# !pip install -q "relbench[example]"
import torch
torch_minor = ".".join(torch.__version__.split("+")[0].split(".")[:2]) + ".0"
accel = f"cu{torch.version.cuda.replace('.', '')}" if torch.cuda.is_available() else "cpu"
# !pip install -q pyg-lib -f https://data.pyg.org/whl/torch-{torch_minor}+{accel}.html

# %%
import os, gc, json, time, zlib, warnings, random, glob, sys, importlib, math
from collections import OrderedDict
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")

import relbench
from relbench.modeling.graph import make_pkey_fkey_graph, get_node_train_table_input, AttachTargetTransform
from relbench.modeling.nn import HeteroEncoder, HeteroTemporalEncoder
from relbench.modeling.utils import get_stype_proposal
from torch_frame.config.text_embedder import TextEmbedderConfig
import torch_geometric
from torch_geometric.loader import NeighborLoader
try:
    from torch_geometric.typing import WITH_PYG_LIB, WITH_TORCH_SPARSE
    assert WITH_PYG_LIB or WITH_TORCH_SPARSE, "Temporal NeighborLoader needs pyg-lib: re-run the install cell."
except ImportError:
    pass

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| pyg", torch_geometric.__version__, "| relbench", getattr(relbench, "__version__", "?"), "|", device,
      torch.cuda.get_device_name(0) if device.type == "cuda" else "")

DATASET, TASK_NAME = "rel-trial", "study-outcome"
TEXT_DIM = 16                       # same text hashing as the rel-trial study (the cache below is reused if present)
PROFILE = "standard"                   # "smoke" | "standard"
ALL = 10**9
PROFILES = {
    "smoke":    dict(n_train=2_000, epochs=2,  patience=2, bs=128, seeds=1, mlp_epochs=20),
    "standard": dict(n_train=ALL,   epochs=20, patience=5, bs=256, seeds=5, mlp_epochs=300),
}
P = PROFILES[PROFILE]
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TAG = f"relgnn_trial_{PROFILE}"
RES_PATH = f"{WORK}/results_{TAG}.jsonl"
PRED_DIR, CKPT_DIR, FIG_DIR = f"{WORK}/preds_{TAG}", f"{WORK}/ckpt_{TAG}", f"{WORK}/figs_{TAG}"
BEST_DIR = f"{WORK}/best_models_{TAG}"
CACHE_DIR = f"{WORK}/{DATASET}_cache_hash{TEXT_DIM}"
for d in (PRED_DIR, CKPT_DIR, FIG_DIR, BEST_DIR, CACHE_DIR): os.makedirs(d, exist_ok=True)
NUM_WORKERS = min(3, max(1, (os.cpu_count() or 4) - 1))
SEEDS = list(range(P["seeds"]))
print(f"{DATASET}/{TASK_NAME} | profile={PROFILE} | seeds={SEEDS} | results -> {RES_PATH}")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
def _sync():
    if device.type == "cuda": torch.cuda.synchronize()

# %% [markdown]
# ## 1. Data and graph (identical to the rel-trial study: same hashed text, same cache)

# %%
class HashTextEmbedder:
    """Cheap signed feature-hashing of the first `max_tokens` tokens -> `dim`-d vector (no download, deterministic)."""
    def __init__(self, dim=8, max_tokens=64):
        self.dim, self.max_tokens = dim, max_tokens
    def __call__(self, sentences):
        out = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for i, s in enumerate(sentences):
            for tok in str(s).lower().split()[: self.max_tokens]:
                h = zlib.crc32(tok.encode())
                out[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        return torch.from_numpy(out)

t0 = time.time()
dataset = relbench.load_dataset(DATASET)
task = dataset.load_task(TASK_NAME)
db = task.get_db()          # already restricted to rows <= test timestamp (no future leakage)
print("schema:")
display(pd.DataFrame({n: dict(rows=len(t.df), time_col=t.time_col or "-", pkey=t.pkey_col or "-",
                              fkeys=", ".join(f"{c}->{p}" for c, p in (getattr(t, "fkey_col_to_pkey_table", {}) or {}).items()) or "-")
                      for n, t in db.table_dict.items()}).T)
data, col_stats_dict = make_pkey_fkey_graph(
    db, get_stype_proposal(db),
    text_embedder_cfg=TextEmbedderConfig(text_embedder=HashTextEmbedder(TEXT_DIM), batch_size=256),
    cache_dir=CACHE_DIR,
)
entity = task.entity_table
node_cols = {nt: data[nt].tf.col_names_dict for nt in data.node_types}
print(f"graph built in {time.time()-t0:.0f}s | entity={entity} | {sum(data[nt].num_nodes for nt in data.node_types):,} nodes | {len(data.edge_types)} edge types")
display(pd.DataFrame({nt: dict(nodes=data[nt].num_nodes, feat_cols=sum(len(v) for v in node_cols[nt].values()), has_time="time" in data[nt]) for nt in data.node_types}).T)

# --- numerical-column repair (fixes NaN gradients): all-NaN / constant columns have NaN or 0 mean/std in col_stats, and torch_frame's numerical
# encoder only masks NaN AFTER the weight multiply -> finite forward but NaN gradient. We repair the stats and fill missing values with the mean.
import torch_frame
from torch_frame.data.stats import StatType
NUM_FILL, STAT_FIXED = {}, []
for nt in data.node_types:
    cols = data[nt].tf.col_names_dict.get(torch_frame.stype.numerical, [])
    fills = []
    for c in cols:
        st = col_stats_dict[nt][c]; m, sd = st.get(StatType.MEAN), st.get(StatType.STD)
        m_ok = m is not None and bool(np.isfinite(m)); s_ok = sd is not None and bool(np.isfinite(sd)) and float(sd) > 0
        if not (m_ok and s_ok): STAT_FIXED.append((nt, c, m, sd))
        if not m_ok: st[StatType.MEAN] = 0.0
        if not s_ok: st[StatType.STD] = 1.0
        fills.append(float(st[StatType.MEAN]))
    if fills: NUM_FILL[nt] = torch.tensor(fills, dtype=torch.float32)
print("numerical columns with repaired stats (table, column, mean, std):", STAT_FIXED)

tabs = {"train": task.get_table("train"), "val": task.get_table("val"), "test": task.get_table("test", mask_input_cols=False)}
TI = {s: get_node_train_table_input(tabs[s], task) for s in tabs}
assert all(TI[s].target is not None for s in TI), "labels missing"
print({s: len(TI[s].nodes[1]) for s in TI})

# %% [markdown]
# ## 2. The baseline configuration ("best config from before")
# The cell looks for the `manifest.csv` written by your rel-trial study run (`best_models_rel-trial_<profile>/manifest.csv`), either in `/kaggle/working` or in an attached Kaggle input (add the previous notebook's output as an input). It takes the GNN with the highest **full-validation** AUC and uses its architecture, fanout, temporal strategy, channels, LR and residual flag. If nothing is found, it falls back to GraphSAGE-mean (the paper's hetero-GNN) at the reference config. To force a config, set `BASELINE_OVERRIDE`.
# RelGNN uses the **same** fanout, temporal strategy, channels and LR.

# %%
BASELINE_OVERRIDE = None     # e.g. dict(model="sum", fanout=(16, 8), channels=64, temporal="uniform", lr=3e-3, res=False)
USE_MANIFEST = False        # no manifest available -> use the fallback (GraphSAGE-mean at the reference config) directly
MANIFEST_PATH = None         # or an explicit path to the old manifest.csv
BASE = dict(model="sage", fanout=(16, 8), channels=64, temporal="uniform", lr=1e-3, res=False)   # fallback = the reference config, GraphSAGE-mean
OLD = None
cands = [] if not (USE_MANIFEST or MANIFEST_PATH) else [MANIFEST_PATH] if MANIFEST_PATH else sorted(glob.glob("/kaggle/input/**/best_models_rel-trial_*/manifest.csv", recursive=True)
                                                    + glob.glob(f"{WORK}/best_models_rel-trial_*/manifest.csv"))
if BASELINE_OVERRIDE is not None:
    BASE.update(BASELINE_OVERRIDE); print("baseline config: override", BASE)
elif cands:
    man = pd.read_csv(cands[-1]); man = man[man.model != "mlp"]
    b = man.loc[man.val_full_auc.idxmax()]; OLD = b
    BASE = dict(model=str(b.model), fanout=tuple(int(x) for x in str(b.fanout).split("-")), channels=int(b.channels), temporal=str(b.temporal),
                lr=float(b.lr), res=bool(b.res) if "res" in b and str(b.res) not in ("nan", "None") else False)
    print(f"baseline config from {cands[-1]}:", BASE)
    print(f"  (that run: val_full AUC {b.val_full_auc:.4f}, test AUC {b.test_auc:.4f}; re-run here with the same seeds as RelGNN for a paired comparison)")
else:
    print("baseline = fallback config (GraphSAGE-mean, the paper's hetero-GNN):", BASE)
COMMON = dict(dropout=0.1, time_enc=True, wd=1e-5, bs=P["bs"], n_train=P["n_train"])
CFG_BASE = dict(BASE, **COMMON)
CFG_RELGNN = dict(BASE, **COMMON, model="relgnn", res=False)
RUN_BASELINE = True          # False: skip re-running the baseline and compare with the manifest numbers only (not paired)

# %% [markdown]
# ## 3. Models
# `relgnn_models.py` holds the hetero-GNN models of the study (unchanged, so the baseline is the same code) plus the RelGNN classes:
# * `atomic_routes(edge_types)` derives the routes from the schema: a table with one foreign key gives two single-hop routes (child -> parent, parent -> child); a table with k >= 2 foreign keys gives a composite route `A -> fact -> B` for every ordered pair of its referenced tables, plus single-hop routes from each referenced table into the fact row.
# * `RouteConv`: multi-head attention with the destination as query; for composite routes the key/value is `FUSE = W1 h_fact + W2 h_partner`, where the partner is the row the fact references on the other side (found through the fact's own foreign-key edge in the sampled subgraph; a fact whose partner was not sampled uses `W1 h_fact` only).
# * `RelGNNModel`: shared encoder + time encoder, L RelGNN layers (sum over routes -> LayerNorm -> ReLU -> dropout), same head.

# %%
# %%writefile relgnn_models.py
"""Relational GNN models for RelBench (rel-trial: hetero-GNN baselines + RelGNN).
Self-contained: copy this file next to a saved bundle and call `load_bundle(path)` to rebuild a trained model."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATv2Conv, LayerNorm
from torch_geometric.utils import trim_to_layer, scatter, softmax as pyg_softmax
from relbench.modeling.nn import HeteroEncoder, HeteroTemporalEncoder

MODEL_NAME = {"sage": "GraphSAGE (mean)", "gat": "GATv2 (attention)", "sum": "GraphSAGE (sum)", "hgt": "HGT (transformer)", "mlp": "no-graph MLP (L=0)"}
HEADS = 4
SELF = "__self__"      # put SELF into `skip` to zero the self term W_self x_v in every layer


def EKEY(et):
    return "__".join(et)


def rel_of(et):
    """Relation name shared by the forward and reverse edge type of one foreign key, e.g. 'votes.PostId'."""
    s, r, d = et
    if r.startswith("rev_f2p_"): return f"{d}.{r[len('rev_f2p_'):]}"
    if r.startswith("f2p_"):     return f"{s}.{r[len('f2p_'):]}"
    return r


def res_mode(res):
    """None/False/'none' -> 'none'; True (v3 bundles) -> 'post'; otherwise 'post' or 'pre'."""
    if res is None or res is False or res == "none" or res == 0: return "none"
    if res is True: return "post"
    return str(res)


def make_conv(kind, C):
    if kind == "sage": return SAGEConv((C, C), C, aggr="mean", root_weight=False)
    if kind == "sum":  return SAGEConv((C, C), C, aggr="sum",  root_weight=False)
    if kind == "gat":  return GATv2Conv((C, C), C // HEADS, heads=HEADS, concat=True, add_self_loops=False, dropout=0.0)
    raise ValueError(kind)


class HGTConvRel(nn.Module):
    """One HGT message-passing step (Hu et al., WWW 2020, Eq. 1-4) WITHOUT the built-in gated residual."""
    def __init__(self, node_types, edge_types, C, heads=HEADS):
        super().__init__()
        assert C % heads == 0, "channels must be divisible by heads"
        self.H, self.D = heads, C // heads
        self.k_lin = nn.ModuleDict({nt: nn.Linear(C, C) for nt in node_types})
        self.q_lin = nn.ModuleDict({nt: nn.Linear(C, C) for nt in node_types})
        self.v_lin = nn.ModuleDict({nt: nn.Linear(C, C) for nt in node_types})
        self.a_lin = nn.ModuleDict({nt: nn.Linear(C, C) for nt in node_types})
        self.w_att, self.w_msg, self.mu = nn.ParameterDict(), nn.ParameterDict(), nn.ParameterDict()
        for et in edge_types:
            k = EKEY(et)
            self.w_att[k] = nn.Parameter(torch.empty(self.H, self.D, self.D))
            self.w_msg[k] = nn.Parameter(torch.empty(self.H, self.D, self.D))
            self.mu[k] = nn.Parameter(torch.ones(self.H))
        for p in list(self.w_att.values()) + list(self.w_msg.values()):
            for h in range(p.size(0)): nn.init.xavier_uniform_(p.data[h])

    def forward(self, x_dict, ei_dict, skip=frozenset(), sink=None, layer_id=0, probe=None):
        H, D = self.H, self.D
        k = {nt: self.k_lin[nt](x).view(-1, H, D) for nt, x in x_dict.items()}
        q = {nt: self.q_lin[nt](x).view(-1, H, D) for nt, x in x_dict.items()}
        v = {nt: self.v_lin[nt](x).view(-1, H, D) for nt, x in x_dict.items()}
        groups = {}
        for et, ei in ei_dict.items():
            s, _, d = et
            if ei.size(1) == 0 or s not in x_dict or d not in x_dict or rel_of(et) in skip: continue
            key = EKEY(et)
            kr = torch.einsum("nhd,hdf->nhf", k[s], self.w_att[key])
            vr = torch.einsum("nhd,hdf->nhf", v[s], self.w_msg[key])
            src, dst = ei[0], ei[1]
            score = (q[d][dst] * kr[src]).sum(-1) * self.mu[key] / math.sqrt(D)        # [E, H]
            groups.setdefault(d, []).append((et, ei, score, vr[src]))
        out = {}
        for d, lst in groups.items():
            n = x_dict[d].size(0)
            score = torch.cat([g[2] for g in lst]); msg = torch.cat([g[3] for g in lst]); dst = torch.cat([g[1][1] for g in lst])
            alpha = pyg_softmax(score, dst, num_nodes=n)                                     # joint softmax across relations
            agg = scatter(alpha.unsqueeze(-1) * msg, dst, dim=0, dim_size=n, reduce="sum").reshape(n, H * D)
            out[d] = self.a_lin[d](agg)
            o = 0
            for et, ei, _, m in lst:
                e = ei.size(1)
                if sink is not None: sink.append((layer_id, et, ei, alpha[o:o + e].detach()))
                if probe is not None:     # this relation's share of the message (A-Linear is linear, so the parts add up, bias excluded)
                    part = scatter(alpha[o:o + e].unsqueeze(-1) * m, ei[1], dim=0, dim_size=n, reduce="sum").reshape(n, H * D)
                    probe["msg"][et] = (part @ self.a_lin[d].weight.t()).detach(); probe["deg"][et] = torch.bincount(ei[1], minlength=n)
                o += e
        return out


class HeteroLayer(nn.Module):
    def __init__(self, kind, node_types, edge_types, C, dropout, norm="post"):
        super().__init__()
        self.kind, self.norm = kind, norm
        self.self_lin = nn.ModuleDict({nt: nn.Linear(C, C) for nt in node_types})
        if kind == "hgt":
            self.hgt = HGTConvRel(node_types, edge_types, C)
        else:
            self.convs = nn.ModuleDict({EKEY(et): make_conv(kind, C) for et in edge_types})
        self.norms = nn.ModuleDict({nt: LayerNorm(C, mode="node") for nt in node_types})
        self.drop = nn.Dropout(dropout)

    def forward(self, x_dict, ei_dict, skip, sink, layer_id, probe=None):
        xin = {nt: self.norms[nt](x) for nt, x in x_dict.items()} if self.norm == "pre" else x_dict
        if SELF in skip: out = {nt: torch.zeros_like(x) for nt, x in xin.items()}
        else:            out = {nt: self.self_lin[nt](x) for nt, x in xin.items()}
        rec = None
        if probe is not None:
            rec = dict(layer=layer_id, self={nt: o.detach() for nt, o in out.items()}, msg={}, deg={}); probe.append(rec)
        if self.kind == "hgt":
            for d, m in self.hgt(xin, ei_dict, skip, sink, layer_id, rec).items():
                out[d] = out[d] + m
        else:
            for et, ei in ei_dict.items():
                s, _, d = et
                if ei.size(1) == 0 or s not in xin or d not in xin or rel_of(et) in skip: continue
                conv = self.convs[EKEY(et)]
                if sink is not None and self.kind == "gat":
                    o, (ei2, alpha) = conv((xin[s], xin[d]), ei, return_attention_weights=True)
                    sink.append((layer_id, et, ei2, alpha))
                else:
                    o = conv((xin[s], xin[d]), ei)
                if rec is not None:
                    rec["msg"][et] = o.detach(); rec["deg"][et] = torch.bincount(ei[1], minlength=xin[d].size(0))
                out[d] = out[d] + o
        if self.norm == "pre":
            return {nt: self.drop(F.relu(h)) for nt, h in out.items()}
        return {nt: self.drop(F.relu(self.norms[nt](h))) for nt, h in out.items()}


class DegreeEncoder(nn.Module):
    """log(1 + sampled in-degree) per incoming relation -> Linear -> C, added to the node's input embedding."""
    def __init__(self, node_types, edge_types, C):
        super().__init__()
        self.in_ets = {nt: [tuple(e) for e in edge_types if e[2] == nt] for nt in node_types}
        self.lin = nn.ModuleDict({nt: nn.Linear(len(ets), C) for nt, ets in self.in_ets.items() if len(ets)})

    def forward(self, x_dict, ei_dict):
        out = {}
        for nt, x in x_dict.items():
            if nt not in self.lin: continue
            cols = []
            for et in self.in_ets[nt]:
                ei = ei_dict.get(et)
                cols.append(torch.zeros(x.size(0), device=x.device) if ei is None or ei.numel() == 0
                            else torch.bincount(ei[1], minlength=x.size(0))[: x.size(0)].float())
            out[nt] = self.lin[nt](torch.log1p(torch.stack(cols, 1)))
        return out


class RelModel(nn.Module):
    def __init__(self, kind, L, C, dropout, time_enc, res, spec, jk=False, deg_feat=False):
        super().__init__()
        self.kind, self.L, self.res, self.entity = kind, L, res_mode(res), spec["entity"]
        nts, ets = list(spec["node_types"]), [tuple(e) for e in spec["edge_types"]]
        self.encoder = HeteroEncoder(C, node_to_col_names_dict=spec["node_cols"], node_to_col_stats=spec["col_stats"],
                                     torch_frame_model_kwargs=dict(channels=C, num_layers=2))
        self.temporal = HeteroTemporalEncoder(list(spec["time_node_types"]), C) if time_enc else None
        self.deg = DegreeEncoder(nts, ets, C) if deg_feat else None
        norm = "pre" if self.res == "pre" else "post"
        self.layers = nn.ModuleList([HeteroLayer(kind, nts, ets, C, dropout, norm) for _ in range(L)])
        self.jk = bool(jk) and L > 0
        self.final_norm = LayerNorm(C, mode="node") if (self.res == "pre" and L > 0) else None
        self.head = nn.Sequential(nn.Linear(C, C), nn.ReLU(), nn.Dropout(dropout), nn.Linear(C, 1))

    def forward(self, batch, skip=frozenset(), attn_sink=None, probe=None):
        seed = batch[self.entity].batch_size
        x_dict = self.encoder(batch.tf_dict)
        if self.temporal is not None:
            rel = self.temporal(batch[self.entity].seed_time, batch.time_dict, batch.batch_dict)
            x_dict = {nt: x + rel[nt] if nt in rel else x for nt, x in x_dict.items()}
        if self.deg is not None:
            dd = self.deg(x_dict, batch.edge_index_dict)
            x_dict = {nt: x + dd[nt] if nt in dd else x for nt, x in x_dict.items()}
        ei_dict = batch.edge_index_dict; zs = []
        for i, layer in enumerate(self.layers):
            x_dict, ei_dict, _ = trim_to_layer(i, batch.num_sampled_nodes_dict, batch.num_sampled_edges_dict, x_dict, ei_dict)
            h = layer(x_dict, ei_dict, skip, attn_sink, i, probe)
            x_dict = {nt: x_dict[nt] + h[nt] for nt in h} if self.res in ("post", "pre") else h
            zs.append(x_dict[self.entity][:seed])
        z = torch.stack(zs, 0).max(0).values if self.jk else x_dict[self.entity][:seed]
        if self.final_norm is not None: z = self.final_norm(z)
        return self.head(z).squeeze(-1)

    def param_breakdown(self):
        n = lambda mods: sum(p.numel() for mod in mods if mod is not None for p in mod.parameters() if p.requires_grad)
        return dict(encoder=n([self.encoder, self.temporal, self.deg]), message_passing=n([self.layers]), head=n([self.head, self.final_norm]))


def build_from_spec(spec, cfg):
    if cfg["model"] == "relgnn":
        return RelGNNModel(len(cfg["fanout"]), cfg["channels"], cfg["dropout"], cfg["time_enc"], spec)
    return RelModel(cfg["model"], len(cfg["fanout"]), cfg["channels"], cfg["dropout"], cfg["time_enc"], cfg.get("res", False), spec,
                    jk=cfg.get("jk", False), deg_feat=cfg.get("deg_feat", False))


def save_bundle(path, model, cfg, spec, metrics=None, extra=None):
    """Weights + config + graph spec (node/edge types, column names and stats for the encoders)."""
    import torch_geometric
    torch.save(dict(format="relgnn-bundle-v1", cfg=dict(cfg), spec=spec, metrics=metrics or {}, extra=extra or {},
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    versions=dict(torch=torch.__version__, pyg=torch_geometric.__version__)), path)


def load_bundle(path, device="cpu"):
    """Returns (model in eval mode, bundle dict). bundle['cfg'] holds fanout / temporal strategy needed for the loader."""
    b = torch.load(path, map_location="cpu", weights_only=False)
    model = build_from_spec(b["spec"], b["cfg"])
    model.load_state_dict(b["state_dict"])
    return model.to(device).eval(), b


# ======================================================================= RelGNN (Chen, Kanatsoulis & Leskovec, ICML 2025)
def atomic_routes(edge_types):
    """Routes from the schema. ('single', (src, rel, dst)) or ('composite', (A, fk_a, T, fk_b, B)) meaning A -> T -> B (dst = B)."""
    ets = set(tuple(e) for e in edge_types)
    fks = {}
    for s, r, d in ets:
        if r.startswith("f2p_"): fks.setdefault(s, []).append((r[len("f2p_"):], d))
    routes = []
    for T, lst in sorted(fks.items()):
        lst = sorted(lst)
        if len(lst) == 1:
            fk, D = lst[0]
            routes += [("single", (T, f"f2p_{fk}", D)), ("single", (D, f"rev_f2p_{fk}", T))]
        else:
            for fa, A in lst:
                routes.append(("single", (A, f"rev_f2p_{fa}", T)))            # update the fact row from the rows it references
                for fb, B in lst:
                    if fa != fb: routes.append(("composite", (A, fa, T, fb, B)))
    ok_ = []
    for kind, r in routes:
        need = [r] if kind == "single" else [(r[2], f"f2p_{r[3]}", r[4]), (r[0], f"rev_f2p_{r[1]}", r[2])]
        if all(e in ets for e in need): ok_.append((kind, r))
    return ok_


def route_key(kind, r):
    return ("c__" if kind == "composite" else "s__") + "__".join(r)


class RouteConv(nn.Module):
    """AGGR (paper Eq. 5): W_proj h_dst + sum_j softmax_j(q_dst . k_j / sqrt(d)) W_V h_j, multi-head; for composite routes h_j = FUSE (Eq. 4)."""
    def __init__(self, C, heads, composite):
        super().__init__()
        assert C % heads == 0
        self.H, self.D, self.composite = heads, C // heads, composite
        self.q, self.k, self.v, self.proj = nn.Linear(C, C), nn.Linear(C, C), nn.Linear(C, C), nn.Linear(C, C)
        if composite:
            self.w_mid, self.w_src = nn.Linear(C, C), nn.Linear(C, C, bias=False)

    def forward(self, x_dst, x_nb, ei, x_src=None, partner=None):
        h = x_nb
        if self.composite:
            h = self.w_mid(x_nb)
            if x_src is not None and partner is not None:
                pad = torch.cat([self.w_src(x_src), x_src.new_zeros(1, x_src.size(1))], 0)
                idx = torch.where(partner >= 0, partner, torch.full_like(partner, x_src.size(0)))
                h = h + pad[idx]
        src, dst = ei[0], ei[1]; N, H, D = x_dst.size(0), self.H, self.D
        q = self.q(x_dst).view(-1, H, D)[dst]; k = self.k(h).view(-1, H, D)[src]; v = self.v(h).view(-1, H, D)[src]
        logit = ((q.float() * k.float()).sum(-1) / math.sqrt(D)).clamp(-30.0, 30.0)     # fp32 + clamp: no overflow in exp
        a = pyg_softmax(logit, dst, num_nodes=N).to(v.dtype)
        out = scatter(a.unsqueeze(-1) * v, dst, dim=0, dim_size=N, reduce="sum").reshape(N, H * D)
        return self.proj(x_dst) + out


class RelGNNModel(nn.Module):
    def __init__(self, L, C, dropout, time_enc, spec, heads=HEADS):
        super().__init__()
        self.L, self.entity = L, spec["entity"]
        nts, ets = list(spec["node_types"]), [tuple(e) for e in spec["edge_types"]]
        self.encoder = HeteroEncoder(C, node_to_col_names_dict=spec["node_cols"], node_to_col_stats=spec["col_stats"],
                                     torch_frame_model_kwargs=dict(channels=C, num_layers=2))
        self.temporal = HeteroTemporalEncoder(list(spec["time_node_types"]), C) if time_enc else None
        self.routes = atomic_routes(ets)
        self.layers = nn.ModuleList([nn.ModuleDict({route_key(k, r): RouteConv(C, heads, k == "composite") for k, r in self.routes}) for _ in range(L)])
        self.norms = nn.ModuleList([nn.ModuleDict({nt: nn.LayerNorm(C) for nt in nts}) for _ in range(L)])
        self.pre = nn.ModuleList([nn.ModuleDict({nt: nn.LayerNorm(C) for nt in nts}) for _ in range(L)])   # pre-norm of the layer inputs (stability)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(C, C), nn.ReLU(), nn.Dropout(dropout), nn.Linear(C, 1))

    def forward(self, batch, **kw):
        seed = batch[self.entity].batch_size
        x = self.encoder(batch.tf_dict)
        if self.temporal is not None:
            rel = self.temporal(batch[self.entity].seed_time, batch.time_dict, batch.batch_dict)
            x = {nt: h + rel[nt] if nt in rel else h for nt, h in x.items()}
        x = {nt: torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0) for nt, h in x.items()}   # guard: a bad encoder row cannot poison the batch
        ei = batch.edge_index_dict
        for l in range(self.L):
            out = {}
            xin = x; x = {nt: self.pre[l][nt](h) for nt, h in x.items()}
            for kind, r in self.routes:
                conv = self.layers[l][route_key(kind, r)]
                if kind == "single":
                    s, _, d = r; e = ei.get(r)
                    if e is None or e.numel() == 0 or s not in x or d not in x: continue
                    m = conv(x[d], x[s], e)
                else:
                    A, fa, T, fb, d = r; e = ei.get((T, f"f2p_{fb}", d))
                    if e is None or e.numel() == 0 or T not in x or d not in x: continue
                    e_p, partner = ei.get((A, f"rev_f2p_{fa}", T)), None
                    if e_p is not None and e_p.numel() and A in x:
                        partner = torch.full((x[T].size(0),), -1, dtype=torch.long, device=e.device); partner[e_p[1]] = e_p[0]
                    m = conv(x[d], x[T], e, x.get(A), partner)
                out[d] = out[d] + m if d in out else m
            x = {nt: (self.drop(F.relu(self.norms[l][nt](out[nt]))) if nt in out else xin[nt]) for nt in xin}
        return self.head(x[self.entity][:seed]).squeeze(-1)

    def param_breakdown(self):
        n = lambda mods: sum(p.numel() for mod in mods if mod is not None for p in mod.parameters() if p.requires_grad)
        return dict(encoder=n([self.encoder, self.temporal]), message_passing=n([self.layers, self.norms, self.pre]), head=n([self.head]))


# %%
if os.getcwd() not in sys.path: sys.path.insert(0, os.getcwd())
import relgnn_models as RG; importlib.reload(RG)
from relgnn_models import MODEL_NAME, build_from_spec, save_bundle, load_bundle, atomic_routes
MODEL_NAME["relgnn"] = "RelGNN"
SPEC = dict(node_types=list(data.node_types), edge_types=[tuple(et) for et in data.edge_types],
            time_node_types=[nt for nt in data.node_types if "time" in data[nt]], node_cols=node_cols, col_stats=col_stats_dict, entity=entity)
def build_model(cfg): return build_from_spec(SPEC, cfg).to(device)
routes = atomic_routes(SPEC["edge_types"])
print(f"{len(routes)} atomic routes:")
display(pd.DataFrame([dict(kind=k, route=(" -> ".join([r[0], r[2]]) + f"  [{r[1]}]") if k == "single" else f"{r[0]} -> {r[2]} -> {r[4]}  [via {r[1]}, {r[3]}]") for k, r in routes]))
pc = {MODEL_NAME[c["model"]]: build_from_spec(SPEC, c).param_breakdown() for c in [CFG_BASE, CFG_RELGNN]}
pc = pd.DataFrame(pc).T; pc["total"] = pc.sum(1); print("trainable parameters:"); display(pc)

# %% [markdown]
# ## 4. Training engine (same protocol for both GNNs)
# Full training set, the **whole validation set** for early stopping (patience from the profile), AdamW with constant LR, BCE, grad-clip 1.0, best epoch restored. Logged: val/test AUC, best epoch, seconds per epoch, total time, inference time, peak VRAM, parameters. Every run saves test predictions and a checkpoint; finished runs are skipped on re-run.

# %%
rng = np.random.default_rng(1234)
N_TR = len(TI["train"].nodes[1]); TRAIN_IDX = rng.permutation(N_TR)[: min(P["n_train"], N_TR)]
def make_input(split, idx):
    t = TI[split]; idx = torch.as_tensor(np.asarray(idx))
    return dict(nodes=t.nodes[1][idx], time=t.time[idx], target=t.target[idx])
def make_loader(inp, fanout, bs, shuffle, temporal, persistent=False):
    kw = dict(num_workers=NUM_WORKERS)
    if NUM_WORKERS > 0: kw.update(prefetch_factor=4, persistent_workers=persistent)
    return NeighborLoader(data, num_neighbors=list(fanout), time_attr="time", input_nodes=(entity, inp["nodes"]), input_time=inp["time"],
                          transform=AttachTargetTransform(entity, inp["target"]), batch_size=bs, shuffle=shuffle, drop_last=shuffle,
                          temporal_strategy=temporal, pin_memory=device.type == "cuda", **kw)
_LOADERS = OrderedDict()
def get_loader(split, fanout, temporal, bs):
    key = (split, tuple(fanout), temporal, bs)
    if key not in _LOADERS:
        idx = TRAIN_IDX if split == "train" else np.arange(len(TI[split].nodes[1]))
        _LOADERS[key] = make_loader(make_input(split, idx), fanout, bs, split == "train", temporal, persistent=NUM_WORKERS > 0 and split != "test")
        while len(_LOADERS) > 6: _LOADERS.popitem(last=False)
    return _LOADERS[key]


def sanitize_batch(b):
    """Numerical columns: NaN / +-inf -> the column mean (normalises to 0, no NaN ever reaches the encoder, so no NaN gradient).
    Other float columns: NaN / inf -> 0."""
    for nt in b.node_types:
        tf = b[nt].tf
        for st, x in list(tf.feat_dict.items()):
            if torch.is_tensor(x) and x.is_floating_point():
                if st == torch_frame.stype.numerical and nt in NUM_FILL:
                    tf.feat_dict[st] = torch.where(torch.isfinite(x), x, NUM_FILL[nt].to(x.device).view(1, -1))
                else:
                    tf.feat_dict[st] = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return b
def nonfinite_grad_params(model):
    return [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]

RESULTS = {}
if os.path.exists(RES_PATH):
    for line in open(RES_PATH): r = json.loads(line); RESULTS[r["key"]] = r
    print(f"resumed {len(RESULTS)} runs")
def key_of(cfg, seed): return json.dumps({**{k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}, "seed": seed}, sort_keys=True)

@torch.no_grad()
def predict(model, loader):
    model.eval(); ps, ys = [], []
    for b in loader:
        b = sanitize_batch(b.to(device)); ps.append(model(b).float().cpu()); ys.append(b[entity].y.cpu())
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()

def train_gnn(cfg, seed):
    k = key_of(cfg, seed)
    if k in RESULTS: return RESULTS[k]
    cuda = device.type == "cuda"; fan, tmp = tuple(cfg["fanout"]), cfg["temporal"]
    set_seed(seed); model = build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    tr, va = get_loader("train", fan, tmp, cfg["bs"]), get_loader("val", fan, tmp, 2 * cfg["bs"])
    if cuda: torch.cuda.reset_peak_memory_stats()
    best, best_state, best_ep, bad, hist, t0, t_train = -1.0, None, 0, 0, [], time.time(), 0.0
    n_bad = n_batches = n_bad_grad = 0; warned = False
    for ep in range(1, P["epochs"] + 1):
        model.train(); te = time.time(); tot, n_seen = 0.0, 0
        for b in tr:
            b = sanitize_batch(b.to(device)); loss = F.binary_cross_entropy_with_logits(model(b), b[entity].y.float())
            n_batches += 1
            if not torch.isfinite(loss):
                n_bad += 1
                if n_bad > max(5, 0.02 * n_batches): raise FloatingPointError(f"non-finite loss in {n_bad}/{n_batches} batches, {cfg['model']} seed {seed} epoch {ep} -> run the diagnostic cell (section 4b)")
                continue
            opt.zero_grad(set_to_none=True); loss.backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)):
                # finite loss but non-finite gradient (the cause of "30/30 batches skipped"): zero the bad entries and still take the step
                n_bad_grad += 1
                if not warned:
                    bp = nonfinite_grad_params(model); warned = True
                    print(f"  warning: non-finite gradient in {len(bp)} parameter tensors (first: {bp[:5]}) -> repaired by zeroing; run section 4b to locate the source")
                for p_ in model.parameters():
                    if p_.grad is not None: p_.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * b[entity].batch_size; n_seen += b[entity].batch_size
        _sync(); t_train += time.time() - te
        vp, vy = predict(model, va); v = auc(vy, vp); hist.append(dict(epoch=ep, train_loss=tot / max(n_seen, 1), val_auc=v, t=time.time() - t0))
        if v > best + 1e-4: best, best_ep, bad = v, ep, 0; best_state = {kk: x.detach().cpu().clone() for kk, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= P["patience"]: break
    if n_bad: print(f"  note: {n_bad}/{n_batches} batches skipped (non-finite loss) for {cfg['model']} seed {seed}")
    if n_bad_grad: print(f"  note: {n_bad_grad}/{n_batches} batches needed a gradient repair for {cfg['model']} seed {seed}")
    model.load_state_dict({kk: x.to(device) for kk, x in best_state.items()})
    peak_train = torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0
    if cuda: torch.cuda.reset_peak_memory_stats()
    ti = time.time(); tp, ty = predict(model, get_loader("test", fan, tmp, 2 * cfg["bs"])); t_inf = time.time() - ti
    name = f"{cfg['model']}_{'-'.join(map(str, fan))}_c{cfg['channels']}_{tmp}_s{seed}"
    vp, vy = predict(model, va)                        # validation predictions of the restored best epoch
    np.savez_compressed(f"{PRED_DIR}/{name}.npz", val_p=vp, val_y=vy, test_p=tp, test_y=ty)
    torch.save(model.state_dict(), f"{CKPT_DIR}/{name}.pt")
    rec = dict(key=k, cfg=cfg, seed=seed, name=name, model=cfg["model"], val_auc=best, test_auc=auc(ty, tp), best_epoch=best_ep, epochs_run=len(hist),
               history=hist, train_sec_per_epoch=t_train / len(hist), total_min=(time.time() - t0) / 60, infer_test_s=t_inf,
               params=sum(p.numel() for p in model.parameters() if p.requires_grad), peak_train_gb=peak_train,
               peak_infer_gb=torch.cuda.max_memory_allocated() / 1e9 if cuda else 0.0)
    RESULTS[k] = rec
    with open(RES_PATH, "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"  {MODEL_NAME[cfg['model']]:20s} s={seed} | val={best:.4f} test={rec['test_auc']:.4f} ep={best_ep}/{len(hist)} {rec['train_sec_per_epoch']:.1f}s/ep params={rec['params']/1e6:.2f}M")
    del model, opt; gc.collect(); torch.cuda.empty_cache() if cuda else None
    return rec

# %% [markdown]
# ## 4b. Diagnostic: one batch, stage by stage
# Runs one training batch of RelGNN and reports the first stage that is non-finite (encoder, time encoder, each route, each layer, logits). Takes seconds; if the run ever fails with a non-finite loss, the output of this cell says where.

# %%
def diag(cfg, n=256):
    model = build_model(cfg).eval()
    inp = make_input("train", TRAIN_IDX[:n]); b = next(iter(make_loader(inp, tuple(cfg["fanout"]), n, False, cfg["temporal"]))).to(device)
    def fin(t): return bool(torch.isfinite(t).all()) if t.numel() else True
    with torch.no_grad():
        x = model.encoder(b.tf_dict); print("encoder:", {nt: ("ok" if fin(h) else f"NON-FINITE ({int((~torch.isfinite(h)).any(1).sum())}/{h.size(0)} rows)") for nt, h in x.items()})
        if model.temporal is not None:
            rel = model.temporal(b[entity].seed_time, b.time_dict, b.batch_dict); print("time encoder:", {nt: ("ok" if fin(h) else "NON-FINITE") for nt, h in rel.items()})
        y = model(b); print("logits finite:", fin(y), "| |logit| max:", float(y.abs().max()), "| loss:", float(F.binary_cross_entropy_with_logits(y, b[entity].y.float())))
    print("batch sizes:", {nt: b[nt].num_nodes for nt in b.node_types})
    # input audit (raw batch, before sanitising)
    for nt in b.node_types:
        for st, x in b[nt].tf.feat_dict.items():
            if torch.is_tensor(x) and x.is_floating_point() and not torch.isfinite(x).all():
                nb_ = (~torch.isfinite(x)); print(f"  input has non-finite values: {nt}/{st}: {int(nb_.sum())} entries, inf={int(torch.isinf(x).sum())}")
        if "time" in b[nt]: 
            t_ = b[nt].time.float(); print(f"  {nt}.time range: {float(t_.min()):.3g} .. {float(t_.max()):.3g}") if nt == entity else None
    # gradient audit: which parameters get a non-finite gradient (finite loss, NaN grad is what skipped every batch)
    for label, bb in [("raw batch", b), ("sanitised batch", sanitize_batch(b))]:
        model.train(); model.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(bb), bb[entity].y.float()); loss.backward()
        bad = nonfinite_grad_params(model); print(f"{label}: loss={float(loss):.4f} | params with non-finite grad: {len(bad)}", bad[:8])
        model.eval()
diag(CFG_RELGNN)
if RUN_BASELINE: diag(CFG_BASE)

# %% [markdown]
# ## 5. Run RelGNN and the baseline (same seeds)

# %%
for s in SEEDS:
    train_gnn(CFG_RELGNN, s)
    if RUN_BASELINE: train_gnn(CFG_BASE, s)

# %% [markdown]
# ## 6. Feature engineering with temporal joins + MLP
# 
# Every feature is computed per (trial, seed time) **using only rows dated at or before the seed time** (rows of tables without a time column are always visible, as in the graph sampler). Text columns are not used (no text model here).
# 
# | Block | Join | Features |
# |---|---|---|
# | own row | `studies` | numeric columns, one-hot of low-cardinality categoricals, days since the trial's own date |
# | children | every table with a foreign key to `studies` (designs, eligibilities, outcomes, outcome_analyses, drop_withdrawals, reported_event_totals, the bridge tables, ...) | row count, mean and max of numeric columns, counts of the most frequent values of low-cardinality categoricals, days since the latest row |
# | 2-hop popularity | bridge tables -> condition / facility / sponsor / intervention | for each linked entity: how many trials it was linked to before the seed time; mean and max per trial |
# 
# What it deliberately does **not** do (each would need careful, task-specific work and is a common source of leakage): sponsor / site "track record" (success rate of earlier trials needs those trials' labels to be known before the seed time), text features, cross-table interactions.

# %%
t_fe = time.time(); DECISIONS = []
ent_tab = db.table_dict[entity]; PK = ent_tab.pkey_col; ECOL, TCOL, YCOL = task.entity_col, task.time_col, task.target_col
def _fk_cols(t): return list((getattr(t, "fkey_col_to_pkey_table", {}) or {}).keys())
def _num_cols(t, exclude):
    return [c for c in t.df.columns if c not in exclude and pd.api.types.is_numeric_dtype(t.df[c]) and not pd.api.types.is_datetime64_any_dtype(t.df[c])]
def _cat_cols(t, exclude, max_card):
    out = {}
    for c in t.df.columns:
        if c in exclude or pd.api.types.is_numeric_dtype(t.df[c]) or pd.api.types.is_datetime64_any_dtype(t.df[c]): continue
        vc = t.df[c].astype(str).value_counts()
        if 2 <= len(vc) <= max_card: out[c] = list(vc.index[:10])
    return out
excl_ent = {PK, ent_tab.time_col, *_fk_cols(ent_tab)}
OWN_NUM, OWN_CAT = _num_cols(ent_tab, excl_ent), _cat_cols(ent_tab, excl_ent, 30)
DECISIONS.append(f"own row: {len(OWN_NUM)} numeric columns, {len(OWN_CAT)} low-cardinality categoricals one-hot (top 10 values)")
CHILDREN = [(n, fk) for n, t in db.table_dict.items() for fk, p in (getattr(t, "fkey_col_to_pkey_table", {}) or {}).items() if p == entity and n != entity]
DECISIONS.append(f"children joined on their foreign key to '{entity}': {[c for c, _ in CHILDREN]}")
CH_SPEC = {}
for n, fk in CHILDREN:
    t = db.table_dict[n]; ex = {t.pkey_col, t.time_col, *_fk_cols(t)}
    CH_SPEC[n] = dict(fk=fk, num=_num_cols(t, ex)[:15], cat=dict(list(_cat_cols(t, ex, 20).items())[:5]),
                      other_fks=[(c, p) for c, p in t.fkey_col_to_pkey_table.items() if c != fk])
DECISIONS.append("children: count, mean/max of up to 15 numeric columns, counts of the top-10 values of up to 5 categoricals, days since latest row")
DECISIONS.append("bridge tables: popularity of each linked entity before the seed time (mean, max per trial)")

def _popularity(bridge, dim_col, time_col, q_dim, q_t):
    codes, uniq = pd.factorize(bridge[dim_col])
    if time_col:
        nat = bridge[time_col].isna().to_numpy(); ts = pd.to_datetime(bridge[time_col]).values.astype("datetime64[s]").astype(np.int64)
        lo = ts[~nat].min() if (~nat).any() else 0; ts = np.where(nat, lo, ts) - lo + 1
        qt = np.clip(pd.to_datetime(q_t).values.astype("datetime64[s]").astype(np.int64) - lo + 1, 0, None)
    else:
        ts = np.ones(len(bridge), np.int64); lo = 0; qt = np.ones(len(q_dim), np.int64)
    big = int(max(ts.max(), qt.max() if len(qt) else 1)) + 2
    keys = np.sort(codes.astype(np.int64) * big + ts)
    qc = pd.Index(uniq).get_indexer(q_dim).astype(np.int64)
    hi = np.searchsorted(keys, qc * big + np.minimum(qt, big - 1), side="right"); lo_ = np.searchsorted(keys, qc * big, side="left")
    return np.where(qc >= 0, hi - lo_, 0)

def fe_build(split):
    S = tabs[split].df[[ECOL, TCOL]].rename(columns={ECOL: "_id", TCOL: "_seed_t"}).reset_index(drop=True); S["_row"] = np.arange(len(S))
    Fd = {}
    own = S.merge(ent_tab.df, left_on="_id", right_on=PK, how="left").sort_values("_row")
    for c in OWN_NUM: Fd[f"own__{c}"] = own[c].astype(float).to_numpy()
    for c, vals in OWN_CAT.items():
        s_ = own[c].astype(str)
        for v in vals: Fd[f"own__{c}=={v}"] = (s_ == v).astype(float).to_numpy()
    if ent_tab.time_col: Fd["own__days_since_own_date"] = (own["_seed_t"] - own[ent_tab.time_col]).dt.days.astype(float).to_numpy()
    ids = S["_id"].unique()
    for n, sp in CH_SPEC.items():
        t = db.table_dict[n]; df = t.df[t.df[sp["fk"]].isin(ids)]
        m = S.merge(df, left_on="_id", right_on=sp["fk"], how="inner")
        if t.time_col: m = m[m[t.time_col] <= m["_seed_t"]]
        g = m.groupby("_row"); idx = pd.RangeIndex(len(S))
        Fd[f"{n}__count"] = g.size().reindex(idx).fillna(0).to_numpy()
        for c in sp["num"]:
            a = g[c].agg(["mean", "max"]).reindex(idx)
            Fd[f"{n}__{c}__mean"], Fd[f"{n}__{c}__max"] = a["mean"].to_numpy(), a["max"].to_numpy()
        for c, vals in sp["cat"].items():
            s_ = m[c].astype(str)
            for v in vals: Fd[f"{n}__{c}=={v}__count"] = (s_ == v).groupby(m["_row"]).sum().reindex(idx).fillna(0).to_numpy()
        if t.time_col: Fd[f"{n}__days_since_last"] = (S["_seed_t"] - g[t.time_col].max().reindex(idx).to_numpy()).dt.days.astype(float).to_numpy()
        for c2, p2 in sp["other_fks"]:
            if len(m) == 0: continue
            pop = _popularity(t.df, c2, t.time_col, m[c2].to_numpy(), m["_seed_t"].to_numpy())
            pg = pd.Series(pop, index=m["_row"].to_numpy()).groupby(level=0)
            Fd[f"{n}__{p2}_popularity__mean"] = pg.mean().reindex(idx).to_numpy(); Fd[f"{n}__{p2}_popularity__max"] = pg.max().reindex(idx).to_numpy()
    X = pd.DataFrame(Fd); y = tabs[split].df[YCOL].to_numpy().astype(np.float32)
    return X, y

FE = {s: fe_build(s) for s in ["train", "val", "test"]}
Xtr = FE["train"][0]; keep = [c for c in Xtr.columns if Xtr[c].notna().any() and Xtr[c].nunique(dropna=True) > 1]
cnt_like = [c for c in keep if c.endswith("__count") or "popularity" in c or c.endswith("__max") and "count" in c]
def fe_transform(X, stats=None):
    X = X[keep].copy()
    for c in cnt_like: X[c] = np.log1p(X[c].clip(lower=0))
    if stats is None: stats = dict(med=X.median(), mu=None, sd=None)
    X = X.fillna(stats["med"])
    if stats["mu"] is None: stats["mu"], stats["sd"] = X.mean(), X.std().replace(0, 1)
    return ((X - stats["mu"]) / stats["sd"]).to_numpy(np.float32), stats
Xtr_, FE_STATS = fe_transform(FE["train"][0]); Xva_, _ = fe_transform(FE["val"][0], FE_STATS); Xte_, _ = fe_transform(FE["test"][0], FE_STATS)
ytr, yva, yte = FE["train"][1], FE["val"][1], FE["test"][1]
Xtr_, ytr = Xtr_[TRAIN_IDX], ytr[TRAIN_IDX]          # same training seeds as the GNNs
FE_INFO = dict(tables_joined=1 + len(CHILDREN), features=len(keep), build_seconds=time.time() - t_fe, decisions=len(DECISIONS))
print(f"feature table: {Xtr_.shape[0]:,} train rows x {len(keep)} features | {FE_INFO['tables_joined']} tables joined | built in {FE_INFO['build_seconds']:.0f}s")
for d in DECISIONS: print("  -", d)
print("example features:", keep[:12], "...")

# %% [markdown]
# ### MLP on the engineered features
# 2 hidden layers of 256 with ReLU, BatchNorm and dropout 0.2, AdamW (LR 1e-3, weight decay 1e-4), batch 512, early stopping on the validation AUC (patience 20 epochs). Same seeds as the GNNs; test predictions saved in the same format.

# %%
class FEMLP(nn.Module):
    def __init__(self, d, h=256, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))
    def forward(self, x): return self.net(x).squeeze(-1)
def train_mlp(seed):
    k = json.dumps(dict(model="fe_mlp", seed=seed, n_feat=len(keep), n_train=len(ytr)), sort_keys=True)
    if k in RESULTS: return RESULTS[k]
    set_seed(seed); m = FEMLP(Xtr_.shape[1]).to(device); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, Yt = torch.tensor(Xtr_, device=device), torch.tensor(ytr, device=device); Xv, Xs = torch.tensor(Xva_, device=device), torch.tensor(Xte_, device=device)
    best, best_state, best_ep, bad, t0 = -1, None, 0, 0, time.time(); g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(1, P["mlp_epochs"] + 1):
        m.train(); perm = torch.randperm(len(Yt), generator=g).to(device)
        for i in range(0, len(perm), 512):
            j = perm[i:i + 512]
            if len(j) < 2: continue
            loss = F.binary_cross_entropy_with_logits(m(Xt[j]), Yt[j]); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): v = auc(yva, m(Xv).cpu().numpy())
        if v > best + 1e-4: best, best_ep, bad, best_state = v, ep, 0, {kk: x.detach().clone() for kk, x in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 20: break
    m.load_state_dict(best_state); m.eval(); ti = time.time()
    with torch.no_grad(): vp, tp = m(Xv).cpu().numpy(), m(Xs).cpu().numpy()
    t_inf = time.time() - ti; name = f"fe_mlp_s{seed}"
    np.savez_compressed(f"{PRED_DIR}/{name}.npz", val_p=vp, val_y=yva, test_p=tp, test_y=yte); torch.save(m.state_dict(), f"{CKPT_DIR}/{name}.pt")
    rec = dict(key=k, model="fe_mlp", seed=seed, name=name, val_auc=best, test_auc=auc(yte, tp), best_epoch=best_ep, epochs_run=ep,
               train_sec_per_epoch=(time.time() - t0) / ep, total_min=(time.time() - t0) / 60 + FE_INFO["build_seconds"] / 60, infer_test_s=t_inf,
               params=sum(p.numel() for p in m.parameters()), peak_train_gb=np.nan, peak_infer_gb=np.nan, n_features=len(keep))
    RESULTS[k] = rec
    with open(RES_PATH, "a") as f: f.write(json.dumps(rec) + "\n")
    print(f"  feature-eng. MLP     s={seed} | val={best:.4f} test={rec['test_auc']:.4f} ep={best_ep}/{ep}")
    return rec
MODEL_NAME["fe_mlp"] = "Feature eng. + MLP"
for s in SEEDS: train_mlp(s)

# %% [markdown]
# ## 7. Results
# * **Per-seed table** and **mean +- sd over seeds** on the validation and test sets.
# * **Paired by seed** (RelGNN and the baseline share the seed, data, sampler settings and epochs): mean difference, its standard error over seeds, and how many seeds RelGNN won.
# * **Paired bootstrap on test** of the seed-ensembles (rank-average of each model's seeds): test-set sampling noise.
# * The validation set has fewer than 1,000 trials and the test set about 800: differences of ~0.01 AUC can be noise, so read the standard errors and intervals, not single numbers.

# %%
rows = [r for r in RESULTS.values() if r["model"] in ("relgnn", "fe_mlp") or (RUN_BASELINE and r["model"] == CFG_BASE["model"] and r.get("cfg", {}).get("model") == CFG_BASE["model"])]
R = pd.DataFrame([{k: r.get(k) for k in ["model", "seed", "val_auc", "test_auc", "best_epoch", "epochs_run", "train_sec_per_epoch", "total_min", "infer_test_s", "params", "peak_train_gb", "peak_infer_gb"]} for r in rows])
R["name"] = R.model.map(MODEL_NAME)
SUMM = R.groupby("name").agg(seeds=("seed", "size"), val_mean=("val_auc", "mean"), val_sd=("val_auc", "std"), test_mean=("test_auc", "mean"), test_sd=("test_auc", "std"),
                             params_M=("params", lambda x: x.mean() / 1e6), train_s_epoch=("train_sec_per_epoch", "mean"), total_min=("total_min", "mean"),
                             infer_test_s=("infer_test_s", "mean"), peak_train_gb=("peak_train_gb", "max")).sort_values("test_mean", ascending=False)
display(SUMM.round(4))
if OLD is not None: print(f"for reference, the baseline's earlier run (manifest): val_full {OLD.val_full_auc:.4f}, test {OLD.test_auc:.4f}")
print("paper (their settings): Hetero-GNN 0.6860 | LightGBM 0.7009 | RelGNN 0.7124")

def paired(a, b, key="test_auc"):
    A = R[R.model == a].set_index("seed")[key]; B = R[R.model == b].set_index("seed")[key]; s = A.index.intersection(B.index)
    d = (B.loc[s] - A.loc[s]); n = len(d)
    return dict(comparison=f"{MODEL_NAME[b]} - {MODEL_NAME[a]}", metric=key, seeds=n, mean_diff=d.mean(), se=d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                z=d.mean() / (d.std(ddof=1) / np.sqrt(n)) if n > 1 and d.std(ddof=1) > 0 else np.nan, wins=f"{int((d > 0).sum())}/{n}")
pairs = [(CFG_BASE["model"], "relgnn"), (CFG_BASE["model"], "fe_mlp"), ("fe_mlp", "relgnn")] if RUN_BASELINE else [("fe_mlp", "relgnn")]
PAIRED = pd.DataFrame([paired(a, b, k) for a, b in pairs for k in ["val_auc", "test_auc"]]); print("Paired by seed:"); display(PAIRED.round(4))

ENS = {}
for mname in R.model.unique():
    files = [r["name"] for r in rows if r["model"] == mname]
    preds = [np.load(f"{PRED_DIR}/{f}.npz") for f in files]
    ENS[mname] = dict(y=preds[0]["test_y"], p=np.mean([rankdata(z["test_p"]) / len(z["test_p"]) for z in preds], 0))
    print(f"{MODEL_NAME[mname]:22s} seed-ensemble test AUC = {auc(ENS[mname]['y'], ENS[mname]['p']):.4f}  ({len(files)} seeds)")
def boot(a, b, B=1000):
    y = ENS[a]["y"]; assert np.array_equal(y, ENS[b]["y"]); r_ = np.random.default_rng(0); d = []
    for _ in range(B):
        i = r_.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2: d.append(auc(y[i], ENS[b]["p"][i]) - auc(y[i], ENS[a]["p"][i]))
    d = np.array(d); return dict(comparison=f"{MODEL_NAME[b]} - {MODEL_NAME[a]} (seed-ensembles, test)", delta=d.mean(), ci_low=np.percentile(d, 2.5), ci_high=np.percentile(d, 97.5),
                                 p_b_better=(d > 0).mean())
BOOT = pd.DataFrame([boot(a, b) for a, b in pairs if a in ENS and b in ENS]); display(BOOT.round(4))

fig, axs = plt.subplots(1, 2, figsize=(13, 4))
order = SUMM.index.tolist()
for ax, key, ttl in [(axs[0], "test_auc", "test AUC per seed"), (axs[1], "val_auc", "validation AUC per seed")]:
    for i, nm in enumerate(order):
        v = R[R.name == nm][key].values; ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.08, .08, len(v)), v, alpha=.7)
        ax.errorbar(i + .25, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="D", color="k", capsize=4)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=10); ax.set_title(ttl); ax.grid(alpha=.3, axis="y")
axs[0].axhline(0.7124, ls=":", color="C2", lw=1, label="paper RelGNN"); axs[0].axhline(0.6860, ls=":", color="C0", lw=1, label="paper Hetero-GNN"); axs[0].axhline(0.7009, ls=":", color="C1", lw=1, label="paper LightGBM")
axs[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{FIG_DIR}/relgnn_vs_baselines.png", dpi=120); plt.show()

print("\nEffort of the feature-engineering route:", FE_INFO)

# %% [markdown]
# ## 8. Save the best RelGNN (and baseline) as reusable files
# Best seed by **validation** AUC (never test). RelGNN loads with `relgnn_models.load_bundle(path)` like the other models; the feature MLP is saved with its feature list and scaling statistics.

# %%
import shutil
shutil.copy(os.path.join(os.getcwd(), "relgnn_models.py"), BEST_DIR); MAN = []
for mname, cfg in [("relgnn", CFG_RELGNN)] + ([(CFG_BASE["model"], CFG_BASE)] if RUN_BASELINE else []):
    rs = [r for r in RESULTS.values() if r["model"] == mname and r.get("cfg", {}) == json.loads(json.dumps(cfg))] or [r for r in RESULTS.values() if r["model"] == mname]
    if not rs: continue
    r = max(rs, key=lambda r: r["val_auc"]); model = build_model(cfg); model.load_state_dict(torch.load(f"{CKPT_DIR}/{r['name']}.pt", map_location=device))
    path = f"{BEST_DIR}/{mname}_best.pt"; save_bundle(path, model, cfg, SPEC, dict(val_auc=r["val_auc"], test_auc=r["test_auc"]), dict(run_name=r["name"]))
    MAN.append(dict(model=mname, file=path, seed=r["seed"], val_auc=r["val_auc"], test_auc=r["test_auc"])); del model
fr = [r for r in RESULTS.values() if r["model"] == "fe_mlp"]
if fr:
    r = max(fr, key=lambda r: r["val_auc"])
    torch.save(dict(state_dict=torch.load(f"{CKPT_DIR}/{r['name']}.pt", map_location="cpu"), features=keep, count_like=cnt_like,
                    median=FE_STATS["med"].to_dict(), mean=FE_STATS["mu"].to_dict(), std=FE_STATS["sd"].to_dict(), hidden=256), f"{BEST_DIR}/fe_mlp_best.pt")
    MAN.append(dict(model="fe_mlp", file=f"{BEST_DIR}/fe_mlp_best.pt", seed=r["seed"], val_auc=r["val_auc"], test_auc=r["test_auc"]))
MAN = pd.DataFrame(MAN); MAN.to_csv(f"{BEST_DIR}/manifest.csv", index=False); display(MAN.round(4))
R.to_csv(f"{WORK}/runs_{TAG}.csv", index=False); SUMM.reset_index().to_csv(f"{WORK}/summary_{TAG}.csv", index=False)
PAIRED.to_csv(f"{WORK}/paired_{TAG}.csv", index=False); BOOT.to_csv(f"{WORK}/bootstrap_{TAG}.csv", index=False)
print("saved in", WORK, "and", BEST_DIR)

# %% [markdown]
# ## How to read this
# * **RelGNN vs baseline**: the paired-by-seed row and the bootstrap row. An improvement is credible if the paired mean difference is > 2 SE **and** the bootstrap interval excludes 0. The paper's gain on this task was about +2.6 AUC points over a hetero-GraphSAGE at RelBench's settings; with fewer than 1k test trials and different settings (fanout, channels, epochs, hashed text), a smaller or noisier gain here would not contradict the paper.
# * **Feature engineering**: compare its test AUC with both GNNs, and read its effort line (tables joined, features, decisions) next to the list of things it deliberately left out. If it matches or beats the GNNs, that is a real finding on this task (RelBench's own LightGBM baseline beats its GNN here), not a failure of the experiment.
# * **Cost**: seconds per epoch, total minutes and peak VRAM in the summary table; the feature route's total includes the time to build the features.
# 
# **Limitations:** no tuning for any model (by design); RelGNN reuses the baseline's LR and sampler; text is hashed (16 dims) for the GNNs and unused by the feature MLP; small validation/test sets.
