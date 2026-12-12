# %% [markdown]
# # Relational GNNs on `rel-stack` / `user-engagement`, v4: seeded sweeps, depth, residuals, count mechanism
# 
# **Task:** predict whether a user votes, posts or comments in the next 91 days (binary, ROC-AUC) on a heterogeneous graph of 7 node types / ~4.2M nodes.
# **Models:** one shared relational GNN with three message-passing operators: **GraphSAGE (sum aggregation)**, **GATv2 (attention)**, **HGT (Heterogeneous Graph Transformer)**, plus the **no-graph MLP** as the reference.
# 
# ## What changed from v3, and why (based on the v2/v3 `fast` run)
# | Observation in the previous run | Change in v4 |
# |---|---|
# | Almost every hyper-parameter effect was the size of seed noise (sigma ~0.0016), and single-seed z-scores used sigma instead of sqrt(2)*sigma | The six OFAT sweeps (**depth, fanout, shape, temporal, time encoding, channels**) run with **3 seeds**; every comparison uses the correct standard error, sigma*sqrt(1/n_a + 1/n_b); each table reports how many comparisons were made. |
# | The per-model "selected config" was picked by noise (e.g. GraphSAGE-sum moved to 128 channels on a tie), which confounded the architecture comparison | **No selection stage.** All architectures are compared at one **matched reference config**, with each model's own learning rate. The reference runs are the finals (3 seeds, full validation + test, checkpoints). |
# | 11 runs hit the 6-epoch cap while still improving, mostly HGT and the MLP | **8 epochs** (patience 2, same data split, same batch size). |
# | Residual connections did not help at 2 layers and hurt GraphSAGE-sum | Residuals compared as **none vs post-norm vs pre-norm** (3 seeds at 2 layers), plus **pre-norm and pre-norm + jumping knowledge at 6 layers**. |
# | GraphSAGE-sum beat GAT and HGT by small margins; the suspected reason is that only a sum can see neighbour counts | **Count-mechanism test**: GAT/HGT (and GraphSAGE-sum as a control) get the sampled per-relation neighbour count as an input feature. **Self-weight analysis**: how much each model uses its self term vs its messages, and whether message size tracks the neighbour count. |
# | One hop carried almost all the signal; train positive rate 5.0% vs 2.7-2.8% in val/test | **One-hop test** (1 layer with fanout 64 vs 2 layers with (64, 8)), **training-window test** (train only on 2017-2020), **capacity at 150k training users** (reference vs 3 layers). |
# | LR sweep was flat within ~1 sigma | Learning rates are **fixed from the previous sweep** (GraphSAGE-sum 3e-3, GATv2 3e-3, HGT 1e-3); `RUN_LR_SWEEP = True` re-runs it (+~30 min). |
# | The timing probe crashed and gave nonsense cost multipliers | Probe removed; the runtime estimate uses per-epoch timings measured in the previous run. |
# 
# ## Experiments and seeds
# | Block | What | Seeds |
# |---|---|---|
# | 1 | Matched reference (2 layers, fanout (16, 8), 64 channels, uniform sampling, time encoder on, no residual) for 3 models + MLP: these are the finals | 3 |
# | 2a | OFAT sweeps: depth L0-L3, fanout (4,2) (8,4) (16,8) (32,16), shape (32,4), temporal `last`, time encoder off, channels 128 | 3 |
# | 2b | Depth 4 and 6 layers (val AUC vs depth curve continues from block 2a) | 1 (expensive) |
# | 2c | Residuals: post-norm and pre-norm at 2 layers; pre-norm and pre-norm + JK at 6 layers | 3 at 2 layers, 1 at 6 layers |
# | 2d | Count mechanism: + sampled-degree features, all 3 models | 3 |
# | 3a | One hop enough? 1 layer fanout 64, 2 layers fanout (64, 8) | 1 |
# | 3b | Training window 2017-2020 (same 60k size) | 1 |
# | 3c | Capacity at 150k training users: reference, 3 layers, MLP | 1 |
# 
# Block 3 is optional (`RUN` toggles) and runs last, so the core results finish first. Everything is resumable: finished runs are stored in `results_v4_<profile>.jsonl`.
# 
# ## Hypotheses (written before running)
# * **Q1 sweeps:** with 3 seeds, fanout >= (8,4), shape, temporal strategy and channels are all within 2 SE of the reference; fanout (4,2) is slightly worse; removing the time encoder is much worse.
# * **Q2 depth:** 1 hop carries almost all the signal; L2 adds little; L3, L4 and L6 add nothing (the user's hypothesis: no gain past 3 layers).
# * **Q3 residuals:** at 2 layers none ~ post ~ pre (nothing to fix); at 6 layers pre-norm (and JK) recovers the shallow AUC but does not beat it.
# * **Q4 count mechanism:** degree features close most of GAT's and HGT's gap to GraphSAGE-sum; if GraphSAGE-sum also improves, the per-node LayerNorm was hiding counts even from sum.
# * **Q5 self-weight:** GraphSAGE-sum's message size grows with the neighbour count (Spearman > 0.5), GAT's and HGT's does not (~0); attention models lean more on the self path.
# * **Q6 one hop:** 2 layers (64, 8) - 1 layer (64) < 2 SE.
# * **Q7 training window:** training on 2017-2020 (positive rate closer to val/test) helps full-validation/test AUC a little.
# * **Q8 capacity:** at 150k users the reference gains ~0.003; 3 layers still do not beat 2.
# 
# ## How to run on Kaggle
# 1. GPU on (T4), Internet on. `PROFILE = "smoke"` first (a few minutes), then `PROFILE = "fast"`.
# 2. Read the runtime estimate (Section 6). If TOTAL > ~10.5 h, switch off `RUN["capacity"]` first (~1 h), then `RUN["jk"]`.
# 3. Re-running top to bottom resumes; finished runs are skipped.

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
import os, gc, json, time, zlib, warnings, random, shutil, sys, importlib
from collections import OrderedDict
from itertools import combinations
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")
try:
    import psutil
except ImportError:
    psutil = None

import relbench
from relbench.modeling.graph import make_pkey_fkey_graph, get_node_train_table_input, AttachTargetTransform
from relbench.modeling.nn import HeteroEncoder, HeteroTemporalEncoder
from relbench.modeling.utils import get_stype_proposal
from torch_frame.config.text_embedder import TextEmbedderConfig
import torch_geometric
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv, GATv2Conv, LayerNorm
from torch_geometric.utils import trim_to_layer, scatter

try:
    from torch_geometric.typing import WITH_PYG_LIB, WITH_TORCH_SPARSE
    assert WITH_PYG_LIB or WITH_TORCH_SPARSE, "Temporal NeighborLoader needs pyg-lib: re-run the install cell."
except ImportError:
    pass

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| pyg", torch_geometric.__version__, "| relbench", getattr(relbench, "__version__", "?"), "|", device,
      torch.cuda.get_device_name(0) if device.type == "cuda" else "")

# ------------------------------------------------------------------ budget profiles
PROFILE = "fast"      # <-- "smoke" | "fast" | "standard" | "thorough"   (start with smoke!)
PROFILES = {
    #            seeds/run   val subset  epochs patience batch  analysis-seeds  final seeds  cap on full val/test eval  mini-sweeps
    "smoke":    dict(n_train=3_000,   n_val=2_000,  epochs=2,  patience=2, bs=128, n_ana=1_000,  final_seeds=1, eval_cap=3_000, mini=True),
    "fast":     dict(n_train=60_000,  n_val=20_000, epochs=8,  patience=2, bs=256, n_ana=8_000,  final_seeds=3, eval_cap=None,  mini=False),
    "standard": dict(n_train=150_000, n_val=30_000, epochs=8,  patience=3, bs=256, n_ana=10_000, final_seeds=3, eval_cap=None,  mini=False),
    "thorough": dict(n_train=300_000, n_val=40_000, epochs=10, patience=3, bs=256, n_ana=15_000, final_seeds=3, eval_cap=None,  mini=False),
}
P = PROFILES[PROFILE]
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
RES_PATH = f"{WORK}/results_v4_{PROFILE}.jsonl"          # v2: new file, v1 results are not mixed in (configs and logged fields changed)
PRED_DIR = f"{WORK}/preds_v4_{PROFILE}";  CKPT_DIR = f"{WORK}/ckpt_v4_{PROFILE}";  FIG_DIR = f"{WORK}/figs_v4_{PROFILE}"
BEST_DIR = f"{WORK}/best_models_v4_{PROFILE}"
CACHE_DIR = f"{WORK}/rel-stack_cache"
for d in (PRED_DIR, CKPT_DIR, FIG_DIR, CACHE_DIR, BEST_DIR): os.makedirs(d, exist_ok=True)
NUM_WORKERS = min(3, max(1, (os.cpu_count() or 4) - 1))
print(f"profile={PROFILE}  workers={NUM_WORKERS}  results -> {RES_PATH}")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def rss_gb():
    return psutil.Process().memory_info().rss / 1e9 if psutil is not None else float("nan")

# %% [markdown]
# ## 1. Data and graph construction
# 
# Row -> node, table -> node type, foreign key -> edge (both directions), column -> feature (via PyTorch Frame).
# Two practical choices worth knowing:
# * **Text columns use a cheap hashed bag-of-words embedder** (8 dims, first 64 tokens) instead of GloVe. This keeps graph construction on Kaggle to minutes and avoids a big download. The cost: text carries little semantic signal here. Any conclusion about *text* is out of scope; conclusions about *structure/time* are unaffected because all models share it.
# * **Test labels** are masked by default in RelBench (`mask_input_cols=True` for test). We request them unmasked for local evaluation, and only ever touch them for the final configs.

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
dataset = relbench.load_dataset("rel-stack")
task = dataset.load_task("user-engagement")
db = task.get_db()          # already restricted to rows <= test timestamp (no future leakage)
data, col_stats_dict = make_pkey_fkey_graph(
    db, get_stype_proposal(db),
    text_embedder_cfg=TextEmbedderConfig(text_embedder=HashTextEmbedder(8), batch_size=256),
    cache_dir=CACHE_DIR,
)
entity = task.entity_table
node_cols = {nt: data[nt].tf.col_names_dict for nt in data.node_types}
print(f"graph built in {time.time()-t0:.0f}s | entity={entity} | {sum(data[nt].num_nodes for nt in data.node_types):,} nodes | {len(data.edge_types)} edge types")
display(pd.DataFrame({nt: dict(nodes=data[nt].num_nodes, feat_cols=sum(len(v) for v in node_cols[nt].values())) for nt in data.node_types}).T)

tabs = {"train": task.get_table("train"), "val": task.get_table("val"), "test": task.get_table("test", mask_input_cols=False)}
TI = {s: get_node_train_table_input(tabs[s], task) for s in tabs}
assert all(TI[s].target is not None for s in TI), "labels missing"
print({s: len(TI[s].nodes[1]) for s in TI})

# %% [markdown]
# ### 1a. Diagnostics: what does the *label* and the *neighbourhood* look like?
# These two views decide how we read the later results: (i) is the task stationary over time (affects how well training generalises to the future test window), (ii) how heavy-tailed are degrees (decides what fanout can possibly do).

# %%
# ---- (i) label rate and seed volume over time, per split
g = pd.concat([tabs[s].df.groupby(tabs[s].time_col)[task.target_col].agg(rate="mean", n="size").reset_index().assign(split=s) for s in tabs])
summ = pd.DataFrame({s: dict(rows=len(tabs[s].df), positive_rate=tabs[s].df[task.target_col].mean(),
                             n_timestamps=tabs[s].df[tabs[s].time_col].nunique(),
                             start=tabs[s].df[tabs[s].time_col].min(), end=tabs[s].df[tabs[s].time_col].max()) for s in tabs}).T
display(summ)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
for s, c in zip(["train", "val", "test"], ["C0", "C1", "C3"]):
    d = g[g.split == s]; ax[0].plot(d[tabs[s].time_col], d.rate, "o-", ms=3, color=c, label=s); ax[1].plot(d[tabs[s].time_col], d.n, "o-", ms=3, color=c, label=s)
ax[0].set_title("positive rate per seed timestamp"); ax[1].set_title("# seeds per timestamp"); ax[0].legend(); fig.autofmt_xdate(); plt.tight_layout(); plt.show()

# ---- (ii) temporal degree of seed users along every FK that points *into* users
node_time = {nt: data[nt].time.numpy() for nt in data.node_types if "time" in data[nt]}
def rel_of(et):
    """Relation name shared by the forward and reverse edge type of one foreign key, e.g. 'votes.PostId'."""
    s, r, d = et
    if r.startswith("rev_f2p_"): return f"{d}.{r[len('rev_f2p_'):]}"
    if r.startswith("f2p_"):     return f"{s}.{r[len('f2p_'):]}"
    return r
in_ets = [et for et in data.edge_types if et[2] == entity]
def build_csr(et):
    ei = data[et].edge_index.numpy(); n_dst = data[et[2]].num_nodes
    order = np.argsort(ei[1], kind="stable"); indptr = np.zeros(n_dst + 1, dtype=np.int64)
    np.cumsum(np.bincount(ei[1], minlength=n_dst), out=indptr[1:])
    return indptr, ei[0][order]
CSR = {et: build_csr(et) for et in in_ets}
def temporal_deg(et, ids, ts, window=None):
    """# neighbours of each (node, seed_time) along et with event time <= seed_time (and > seed_time-window if given)."""
    indptr, col = CSR[et]; st = indptr[ids]; cnt = indptr[ids + 1] - st; total = int(cnt.sum())
    if total == 0: return np.zeros(len(ids), dtype=np.int64)
    pos = np.repeat(np.arange(len(ids)), cnt)
    idx = np.repeat(st, cnt) + np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    nt_ = node_time[et[0]][col[idx]]; ok = nt_ <= ts[pos]
    if window is not None: ok &= nt_ > ts[pos] - window
    return np.bincount(pos[ok], minlength=len(ids))

_r = np.random.default_rng(0); vi = _r.choice(len(TI["val"].nodes[1]), min(30_000, len(TI["val"].nodes[1])), replace=False)
vid, vts = TI["val"].nodes[1].numpy()[vi], TI["val"].time.numpy()[vi]
D = pd.DataFrame({rel_of(et): temporal_deg(et, vid, vts) for et in in_ets})
KS = [4, 8, 16, 32, 64]
print("Temporal degree of val seeds per relation (events before the seed time):")
display(pd.DataFrame({"mean": D.mean(), "p50": D.median(), "p90": D.quantile(.9), "p99": D.quantile(.99), "max": D.max(), "% zero": 100 * (D == 0).mean()}).round(1))
print("% of seeds whose neighbourhood is TRUNCATED by fanout k (degree > k), per relation. This is the share of users a fanout can 'hurt':")
tr_tab = pd.DataFrame({k: (D > k).mean() * 100 for k in KS}).T; tr_tab.index.name = "k"; display(tr_tab.round(1))

# %% [markdown]
# ## 2. Fixed data subsets and loaders
# 
# * **Train subset:** a fixed random subset of the 1.36M training seeds (nested prefixes of one permutation, so a learning curve later is clean). Seeds are drawn uniformly over all train timestamps, so the temporal mix is preserved.
# * **Validation subset:** fixed random subset used for *all* model selection and early stopping, identical across runs, so differences are paired.
# * **Full val / test:** only evaluated for the final configs.
# * Neighbour sampling is **temporal** (`time_attr`): a seed at time *t* can only see rows with time <= *t*. Strategy is `uniform` or `last` (most recent k), which is one of the factors we study.
# * Loaders are cached (LRU) so consecutive runs with the same fanout reuse sampler workers (graph-store construction is a noticeable fixed cost).

# %%
rng = np.random.default_rng(1234)
N_TR, N_VA, N_TE = (len(TI[s].nodes[1]) for s in ["train", "val", "test"])
perm_train = rng.permutation(N_TR)
P["n_train"] = min(P["n_train"], N_TR)
val_idx = np.sort(rng.choice(N_VA, min(P["n_val"], N_VA), replace=False))
cap = P["eval_cap"]
VALFULL_IDX = np.arange(N_VA) if cap is None else np.sort(rng.choice(N_VA, min(cap, N_VA), replace=False))
TEST_IDX    = np.arange(N_TE) if cap is None else np.sort(rng.choice(N_TE, min(cap, N_TE), replace=False))
ana_idx = np.sort(rng.choice(val_idx, min(P["n_ana"], len(val_idx)), replace=False))   # fixed seeds for knock-out / attention / self-weight analyses
TRAIN_T, TRAIN_Y = TI["train"].time.numpy(), TI["train"].target.numpy()

def train_ids(n_train, train_from=None):
    """First n_train seeds of the fixed permutation, optionally restricted to seed times >= train_from (same size, other period)."""
    idx = perm_train
    if train_from is not None:
        idx = idx[TRAIN_T[idx] >= pd.Timestamp(train_from).value // 10**9]
    return idx[: min(n_train, len(idx))]
print(f"train subset={P['n_train']:,}  val subset={len(val_idx):,}  full-val eval={len(VALFULL_IDX):,}  test eval={len(TEST_IDX):,}  analysis seeds={len(ana_idx):,}")

def make_input(split, idx):
    t = TI[split]; idx = torch.as_tensor(np.asarray(idx))
    return dict(nodes=t.nodes[1][idx], time=t.time[idx], target=t.target[idx])

def make_loader(inp, fanout, bs, shuffle, temporal, persistent=False, pin=None):
    nf = list(fanout) if len(fanout) else [1]          # L=0 (no-graph MLP): trivial 1-hop loader, model ignores edges
    kw = dict(num_workers=NUM_WORKERS)
    if NUM_WORKERS > 0: kw.update(prefetch_factor=4, persistent_workers=persistent)
    return NeighborLoader(data, num_neighbors=nf, time_attr="time", input_nodes=(entity, inp["nodes"]), input_time=inp["time"],
                          transform=AttachTargetTransform(entity, inp["target"]), batch_size=bs, shuffle=shuffle, drop_last=shuffle,
                          temporal_strategy=temporal, pin_memory=(device.type == "cuda") if pin is None else pin, **kw)

_LOADERS = OrderedDict()
def get_loader(kind, fanout, temporal, bs, n_train=None, train_from=None):
    key = (kind, (n_train, train_from) if kind == "train" else None, tuple(fanout), temporal, bs)
    if key in _LOADERS:
        _LOADERS.move_to_end(key); return _LOADERS[key]
    inp = {"train": lambda: make_input("train", train_ids(n_train, train_from)), "val": lambda: make_input("val", val_idx),
           "val_full": lambda: make_input("val", VALFULL_IDX), "test": lambda: make_input("test", TEST_IDX)}[kind]()
    _LOADERS[key] = make_loader(inp, fanout, bs, shuffle=(kind == "train"), temporal=temporal, persistent=NUM_WORKERS > 0 and kind in ("train", "val"))
    while len(_LOADERS) > 4: _LOADERS.popitem(last=False)
    return _LOADERS[key]
def flush_loaders():
    _LOADERS.clear(); gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()

# %% [markdown]
# ## 3. One relational GNN, three aggregators, plus the v4 options
# 
# ```
# x_v  = Encoder_type(v)(row features) + TimeEnc_type(v)(seed_time - row_time)  [+ DegEnc_type(v)(log(1 + sampled in-degree per relation))]
# layer (post-norm, default):  h_v = Dropout(ReLU(LayerNorm( W_self x_v + m_v )))
# layer (pre-norm):            h_v = Dropout(ReLU( W_self x~_v + m~_v )),  x~ = LayerNorm(x)  (messages computed from x~)
# m_v  = sum over relations r of AGG_r({x_u : u in N_r(v)})   (GraphSAGE-sum, GATv2)   or   HGT(all relations jointly)
# x_v <- h_v (no residual) | x_v + h_v (post-norm or pre-norm residual)
# z    = x_seed after the last layer | max over layers (jumping knowledge);  pre-norm adds a final LayerNorm on z
# logit = MLP(z)
# ```
# * **GraphSAGE (sum)** is PyG `SAGEConv(aggr="sum")`; together with the shared self term `W_self x_v` it is exactly GraphSAGE's update with a sum. **GATv2** attends within each relation; **HGT** follows Hu et al. (2020) Eq. 1-4 with one softmax across all relations, without its built-in gated skip.
# * **Pre-norm residual** (Xiong et al., 2020; "res+" in DeeperGCN, Li et al., 2020): normalise *before* message passing, add the un-normalised branch to the stream, final LayerNorm before the head. This keeps the residual stream on one scale.
# * **Jumping knowledge** (Xu et al., 2018): the head sees the element-wise max of the seed's representation after every layer, so a deep model can fall back on shallow representations.
# * **Degree features** (`deg_feat=True`): for every node, the number of *sampled* neighbours per incoming relation (capped by the fanout, i.e. exactly the count information GraphSAGE-sum can see), log(1 + count), projected to the hidden size and added to the input. Equalises count information across aggregators.
# * **Probes for the self-weight analysis:** `probe=[]` records, per layer, the self term `W_self x_v`, each relation's message and the sampled in-degree; putting `SELF` in `skip` zeroes the self term in every layer.
# * The code is written to **`relgnn_models.py`**; saved bundles rebuild with `load_bundle(path)`. Bundles from v3 still load (old `res=True` = post-norm).

# %%
# %%writefile relgnn_models.py
"""Relational GNN models for RelBench (rel-stack study, v4).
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

# %%
if os.getcwd() not in sys.path: sys.path.insert(0, os.getcwd())
import relgnn_models as RG; importlib.reload(RG)
from relgnn_models import MODEL_NAME, HEADS, SELF, EKEY, rel_of, res_mode, RelModel, build_from_spec, save_bundle, load_bundle

MODELS = ["sum", "gat", "hgt"]          # GraphSAGE (sum), GATv2, HGT; "mlp" = the L=0 no-graph baseline
COLOR = {"mlp": "0.45", **{m: f"C{i}" for i, m in enumerate(MODELS)}}
SPEC = dict(node_types=list(data.node_types), edge_types=[tuple(et) for et in data.edge_types],
            time_node_types=[nt for nt in data.node_types if "time" in data[nt]],
            node_cols=node_cols, col_stats=col_stats_dict, entity=entity)
def build_model(cfg):
    return build_from_spec(SPEC, cfg).to(device)

RELS = sorted({rel_of(et) for et in data.edge_types})
print("relations (FK, both directions):", RELS)
_pc = {MODEL_NAME[m]: build_from_spec(SPEC, dict(model=m, fanout=(16, 8), channels=64, dropout=0.1, time_enc=True)).param_breakdown() for m in MODELS}
_pc["no-graph MLP (L=0)"] = build_from_spec(SPEC, dict(model="mlp", fanout=(), channels=64, dropout=0.1, time_enc=True)).param_breakdown()
_pc = pd.DataFrame(_pc).T; _pc["total"] = _pc.sum(1); _pc["% in shared encoder"] = 100 * _pc.encoder / _pc.total
print("Trainable parameters at the reference config (2 layers, 64 channels):"); display(_pc.round(1))

# %% [markdown]
# ## 4. Experiment engine
# 
# * A **config** is a plain dict; its JSON form is the cache key, so finished runs are never repeated (resumable).
# * A **final** run (`final=True`) is an ordinary run plus full-validation and test evaluation, predictions and a checkpoint. When a non-final config is looked up and its final twin exists, the final run is used (it contains everything the non-final one would).
# * Each run: AdamW, constant LR, BCE loss, grad-clip 1.0, early stopping on **validation-subset AUC** (patience 2, at most 8 epochs); best epoch restored.
# * Cost logging per run: trainable parameters (encoder / message passing / head), seconds per epoch split into sampler wait / compute / evaluation, total time, time to best epoch, throughput, peak VRAM, RAM; for final runs also end-to-end inference latency and peak inference VRAM.
# * On CUDA OOM the batch size is halved (up to 2x) and the effective batch size is recorded.

# %%
REF = dict(model="sum", fanout=(16, 8), channels=64, lr=1e-3, temporal="uniform", time_enc=True, dropout=0.1, wd=1e-5,
           res=False, jk=False, deg_feat=False, train_from=None, seed=0, n_train=P["n_train"], bs=P["bs"], final=False)
BEST_LR = {}
def cfg_of(model, **kw):
    c = dict(REF); c["model"] = model; c["lr"] = BEST_LR.get(model, REF["lr"]); c.update(kw); return c
def cfg_key(c):
    return json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}, sort_keys=True)
fan_str = lambda f: "L0" if len(f) == 0 else "-".join(map(str, f))
lvl_str = lambda l: fan_str(l) if isinstance(l, (tuple, list)) else str(l)
def variant_of(c):
    parts = []
    if res_mode(c.get("res")) != "none": parts.append(f"res-{res_mode(c.get('res'))}")
    if c.get("jk"): parts.append("jk")
    if c.get("deg_feat"): parts.append("deg")
    if c.get("train_from"): parts.append(f"from{str(c['train_from'])[:4]}")
    if c.get("n_train") != P["n_train"]: parts.append(f"n{c['n_train'] // 1000}k")
    return "+".join(parts) if parts else "base"
def run_name(cfg):
    v = variant_of(cfg)
    return f"{cfg['model']}_{fan_str(cfg['fanout'])}_c{cfg['channels']}_{cfg['temporal']}_te{int(cfg['time_enc'])}{'' if v == 'base' else '_' + v}_s{cfg['seed']}"

RESULTS = {}
if os.path.exists(RES_PATH):
    for line in open(RES_PATH):
        r = json.loads(line); RESULTS[r["key"]] = r
    print(f"resumed {len(RESULTS)} finished runs from {RES_PATH}")
def get(c):
    if not c.get("final"):
        r = RESULTS.get(cfg_key(dict(c, final=True)))
        if r is not None and "error" not in r: return r
    return RESULTS.get(cfg_key(c))
def ok(c):
    r = get(c); return r if (r is not None and "error" not in r) else None
def _g(r, k):
    v = r.get(k) if r is not None else None
    return np.nan if v is None else v

def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
def _sync():
    if device.type == "cuda": torch.cuda.synchronize()

@torch.no_grad()
def predict(model, loader, skip=frozenset(), batches=None):
    model.eval(); ps, ys = [], []
    for b in (batches if batches is not None else loader):
        b = b.to(device); ps.append(model(b, skip=skip).float().cpu()); ys.append(b[entity].y.cpu())
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()

def _train_once(cfg, bs, save_extra):
    fanout, temporal = tuple(cfg["fanout"]), cfg["temporal"]
    cuda = device.type == "cuda"
    set_seed(cfg["seed"])
    model = build_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    tids = train_ids(cfg["n_train"], cfg.get("train_from"))
    tr = get_loader("train", fanout, temporal, bs, n_train=cfg["n_train"], train_from=cfg.get("train_from")); va = get_loader("val", fanout, temporal, 2 * bs)
    if cuda: torch.cuda.reset_peak_memory_stats()
    best, best_state, best_ep, bad, hist = -1.0, None, 0, 0, []
    S = dict(nodes=0, edges=0, seeds=0, wait=0.0, train_t=0.0, eval_t=0.0)
    t_start = time.time()
    for ep in range(1, P["epochs"] + 1):
        model.train(); t_ep = time.time(); tot = torch.zeros((), device=device); n_seen = 0
        it = iter(tr); tw = time.time()
        while True:
            try: batch = next(it)
            except StopIteration: break
            S["wait"] += time.time() - tw
            batch = batch.to(device, non_blocking=True)
            S["nodes"] += batch.num_nodes; S["edges"] += batch.num_edges
            n = batch[entity].batch_size; S["seeds"] += n
            loss = F.binary_cross_entropy_with_logits(model(batch), batch[entity].y.float())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss (epoch {ep}, {run_name(cfg)})")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.detach() * n; n_seen += n; tw = time.time()
        _sync()
        S["train_t"] += time.time() - t_ep
        t_ev = time.time(); vp, vy = predict(model, va); S["eval_t"] += time.time() - t_ev; v = auc(vy, vp)
        hist.append(dict(epoch=ep, train_loss=float(tot / max(n_seen, 1)), val_auc=v, t=time.time() - t_start))
        if v > best + 1e-4: best, best_ep, bad = v, ep, 0; best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= P["patience"]: break
    model.load_state_dict({k: x.to(device) for k, x in best_state.items()})
    E = len(hist); hb = hist[best_ep - 1]; pb = model.param_breakdown(); sec_total = time.time() - t_start
    rec = dict(val_auc=best, best_epoch=best_ep, epochs_run=E, hit_cap=bool(E == P["epochs"] and best_ep > E - P["patience"]), history=hist,
               params=sum(p.numel() for p in model.parameters()), params_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
               params_enc=pb["encoder"], params_mp=pb["message_passing"], params_head=pb["head"],
               n_train_eff=int(len(tids)), train_pos_rate=float(TRAIN_Y[tids].mean()),
               sec_total=sec_total, sec_per_epoch=sec_total / E, train_sec_per_epoch=S["train_t"] / E, eval_sec_per_epoch=S["eval_t"] / E,
               sampler_sec_per_epoch=S["wait"] / E, sec_to_best=hb["t"], train_loss_best=hb["train_loss"],
               seeds_per_sec_train=S["seeds"] / max(S["train_t"], 1e-9), wait_frac=S["wait"] / max(S["train_t"], 1e-9),
               nodes_per_seed=S["nodes"] / max(S["seeds"], 1), edges_per_seed=S["edges"] / max(S["seeds"], 1),
               peak_gb=(torch.cuda.max_memory_allocated() / 1e9) if cuda else 0.0,
               peak_reserved_gb=(torch.cuda.max_memory_reserved() / 1e9) if cuda else 0.0, rss_gb=rss_gb(), bs_eff=bs)
    if save_extra:                                    # final runs: full val + test, latency, predictions and checkpoint
        name = run_name(cfg)
        vf, tf_ = get_loader("val_full", fanout, temporal, 2 * bs), get_loader("test", fanout, temporal, 2 * bs)
        _sync()
        if cuda: torch.cuda.reset_peak_memory_stats()
        t0 = time.time(); vfp, vfy = predict(model, vf); t_vf = time.time() - t0
        t0 = time.time(); tp, ty = predict(model, tf_); t_te = time.time() - t0
        rec.update(val_full_auc=auc(vfy, vfp), test_auc=auc(ty, tp), infer_sec_val_full=t_vf, infer_sec_test=t_te,
                   infer_ms_per_1k=1e6 * t_te / max(len(ty), 1), infer_peak_gb=(torch.cuda.max_memory_allocated() / 1e9) if cuda else 0.0)
        np.savez_compressed(f"{PRED_DIR}/{name}.npz", val_p=vfp, val_y=vfy, test_p=tp, test_y=ty)
        torch.save(model.state_dict(), f"{CKPT_DIR}/{name}.pt"); rec["name"] = name
    del model, opt
    return rec

def run(cfg, save_extra=False, verbose=True):
    k = cfg_key(cfg)
    if k in RESULTS: return RESULTS[k]
    if not cfg.get("final") and ok(cfg): return ok(cfg)          # the final twin already contains this run
    bs, rec = cfg["bs"], None
    for attempt in range(3):
        try:
            rec = _train_once(cfg, bs, save_extra); break
        except Exception as e:
            if "out of memory" in str(e).lower() or e.__class__.__name__ == "OutOfMemoryError":
                flush_loaders(); bs //= 2; print(f"   OOM -> retry with bs={bs}")
                if bs < 16: rec = dict(error="OOM"); break
            else: raise
    if rec is None: rec = dict(error="OOM")
    rec.update(key=k, cfg=json.loads(k)); RESULTS[k] = rec
    with open(RES_PATH, "a") as f: f.write(json.dumps(rec) + "\n")
    if verbose:
        if "error" in rec: print(f"  {cfg['model']:4s} {fan_str(cfg['fanout']):8s} ERROR {rec['error']}")
        else: print(f"  {cfg['model']:4s} L={len(cfg['fanout'])} fan={fan_str(cfg['fanout']):13s} c={cfg['channels']:<3d} {cfg['temporal']:7s} te={int(cfg['time_enc'])} {variant_of(cfg):14s} s={cfg['seed']} | "
                   f"val={rec['val_auc']:.4f} ep={rec['best_epoch']}/{rec['epochs_run']}{' CAP' if rec['hit_cap'] else ''} train={rec['train_sec_per_epoch']:.0f}s/ep "
                   f"nodes/seed={rec['nodes_per_seed']:.0f} gpu={rec['peak_gb']:.2f}GB" + (f" | test={rec['test_auc']:.4f}" if "test_auc" in rec else ""))
    if "error" in rec: flush_loaders()
    gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()
    return rec

COST_COLS = ["params_trainable", "params_enc", "params_mp", "train_sec_per_epoch", "eval_sec_per_epoch", "sampler_sec_per_epoch", "sec_total",
             "sec_to_best", "train_loss_best", "seeds_per_sec_train", "peak_reserved_gb", "rss_gb", "infer_sec_test", "infer_ms_per_1k", "infer_peak_gb", "hit_cap"]
def results_df(final=False):
    rows = []
    for r in RESULTS.values():
        if "error" in r or bool(r["cfg"]["final"]) != final: continue
        c = r["cfg"]; rows.append({**{k: c[k] for k in ["model", "channels", "lr", "temporal", "time_enc", "seed", "n_train"]},
              "res": res_mode(c.get("res")), "jk": bool(c.get("jk")), "deg_feat": bool(c.get("deg_feat")), "train_from": c.get("train_from"), "variant": variant_of(c),
              "L": len(c["fanout"]), "fanout": fan_str(c["fanout"]), **{k: r[k] for k in ["val_auc", "best_epoch", "epochs_run", "sec_per_epoch", "wait_frac", "nodes_per_seed", "edges_per_seed", "peak_gb", "params", "bs_eff"]},
              **{k: r.get(k) for k in COST_COLS}, **{k: r[k] for k in ["val_full_auc", "test_auc"] if k in r}})
    return pd.DataFrame(rows)

# %% [markdown]
# ## 5. Empirical receptive field (what each extra layer reaches)
# 
# Average sampled nodes per seed, by node type and hop, for the deepest sampler used (6 layers, fanout (16, 8, 4, 4, 4, 4)). Read it next to the depth results: how much new material does each hop add? (The runtime probe of v3 was removed; the estimate in Section 6 uses timings measured in the previous run.)

# %%
RF_FAN = (16, 8, 4, 4, 4, 4)
_inp = make_input("val", val_idx[:2048]); _ld = make_loader(_inp, RF_FAN, 256, False, "uniform", pin=False)
acc, nb, ns_ = {}, 0, 0
for b in _ld:
    ns_ += int(b[entity].batch_size)
    for nt, c in b.num_sampled_nodes_dict.items():
        acc.setdefault(nt, np.zeros(len(c))); acc[nt] += np.array(c, dtype=float)
    nb += 1
    if nb >= 6: break
rf = pd.DataFrame({nt: v / ns_ for nt, v in acc.items()}).T; rf.columns = [f"hop {i}" for i in range(rf.shape[1])]
rf.loc["TOTAL"] = rf.sum(); rf["cumulative (all hops)"] = rf.sum(1)
print(f"avg sampled nodes per seed, by node type and hop (hop 0 = the seed itself), fanout {RF_FAN}, uniform:"); display(rf.round(1))
_tot = rf.loc["TOTAL"].iloc[:-1].values; print("cumulative receptive field after L hops:", {f"L{i}": round(float(_tot[: i + 1].sum()), 1) for i in range(len(_tot))}); del _ld

# %% [markdown]
# ## 6. Experimental plan and runtime estimate
# 
# All runs use the same data split (60k training users from one fixed permutation, 20k validation subset for early stopping), batch 256, at most 8 epochs with patience 2, and each model's fixed learning rate. Seeds: `SEEDS = [0, 1, 2]` (1 in `smoke`).
# 
# | Stage | Configs | Seeds | Why |
# |---|---|---|---|
# | 1 reference finals | 2 layers (16, 8), 64 ch, uniform, time enc on, no residual; 3 models + MLP | 3 | the matched comparison, the noise floor sigma, and the checkpoints for every explainability analysis |
# | 2a OFAT sweeps | depth L0/L1/L3; fanout (4,2)/(8,4)/(32,16); shape (32,4); temporal `last`; time encoder off; 128 channels | 3 | which knobs matter at all, with enough seeds to call "flat" flat |
# | 2b depth probe | 4 and 6 layers, fanout (16,8,4) extended with 4s (nested receptive fields) | 1 | val AUC vs depth beyond 3; 6-layer runs cost ~4x a reference run |
# | 2c residuals | post-norm and pre-norm at 2 layers; pre-norm and pre-norm + JK at 6 layers | 3 / 1 | does any residual form help, and does it rescue depth? |
# | 2d count mechanism | reference + degree features, all 3 models | 3 | do counts explain GraphSAGE-sum's edge? |
# | 3a one hop | 1 layer fanout 64; 2 layers (64, 8) | 1 | is hop 2 worth anything once hop 1 is fully sampled? |
# | 3b training window | reference trained on 2017-2020 seeds only (still 60k) | 1 | label drift (train 5.0% positives vs 2.7% in test) |
# | 3c capacity at 150k | reference and 3 layers at 150k users, MLP at 150k | 1 | does depth start to pay off with 2.5x more data? |
# 
# Dropped compared with v3: LR sweep (fixed LRs; toggle to re-run), (8,16) shape, 32 channels, (64,32) fanout, learning curve (3c gives the 60k -> 150k point), runtime probe, selection stage.

# %%
# ---- fixed choices
FIXED_LR = {"sum": 3e-3, "gat": 3e-3, "hgt": 1e-3, "mlp": 1e-3}     # from the v2/v3 'fast' LR sweep (flat within ~1 sigma); MLP keeps the default
RUN_LR_SWEEP = False                                                # True: re-run the LR sweep (3 LRs x 3 models, seed 0, ~30 min)
BEST_LR = dict(FIXED_LR)
SEEDS = [0] if P["mini"] else list(range(P["final_seeds"]))
RUN = dict(onehop=True, window=True, jk=True, capacity=False)        # optional blocks (3a, 3b, the JK run, 3c)

L1, L2, L3, L4, L6 = (16,), (16, 8), (16, 8, 4), (16, 8, 4, 4), (16, 8, 4, 4, 4, 4)
WINDOW_FROM = "2017-01-01"
N_BIG = 150_000 if not P["mini"] else 2 * P["n_train"]
SWEEPS = {   # name -> (cfg key, levels); REF level first
    "depth":    ("fanout",   [L2, (), L1, L3]),
    "fanout":   ("fanout",   [L2, (4, 2), (8, 4), (32, 16)]),
    "shape":    ("fanout",   [L2, (32, 4)]),
    "temporal": ("temporal", ["uniform", "last"]),
    "time_enc": ("time_enc", [True, False]),
    "channels": ("channels", [64, 128]),
}
def levels_of(name):
    lv = SWEEPS[name][1]
    return lv[:2] if P["mini"] else lv
DEEP_PLAIN = [L4, L6]

def sweep_cfg(m, key, lvl, seed):
    """L0 is model-agnostic: one shared no-graph MLP run."""
    return cfg_of("mlp", fanout=(), seed=seed) if (key == "fanout" and len(lvl) == 0) else cfg_of(m, seed=seed, **{key: lvl})

def plan():
    S = []
    for s in SEEDS:
        S.append(("1  reference finals (matched config)", dict(cfg_of("mlp", fanout=()), seed=s, final=True), True))
        for m in MODELS: S.append(("1  reference finals (matched config)", dict(cfg_of(m), seed=s, final=True), True))
    for name, (key, _) in SWEEPS.items():
        for lvl in levels_of(name)[1:]:
            for s in SEEDS:
                for m in (["mlp"] if (key == "fanout" and len(lvl) == 0) else MODELS):
                    S.append((f"2a sweep: {name}", sweep_cfg(m, key, lvl, s), False))
    for f in DEEP_PLAIN:
        for m in MODELS: S.append(("2b depth probe (4, 6 layers)", cfg_of(m, fanout=f), False))
    for r_ in ["post", "pre"]:
        for s in SEEDS:
            for m in MODELS: S.append(("2c residuals at 2 layers", cfg_of(m, res=r_, seed=s), False))
    for m in MODELS: S.append(("2c residuals at 6 layers", cfg_of(m, fanout=L6, res="pre"), False))
    if RUN["jk"]:
        for m in MODELS: S.append(("2c residuals at 6 layers", cfg_of(m, fanout=L6, res="pre", jk=True), False))
    for s in SEEDS:
        for m in MODELS: S.append(("2d count mechanism (+degree features)", dict(cfg_of(m, deg_feat=True), seed=s, final=True), True))
    if RUN["onehop"]:
        for f in [(64,), (64, 8)]:
            for m in MODELS: S.append(("3a one hop enough?", cfg_of(m, fanout=f), False))
    if RUN["window"]:
        for m in MODELS: S.append(("3b training window 2017-2020", dict(cfg_of(m, train_from=WINDOW_FROM), final=True), True))
    if RUN["capacity"]:
        S.append(("3c capacity at 150k users", cfg_of("mlp", fanout=(), n_train=N_BIG), False))
        for m in MODELS:
            S.append(("3c capacity at 150k users", dict(cfg_of(m, n_train=N_BIG), final=True), True))
            S.append(("3c capacity at 150k users", cfg_of(m, fanout=L3, n_train=N_BIG), False))
    out, seen = [], set()
    for st, c, se in S:                       # de-duplicate (e.g. L0 sweep == MLP finals)
        k = cfg_key(c); kf = cfg_key(dict(c, final=True))
        if k in seen or kf in seen: continue
        seen.add(k); out.append((st, c, se))
    return out

# ---- runtime estimate from the per-epoch timings measured in the v2/v3 'fast' run (train + val-subset eval, T4, bs 256, 60k users)
SEC_EP = {("mlp", 0): 15, ("sum", 1): 18, ("gat", 1): 20, ("hgt", 1): 20, ("sum", 2): 27, ("gat", 2): 38, ("hgt", 2): 37,
          ("sum", 3): 33, ("gat", 3): 50, ("hgt", 3): 50, ("sum", 4): 37, ("gat", 4): 64, ("hgt", 4): 62, ("sum", 6): 66, ("gat", 6): 101, ("hgt", 6): 135}
EP_AVG = min(5.0, P["epochs"])               # expected epochs with patience 2 (best epoch is usually 2-4)
def est_min(c, save_extra):
    L = len(c["fanout"]); m = "mlp" if L == 0 else c["model"]
    s = SEC_EP.get((m, L), 40) * (c["n_train"] / 60_000) * EP_AVG + 30 + (35 if save_extra else 0)
    return s / 60
PLAN = plan()
todo = [dict(stage=st, minutes=est_min(c, se)) for st, c, se in PLAN if not ok(c)]
if todo:
    est = pd.DataFrame(todo).groupby("stage", sort=False).agg(runs=("minutes", "size"), minutes=("minutes", "sum"))
    est["hours"] = est.minutes / 60; est.loc["TOTAL (+~25 min analyses)"] = [est.runs.sum(), est.minutes.sum() + 25, (est.minutes.sum() + 25) / 60]
    print(f"{len(PLAN)} runs in the plan, {len(todo)} still to do. Rough estimate for profile '{PROFILE}' (+-30%):"); display(est.round(2))
else:
    print(f"all {len(PLAN)} planned runs are already in {RES_PATH}")
print("If TOTAL > ~10.5 h: set RUN['capacity'] = False (~1 h), then RUN['jk'] = False (~25 min), and re-run this cell.")

# %% [markdown]
# ### Learning rates (fixed from the previous sweep unless `RUN_LR_SWEEP = True`)

# %%
if RUN_LR_SWEEP:
    LRS = [1e-3] if P["mini"] else [3e-4, 1e-3, 3e-3]
    print("LR sweep (reference structure, seed 0)")
    for lr in LRS:
        for m in MODELS: run(cfg_of(m, lr=lr))
    lr_tab = pd.DataFrame({m: {lr: get(cfg_of(m, lr=lr))["val_auc"] for lr in LRS} for m in MODELS}); lr_tab.index.name = "lr"
    BEST_LR.update({m: float(lr_tab[m].idxmax()) for m in MODELS}); display(lr_tab.round(4))
    PLAN = plan()                                                    # configs depend on the LRs
print("learning rates used:", {MODEL_NAME.get(m, m): lr for m, lr in BEST_LR.items()})

# %% [markdown]
# ### Run the core experiments (stages 1-2)
# Prints one line per run; `CAP` marks a run that hit the 8-epoch cap while still improving (should be rare now).

# %%
def run_stages(prefixes):
    for stage in dict.fromkeys(st for st, _, _ in PLAN):
        if not stage.startswith(prefixes): continue
        print(f"\n== {stage} ==")
        for st, c, se in PLAN:
            if st == stage: run(c, save_extra=se)
t0_ = time.time(); run_stages(("1", "2")); print(f"\ncore stages done in {(time.time() - t0_) / 3600:.2f} h; {len(RESULTS)} runs in store")

# %% [markdown]
# ### Run the optional experiments (stage 3: one hop, training window, capacity)
# Controlled by `RUN` in Section 6. Every analysis below skips gracefully if a block was not run.

# %%
t0_ = time.time(); run_stages(("3",)); print(f"\noptional stages done in {(time.time() - t0_) / 3600:.2f} h; {len(RESULTS)} runs in store")

# %% [markdown]
# ## 7. Statistics used in every table
# 
# * **sigma** = pooled seed-to-seed standard deviation of the matched reference runs (3 models x 3 seeds), on the validation subset (`SIGMA`), the full validation set (`SIGMA_VF`) and test (`SIGMA_TE`).
# * A difference between a mean of n_a runs and a mean of n_b runs has standard error **SE = sigma * sqrt(1/n_a + 1/n_b)**: sqrt(2)*sigma for single vs single, sigma*sqrt(2/3) for two 3-seed means, sigma*sqrt(4/3) for one run vs a 3-seed mean. **z = delta / SE**; |z| < 2 = not distinguishable from seed noise.
# * Each table states how many comparisons it makes; at |z| >= 2 about 5% of null comparisons cross the line by chance, so one stray "significant" cell in a table of 20 is expected.
# * sigma is itself estimated from few runs (95% range roughly 0.65x-2.2x with 6 degrees of freedom), so treat z between 2 and 3 as "probably real", not certain.

# %%
def recs(c, seeds=None):
    seeds = SEEDS if seeds is None else seeds
    return [r for r in (ok(dict(c, seed=s)) for s in seeds) if r]
def stat(rs, key="val_auc"):
    v = np.array([r[key] for r in rs if r.get(key) is not None], float)
    return (float(v.mean()) if len(v) else np.nan, float(v.std(ddof=1)) if len(v) > 1 else np.nan, len(v))
def ztest(a, b, key="val_auc", sig=None):
    """mean(b) - mean(a) and its z = delta / (sigma * sqrt(1/n_a + 1/n_b))."""
    sig = {"val_auc": SIGMA, "val_full_auc": SIGMA_VF, "test_auc": SIGMA_TE}.get(key, SIGMA) if sig is None else sig
    ma, _, na = stat(a, key); mb, _, nb = stat(b, key)
    if na == 0 or nb == 0: return np.nan, np.nan
    d = mb - ma; return d, d / (sig * np.sqrt(1 / na + 1 / nb))
def nfp(n): return f"{n} comparisons -> ~{0.046 * n:.1f} expected to cross |z| >= 2 by chance"

REF_RECS = {m: recs(cfg_of(m)) for m in MODELS}
MLP_RECS = recs(cfg_of("mlp", fanout=()))
def pooled_sd(key):
    v = [np.var([r[key] for r in rs if key in r], ddof=1) for rs in REF_RECS.values() if sum(key in r for r in rs) > 1]
    return float(np.sqrt(np.mean(v))) if v else np.nan
SIGMA, SIGMA_VF, SIGMA_TE = pooled_sd("val_auc"), pooled_sd("val_full_auc"), pooled_sd("test_auc")
if not np.isfinite(SIGMA): SIGMA = SIGMA_VF = SIGMA_TE = 0.002; print("single seed (smoke): sigma set to a 0.002 placeholder")
tab = pd.DataFrame({MODEL_NAME[m]: {f"seed{r['cfg']['seed']}": r["val_auc"] for r in rs} for m, rs in REF_RECS.items()})
tab.loc["mean"] = tab.mean(); tab.loc["sd"] = tab.iloc[:-1].std(ddof=1); display(tab.round(4))
print(f"pooled sigma: val subset {SIGMA:.4f} | full val {SIGMA_VF:.4f} | test {SIGMA_TE:.4f}  ->  SE(3 vs 3 seeds) = {SIGMA * np.sqrt(2/3):.4f}, SE(1 vs 1) = {SIGMA * np.sqrt(2):.4f}")
capped = [r for r in RESULTS.values() if r.get("hit_cap")]
print(f"runs that hit the {P['epochs']}-epoch cap while still improving: {len(capped)} of {len(RESULTS)}", [run_name(r["cfg"]) for r in capped][:10])
FINAL = {m: [dict(cfg_of(m), seed=s, final=True) for s in SEEDS] for m in MODELS}
FINAL["mlp"] = [dict(cfg_of("mlp", fanout=()), seed=s, final=True) for s in SEEDS]

# %% [markdown]
# ## 7a. OFAT sweeps with 3 seeds
# Each point is the mean of the seeds, error bars = standard error of that mean (sd/sqrt(n)). The table gives each level's difference from the model's own reference and its z (difference of two 3-seed means). The cost panels show what each level costs.

# %%
rows = []
for name, (key, _) in SWEEPS.items():
    for lvl in levels_of(name):
        for m in MODELS:
            c = cfg_of("mlp", fanout=()) if (key == "fanout" and len(lvl) == 0) else cfg_of(m, **{key: lvl})
            rs = recs(c); mu, sd, n = stat(rs)
            if n == 0: continue
            is_ref = (lvl == REF[key])
            d, z = (0.0, 0.0) if is_ref else ztest(REF_RECS[m], rs)
            rows.append(dict(factor=name, level=lvl_str(lvl), model=m, n=n, val_auc=mu, sd=sd, delta=d, z=z, is_ref=is_ref,
                             train_s_ep=np.nanmean([_g(r, "train_sec_per_epoch") for r in rs]), nodes_seed=np.mean([r["nodes_per_seed"] for r in rs]),
                             gpu_gb=np.mean([r["peak_gb"] for r in rs]), params=np.nanmean([_g(r, "params_trainable") for r in rs]),
                             best_epoch=np.mean([r["best_epoch"] for r in rs])))
SW = pd.DataFrame(rows)
fig, axs = plt.subplots(2, 3, figsize=(17, 8)); axs = axs.ravel()
for ax, name in zip(axs, SWEEPS):
    d = SW[SW.factor == name]
    if d.empty: continue
    lv = [lvl_str(l) for l in levels_of(name)]
    for m in MODELS:
        dm = d[d.model == m].set_index("level").reindex(lv)
        se = np.where(dm.n > 1, dm.sd / np.sqrt(dm.n), SIGMA)
        ax.errorbar(range(len(lv)), dm.val_auc.values, yerr=se, fmt="o-", capsize=3, color=COLOR[m], label=MODEL_NAME[m])
    ax.set_xticks(range(len(lv))); ax.set_xticklabels(lv); ax.set_title(f"{name}  (first level = reference)"); ax.set_ylabel("val AUC (subset)"); ax.grid(alpha=.3)
axs[0].legend(fontsize=8); plt.suptitle(f"OFAT sweeps: mean of {len(SEEDS)} seed(s), error bars = SE"); plt.tight_layout(); plt.savefig(f"{FIG_DIR}/sweeps.png", dpi=120); plt.show()
EFF = SW[~SW.is_ref].pivot_table(index=["factor", "level"], columns="model", values="z", sort=False); EFF.columns = [MODEL_NAME[c] for c in EFF.columns]
DEL = SW[~SW.is_ref].pivot_table(index=["factor", "level"], columns="model", values="delta", sort=False); DEL.columns = EFF.columns
print("Difference from the reference (val AUC):"); display(DEL.round(4))
print(f"z = difference / SE ({nfp(int(EFF.notna().sum().sum()))}):"); display(EFF.round(1))
fig, axs = plt.subplots(1, 3, figsize=(16, 3.8))
for ax, (col, ttl) in zip(axs, [("train_s_ep", "training seconds / epoch"), ("nodes_seed", "sampled nodes per seed"), ("gpu_gb", "peak training VRAM (GB)")]):
    for name in ["depth", "fanout", "shape"]:
        d = SW[(SW.factor == name) & (SW.model == MODELS[0])]
        ax.plot(d.level, d[col], "o-" if name == "depth" else "o", label=name)
    ax.set_title(f"{ttl} ({MODEL_NAME[MODELS[0]]})"); ax.tick_params(axis="x", rotation=45); ax.grid(alpha=.3)
axs[0].legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7b. Validation AUC vs depth (L0-L6), plain and with residuals
# 
# L0-L3 are 3-seed means (from the depth sweep); L4 and L6 are single runs (hollow markers), as are the 6-layer residual / JK runs. The verdict table compares every L >= 4 run with **the best L <= 3 plain model of the same architecture** (z with SE = sigma*sqrt(1/1 + 1/3)).
# How to read the training-loss columns: a deep model with **higher training loss** is harder to optimise (the residual / JK arm should fix that); **lower training loss but no better validation AUC** means the extra hops are fit as noise. Both are consistent with "no gain past 3 layers"; only z >= 2 contradicts it.

# %%
DEPTH_FANS = [(), L1, L2, L3, L4, L6]
rows, DREC = [], {}
for m in MODELS:
    arms = [("plain", f, cfg_of("mlp", fanout=()) if len(f) == 0 else cfg_of(m, fanout=f)) for f in DEPTH_FANS]
    arms += [("post-norm residual", L2, cfg_of(m, res="post")), ("pre-norm residual", L2, cfg_of(m, res="pre")),
             ("pre-norm residual", L6, cfg_of(m, fanout=L6, res="pre")), ("pre-norm + JK", L6, cfg_of(m, fanout=L6, res="pre", jk=True))]
    for arm, f, c in arms:
        rs = recs(c)
        if not rs: continue
        mu, sd, n = stat(rs); DREC[(m, arm, len(f))] = rs
        rows.append(dict(model=m, arm=arm, L=len(f), n=n, val_auc=mu, sd=sd, train_loss_best=np.mean([_g(r, "train_loss_best") for r in rs]),
                         best_epoch=np.mean([r["best_epoch"] for r in rs]), train_s_ep=np.nanmean([_g(r, "train_sec_per_epoch") for r in rs]),
                         gpu_gb=np.mean([r["peak_gb"] for r in rs]), nodes_seed=np.mean([r["nodes_per_seed"] for r in rs])))
DPT = pd.DataFrame(rows)
t_ = DPT.pivot_table(index=["arm", "L"], columns="model", values="val_auc"); t_.columns = [MODEL_NAME[c] for c in t_.columns]
print("val AUC (subset), mean over available seeds:"); display(t_.round(4))
ver = []
for m in MODELS:
    d = DPT[(DPT.model == m) & (DPT.arm == "plain") & DPT.L.between(1, 3)]
    if d.empty: continue
    b = d.loc[d.val_auc.idxmax()]; brs = DREC[(m, "plain", int(b.L))]
    for _, r in DPT[(DPT.model == m) & (DPT.L >= 4)].iterrows():
        dl, z = ztest(brs, DREC[(m, r.arm, int(r.L))])
        ver.append({"model": MODEL_NAME[m], "deep run": f"L{int(r.L)} {r.arm}", "best shallow": f"L{int(b.L)} plain", "AUC deep": r.val_auc, "AUC best shallow": b.val_auc,
                    "delta": dl, "z": z, "train_loss deep": r.train_loss_best, "train_loss shallow": b.train_loss_best, "cost x (s/epoch)": r.train_s_ep / b.train_s_ep,
                    "verdict": "deeper BETTER" if z >= 2 else ("deeper WORSE" if z <= -2 else "no detectable difference")})
VER = pd.DataFrame(ver)
if len(VER):
    print(f"Deep vs best shallow ({nfp(len(VER))}):"); display(VER.round(4))
    print(f"Summary: {(VER.verdict != 'deeper BETTER').sum()}/{len(VER)} deep runs do not beat the best <=3-layer model.")
fig, axs = plt.subplots(1, 3, figsize=(18, 4.4)); mks = {"plain": "o", "post-norm residual": "s", "pre-norm residual": "^", "pre-norm + JK": "*"}
for m in MODELS:
    for arm in mks:
        d = DPT[(DPT.model == m) & (DPT.arm == arm)].sort_values("L")
        if d.empty: continue
        se = np.where(d.n > 1, d.sd.fillna(0) / np.sqrt(d.n), np.nan)
        ls = "-" if arm == "plain" else "none"
        axs[0].errorbar(d.L, d.val_auc, yerr=se, marker=mks[arm], ls=ls, color=COLOR[m], capsize=3, ms=8 if arm != "plain" else 6,
                        mfc=COLOR[m] if arm == "plain" else "none", label=f"{MODEL_NAME[m]} {arm}")
        single = d[d.n == 1]
        if arm == "plain" and len(single): axs[0].plot(single.L, single.val_auc, "o", mfc="white", mec=COLOR[m], ms=8)
        if arm == "plain":
            axs[1].plot(d.L, d.train_s_ep, "o-", color=COLOR[m], label=MODEL_NAME[m]); axs[2].plot(d.L, d.gpu_gb, "o-", color=COLOR[m], label=MODEL_NAME[m])
for ax, t in zip(axs, ["val AUC vs depth (filled = 3-seed mean +- SE, hollow = single run)", "training seconds / epoch vs depth", "peak training VRAM (GB) vs depth"]):
    ax.axvline(3, ls=":", color="k", lw=1); ax.set_xlabel("layers (L)"); ax.set_title(t, fontsize=10); ax.grid(alpha=.3)
axs[0].legend(fontsize=6, ncol=2); axs[1].legend(fontsize=8); plt.tight_layout(); plt.savefig(f"{FIG_DIR}/depth.png", dpi=120); plt.show()

# %% [markdown]
# ## 7c. Residual connections: which form, and where?
# 
# At 2 layers (3 seeds each): none (= reference) vs post-norm (`x + Dropout(ReLU(LN(...)))`, the v3 form) vs pre-norm (`x + Dropout(ReLU(f(LN(x))))` + final LayerNorm). At 6 layers (single runs): plain vs pre-norm vs pre-norm + jumping knowledge.
# **Why residuals may not help at 2 layers:** (i) residuals fix optimisation / over-smoothing in deep stacks, and a 2-layer model peaking at epoch 2-3 has no such problem; (ii) every layer already has a learned skip, the self term `W_self x_v` (GraphSAGE's root weight), so an identity skip duplicates it; (iii) the post-norm form adds the un-normalised encoder output to a normalised, non-negative message, so the stream's scale drifts; pre-norm fixes (iii). Expected: none ~ post ~ pre at 2 layers; at 6 layers pre-norm (+JK) should recover the shallow AUC.

# %%
rows = []
for m in MODELS:
    base = REF_RECS[m]
    for lab, c in [("none (reference)", cfg_of(m)), ("post-norm", cfg_of(m, res="post")), ("pre-norm", cfg_of(m, res="pre"))]:
        rs = recs(c)
        if not rs: continue
        mu, sd, n = stat(rs); d, z = (0.0, 0.0) if lab.startswith("none") else ztest(base, rs)
        rows.append({"model": MODEL_NAME[m], "depth": 2, "variant": lab, "n": n, "val_auc": mu, "sd": sd, "delta vs none": d, "z": z,
                     "train_loss_best": np.mean([_g(r, "train_loss_best") for r in rs]), "best_epoch": np.mean([r["best_epoch"] for r in rs])})
    base6 = recs(cfg_of(m, fanout=L6), seeds=[0])
    for lab, c in [("plain", cfg_of(m, fanout=L6)), ("pre-norm", cfg_of(m, fanout=L6, res="pre")), ("pre-norm + JK", cfg_of(m, fanout=L6, res="pre", jk=True))]:
        rs = recs(c, seeds=[0])
        if not rs: continue
        mu, sd, n = stat(rs); d, z = (0.0, 0.0) if lab == "plain" or not base6 else ztest(base6, rs)
        rows.append({"model": MODEL_NAME[m], "depth": 6, "variant": lab, "n": n, "val_auc": mu, "sd": sd, "delta vs none": d, "z": z,
                     "train_loss_best": np.mean([_g(r, "train_loss_best") for r in rs]), "best_epoch": np.mean([r["best_epoch"] for r in rs])})
RES_TAB = pd.DataFrame(rows)
if len(RES_TAB):
    print(f"Residual variants ({nfp(int((RES_TAB['delta vs none'] != 0).sum()))}); at depth 6 the reference is the plain 6-layer run:"); display(RES_TAB.round(4))
    fig, ax = plt.subplots(figsize=(10, 3.8)); xs = np.arange(len(MODELS)); w = 0.25
    for j, lab in enumerate(["none (reference)", "post-norm", "pre-norm"]):
        d = RES_TAB[(RES_TAB.depth == 2) & (RES_TAB.variant == lab)].set_index("model").reindex([MODEL_NAME[m] for m in MODELS])
        ax.bar(xs + (j - 1) * w, d.val_auc, w, yerr=d.sd / np.sqrt(d.n), capsize=3, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels([MODEL_NAME[m] for m in MODELS]); lo = RES_TAB[RES_TAB.depth == 2].val_auc.min()
    ax.set_ylim(lo - 0.01, RES_TAB[RES_TAB.depth == 2].val_auc.max() + 0.005); ax.set_ylabel("val AUC (subset)"); ax.set_title("Residual form at 2 layers (3 seeds, error bars = SE)"); ax.legend(); ax.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7d. Is one hop enough? (single runs)
# Four configs: 1 layer with fanout 16 (3 seeds, depth sweep) and fanout 64 (single), 2 layers with (16, 8) (reference, 3 seeds) and (64, 8) (single). The key contrast is **2 layers (64, 8) - 1 layer (64)**: the same, nearly complete hop-1 neighbourhood (at k = 64 fewer than 2% of users are truncated on any relation), with and without hop 2.

# %%
OH = {}
for m in MODELS:
    OH[m] = {"1 layer (16)": recs(cfg_of(m, fanout=L1)), "1 layer (64)": recs(cfg_of(m, fanout=(64,)), seeds=[0]),
             "2 layers (16, 8)": REF_RECS[m], "2 layers (64, 8)": recs(cfg_of(m, fanout=(64, 8)), seeds=[0])}
rows = []
for m in MODELS:
    for lab, rs in OH[m].items():
        mu, sd, n = stat(rs)
        if n: rows.append({"model": MODEL_NAME[m], "config": lab, "n": n, "val_auc": mu, "sd": sd})
ONEHOP = pd.DataFrame(rows)
if len(ONEHOP):
    display(ONEHOP.pivot_table(index="config", columns="model", values="val_auc", sort=False).round(4))
    con = []
    for m in MODELS:
        for a, b, q in [("1 layer (64)", "2 layers (64, 8)", "value of hop 2 given a full hop 1"), ("1 layer (16)", "1 layer (64)", "value of a wider hop 1"),
                        ("1 layer (16)", "2 layers (16, 8)", "value of hop 2 at the reference width")]:
            if OH[m][a] and OH[m][b]:
                d, z = ztest(OH[m][a], OH[m][b]); con.append({"model": MODEL_NAME[m], "contrast": f"{b} - {a}", "question": q, "delta": d, "z": z})
    ONEHOP_C = pd.DataFrame(con); print(f"Contrasts ({nfp(len(ONEHOP_C))}):"); display(ONEHOP_C.round(4))
else:
    ONEHOP_C = pd.DataFrame(); print("one-hop block not run")

# %% [markdown]
# ## 7e. Count mechanism: does giving GAT / HGT the neighbour counts close the gap?
# Each model is re-run (3 seeds, with test evaluation) with **degree features**: per node, log(1 + number of sampled neighbours) for every incoming relation, projected and added to the input. These are exactly the (fanout-capped) counts GraphSAGE-sum can already see by summing.
# 
# | Outcome | Reading |
# |---|---|
# | GAT/HGT + degree reach GraphSAGE-sum, sum + degree unchanged | counts **are** the mechanism behind sum's advantage |
# | everyone improves, gaps unchanged | counts help, but were not what separated the aggregators (per-node LayerNorm was hiding counts even from sum) |
# | nothing moves | the advantage is not about counts (look at the self-weight analysis, Section 10E) |

# %%
rows = []
SUM_REF = REF_RECS["sum"]
for m in MODELS:
    a, b = REF_RECS[m], recs(cfg_of(m, deg_feat=True))
    if not b: continue
    for key in ["val_auc", "val_full_auc", "test_auc"]:
        d, z = ztest(a, b, key); gap0, _ = ztest(SUM_REF, a, key); gap1, zg = ztest(SUM_REF, b, key)
        rows.append({"model": MODEL_NAME[m], "metric": key, "reference": stat(a, key)[0], "+degree": stat(b, key)[0], "delta": d, "z": z,
                     "gap to GraphSAGE-sum (ref) before": gap0, "gap after": gap1, "z of gap after": zg})
CNT_TAB = pd.DataFrame(rows)
if len(CNT_TAB):
    print(f"Degree features ({nfp(len(CNT_TAB))}); 'gap' = model - GraphSAGE-sum reference (negative = behind sum):"); display(CNT_TAB.round(4))
    if all(ok(dict(cfg_of(m, deg_feat=True), seed=SEEDS[0], final=True)) for m in MODELS):
        def preds_of(c): return np.load(f"{PRED_DIR}/{ok(c)['name']}.npz")
        s0 = lambda c: dict(c, seed=SEEDS[0], final=True)
        ref_sum = preds_of(s0(cfg_of("sum"))); y_ = ref_sum["test_y"]
        bt = []
        for m in MODELS:
            pa = preds_of(s0(cfg_of(m)))["test_p"]; pb = preds_of(s0(cfg_of(m, deg_feat=True)))["test_p"]
            r_ = np.random.default_rng(0); dd, dg = [], []
            for _ in range(200):
                i = r_.integers(0, len(y_), len(y_)); dd.append(auc(y_[i], pb[i]) - auc(y_[i], pa[i])); dg.append(auc(y_[i], pb[i]) - auc(y_[i], ref_sum["test_p"][i]))
            bt.append({"model": MODEL_NAME[m], "+degree - reference (test)": np.mean(dd), "CI": f"[{np.percentile(dd, 2.5):.4f}, {np.percentile(dd, 97.5):.4f}]",
                       "+degree - GraphSAGE-sum ref (test)": np.mean(dg), "CI ": f"[{np.percentile(dg, 2.5):.4f}, {np.percentile(dg, 97.5):.4f}]"})
        print("Paired bootstrap on test (seed 0, 200 resamples): test-set sampling noise only"); display(pd.DataFrame(bt).round(4))
else:
    print("count-mechanism runs not available")

# %% [markdown]
# ## 7f. Training window: does training only on recent seeds help? (label drift)
# Same size (60k) and everything else as the reference, but seeds drawn only from 2017-2020. The training positive rate moves towards the validation/test rate (2.7-2.8%). Single runs compared with the 3-seed reference (SE = sigma*sqrt(1 + 1/3)); **full validation and test** matter most here because they are the future periods.

# %%
rows = []
for m in MODELS:
    a, b = REF_RECS[m], recs(cfg_of(m, train_from=WINDOW_FROM), seeds=[0])
    if not b: continue
    for key in ["val_auc", "val_full_auc", "test_auc"]:
        d, z = ztest(a, b, key)
        rows.append({"model": MODEL_NAME[m], "metric": key, "all years (3 seeds)": stat(a, key)[0], f"from {WINDOW_FROM[:4]} (1 run)": stat(b, key)[0], "delta": d, "z": z})
WIN_TAB = pd.DataFrame(rows)
if len(WIN_TAB):
    r0 = recs(cfg_of(MODELS[0], train_from=WINDOW_FROM), seeds=[0])[0]
    print(f"training positive rate: all years {REF_RECS[MODELS[0]][0]['train_pos_rate']:.4f} | from {WINDOW_FROM[:4]} {r0['train_pos_rate']:.4f} "
          f"(window has {r0['n_train_eff']:,} training seeds used)")
    print(f"({nfp(len(WIN_TAB))})"); display(WIN_TAB.round(4))
else:
    print("training-window block not run")

# %% [markdown]
# ## 7g. Capacity at 150k training users
# Does 2.5x more data lift the reference, and does a 3rd layer start to pay off with more data? The interaction `(L3 - L2) at 150k  -  (L3 - L2) at 60k` is the capacity question (single runs at 150k, 3 seeds at 60k; SE = sigma*sqrt(1 + 1 + 1/3 + 1/3)).

# %%
rows = []
for m in MODELS + ["mlp"]:
    if m == "mlp": a60, b60, a150, b150 = MLP_RECS, [], recs(cfg_of("mlp", fanout=(), n_train=N_BIG), seeds=[0]), []
    else: a60, b60, a150, b150 = REF_RECS[m], recs(cfg_of(m, fanout=L3)), recs(cfg_of(m, n_train=N_BIG), seeds=[0]), recs(cfg_of(m, fanout=L3, n_train=N_BIG), seeds=[0])
    if not a150: continue
    d_data, z_data = ztest(a60, a150)
    row = {"model": MODEL_NAME[m], "ref 60k": stat(a60)[0], "ref 150k": stat(a150)[0], "data gain": d_data, "z data": z_data}
    if b60 and b150:
        dd = (stat(b150)[0] - stat(a150)[0]) - (stat(b60)[0] - stat(a60)[0])
        se = SIGMA * np.sqrt(1 / len(b150) + 1 / len(a150) + 1 / len(b60) + 1 / len(a60))
        row.update({"L3 60k": stat(b60)[0], "L3 150k": stat(b150)[0], "(L3-L2) at 60k": stat(b60)[0] - stat(a60)[0], "(L3-L2) at 150k": stat(b150)[0] - stat(a150)[0],
                    "interaction": dd, "z interaction": dd / se})
    if m != "mlp" and "test_auc" in a150[0]: row.update({"test ref 60k": stat(a60, "test_auc")[0], "test ref 150k": a150[0]["test_auc"]})
    rows.append(row)
CAP_TAB = pd.DataFrame(rows)
if len(CAP_TAB): print("val AUC (subset) unless marked test:"); display(CAP_TAB.round(4))
else: print("capacity block not run")

# %% [markdown]
# ## 8. Matched comparison (reference config, 3 seeds, full validation + test)
# All architectures at the same configuration and their own LR; no per-model selection. `+degree` rows (Section 7e) are shown for reference.

# %%
rows = []
for lab, key, rs in [("mlp (L=0)", "mlp", MLP_RECS)] + [(MODEL_NAME[m], m, REF_RECS[m]) for m in MODELS] + [(MODEL_NAME[m] + " +degree", m, recs(cfg_of(m, deg_feat=True))) for m in MODELS]:
    rs = [r for r in rs if "test_auc" in r]
    if not rs: continue
    rows.append({"name": lab, "seeds": len(rs), "val_sub": stat(rs)[0], "val_full": stat(rs, "val_full_auc")[0], "test_mean": stat(rs, "test_auc")[0], "test_std": stat(rs, "test_auc")[1],
                 "params_M": np.mean([_g(r, "params_trainable") for r in rs]) / 1e6, "train_s_ep": np.mean([_g(r, "train_sec_per_epoch") for r in rs]),
                 "total_min": np.mean([r["sec_total"] for r in rs]) / 60, "best_epoch": np.mean([r["best_epoch"] for r in rs]),
                 "gpu_gb": np.max([r["peak_gb"] for r in rs]), "infer_test_s": np.mean([_g(r, "infer_sec_test") for r in rs])})
agg = pd.DataFrame(rows).set_index("name")
if "mlp (L=0)" in agg.index: agg["gain_vs_mlp_test"] = agg.test_mean - agg.loc["mlp (L=0)", "test_mean"]
display(agg.round(4))
pairs = [(MODEL_NAME[a], MODEL_NAME[b]) for a, b in combinations(MODELS, 2)]
print(f"Architecture differences (mean of 3 seeds; z uses sigma_test = {SIGMA_TE:.4f}, {nfp(len(pairs))}):")
display(pd.DataFrame([{"comparison": f"{b} - {a}", "delta test": ztest(REF_RECS[ka], REF_RECS[kb], "test_auc")[0], "z": ztest(REF_RECS[ka], REF_RECS[kb], "test_auc")[1]}
                      for ka, kb in combinations(MODELS, 2) for a, b in [(MODEL_NAME[ka], MODEL_NAME[kb])]]).round(4))

# %% [markdown]
# ## 9. Save the best model of each architecture as a reusable file
# For each architecture, the run with the highest **full-validation** AUC among the runs that have a checkpoint (reference seeds, +degree seeds, training window, 150k) is written to `best_models_v4_<profile>/<model>_best.pt` (weights + config + graph spec), with `relgnn_models.py` and `manifest.csv`. The MLP is saved too. Reload with `load_bundle(path)` (Section 13).

# %%
shutil.copy(os.path.join(os.getcwd(), "relgnn_models.py"), BEST_DIR)
cand_sets = {m: [dict(c, seed=s, final=True) for c in [cfg_of(m), cfg_of(m, deg_feat=True)] for s in SEEDS]
                + [dict(cfg_of(m, train_from=WINDOW_FROM), seed=0, final=True), dict(cfg_of(m, n_train=N_BIG), seed=0, final=True)] for m in MODELS}
cand_sets["mlp"] = FINAL["mlp"]
MANIFEST = []
for m, cands in cand_sets.items():
    cands = [c for c in cands if ok(c) and "val_full_auc" in ok(c)]
    if not cands: continue
    c = max(cands, key=lambda c: ok(c)["val_full_auc"]); r = ok(c)
    model = build_model(c); model.load_state_dict(torch.load(f"{CKPT_DIR}/{r['name']}.pt", map_location=device))
    metrics = {k: r.get(k) for k in ["val_auc", "val_full_auc", "test_auc", "best_epoch", "params", "params_trainable", "train_sec_per_epoch",
                                     "sec_total", "peak_gb", "infer_sec_test", "infer_ms_per_1k", "infer_peak_gb"]}
    path = f"{BEST_DIR}/{m}_best.pt"
    save_bundle(path, model, c, SPEC, metrics, extra=dict(run_name=r["name"], profile=PROFILE, test_eval_cap=P["eval_cap"],
                                                          selection="highest full-val AUC among runs with checkpoints"))
    MANIFEST.append(dict(model=m, file=path, run=r["name"], variant=variant_of(c), L=len(c["fanout"]), fanout=fan_str(c["fanout"]), channels=c["channels"],
                         temporal=c["temporal"], seed=c["seed"], lr=c["lr"], val_full_auc=r["val_full_auc"], test_auc=r["test_auc"],
                         params_trainable=r.get("params_trainable"), size_mb=os.path.getsize(path) / 2**20))
    del model
MAN = pd.DataFrame(MANIFEST); MAN.to_csv(f"{BEST_DIR}/manifest.csv", index=False)
print("saved best-model bundles in", BEST_DIR); display(MAN.round(4))

# %% [markdown]
# ## 10. Explainability analyses (on the matched reference finals, seed 0)
# 
# | Analysis | Question |
# |---|---|
# | A. Relation knock-out | Which foreign-key relations does each trained model rely on? |
# | B. Stratified AUC + heuristic | Where does the graph help, and does it beat "count recent activity"? |
# | C. GATv2 attention | Is attention uniform? Does it prefer recent events? |
# | C2. HGT relation-level attention | Does HGT's joint softmax re-weight relations? |
# | **E. Self term vs messages** | How much does each model use `W_self x_v` vs its messages, and do messages carry neighbour **counts**? (why GAT/HGT do not win) |
# | D. Agreement, ensembling, uncertainty | Do the architectures learn the same function? Are gaps larger than test-set noise? |

# %%
from scipy.stats import rankdata
def load_final(m, seed=0):
    cfg = FINAL[m][seed]; name = get(cfg)["name"]
    model = build_model(cfg); model.load_state_dict(torch.load(f"{CKPT_DIR}/{name}.pt", map_location=device)); model.eval(); return model, cfg
def cache_batches(cfg, bs=512):
    """Sample the analysis seeds ONCE so that every knock-out / attention measurement sees the identical subgraphs (paired comparison)."""
    ld = make_loader(make_input("val", ana_idx), tuple(cfg["fanout"]), bs, False, cfg["temporal"], persistent=False, pin=False)
    set_seed(0); return [b for b in ld]

# %% [markdown]
# ### A. Relation knock-out (permutation-style importance at the relation level)
# For each foreign-key relation we delete **all its edges (both directions)** at inference time on a *fixed, cached* set of sampled subgraphs and report the **AUC drop**. The `ALL relations` row removes every edge, leaving only each node's own features. The result is a within-model attribution (what *this* model uses), **not** a causal statement about the data: removing a relation also shifts the input distribution the model was trained on, so drops are best read as *reliance*, and rankings across relations are more trustworthy than absolute magnitudes. Relations deeper than a model's depth necessarily show 0.

# %%
KO, BASE = {}, {}
for m in MODELS:
    model, cfg = load_final(m); batches = cache_batches(cfg)
    p0, y = predict(model, None, batches=batches); BASE[m] = auc(y, p0)
    for rel in RELS:
        p, _ = predict(model, None, batches=batches, skip=frozenset([rel])); KO[(rel, m)] = BASE[m] - auc(y, p)
    p, _ = predict(model, None, batches=batches, skip=frozenset(RELS)); KO[("ALL relations", m)] = BASE[m] - auc(y, p)
    del batches, model; gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None
ko = pd.Series(KO).unstack(); ko.columns = [MODEL_NAME[c] for c in ko.columns]
order = ko.drop("ALL relations").mean(axis=1).sort_values(ascending=False).index.tolist() + ["ALL relations"]; ko = ko.loc[order]
print("Baseline AUC on the analysis seeds:", {MODEL_NAME[m]: round(BASE[m], 4) for m in MODELS}); display(ko.round(4))
fig, ax = plt.subplots(figsize=(7, 0.42 * len(ko) + 1.5)); im = ax.imshow(ko.values, cmap="Reds", aspect="auto")
ax.set_xticks(range(ko.shape[1])); ax.set_xticklabels(ko.columns, rotation=20); ax.set_yticks(range(len(ko))); ax.set_yticklabels(ko.index)
for i in range(ko.shape[0]):
    for j in range(ko.shape[1]): ax.text(j, i, f"{ko.values[i, j]:.3f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, label="AUC drop when relation removed"); ax.set_title("A. Which relations does each model rely on?"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### B. Where does the graph help? Stratified AUC and a "just count recent activity" baseline
# Test seeds are bucketed by **how many events the user had before the seed time** (posts + comments + votes + badges + edits). Two things to look for: (1) whether the gain over the no-graph MLP is concentrated in users with history (H8), and (2) how close a one-line heuristic, *the number of events in the last 91 days*, gets to the GNNs. This tells you how much of the task is "activity momentum" vs. richer relational structure. AUC inside a bucket measures ranking among *comparable-activity* users.

# %%
tid = TI["test"].nodes[1].numpy()[TEST_IDX]; tts = TI["test"].time.numpy()[TEST_IDX]
ev_total = sum(temporal_deg(et, tid, tts) for et in in_ets)
ev_91 = sum(temporal_deg(et, tid, tts, window=91 * 86400) for et in in_ets)
PRED = {"mlp (L=0)": [np.load(f"{PRED_DIR}/{get(FINAL['mlp'][s])['name']}.npz") for s in range(P["final_seeds"])]}
for m in MODELS: PRED[MODEL_NAME[m]] = [np.load(f"{PRED_DIR}/{get(FINAL[m][s])['name']}.npz") for s in range(P["final_seeds"])]
y_te = PRED["mlp (L=0)"][0]["test_y"]; assert np.array_equal(y_te, TI["test"].target.numpy()[TEST_IDX])

bins = [-1, 0, 4, 19, 99, np.inf]; labels = ["0 events", "1-4", "5-19", "20-99", "100+"]
bucket = pd.cut(ev_total, bins=bins, labels=labels)
rows = []
for lab in labels + ["ALL"]:
    mk = np.ones(len(y_te), bool) if lab == "ALL" else (bucket == lab)
    row = dict(bucket=lab, n=int(mk.sum()), pos_rate=y_te[mk].mean(), **{"heuristic: #events last 91d": auc(y_te[mk], ev_91[mk])})
    for name, zs in PRED.items(): row[name] = np.mean([auc(y_te[mk], z["test_p"][mk]) for z in zs])
    rows.append(row)
SB = pd.DataFrame(rows).set_index("bucket"); display(SB.round(4))
gain = SB.drop(columns=["n", "pos_rate", "heuristic: #events last 91d", "mlp (L=0)"]).sub(SB["mlp (L=0)"], axis=0)
fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
SB.drop("ALL")[["heuristic: #events last 91d", "mlp (L=0)"] + [MODEL_NAME[m] for m in MODELS]].plot(kind="bar", ax=ax[0], rot=0); ax[0].set_ylim(0.4, 1.0); ax[0].set_ylabel("test AUC within bucket"); ax[0].set_title("AUC by prior-activity bucket")
gain.drop("ALL").plot(kind="bar", ax=ax[1], rot=0); ax[1].axhline(0, color="k", lw=.8); ax[1].set_ylabel("AUC gain over MLP"); ax[1].set_title("Gain from the graph, by bucket"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### C. GATv2 attention: is it doing anything beyond a mean?
# For every destination node with >= 2 incoming edges of one type we measure the **normalised entropy** of its attention distribution, `H / ln(degree)`: **1.0 = perfectly uniform attention** (GAT would then behave like a mean aggregator), lower = peaked. We also report the largest attention weight versus the uniform value `1/degree`, and the **Spearman correlation between (attention x degree) and event recency** (age = seed time - event time). A *negative* correlation means the model attends more to *recent* events. Layer 0 is the outermost layer (sees all hops); the last layer only sees edges into the seed users.

# %%
model, cfg = load_final("gat"); batches = cache_batches(cfg)
AS, AGE = {}, {}
with torch.no_grad():
    for b in batches:
        b = b.to(device); sink = []; model(b, attn_sink=sink); seed_time = b[entity].seed_time
        for layer_id, et, ei, alpha in sink:
            s_, _, d_ = et; dst = ei[1]; deg = torch.bincount(dst); n = deg.numel()
            ent = scatter(-(alpha * torch.log(alpha.clamp_min(1e-12))), dst, dim=0, dim_size=n, reduce="sum")
            mx = scatter(alpha, dst, dim=0, dim_size=n, reduce="max"); m2 = deg >= 2
            if int(m2.sum()) == 0: continue
            r = ent[m2] / torch.log(deg[m2].float()).unsqueeze(1)
            a = AS.setdefault((layer_id, et), dict(n=0, ratio=0.0, mx=0.0, umx=0.0, edges=0))
            a["n"] += int(m2.sum()); a["ratio"] += float(r.mean(1).sum()); a["mx"] += float(mx[m2].mean(1).sum()); a["umx"] += float((1.0 / deg[m2].float()).sum()); a["edges"] += ei.size(1)
            if s_ in b.time_dict:                                   # recency of the *source* event relative to its seed
                me = (deg[dst] >= 2); age = (seed_time[b.batch_dict[s_][ei[0]]] - b.time_dict[s_][ei[0]]).float() / 86400.0
                rel_a = alpha.mean(1) * deg[dst].float()
                AGE.setdefault((layer_id, et), []).append(torch.stack([age[me], rel_a[me]], 1).cpu())
rows = []
for (lid, et), a in sorted(AS.items(), key=lambda kv: (kv[0][0], kv[0][1])):
    row = dict(layer=lid, edge=f"{et[0]} -> {et[2]}  [{rel_of(et)}]", nodes_deg_ge2=a["n"], norm_entropy=a["ratio"] / a["n"], max_attn=a["mx"] / a["n"], uniform_max=a["umx"] / a["n"])
    if (lid, et) in AGE:
        z = torch.cat(AGE[(lid, et)]).numpy(); z = z[np.random.default_rng(0).permutation(len(z))[:200_000]]
        row["spearman(attn, age)"] = spearmanr(z[:, 0], z[:, 1])[0] if len(z) > 50 else np.nan
    rows.append(row)
ATT = pd.DataFrame(rows)
if len(ATT): display(ATT[ATT.nodes_deg_ge2 >= 50].round(3))
else: print("no destination node had >= 2 incoming edges of one type in the analysis batches (expected only in the tiny smoke profile)")
print("norm_entropy ~ 1.0 -> near-uniform attention (GAT ~ mean);  spearman < 0 -> attends to more RECENT events.")
del batches, model; gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None

# %% [markdown]
# ### C2. HGT: which relations win the (joint) attention?
# HGT normalises attention over **all** incoming edges of a node, across relation types, so relations compete. For each layer and destination type we compare a relation's **share of the attention mass** with its **share of the edges** (what uniform attention would give it). `ratio > 1`: HGT up-weights that relation beyond its edge count; `< 1`: it down-weights it. We also report the normalised entropy of the joint attention distribution (1.0 = uniform). Compare the ranking with the knock-out table (A): if both agree, attention is an informative explanation here; if not, attention weights are not a faithful importance measure (Jain & Wallace, 2019), which is itself a finding.

# %%
HATT, HENT = pd.DataFrame(), pd.DataFrame()
if "hgt" in MODELS and all(ok(c) for c in FINAL["hgt"][:1]):
    model, cfg = load_final("hgt"); batches = cache_batches(cfg)
    MASS, NE, JE = {}, {}, {}
    with torch.no_grad():
        for b in batches:
            b = b.to(device); sink = []; model(b, attn_sink=sink); by = {}
            for lid, et, ei, alpha in sink:
                a = alpha.mean(1); key = (lid, et)
                MASS[key] = MASS.get(key, 0.0) + float(a.sum()); NE[key] = NE.get(key, 0) + int(ei.size(1))
                by.setdefault((lid, et[2]), []).append((ei[1], alpha))
            for (lid, d), lst in by.items():
                dst = torch.cat([x[0] for x in lst]); al = torch.cat([x[1] for x in lst])
                n = int(dst.max()) + 1; deg = torch.bincount(dst, minlength=n)
                ent = scatter(-(al * torch.log(al.clamp_min(1e-12))), dst, dim=0, dim_size=n, reduce="sum")
                m2 = deg >= 2
                if int(m2.sum()) == 0: continue
                rr = (ent[m2] / torch.log(deg[m2].float()).unsqueeze(1)).mean(1)
                acc_ = JE.setdefault((lid, d), [0, 0.0]); acc_[0] += int(m2.sum()); acc_[1] += float(rr.sum())
    rows = []
    for (lid, et), mass in MASS.items():
        grp = [k for k in MASS if k[0] == lid and k[1][2] == et[2]]
        tm, te = sum(MASS[k] for k in grp), sum(NE[k] for k in grp)
        rows.append(dict(layer=lid, dst=et[2], relation=f"{et[0]} -> {et[2]}  [{rel_of(et)}]", edges=NE[(lid, et)],
                         attn_share=mass / tm, edge_share=NE[(lid, et)] / te, ratio=(mass / tm) / (NE[(lid, et)] / te)))
    HATT = pd.DataFrame(rows).sort_values(["layer", "dst", "ratio"], ascending=[True, True, False])
    HENT = pd.DataFrame([dict(layer=l, dst=d, nodes_deg_ge2=v[0], joint_norm_entropy=v[1] / v[0]) for (l, d), v in sorted(JE.items())])
    last = HATT.layer.max()
    print(f"Attention share vs edge share for edges INTO the seed type '{entity}' at the last layer (layer {last}):")
    display(HATT[(HATT.layer == last) & (HATT.dst == entity)].round(3))
    print("All layers / destination types (edges >= 50):"); display(HATT[HATT.edges >= 50].round(3))
    print("Normalised entropy of HGT's joint attention (1 = uniform over all incoming edges):"); display(HENT.round(3))
    d_ = HATT[(HATT.layer == last) & (HATT.dst == entity)].copy(); d_["rel"] = d_.relation.str.extract(r"\[(.*)\]")[0]
    if "ko" in globals() and MODEL_NAME["hgt"] in ko.columns and len(d_) > 2:
        kk = ko.loc[ko.index.intersection(d_.rel), MODEL_NAME["hgt"]]
        rho = spearmanr(d_.set_index("rel").loc[kk.index, "ratio"], kk.values)[0]
        print(f"Spearman(HGT attention ratio, HGT knock-out AUC drop) over relations into {entity}: {rho:.2f}  (n={len(kk)})")
    del batches, model; gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None
else:
    print("HGT final checkpoint not available")

# %% [markdown]
# ### E. Self term vs messages: why do GAT and HGT not win?
# Three measurements on the same cached analysis subgraphs (seed-0 reference checkpoints):
# 1. **Reliance (knock-out at inference):** AUC drop when the self term `W_self x_v` is zeroed in every layer vs when all messages are removed.
# 2. **Contribution size:** mean L2 norm of the self term and of the summed messages, per layer and node type, and the **message share** = ||m|| / (||self|| + ||m||). (The sum of these two terms is what the LayerNorm sees, so their relative size is what matters.)
# 3. **Count sensitivity:** for the seed users at the last layer, the Spearman correlation between the size of each relation's message ||AGG_r(v)|| and the number of sampled neighbours of that relation. A sum should give a clearly positive correlation; mean-like operators (softmax attention, GAT; HGT's joint softmax) should give ~0, because a convex combination does not grow with the neighbour count.
# 
# Plus, for **GraphSAGE (sum)**, the Frobenius norms of the self weight `W_self` and of each relation's neighbour weight `W_neigh,r` into the user node, per layer (weights only; the contribution sizes above are the more meaningful comparison because inputs differ in scale).
# **Reading:** if GraphSAGE-sum's messages track counts (high Spearman) and GAT's/HGT's do not, while GAT/HGT lean more on the self path, the gap is the counting mechanism; Section 7e tests it causally.

# %%
SELFKO, SW_ACC, CNT_PTS = {}, {}, {}
for m in MODELS:
    model, cfg = load_final(m); batches = cache_batches(cfg)
    p0, y = predict(model, None, batches=batches); base = auc(y, p0)
    p_s, _ = predict(model, None, batches=batches, skip=frozenset([SELF])); p_m, _ = predict(model, None, batches=batches, skip=frozenset(RELS))
    SELFKO[MODEL_NAME[m]] = {"AUC (analysis seeds)": base, "drop without self term": base - auc(y, p_s), "drop without all messages": base - auc(y, p_m)}
    with torch.no_grad():
        for b in batches:
            b = b.to(device); probe = []; model(b, probe=probe); seed = b[entity].batch_size; last = len(probe) - 1
            for rec in probe:
                lid = rec["layer"]
                for nt, s in rec["self"].items():
                    ms = [o for et, o in rec["msg"].items() if et[2] == nt]
                    mt = torch.stack(ms).sum(0) if ms else torch.zeros_like(s)
                    sel = slice(0, seed) if nt == entity else slice(None)
                    sn, mn = s[sel].norm(dim=1), mt[sel].norm(dim=1)
                    a = SW_ACC.setdefault((m, lid, nt), dict(n=0, self=0.0, msg=0.0, share=0.0))
                    a["n"] += int(sn.numel()); a["self"] += float(sn.sum()); a["msg"] += float(mn.sum()); a["share"] += float((mn / (sn + mn + 1e-12)).sum())
                if lid == last:
                    for et, o in rec["msg"].items():
                        if et[2] != entity: continue
                        dg = rec["deg"][et][:seed].float(); nm = o[:seed].norm(dim=1); keep = dg > 0
                        CNT_PTS.setdefault((m, rel_of(et)), []).append(torch.stack([dg[keep], nm[keep]], 1).cpu())
    del batches, model; gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None

SELFKO = pd.DataFrame(SELFKO).T; print("Reliance: AUC drop at inference"); display(SELFKO.round(4))
SELFW = pd.DataFrame([dict(model=MODEL_NAME[m], layer=l, node_type=nt, nodes=a["n"], self_norm=a["self"] / a["n"], msg_norm=a["msg"] / a["n"], message_share=a["share"] / a["n"])
                      for (m, l, nt), a in sorted(SW_ACC.items()) if a["n"]])
print(f"Contribution sizes for the seed users ('{entity}'), every layer:"); display(SELFW[SELFW.node_type == entity].round(3))
rows = []
for (m, rel), pts in CNT_PTS.items():
    z = torch.cat(pts).numpy()
    if len(z) > 50: rows.append(dict(model=MODEL_NAME[m], relation=rel, users=len(z), mean_degree=z[:, 0].mean(), spearman_msgnorm_degree=spearmanr(z[:, 0], z[:, 1])[0]))
CNTCORR = pd.DataFrame(rows)
if len(CNTCORR):
    print("Count sensitivity at the last layer (seed users): Spearman(||message_r||, sampled degree_r)")
    display(CNTCORR.pivot_table(index="relation", columns="model", values="spearman_msgnorm_degree").round(3))
# GraphSAGE-sum weight norms into the user node
if "sum" in MODELS:
    model, _ = load_final("sum"); wr = []
    for i, layer in enumerate(model.layers):
        wr.append(dict(layer=i, weight="W_self (users)", fro_norm=float(layer.self_lin[entity].weight.norm())))
        for et in data.edge_types:
            if et[2] == entity: wr.append(dict(layer=i, weight=f"W_neigh [{rel_of(et)}]", fro_norm=float(layer.convs[EKEY(et)].lin_l.weight.norm())))
    SUMW = pd.DataFrame(wr); print("GraphSAGE (sum): weight norms into users"); display(SUMW.pivot_table(index="weight", columns="layer", values="fro_norm", sort=False).round(3)); del model
fig, axs = plt.subplots(1, 2, figsize=(14, 4))
d = SELFW[SELFW.node_type == entity]
for m in MODELS:
    dm = d[d.model == MODEL_NAME[m]]; axs[0].plot(dm.layer, dm.message_share, "o-", color=COLOR[m], label=MODEL_NAME[m])
axs[0].set_xlabel("layer"); axs[0].set_ylabel("message share ||m|| / (||self|| + ||m||)"); axs[0].set_title("How much of the user update comes from messages"); axs[0].legend(); axs[0].grid(alpha=.3)
rel0 = "posts.OwnerUserId"
for m in MODELS:
    if (m, rel0) in CNT_PTS:
        z = torch.cat(CNT_PTS[(m, rel0)]).numpy(); z = z[np.random.default_rng(0).permutation(len(z))[:3000]]
        axs[1].scatter(z[:, 0] + np.random.default_rng(1).uniform(-.15, .15, len(z)), z[:, 1] / np.median(z[:, 1]), s=4, alpha=.3, color=COLOR[m], label=MODEL_NAME[m])
axs[1].set_xlabel(f"sampled neighbours via {rel0} (jittered)"); axs[1].set_ylabel("message norm / its median"); axs[1].set_yscale("log"); axs[1].set_title("Does the message grow with the neighbour count?"); axs[1].legend(markerscale=4); axs[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/self_vs_messages.png", dpi=120); plt.show()

# %% [markdown]
# ### D. Do the architectures learn the same function? Ensembling and uncertainty
# * **Rank agreement:** Spearman correlation of test predictions (seed 0). Near 1.0 = interchangeable models.
# * **Ensembles:** rank-averaging seeds of one model estimates how much of the error is *variance*; rank-averaging *across* architectures estimates how much is *diversity*.
# * **Uncertainty:** paired bootstrap over test users for AUC differences (seed 0, model B - model A). If the 95% CI contains 0, the test set cannot separate the two. This quantifies test-set sampling noise only; seed-to-seed noise is in the mean +/- std table above.

# %%
names = list(PRED.keys())
sp = pd.DataFrame({a: {b: spearmanr(PRED[a][0]["test_p"], PRED[b][0]["test_p"])[0] for b in names} for a in names}); print("Spearman correlation of test predictions (seed 0):"); display(sp.round(3))
ens = {}
rk = lambda p: rankdata(p) / len(p)
for n in names:
    ens[f"{n}: single (mean of seeds)"] = np.mean([auc(y_te, z["test_p"]) for z in PRED[n]])
    if P["final_seeds"] > 1: ens[f"{n}: rank-avg of {P['final_seeds']} seeds"] = auc(y_te, np.mean([rk(z["test_p"]) for z in PRED[n]], 0))
gnn = [MODEL_NAME[m] for m in MODELS]
ens[f"{len(gnn)} architectures, seed 0 (rank-avg)"] = auc(y_te, np.mean([rk(PRED[n][0]["test_p"]) for n in gnn], 0))
ens["all GNN seeds x architectures (rank-avg)"] = auc(y_te, np.mean([rk(z["test_p"]) for n in gnn for z in PRED[n]], 0))
display(pd.Series(ens, name="test AUC").round(4).to_frame())

B = 200; brng = np.random.default_rng(0); idxs = [brng.integers(0, len(y_te), len(y_te)) for _ in range(B)]
def paired_ci(pa, pb):
    d = np.array([auc(y_te[i], pb[i]) - auc(y_te[i], pa[i]) for i in idxs]); return np.nanmean(d), np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
pairs = list(combinations(gnn, 2)) + [("mlp (L=0)", MODEL_NAME[MODELS[0]])]
tab = {f"{b} - {a}": dict(zip(["delta_AUC", "ci_low", "ci_high"], paired_ci(PRED[a][0]["test_p"], PRED[b][0]["test_p"]))) for a, b in pairs}
T = pd.DataFrame(tab).T; T["separable_by_test_set"] = (T.ci_low > 0) | (T.ci_high < 0); print("Paired bootstrap (seed 0), AUC difference B - A:"); display(T.round(4))

# %% [markdown]
# ## 11. Computational cost of accuracy
# 
# Three complementary views, because "cost" on Kaggle has two very different sources: **CPU neighbour sampling** (4 vCPUs) and **GPU compute**.
# 
# | View | What it isolates | Source |
# |---|---|---|
# | **(a) Controlled micro-benchmark** | Pure *architecture* cost: every model runs on the **identical cached subgraphs** already on the GPU, untrained weights (cost does not depend on weight values), at the REF config and at depths 1-6. Reports GPU ms per training step (forward + backward + optimiser), GPU ms per inference batch, microseconds per seed, and peak VRAM (model + optimiser + activations, the resident batches are subtracted). No sampler, no early stopping, no noise from other processes. | measured here |
# | **(b) Realised cost at the common REF config** | What training actually costs end-to-end at identical hyper-parameters (noise-floor seeds): seconds/epoch split into **sampler wait**, **compute** and **evaluation**, total time, throughput, peak VRAM. | run logs |
# | **(c) Cost of the accuracy actually achieved** | Each model at the matched reference config, plus every variant that has test results (+degree, training window, 150k users): test AUC, trainable params, train s/epoch, total training minutes, **minutes to reach a common target AUC**, **end-to-end inference latency** on the full test set (incl. sampling) and ms per 1k users, peak training and inference VRAM, and AUC gain over the MLP per extra minute of training / per extra 100k parameters. | final-run logs |
# 
# Notes: "peak VRAM" is `torch.cuda.max_memory_allocated` (tensors actually allocated); the PyTorch caching allocator reserves somewhat more (`peak_reserved_gb` in the CSV). The time-to-target uses the lowest of the three models' final validation-subset AUCs as the target, so every GNN reaches it; it is epoch-granular.

# %%
# ---- (a) controlled micro-benchmark on identical cached subgraphs
BENCH_FANS = [(16, 8), (16, 8, 4, 4, 4, 4)] if P["mini"] else [(16,), (16, 8), (16, 8, 4), (16, 8, 4, 4), (16, 8, 4, 4, 4, 4)]
N_BENCH = 3 if P["mini"] else 10
cuda = device.type == "cuda"
def _timeit(fn):
    _sync(); t = time.perf_counter(); fn(); _sync(); return time.perf_counter() - t
flush_loaders(); BENCH = []
for f in BENCH_FANS:
    ld = make_loader(make_input("train", perm_train[: N_BENCH * P["bs"]]), f, P["bs"], False, "uniform", pin=False)
    set_seed(0); gb = [b.to(device) for b in ld][:N_BENCH]; del ld
    nps = float(np.mean([b.num_nodes / b[entity].batch_size for b in gb]))
    for m in MODELS:
        model = opt = None
        try:
            gc.collect()
            if cuda: torch.cuda.empty_cache()
            base = torch.cuda.memory_allocated() if cuda else 0
            set_seed(0); model = build_model(cfg_of(m, fanout=f)); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if cuda: torch.cuda.reset_peak_memory_stats()
            def step(b):
                loss = F.binary_cross_entropy_with_logits(model(b), b[entity].y.float())
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            model.train(); step(gb[0])                                      # warm-up (allocator, cuDNN/cuBLAS handles)
            tr_t = [_timeit(lambda b=b: step(b)) for b in gb]
            tr_mb = (torch.cuda.max_memory_allocated() - base) / 2**20 if cuda else np.nan
            opt.zero_grad(set_to_none=True); opt = None; gc.collect()
            if cuda: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model.eval()
            with torch.no_grad():
                model(gb[0]); inf_t = [_timeit(lambda b=b: model(b)) for b in gb]
            inf_mb = (torch.cuda.max_memory_allocated() - base) / 2**20 if cuda else np.nan
            BENCH.append(dict(model=m, L=len(f), fanout=fan_str(f), nodes_seed=nps, params_trainable=n_par, train_ms_step=1e3 * np.median(tr_t),
                              infer_ms_batch=1e3 * np.median(inf_t), infer_us_per_seed=1e6 * np.median(inf_t) / P["bs"], train_peak_mb=tr_mb, infer_peak_mb=inf_mb))
        except Exception as e:
            if "out of memory" not in str(e).lower() and e.__class__.__name__ != "OutOfMemoryError": raise
            BENCH.append(dict(model=m, L=len(f), fanout=fan_str(f), nodes_seed=nps, note="OOM"))
        finally:
            model = opt = None; gc.collect()
            if cuda: torch.cuda.empty_cache()
    del gb; gc.collect()
    if cuda: torch.cuda.empty_cache()
BENCH = pd.DataFrame(BENCH)
print(f"Controlled micro-benchmark: batch = {P['bs']} seeds, median over {N_BENCH} identical cached batches, untrained weights, {device}.")
for col, t in [("train_ms_step", "GPU ms per TRAINING step (fwd+bwd+AdamW)"), ("infer_ms_batch", "GPU ms per INFERENCE batch"),
               ("train_peak_mb", "peak VRAM while training (MB, model+optimiser+activations)"), ("infer_peak_mb", "peak VRAM at inference (MB)"),
               ("params_trainable", "trainable parameters")]:
    print(t); tb = BENCH.pivot_table(index=["L", "fanout"], columns="model", values=col); tb.columns = [MODEL_NAME[c] for c in tb.columns]; display(tb.round(1))
_r2 = BENCH[BENCH.fanout == fan_str(REF["fanout"])].set_index("model")
if len(_r2) and "train_ms_step" in _r2 and MODELS[0] in _r2.index:
    b0 = MODELS[0]; print(f"Relative GPU cost at REF ({MODEL_NAME[b0]} = 1.0):"); display(pd.DataFrame({"train step": _r2.train_ms_step / _r2.loc[b0, "train_ms_step"],
                  "inference": _r2.infer_ms_batch / _r2.loc[b0, "infer_ms_batch"], "train VRAM": _r2.train_peak_mb / _r2.loc[b0, "train_peak_mb"]}).rename(index=MODEL_NAME).round(2))

# %%
# ---- (b) realised cost at the matched reference config and (c) cost of each variant that has test results
def _mn(rs, k):
    v = [_g(r, k) for r in rs]; return float(np.nanmean(v)) if len(v) else np.nan
rows = []
for label, rs in [("mlp (L=0)", MLP_RECS)] + [(MODEL_NAME[m], REF_RECS[m]) for m in MODELS]:
    if not rs: continue
    rows.append(dict(model=label, seeds=len(rs), val_auc=_mn(rs, "val_auc"), params_trainable=_mn(rs, "params_trainable"), params_message_passing=_mn(rs, "params_mp"),
                     train_s_epoch=_mn(rs, "train_sec_per_epoch"), sampler_s_epoch=_mn(rs, "sampler_sec_per_epoch"),
                     compute_s_epoch=_mn(rs, "train_sec_per_epoch") - _mn(rs, "sampler_sec_per_epoch"), eval_s_epoch=_mn(rs, "eval_sec_per_epoch"),
                     sampler_wait_frac=_mn(rs, "wait_frac"), seeds_per_s=_mn(rs, "seeds_per_sec_train"), total_train_min=_mn(rs, "sec_total") / 60,
                     train_peak_gb=_mn(rs, "peak_gb"), nodes_seed=_mn(rs, "nodes_per_seed")))
COST_REF = pd.DataFrame(rows).set_index("model")
print("(b) Realised cost at the matched reference config:"); display(COST_REF.round(3))

TARGET = float(min(stat(REF_RECS[m])[0] for m in MODELS))
def time_to(rec, tgt):
    for h in rec["history"]:
        if h["val_auc"] >= tgt - 1e-12: return h["t"]
    return np.nan
groups = [("mlp (L=0)", "mlp", False, MLP_RECS)] + [(MODEL_NAME[m], m, False, REF_RECS[m]) for m in MODELS]
groups += [(MODEL_NAME[m] + " +degree", m, True, recs(cfg_of(m, deg_feat=True))) for m in MODELS]
groups += [(MODEL_NAME[m] + f" window {WINDOW_FROM[:4]}+", m, True, recs(cfg_of(m, train_from=WINDOW_FROM), seeds=[0])) for m in MODELS]
groups += [(MODEL_NAME[m] + f" {N_BIG // 1000}k users", m, True, recs(cfg_of(m, n_train=N_BIG), seeds=[0])) for m in MODELS]
rows = []
for label, key, is_var, rs in groups:
    rs = [r for r in rs if "test_auc" in r]
    if not rs: continue
    c0 = rs[0]["cfg"]
    rows.append(dict(model=label, key=key, res=is_var, config=f"L{len(c0['fanout'])} {fan_str(c0['fanout'])} c{c0['channels']} {variant_of(c0)}", seeds=len(rs),
                     test_auc=_mn(rs, "test_auc"), test_std=float(np.std([r["test_auc"] for r in rs], ddof=1)) if len(rs) > 1 else np.nan, val_full_auc=_mn(rs, "val_full_auc"),
                     params_trainable=_mn(rs, "params_trainable"), params_message_passing=_mn(rs, "params_mp"), train_s_epoch=_mn(rs, "train_sec_per_epoch"),
                     sampler_s_epoch=_mn(rs, "sampler_sec_per_epoch"), epochs_run=_mn(rs, "epochs_run"), total_train_min=_mn(rs, "sec_total") / 60,
                     min_to_best=_mn(rs, "sec_to_best") / 60, min_to_target=float(np.nanmean([time_to(r, TARGET) for r in rs])) / 60,
                     train_peak_gb=_mn(rs, "peak_gb"), infer_test_s=_mn(rs, "infer_sec_test"), infer_ms_per_1k_users=_mn(rs, "infer_ms_per_1k"), infer_peak_gb=_mn(rs, "infer_peak_gb")))
COST_BEST = pd.DataFrame(rows).set_index("model")
if "mlp (L=0)" in COST_BEST.index:
    mlp = COST_BEST.loc["mlp (L=0)"]
    COST_BEST["gain_vs_mlp"] = COST_BEST.test_auc - mlp.test_auc
    COST_BEST["gain_per_extra_train_min"] = COST_BEST.gain_vs_mlp / (COST_BEST.total_train_min - mlp.total_train_min)
    COST_BEST["gain_per_extra_100k_params"] = COST_BEST.gain_vs_mlp / ((COST_BEST.params_trainable - mlp.params_trainable) / 1e5)
    COST_BEST.loc["mlp (L=0)", ["gain_per_extra_train_min", "gain_per_extra_100k_params"]] = np.nan
print(f"(c) Cost of the accuracy achieved (time-to-target AUC = {TARGET:.4f} on the val subset; 'res' column = variant row):")
display(COST_BEST.drop(columns=["key"]).round(4))

# %%
# ---- plots
Rall = results_df(final=False); Fall = results_df(final=True)
fig, axs = plt.subplots(2, 3, figsize=(18, 9.5)); axs = axs.ravel()
mk = {"sage": "o", "gat": "s", "sum": "^", "hgt": "D"}
# 1) accuracy vs trainable parameters
ax = axs[0]
for m in MODELS:
    d = Rall[(Rall.model == m) & (Rall.L > 0)]
    ax.scatter(d.params_trainable, d.val_auc, marker=mk[m], color=COLOR[m], alpha=.3, s=22)
    d = Fall[(Fall.model == m) & (Fall.L > 0) & (Fall.variant == "base")]
    if len(d): ax.errorbar(d.params_trainable.mean(), d.val_auc.mean(), yerr=d.val_auc.std() if len(d) > 1 else 0, marker=mk[m], color=COLOR[m], ms=11, mec="k", capsize=3, label=MODEL_NAME[m])
d = Rall[Rall.L == 0]; ax.scatter(d.params_trainable, d.val_auc, marker="x", color=COLOR["mlp"], s=40, label="no-graph MLP (L=0)")
ax.set_xscale("log"); ax.set_xlabel("trainable parameters (log)"); ax.set_ylabel("val AUC (subset)"); ax.set_title("Accuracy vs #params\n(faint: every sweep/deep run; big: matched reference finals, mean +/- sd)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
# 2) test AUC vs total training time
ax = axs[1]
for lab, r in COST_BEST.iterrows():
    m = r.key; ax.errorbar(r.total_train_min, r.test_auc, yerr=0 if np.isnan(r.test_std) else r.test_std, marker=("x" if m == "mlp" else mk[m]), color=COLOR[m],
                           mfc="none" if r.res else COLOR[m], ms=10, capsize=3, ls="none", label=lab)
ax.set_xlabel("total training time per run (min)"); ax.set_ylabel("test AUC"); ax.set_title("Accuracy vs training time\nfilled = matched reference, hollow = variants (+degree, window, 150k)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
# 3) where the epoch goes (REF)
ax = axs[2]; cr = COST_REF
ax.bar(cr.index, cr.sampler_s_epoch, label="sampler wait (CPU)", color="0.6")
ax.bar(cr.index, cr.compute_s_epoch, bottom=cr.sampler_s_epoch, label="compute (GPU + Python)", color="C0")
ax.bar(cr.index, cr.eval_s_epoch, bottom=cr.sampler_s_epoch + cr.compute_s_epoch, label="validation pass", color="C1", alpha=.6)
ax.set_ylabel("seconds / epoch"); ax.set_title("Realised time per epoch at REF config"); ax.tick_params(axis="x", rotation=15); ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
# 4) inference latency: end-to-end (selected configs) vs GPU-only (REF, micro-benchmark)
ax = axs[3]; cb = COST_BEST[~COST_BEST.res]
ax.bar(cb.index, cb.infer_ms_per_1k_users, color=[COLOR[k] for k in cb.key])
for i, v in enumerate(cb.infer_test_s): ax.text(i, cb.infer_ms_per_1k_users.iloc[i], f"{v:.0f}s total", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("ms per 1k users (end-to-end, incl. sampling)"); ax.set_title(f"Inference latency on the test set ({len(TEST_IDX):,} users)"); ax.tick_params(axis="x", rotation=15); ax.grid(alpha=.3, axis="y")
if "infer_us_per_seed" in BENCH:
    ax2 = ax.twinx(); br = BENCH[BENCH.fanout == fan_str(REF["fanout"])].set_index("model")
    ax2.plot([MODEL_NAME[m] for m in MODELS if m in br.index], [br.loc[m, "infer_us_per_seed"] for m in MODELS if m in br.index], "k*--", ms=10, label="GPU-only us/seed at REF")
    ax2.set_ylabel("GPU-only us per seed (REF, micro-benchmark)"); ax2.legend(fontsize=7, loc="upper left")
# 5) peak VRAM train vs inference (selected configs)
ax = axs[4]; xs = np.arange(len(cb)); w = .38
ax.bar(xs - w / 2, cb.train_peak_gb * 1024, w, label="training peak"); ax.bar(xs + w / 2, cb.infer_peak_gb * 1024, w, label="inference peak")
ax.set_xticks(xs); ax.set_xticklabels(cb.index, rotation=15); ax.set_ylabel("MB (max_memory_allocated)"); ax.set_title("Peak GPU memory (matched reference)"); ax.legend(); ax.grid(alpha=.3, axis="y")
# 6) GPU cost vs depth (micro-benchmark)
ax = axs[5]
if "train_ms_step" in BENCH:
    for m in MODELS:
        d = BENCH[BENCH.model == m].sort_values("L"); ax.plot(d.L, d.train_ms_step, mk[m] + "-", color=COLOR[m], label=f"{MODEL_NAME[m]} train step")
        ax.plot(d.L, d.infer_ms_batch, mk[m] + ":", color=COLOR[m], alpha=.7)
ax.set_yscale("log"); ax.set_xlabel("layers (L)"); ax.set_ylabel("GPU ms per batch (log)"); ax.set_title("GPU cost vs depth (solid = train step, dotted = inference)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
plt.suptitle("Computational cost of accuracy", fontsize=14); plt.tight_layout(); plt.savefig(f"{FIG_DIR}/cost_report.png", dpi=120); plt.show()

if "train_peak_mb" in BENCH:
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    for m in MODELS:
        d = BENCH[BENCH.model == m].sort_values("L")
        axs[0].plot(d.L, d.train_peak_mb, mk[m] + "-", color=COLOR[m], label=MODEL_NAME[m]); axs[1].plot(d.L, d.params_trainable / 1e6, mk[m] + "-", color=COLOR[m], label=MODEL_NAME[m])
    axs[0].set_title("peak training VRAM vs depth (MB, micro-benchmark)"); axs[1].set_title("trainable parameters vs depth (M)")
    for a in axs: a.set_xlabel("layers (L)"); a.grid(alpha=.3); a.legend(fontsize=7)
    plt.tight_layout(); plt.show()

# %%
# ---- the cost report in words (generated from the tables above)
cb = COST_BEST[(~COST_BEST.res) & (COST_BEST.key != "mlp")]
L_ = []
if len(cb):
    best = cb.test_auc.idxmax()
    L_.append(f"**Most accurate (test AUC):** {best} = {cb.test_auc.max():.4f}" + (f" (+{cb.loc[best, 'gain_vs_mlp']:.4f} over the no-graph MLP)" if "gain_vs_mlp" in cb else ""))
    L_.append(f"**Cheapest to train per epoch (matched reference config):** {cb.train_s_epoch.idxmin()} ({cb.train_s_epoch.min():.1f} s) vs most expensive {cb.train_s_epoch.idxmax()} ({cb.train_s_epoch.max():.1f} s).")
    L_.append(f"**Fastest to the common target AUC {TARGET:.3f}:** {cb.min_to_target.idxmin()} ({cb.min_to_target.min():.1f} min).")
    L_.append(f"**Lowest end-to-end inference latency:** {cb.infer_ms_per_1k_users.idxmin()} ({cb.infer_ms_per_1k_users.min():.0f} ms per 1k users; full test set {cb.loc[cb.infer_ms_per_1k_users.idxmin(), 'infer_test_s']:.0f} s).")
    L_.append(f"**Lowest / highest peak training VRAM:** {cb.train_peak_gb.idxmin()} ({1024 * cb.train_peak_gb.min():.0f} MB) / {cb.train_peak_gb.idxmax()} ({1024 * cb.train_peak_gb.max():.0f} MB).")
    if "gain_per_extra_train_min" in cb: L_.append(f"**Best accuracy per extra training minute:** {cb.gain_per_extra_train_min.idxmax()}; **per extra 100k parameters:** {cb.gain_per_extra_100k_params.idxmax()}.")
if len(COST_REF) and "sampler_wait_frac" in COST_REF:
    L_.append(f"**Sampler share of training time at REF:** {100 * COST_REF.drop(index='mlp (L=0)', errors='ignore').sampler_wait_frac.mean():.0f}% on average (a high share means the CPU, not the architecture, sets the wall-clock cost).")
enc_share = 100 * (1 - COST_REF.params_message_passing / COST_REF.params_trainable).drop(index="mlp (L=0)", errors="ignore")
if len(enc_share): L_.append(f"**Share of parameters in the shared encoder + head (REF):** {enc_share.min():.0f}-{enc_share.max():.0f}%, so differences in #params between architectures are small relative to the total.")
if "train_ms_step" in BENCH:
    br = BENCH[BENCH.fanout == fan_str(REF["fanout"])].set_index("model")
    b0 = MODELS[0]
    if b0 in br.index: L_.append(f"**Pure GPU training-step cost at REF relative to {MODEL_NAME[b0]}:** " + ", ".join(f"{MODEL_NAME[m]} x{br.loc[m, 'train_ms_step'] / br.loc[b0, 'train_ms_step']:.2f}" for m in MODELS if m in br.index) + ".")
    dd = BENCH.dropna(subset=["train_ms_step"]); lmax = dd.L.max(); lmin = 2 if 2 in dd.L.values else dd.L.min()
    if lmax > lmin: L_.append(f"**Depth {lmin} -> {lmax} multiplies the GPU step time by** " + ", ".join(f"{MODEL_NAME[m]} x{dd[(dd.model == m) & (dd.L == lmax)].train_ms_step.mean() / dd[(dd.model == m) & (dd.L == lmin)].train_ms_step.mean():.1f}" for m in MODELS) + ".")
display(Markdown("### Cost report: summary\n" + "\n".join(f"* {l}" for l in L_)))

# %% [markdown]
# ## 12. Reload the saved best models and evaluate them (round-trip check)
# 
# Rebuilds every saved bundle **from the file only** (`load_bundle`), samples the test set with the bundle's own fanout and temporal strategy, and compares the AUC with the stored one. Small differences (~1e-3) are expected with `uniform` temporal sampling, because the sampled neighbourhoods are random; `last` is essentially deterministic.
# 
# **In a new notebook**, the minimum is:
# ```python
# # 1) rebuild `data`, `task`, `TI` exactly as in Section 1 (same HashTextEmbedder, same rel-stack version)
# # 2) load
# import sys; sys.path.insert(0, "/kaggle/input/<your-saved-output>/best_models_v4_fast")
# from relgnn_models import load_bundle
# model, bundle = load_bundle(".../hgt_best.pt", device="cuda")
# cfg = bundle["cfg"]               # fanout, temporal, channels, res, lr, seed ...
# # 3) NeighborLoader(data, num_neighbors=list(cfg["fanout"]), time_attr="time", input_nodes=(task.entity_table, nodes),
# #                   input_time=times, temporal_strategy=cfg["temporal"], batch_size=512, ...)  -> model(batch) gives logits
# ```

# %%
rows = []
for m in MODELS + ["mlp"]:
    path = f"{BEST_DIR}/{m}_best.pt"
    if not os.path.exists(path): continue
    model, bun = load_bundle(path, device)
    c = bun["cfg"]
    ld = make_loader(make_input("test", TEST_IDX), tuple(c["fanout"]), 2 * P["bs"], False, c["temporal"], pin=False)
    set_seed(0); t0 = time.time(); p, y = predict(model, ld); dt = time.time() - t0
    rows.append(dict(model=m, file=os.path.basename(path), config=f"L{len(c['fanout'])} {fan_str(c['fanout'])} c{c['channels']} {c['temporal']}{' +res' if c.get('res') else ''} seed{c['seed']}",
                     stored_test_auc=bun["metrics"].get("test_auc"), reloaded_test_auc=auc(y, p), abs_diff=abs(auc(y, p) - bun["metrics"].get("test_auc", np.nan)), infer_s=dt))
    del model, ld; gc.collect()
RELOAD = pd.DataFrame(rows); display(RELOAD.round(4))

# %% [markdown]
# ## 13. Export

# %%
allr = results_df(final=False); finr = results_df(final=True)
allr.to_csv(f"{WORK}/all_runs_v4_{PROFILE}.csv", index=False); finr.to_csv(f"{WORK}/final_runs_v4_{PROFILE}.csv", index=False)
OUT = {"sweeps": SW, "sweep_z": EFF.reset_index(), "depth": DPT, "depth_verdict": VER, "residuals": RES_TAB, "one_hop": ONEHOP, "one_hop_contrasts": ONEHOP_C,
       "count_mechanism": CNT_TAB, "training_window": WIN_TAB, "capacity_150k": CAP_TAB, "matched_comparison": agg.reset_index(),
       "relation_knockout": ko.reset_index(), "stratified_auc": SB.reset_index(), "attention_gat": ATT, "attention_hgt": HATT, "attention_hgt_entropy": HENT,
       "self_knockout": SELFKO.reset_index(), "self_vs_messages": SELFW, "count_sensitivity": CNTCORR,
       "cost_microbenchmark": BENCH, "cost_ref": COST_REF.reset_index(), "cost_variants": COST_BEST.reset_index(), "reload_check": RELOAD}
for nme, df_ in OUT.items():
    if df_ is not None and len(df_): df_.to_csv(f"{WORK}/{nme}_v4_{PROFILE}.csv", index=False)
print("saved CSVs + results jsonl + preds + checkpoints + figures in", WORK, "| best-model bundles in", BEST_DIR)

# %% [markdown]
# ## How to read the outputs (question -> evidence)
# 
# | Question | Where | Supports the hypothesis | Contradicts it |
# |---|---|---|---|
# | Q1 which knobs matter | 7a z-table | only time encoder off and fanout (4,2) with |z| >= 2 | other levels with |z| >= 2 in all three models |
# | Q2 depth | 7b depth table, verdict, plot | L1 -> L2 small, L3/L4/L6 no gain; cost and VRAM grow fast | any L >= 4 with z >= 2 vs best shallow |
# | Q3 residuals | 7c | 2 layers: none ~ post ~ pre; 6 layers: pre-norm/JK >= plain 6 layers, not above best shallow | pre-norm clearly better at 2 layers (then the post-norm design was the problem) |
# | Q4 counts | 7e | GAT/HGT + degree close the gap to GraphSAGE-sum | gaps unchanged |
# | Q5 self vs messages | 10E | sum: Spearman(message, degree) clearly > 0; GAT/HGT ~ 0 | similar count sensitivity across models |
# | Q6 one hop | 7d | (64, 8) - (64) within 2 SE | hop 2 adds > 2 SE |
# | Q7 drift | 7f | window run better on full val / test | worse or no change |
# | Q8 capacity | 7g | data gain > 0; L3 - L2 interaction ~ 0 | L3 starts to win at 150k |
# 
# ## Known limitations
# * **Single runs** for depth 4/6, the 6-layer residual / JK runs, one-hop, training window and 150k: z between 2 and 3 there is suggestive only.
# * **sigma from 9 runs** (3 models x 3 seeds): its own uncertainty is roughly 0.65x-2.2x.
# * **Fixed learning rates** from the previous sweep (flat within ~1 sigma); 8-epoch cap with patience 2 (runs marked `CAP` were still improving).
# * **Fixed training subset** (60k of 1.36M); sigma covers optimisation + sampling noise, not data-sampling noise.
# * **Degree features** use sampled (fanout-capped) counts on purpose, to equalise information with the sum aggregator; true counts would add information beyond it.
# * **Knock-out and self-term knock-out** measure reliance under a distribution shift, not causal effects; attention weights are not guaranteed to be faithful explanations.
# * **Hash text embedder**: text conclusions out of scope.
