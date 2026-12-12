# %% [markdown]
# # Relational GNNs on `rel-trial` / `study-outcome`: aggregators, depth, residuals and compute cost
# 
# **Task:** predict whether a clinical trial (a row of `studies`) will achieve its **primary outcome** (binary, metric = ROC-AUC). Source: ClinicalTrials.gov (AACT) as packaged by RelBench; only rows dated before the seed time are visible (temporal sampling).
# **Models:** one shared relational GNN with four message-passing operators: **GraphSAGE (mean)**, **GATv2 (attention)**, **Sum-aggregation (GIN-style)** and **HGT (Heterogeneous Graph Transformer)**.
# 
# **Contents**
# 1. Four models (SAGE, GATv2, Sum, **HGT**) in one shared block, so only the aggregator differs.
# 2. **Depth probe up to 6 layers** with a residual control and **several seeds** (Stage 2b + Section 7b).
# 3. **Best models saved as self-contained files** (`best_models_rel-trial_<profile>/<model>_best.pt` + `relgnn_models.py`) with a reload-and-evaluate check (Sections 9c, 13).
# 4. **Residual-connection ablation** on every model's selected configuration (Section 9b).
# 5. **Compute cost report** (Section 12): time per epoch (sampler / compute / eval), total training time, time-to-target AUC, end-to-end inference latency, a controlled GPU micro-benchmark, trainable parameters, peak VRAM, AUC vs params and AUC vs time.
# 
# ## What is different about rel-trial (and why the notebook differs from the rel-stack one)
# | Property | Consequence for the study |
# |---|---|
# | **Small task**: ~12k training seeds, under 1k val and under 1k test seeds (printed in Section 1) | Training is cheap (seconds per epoch), but **noise is large**: AUC on ~900 seeds has a standard error of roughly 0.015-0.02. So the profiles use the **full** training set, more epochs, **more seeds** (noise floor, finals and the depth probe), and the whole validation set is the selection set. Read every difference in sigma units. |
# | **Bridge tables** (`conditions_studies`, `facilities_studies`, `sponsors_studies`, `interventions_studies`) are rows with two foreign keys | Path lengths are long: study (hop 0) -> bridge row (1) -> condition / facility / sponsor / intervention (2) -> other bridge rows (3) -> **other studies (4)** -> *their* outcomes and analyses (5). Any "track record" signal (e.g. how a sponsor's earlier trials went) needs **4-5 hops**. This makes rel-trial a **harder test** of the "no gain beyond 3 layers" hypothesis than rel-stack. |
# | Dimension tables (`conditions`, `facilities`, `sponsors`, `interventions`) have **no time column** and very high degree | The temporal sampler cannot filter them by time, so fanout truncation is severe at hop 3. The diagnostics treat untimed tables explicitly, and the fanout sweep goes up to (128, 64), RelBench's default width. |
# | **Text-heavy** studies table (titles, summaries, eligibility criteria) | The cheap hash text embedder (here 16 dims) carries little semantic signal; text conclusions remain out of scope, and absolute AUCs will be below text-aware baselines. |
# | RelBench reports that on this task a from-scratch GNN does **not** clearly beat a tuned LightGBM on hand-made features (both around 0.69-0.70 test AUC in the RelBench paper) | Expect **modest** gains from the graph over the no-graph MLP, much smaller than on rel-stack. The interesting questions are *where* the signal sits (which relations, which depth), not the absolute number. |
# 
# ## How the study is designed
# | Design decision | Why |
# |---|---|
# | One shared architecture; *only the aggregator changes* | Differences are attributable to the aggregation function. RelBench's stock `HeteroGAT` has no self-term, its `HeteroGraphSAGE` does not trim sampled subgraphs, and PyG's `HGTConv` hard-wires a gated skip; mixing them would confound the comparison and the residual ablation. |
# | Third model = **sum** (GIN-style) | Mean and softmax-attention cannot see neighbour **counts** (Xu et al., 2019). Counts are plausible signals here (number of sites, conditions, interventions, sponsors). |
# | Fourth model = **HGT** (Hu et al., WWW 2020) | Type-specific Q/K/V, relation-specific attention/message matrices, learned relation prior, and one softmax across **all** relation types (relations compete for attention). |
# | OFAT sweeps around a reference config; noise floor first; per-model LR sweep | Isolate one factor per plot; express effects in sigma units; avoid an LR tuned for one model. |
# | Selection on the **validation set**; **test touched only for final configs**; saved "best" model chosen by validation AUC only | No test leakage. |
# | Selection rule = cheapest config within 1 sigma of the best | Avoids the winner's curse. |
# 
# ## Hypotheses (written *before* running)
# * **H1 relational signal:** L=0 -> L=1 gives the largest step (hop 1 brings the study's own design, eligibility, bridge rows and any earlier outcomes/withdrawals); L=2 adds the dimension nodes (conditions, sponsors, facilities, interventions); **gains overall are modest** (see the RelBench note above).
# * **H2 fanout saturation:** AUC saturates once k exceeds the typical number of bridge rows per study; very wide fanout adds noise from high-degree dimension nodes.
# * **H3 recency:** `last` vs `uniform` matters little for the study's own rows (they share its dates) and mainly changes *which* other-study rows are seen at hops >= 3; expect |delta| < 2 sigma at REF depth.
# * **H4 time encoding:** removing the relative-time encoder hurts less than on rel-stack (outcome is a property of the trial, not of recent activity), but not zero (trial era / start-date effects).
# * **H5 aggregator:** sum >= mean ~ attention if counts (sites, conditions) carry signal; the gap shrinks at small k.
# * **H6 attention is ~uniform:** GAT's normalised attention entropy is close to 1, so GAT ~ SAGE within noise.
# * **H7 capacity:** channels > 64 help little; with ~12k labelled studies the learning curve is still rising (data-limited).
# * **H8 where graphs help:** the gain over the no-graph MLP grows with the study's **relational context size** (number of linked rows before the seed time); studies with sparse context stay near MLP level.
# * **H9 depth beyond 3 does not help:** L=4 and L=6 are within 2 sigma of (or below) the best L<=3 model, also with residual connections. Reasons: over-smoothing (Li et al., 2018; Oono & Suzuki, 2020), over-squashing through high-degree dimension nodes (Alon & Yahav, 2021), and fanout-4 samples of other studies being too small to estimate a "track record". **What would refute it here:** L>=4 is where other studies first appear, so a > 2 sigma gain at L4-L6 would mean cross-study (sponsor / site / condition) history is predictive and reachable.
# * **H10 residuals:** at the (shallow) selected configs a residual changes AUC by < 2 sigma; at L=6 residual >= plain.
# * **H11 HGT:** HGT ~ GAT within noise at higher cost; its relation-level attention shares rank relations like the knock-out analysis.
# * **H12 cost:** the shared tabular encoder holds most parameters (the studies table is wide); per-epoch wall time is partly sampler-bound; GAT/HGT cost the most GPU time and VRAM; cost grows with depth roughly like the receptive field.
# 
# ## How to run on Kaggle
# 1. Settings: **Accelerator = GPU (T4 x2 or P100)**, **Internet = on**. Only one GPU is used.
# 2. Run with `PROFILE = "smoke"` first to verify the pipeline end-to-end.
# 3. Read the **per-stage runtime estimate** printed in Section 6. Because the task is small, `standard` (full training set, 20 epochs, 5 seeds for noise floor and finals, 3 seeds for the depth probe) should fit comfortably in one session; `fast` is a quicker first pass. Stage toggles (`RUN = dict(...)`) skip the deep probe, residual ablation or learning curve.
# 4. Resumable: finished runs are appended to `results_rel-trial_v2_<profile>.jsonl` in `/kaggle/working`; re-running skips them.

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

# ------------------------------------------------------------------ dataset / task
DATASET, TASK_NAME = "rel-trial", "study-outcome"
TEXT_DIM = 16          # hashed bag-of-words dims for text columns (cache dir depends on it)

# ------------------------------------------------------------------ budget profiles (small task: full train set, more epochs and more seeds)
PROFILE = "standard"      # <-- "smoke" | "fast" | "standard" | "thorough"   (start with smoke!)
ALL = 10**9            # "use everything" (capped to the split size later)
PROFILES = {
    #            train seeds  val seeds  epochs patience batch analysis-seeds seeds: final / noise floor / depth probe  cap on val/test eval  mini-sweeps
    "smoke":    dict(n_train=2_000, n_val=ALL, epochs=2,  patience=2, bs=128, n_ana=ALL, final_seeds=1, nf_seeds=1, deep_seeds=1, eval_cap=None, mini=True),
    "fast":     dict(n_train=ALL,   n_val=ALL, epochs=10, patience=3, bs=256, n_ana=ALL, final_seeds=3, nf_seeds=3, deep_seeds=2, eval_cap=None, mini=False),
    "standard": dict(n_train=ALL,   n_val=ALL, epochs=20, patience=5, bs=256, n_ana=ALL, final_seeds=5, nf_seeds=5, deep_seeds=3, eval_cap=None, mini=False),
    "thorough": dict(n_train=ALL,   n_val=ALL, epochs=30, patience=6, bs=256, n_ana=ALL, final_seeds=5, nf_seeds=5, deep_seeds=5, eval_cap=None, mini=False),
}
P = PROFILES[PROFILE]
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
TAG = f"{DATASET}_v2_{PROFILE}"
RES_PATH = f"{WORK}/results_{TAG}.jsonl"
PRED_DIR = f"{WORK}/preds_{TAG}";  CKPT_DIR = f"{WORK}/ckpt_{TAG}";  FIG_DIR = f"{WORK}/figs_{TAG}"
BEST_DIR = f"{WORK}/best_models_{DATASET}_{PROFILE}"
CACHE_DIR = f"{WORK}/{DATASET}_cache_hash{TEXT_DIM}"
for d in (PRED_DIR, CKPT_DIR, FIG_DIR, CACHE_DIR, BEST_DIR): os.makedirs(d, exist_ok=True)
NUM_WORKERS = min(3, max(1, (os.cpu_count() or 4) - 1))
print(f"{DATASET}/{TASK_NAME} | profile={PROFILE}  workers={NUM_WORKERS}  results -> {RES_PATH}")

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
def rss_gb():
    return psutil.Process().memory_info().rss / 1e9 if psutil is not None else float("nan")

# %% [markdown]
# ## 1. Data and graph construction
# 
# Row -> node, table -> node type, foreign key -> edge (both directions), column -> feature (via PyTorch Frame). The schema table printed below lists every table's size, time column (or none) and foreign keys: read it with the hop diagram from the introduction (study -> bridge row -> dimension node -> bridge row -> other study -> its outcomes).
# * **Text columns use a cheap hashed bag-of-words embedder** (`TEXT_DIM` dims, first 64 tokens) instead of GloVe: fast and download-free, but with little semantic signal. rel-trial is text-heavy, so this lowers absolute AUC; it affects all models equally, so the *comparisons* stay valid.
# * **Test labels** are masked by default in RelBench (`mask_input_cols=True` for test). We request them unmasked for local evaluation, and only touch them for the final configs.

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

tabs = {"train": task.get_table("train"), "val": task.get_table("val"), "test": task.get_table("test", mask_input_cols=False)}
TI = {s: get_node_train_table_input(tabs[s], task) for s in tabs}
assert all(TI[s].target is not None for s in TI), "labels missing"
print({s: len(TI[s].nodes[1]) for s in TI})

# %%
from torch_frame import stype
for nt in data.node_types:
    x = data[nt].tf.feat_dict.get(stype.numerical)
    if x is not None:
        mu = torch.nanmean(x, dim=0, keepdim=True).nan_to_num(0.0)
        x = torch.where(torch.isnan(x), mu.expand_as(x), x)
        data[nt].tf.feat_dict[stype.numerical] = x.nan_to_num(0.0, posinf=0.0, neginf=0.0)
print("studies numerical NaNs left:", int(torch.isnan(data["studies"].tf.feat_dict[stype.numerical]).sum()))

# %% [markdown]
# ### 1a. Diagnostics: what does the *label* and the *neighbourhood* look like?
# These two views decide how we read the later results: (i) is the task stationary over time (affects how well training generalises to the future test window), (ii) how heavy-tailed are degrees (decides what fanout can possibly do).

# %%
# ---- (i) label rate and seed volume over time, per split
g = pd.concat([tabs[s].df.groupby(tabs[s].time_col)[task.target_col].agg(rate="mean", n="size").reset_index().assign(split=s) for s in tabs])
summ = pd.DataFrame({s: dict(rows=len(tabs[s].df), positives=int(tabs[s].df[task.target_col].sum()), positive_rate=tabs[s].df[task.target_col].mean(),
                             n_timestamps=tabs[s].df[tabs[s].time_col].nunique(),
                             start=tabs[s].df[tabs[s].time_col].min(), end=tabs[s].df[tabs[s].time_col].max()) for s in tabs}).T
display(summ)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
for s, c in zip(["train", "val", "test"], ["C0", "C1", "C3"]):
    d = g[g.split == s]; ax[0].plot(d[tabs[s].time_col], d.rate, "o-", ms=3, color=c, label=s); ax[1].plot(d[tabs[s].time_col], d.n, "o-", ms=3, color=c, label=s)
ax[0].set_title("positive rate per seed timestamp"); ax[1].set_title("# seeds per timestamp"); ax[0].legend(); fig.autofmt_xdate(); plt.tight_layout(); plt.show()

# ---- (ii) temporal degree of seed entities along every FK that points *into* the entity table
node_time = {nt: data[nt].time.numpy() for nt in data.node_types if "time" in data[nt]}
def rel_of(et):
    """Relation name shared by the forward and reverse edge type of one foreign key, e.g. 'outcomes.nct_id'."""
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
    """# neighbours of each (node, seed_time) along et with row time <= seed_time (and > seed_time-window if given).
    Source tables without a time column are always visible to the temporal sampler, so all their rows count."""
    indptr, col = CSR[et]; st = indptr[ids]; cnt = indptr[ids + 1] - st; total = int(cnt.sum())
    if total == 0: return np.zeros(len(ids), dtype=np.int64)
    pos = np.repeat(np.arange(len(ids)), cnt)
    idx = np.repeat(st, cnt) + np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    src_t = node_time.get(et[0])
    if src_t is None:
        ok_ = np.ones(total, dtype=bool)
    else:
        nt_ = src_t[col[idx]]; ok_ = nt_ <= ts[pos]
        if window is not None: ok_ &= nt_ > ts[pos] - window
    return np.bincount(pos[ok_], minlength=len(ids))

_r = np.random.default_rng(0); vi = _r.choice(len(TI["val"].nodes[1]), min(30_000, len(TI["val"].nodes[1])), replace=False)
vid, vts = TI["val"].nodes[1].numpy()[vi], TI["val"].time.numpy()[vi]
D = pd.DataFrame({rel_of(et): temporal_deg(et, vid, vts) for et in in_ets})
KS = [4, 8, 16, 32, 64, 128]
print(f"Temporal degree of val seeds per relation into '{entity}' (rows visible at the seed time):")
display(pd.DataFrame({"mean": D.mean(), "p50": D.median(), "p90": D.quantile(.9), "p99": D.quantile(.99), "max": D.max(), "% zero": 100 * (D == 0).mean(),
                      "source has time": [et[0] in node_time for et in in_ets]}).round(1))
print("% of seeds whose neighbourhood is TRUNCATED by fanout k (degree > k), per relation:")
tr_tab = pd.DataFrame({k: (D > k).mean() * 100 for k in KS}).T; tr_tab.index.name = "k"; display(tr_tab.round(1))
# degree of the untimed dimension tables (hop 2 -> hop 3): how many bridge rows hang off one condition / facility / sponsor?
dim_rows = []
for et in data.edge_types:
    s, _, d = et
    if d != entity and d not in node_time and s in node_time:
        deg = np.bincount(data[et].edge_index[1].numpy(), minlength=data[d].num_nodes)
        dim_rows.append(dict(relation=f"{s} -> {d}", mean=deg.mean(), p50=np.median(deg), p99=np.quantile(deg, .99), max=deg.max()))
if dim_rows:
    print("Degree of untimed dimension nodes (all time, i.e. an upper bound): this is where fanout truncates hop 3 hardest:"); display(pd.DataFrame(dim_rows).round(1))

# %% [markdown]
# ## 2. Fixed data subsets and loaders
# 
# * **Train set:** the profile's `n_train` seeds as nested prefixes of one fixed permutation (in `fast`/`standard` that is the **whole** training set; the learning curve uses the prefixes).
# * **Validation set:** with < 1k validation seeds, the **whole validation set** is used for model selection and early stopping (identical across runs, so differences are paired). "val subset" and "full val" in the tables are therefore the same seeds here.
# * **Test:** only evaluated for the final configs.
# * Neighbour sampling is **temporal** (`time_attr`): a seed at time *t* only sees rows with time <= *t*. Tables without a time column (the dimension tables) are always visible. Strategy `uniform` or `last` is one of the studied factors.
# * Loaders are cached (LRU) so consecutive runs with the same fanout reuse sampler workers.

# %%
rng = np.random.default_rng(1234)
N_TR, N_VA, N_TE = (len(TI[s].nodes[1]) for s in ["train", "val", "test"])
perm_train = rng.permutation(N_TR)
P["n_train"] = min(P["n_train"], N_TR)
val_idx = np.sort(rng.choice(N_VA, min(P["n_val"], N_VA), replace=False))
cap = P["eval_cap"]
VALFULL_IDX = np.arange(N_VA) if cap is None else np.sort(rng.choice(N_VA, min(cap, N_VA), replace=False))
TEST_IDX    = np.arange(N_TE) if cap is None else np.sort(rng.choice(N_TE, min(cap, N_TE), replace=False))
ana_idx = np.sort(rng.choice(val_idx, min(P["n_ana"], len(val_idx)), replace=False))   # fixed seeds for knock-out / attention analyses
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
def get_loader(kind, fanout, temporal, bs, n_train=None):
    key = (kind, n_train if kind == "train" else None, tuple(fanout), temporal, bs)
    if key in _LOADERS:
        _LOADERS.move_to_end(key); return _LOADERS[key]
    inp = {"train": lambda: make_input("train", perm_train[:n_train]), "val": lambda: make_input("val", val_idx),
           "val_full": lambda: make_input("val", VALFULL_IDX), "test": lambda: make_input("test", TEST_IDX)}[kind]()
    _LOADERS[key] = make_loader(inp, fanout, bs, shuffle=(kind == "train"), temporal=temporal, persistent=NUM_WORKERS > 0 and kind in ("train", "val"))
    while len(_LOADERS) > 4: _LOADERS.popitem(last=False)
    return _LOADERS[key]
def flush_loaders():
    _LOADERS.clear(); gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()

# %% [markdown]
# ## 3. One relational GNN, four aggregators
# 
# ```
# x_v  = Encoder_type(v)(row features)  +  TimeEnc_type(v)(seed_time - row_time)      # RelBench encoders, shared by all models
# m_v  = sum_over_edge_types AGG_r({x_u : u in N_r(v)})          (SAGE / Sum / GATv2: one operator per relation, summed)
#      = HGT({x_u : u in N(v), all relation types jointly})      (HGT: one softmax across all relations)
# h_v' = Dropout( ReLU( LayerNorm_type(v)( W_self,type(v) x_v + m_v ) ) )
# x_v <- h_v'            (plain)          or          x_v <- x_v + h_v'        (residual ablation, `res=True`)
# logit = MLP( x_seed )
# ```
# * `AGG` is the **only** thing that differs between models: `mean` (GraphSAGE), `GATv2` attention (Brody et al. 2022), `sum` (GIN-style), or HGT.
# * **HGT implementation.** Follows Hu et al. (2020), Eq. 1-4: type-specific linear maps K/Q/V per node type, per-relation attention matrix `W_ATT`, per-relation message matrix `W_MSG`, learned per-relation prior `mu`, 4 heads, softmax over *all* incoming edges of *all* types into a node, then a target-type-specific output linear (A-Linear). Two deliberate departures, both to keep the comparison clean: (i) HGT's own gated residual is **removed** (the shared block supplies self-term/LayerNorm, and residuals are a separate ablation; PyG's `HGTConv` hard-wires a gated skip); (ii) HGT's relative temporal encoding is played by the shared RelBench temporal encoder, which encodes the same quantity (seed time - row time) for every node.
# * **Residual option** (`res=True`): identity skip around every layer, `x <- x + layer(x)` (ResGCN form, Li et al. 2019). It adds no parameters, so any change is due to optimisation/information flow, not capacity.
# * Sampled subgraphs are **trimmed per layer** (`trim_to_layer`). **L=0** is the no-graph MLP baseline.
# * The model code is written to **`relgnn_models.py`** (next cell) and imported. Saved best-model bundles contain the weights, the config and everything needed to rebuild the encoders, so `relgnn_models.load_bundle(path)` rebuilds a model in any notebook.

# %%
# %%writefile relgnn_models.py
"""Relational GNN models for RelBench (rel-trial study, v2).
Self-contained: copy this file next to a saved bundle and call `load_bundle(path)` to rebuild a trained model."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATv2Conv, LayerNorm
from torch_geometric.utils import trim_to_layer, scatter, softmax as pyg_softmax
from relbench.modeling.nn import HeteroEncoder, HeteroTemporalEncoder

MODEL_NAME = {"sage": "SAGE (mean)", "gat": "GATv2 (attention)", "sum": "Sum (GIN-style)", "hgt": "HGT (transformer)"}
HEADS = 4


def EKEY(et):
    return "__".join(et)


def rel_of(et):
    """Relation name shared by the forward and reverse edge type of one foreign key, e.g. 'outcomes.nct_id'."""
    s, r, d = et
    if r.startswith("rev_f2p_"): return f"{d}.{r[len('rev_f2p_'):]}"
    if r.startswith("f2p_"):     return f"{s}.{r[len('f2p_'):]}"
    return r


def make_conv(kind, C):
    if kind == "sage": return SAGEConv((C, C), C, aggr="mean", root_weight=False)
    if kind == "sum":  return SAGEConv((C, C), C, aggr="sum",  root_weight=False)
    if kind == "gat":  return GATv2Conv((C, C), C // HEADS, heads=HEADS, concat=True, add_self_loops=False, dropout=0.0)
    raise ValueError(kind)


class HGTConvRel(nn.Module):
    """One HGT message-passing step (Hu et al., WWW 2020, Eq. 1-4) WITHOUT the built-in gated residual.
    score(e=(s->t), r) = <Q_tau(t) x_t , W_ATT[r] K_tau(s) x_s> * mu[r] / sqrt(d)      (per head)
    alpha = softmax over ALL incoming edges of t, across all relation types
    m_t   = A-Linear_tau(t)( concat_heads sum_e alpha_e * W_MSG[r] V_tau(s) x_s )"""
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

    def forward(self, x_dict, ei_dict, skip=frozenset(), sink=None, layer_id=0):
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
            if sink is not None:
                o = 0
                for et, ei, _, _ in lst:
                    e = ei.size(1); sink.append((layer_id, et, ei, alpha[o:o + e].detach())); o += e
        return out


class HeteroLayer(nn.Module):
    def __init__(self, kind, node_types, edge_types, C, dropout):
        super().__init__()
        self.kind = kind
        self.self_lin = nn.ModuleDict({nt: nn.Linear(C, C) for nt in node_types})
        if kind == "hgt":
            self.hgt = HGTConvRel(node_types, edge_types, C)
        else:
            self.convs = nn.ModuleDict({EKEY(et): make_conv(kind, C) for et in edge_types})
        self.norms = nn.ModuleDict({nt: LayerNorm(C, mode="node") for nt in node_types})
        self.drop = nn.Dropout(dropout)

    def forward(self, x_dict, ei_dict, skip, sink, layer_id):
        out = {nt: self.self_lin[nt](x) for nt, x in x_dict.items()}
        if self.kind == "hgt":
            for d, m in self.hgt(x_dict, ei_dict, skip, sink, layer_id).items():
                out[d] = out[d] + m
        else:
            for et, ei in ei_dict.items():
                s, _, d = et
                if ei.size(1) == 0 or s not in x_dict or d not in x_dict or rel_of(et) in skip: continue
                conv = self.convs[EKEY(et)]
                if sink is not None and self.kind == "gat":
                    o, (ei2, alpha) = conv((x_dict[s], x_dict[d]), ei, return_attention_weights=True)
                    sink.append((layer_id, et, ei2, alpha))
                else:
                    o = conv((x_dict[s], x_dict[d]), ei)
                out[d] = out[d] + o
        return {nt: self.drop(F.relu(self.norms[nt](h))) for nt, h in out.items()}


class RelModel(nn.Module):
    def __init__(self, kind, L, C, dropout, time_enc, res, spec):
        super().__init__()
        self.kind, self.L, self.res, self.entity = kind, L, bool(res), spec["entity"]
        nts, ets = list(spec["node_types"]), [tuple(e) for e in spec["edge_types"]]
        self.encoder = HeteroEncoder(C, node_to_col_names_dict=spec["node_cols"], node_to_col_stats=spec["col_stats"],
                                     torch_frame_model_kwargs=dict(channels=C, num_layers=2))
        self.temporal = HeteroTemporalEncoder(list(spec["time_node_types"]), C) if time_enc else None
        self.layers = nn.ModuleList([HeteroLayer(kind, nts, ets, C, dropout) for _ in range(L)])
        self.head = nn.Sequential(nn.Linear(C, C), nn.ReLU(), nn.Dropout(dropout), nn.Linear(C, 1))

    def forward(self, batch, skip=frozenset(), attn_sink=None):
        seed = batch[self.entity].batch_size
        x_dict = self.encoder(batch.tf_dict)
        if self.temporal is not None:
            rel = self.temporal(batch[self.entity].seed_time, batch.time_dict, batch.batch_dict)
            x_dict = {nt: x + rel[nt] if nt in rel else x for nt, x in x_dict.items()}
        ei_dict = batch.edge_index_dict
        for i, layer in enumerate(self.layers):
            x_dict, ei_dict, _ = trim_to_layer(i, batch.num_sampled_nodes_dict, batch.num_sampled_edges_dict, x_dict, ei_dict)
            h = layer(x_dict, ei_dict, skip, attn_sink, i)
            x_dict = {nt: x_dict[nt] + h[nt] for nt in h} if self.res else h
        return self.head(x_dict[self.entity][:seed]).squeeze(-1)

    def param_breakdown(self):
        n = lambda mods: sum(p.numel() for mod in mods if mod is not None for p in mod.parameters() if p.requires_grad)
        return dict(encoder=n([self.encoder, self.temporal]), message_passing=n([self.layers]), head=n([self.head]))


def build_from_spec(spec, cfg):
    return RelModel(cfg["model"], len(cfg["fanout"]), cfg["channels"], cfg["dropout"], cfg["time_enc"], cfg.get("res", False), spec)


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
from relgnn_models import MODEL_NAME, HEADS, EKEY, rel_of, RelModel, build_from_spec, save_bundle, load_bundle

MODELS = ["sage", "gat", "sum", "hgt"]
COLOR = {"mlp": "0.45", **{m: f"C{i}" for i, m in enumerate(MODELS)}}
SPEC = dict(node_types=list(data.node_types), edge_types=[tuple(et) for et in data.edge_types],
            time_node_types=[nt for nt in data.node_types if "time" in data[nt]],
            node_cols=node_cols, col_stats=col_stats_dict, entity=entity)
def build_model(cfg):
    return build_from_spec(SPEC, cfg).to(device)

RELS = sorted({rel_of(et) for et in data.edge_types})
print("relations (FK, both directions):", RELS)
_pc = {MODEL_NAME[m]: build_from_spec(SPEC, dict(model=m, fanout=(16, 8), channels=64, dropout=0.1, time_enc=True)).param_breakdown() for m in MODELS}
_pc["no-graph MLP (L=0)"] = build_from_spec(SPEC, dict(model="sage", fanout=(), channels=64, dropout=0.1, time_enc=True)).param_breakdown()
_pc = pd.DataFrame(_pc).T; _pc["total"] = _pc.sum(1); _pc["% in shared encoder"] = 100 * _pc.encoder / _pc.total
print("Trainable parameters at the reference config (2 layers, 64 channels):"); display(_pc.round(1))

# %% [markdown]
# ## 4. Experiment engine
# 
# * A **config** is a plain dict; its JSON form is the cache key, so finished runs are never repeated (resumable across Kaggle sessions).
# * Each run: AdamW, constant LR, BCE loss, grad-clip 1.0, early stopping on **validation-subset AUC**; best epoch is restored.
# * **Cost logging (new).** Per run: trainable parameters (split into shared encoder / message passing / head), training seconds per epoch split into *sampler wait* (CPU neighbour sampling, the loader blocking) and *compute* (GPU + Python), evaluation seconds per epoch, total wall time, wall time to the best epoch, training throughput (seeds/s), peak GPU memory allocated and reserved, process RAM. For final configs additionally: **end-to-end inference latency** on the full validation and test sets (including sampling) and **peak inference VRAM**.
# * On CUDA OOM the batch size is halved (up to 2x) and the effective batch size is recorded.

# %%
REF = dict(model="sage", fanout=(16, 8), channels=64, lr=1e-3, temporal="uniform", time_enc=True, dropout=0.1, wd=1e-5,
           res=False, seed=0, n_train=P["n_train"], bs=P["bs"], final=False)
BEST_LR = {}
def cfg_of(model, **kw):
    c = dict(REF); c["model"] = model; c["lr"] = BEST_LR.get(model, REF["lr"]); c.update(kw); return c
def cfg_key(c):
    return json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}, sort_keys=True)
fan_str = lambda f: "L0" if len(f) == 0 else "-".join(map(str, f))
def run_name(cfg):
    return f"{cfg['model']}_{fan_str(cfg['fanout'])}_c{cfg['channels']}_{cfg['temporal']}{'_res' if cfg.get('res') else ''}_s{cfg['seed']}"

RESULTS = {}
if os.path.exists(RES_PATH):
    for line in open(RES_PATH):
        r = json.loads(line); RESULTS[r["key"]] = r
    print(f"resumed {len(RESULTS)} finished runs from {RES_PATH}")
get = lambda c: RESULTS.get(cfg_key(c))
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
    tr = get_loader("train", fanout, temporal, bs, n_train=cfg["n_train"]); va = get_loader("val", fanout, temporal, 2 * bs)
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
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.detach() * n; n_seen += n; tw = time.time()
        _sync()
        S["train_t"] += time.time() - t_ep
        t_ev = time.time(); vp, vy = predict(model, va); S["eval_t"] += time.time() - t_ev; v = auc(vy, vp)
        hist.append(dict(epoch=ep, train_loss=float(tot / max(n_seen, 1)), val_auc=v, t=time.time() - t_start))
        if best_state is None or v > best + 1e-4: best, best_ep, bad = v, ep, 0; best_state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= P["patience"]: break
    model.load_state_dict({k: x.to(device) for k, x in best_state.items()})
    E = len(hist); hb = hist[best_ep - 1]; pb = model.param_breakdown(); sec_total = time.time() - t_start
    rec = dict(val_auc=best, best_epoch=best_ep, epochs_run=E, history=hist,
               params=sum(p.numel() for p in model.parameters()), params_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
               params_enc=pb["encoder"], params_mp=pb["message_passing"], params_head=pb["head"],
               sec_total=sec_total, sec_per_epoch=sec_total / E, train_sec_per_epoch=S["train_t"] / E, eval_sec_per_epoch=S["eval_t"] / E,
               sampler_sec_per_epoch=S["wait"] / E, sec_to_best=hb["t"], train_loss_best=hb["train_loss"],
               seeds_per_sec_train=S["seeds"] / max(S["train_t"], 1e-9), wait_frac=S["wait"] / max(S["train_t"], 1e-9),
               nodes_per_seed=S["nodes"] / max(S["seeds"], 1), edges_per_seed=S["edges"] / max(S["seeds"], 1),
               peak_gb=(torch.cuda.max_memory_allocated() / 1e9) if cuda else 0.0,
               peak_reserved_gb=(torch.cuda.max_memory_reserved() / 1e9) if cuda else 0.0, rss_gb=rss_gb(), bs_eff=bs)
    if save_extra:                                    # final configs: full val + test, latency, predictions and checkpoint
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
        else: print(f"  {cfg['model']:4s} L={len(cfg['fanout'])} fan={fan_str(cfg['fanout']):11s} c={cfg['channels']:<3d} lr={cfg['lr']:<6g} {cfg['temporal']:7s} te={int(cfg['time_enc'])} res={int(cfg.get('res', False))} s={cfg['seed']} | "
                   f"val={rec['val_auc']:.4f} ep={rec['best_epoch']}/{rec['epochs_run']} train={rec['train_sec_per_epoch']:.0f}s/ep wait={rec['wait_frac']:.0%} "
                   f"nodes/seed={rec['nodes_per_seed']:.0f} gpu={rec['peak_gb']:.2f}GB params={rec['params_trainable']/1e6:.2f}M")
    if "error" in rec: flush_loaders()
    gc.collect()
    if device.type == "cuda": torch.cuda.empty_cache()
    return rec

COST_COLS = ["params_trainable", "params_enc", "params_mp", "train_sec_per_epoch", "eval_sec_per_epoch", "sampler_sec_per_epoch", "sec_total",
             "sec_to_best", "train_loss_best", "seeds_per_sec_train", "peak_reserved_gb", "rss_gb", "infer_sec_test", "infer_ms_per_1k", "infer_peak_gb"]
def results_df(final=False):
    rows = []
    for r in RESULTS.values():
        if "error" in r or bool(r["cfg"]["final"]) != final: continue
        c = r["cfg"]; rows.append({**{k: c[k] for k in ["model", "channels", "lr", "temporal", "time_enc", "seed", "n_train"]}, "res": bool(c.get("res", False)),
              "L": len(c["fanout"]), "fanout": fan_str(c["fanout"]), **{k: r[k] for k in ["val_auc", "best_epoch", "epochs_run", "sec_per_epoch", "wait_frac", "nodes_per_seed", "edges_per_seed", "peak_gb", "params", "bs_eff"]},
              **{k: r.get(k) for k in COST_COLS}, **{k: r[k] for k in ["val_full_auc", "test_auc"] if k in r}})
    return pd.DataFrame(rows)

# %%
import glob, os
for f in glob.glob(f"{WORK}/results_*smoke.jsonl"): os.remove(f)
RESULTS.clear(); flush_loaders()
print("cleared")

# %%
b = next(iter(get_loader("train", (), "uniform", 128, n_train=P["n_train"]))).to(device)
m = build_model(cfg_of("sage", fanout=())).train()
loss = F.binary_cross_entropy_with_logits(m(b), b[entity].y.float())
print("loss", float(loss))
loss.backward()
bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
print(len(bad), "params with non-finite grad:", bad[:10])

# %% [markdown]
# ## 5. Budget probe: what does the sampled receptive field look like, and how long will this take?
# 
# Two outputs: (a) **average sampled subgraph per seed by node type and hop** for the deepest config of the depth probe, a 6-layer sampler (16, 8, 4, 4, 4, 4): this is the *empirical receptive field*, i.e. what each extra layer actually reaches in this schema (read it next to H9: what do hops 4-6 add?); (b) a **timing probe** for every fanout in the plan (SAGE) plus cost multipliers for GAT / Sum / HGT, then a per-stage runtime estimate.

# %%
# ---- (a) empirical receptive field of the deepest (6-layer) sampler used in the depth probe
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

# ---- (b) timing probe
def probe(kind, fanout, steps=20, temporal="uniform"):
    cfg = cfg_of(kind, fanout=fanout, temporal=temporal)
    set_seed(0); model = build_model(cfg); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tr = make_loader(make_input("train", perm_train[: (steps + 4) * cfg["bs"]]), fanout, cfg["bs"], True, temporal)
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats()
    ts, nodes, wait, it = [], [], 0.0, iter(tr)
    try:
        for i in range(steps + 3):
            tw = time.time(); b = next(it); w = time.time() - tw
            b = b.to(device); l = F.binary_cross_entropy_with_logits(model(b), b[entity].y.float())
            opt.zero_grad(); l.backward(); opt.step()
            _sync()
            if i >= 3: ts.append(time.time() - tw); nodes.append(b.num_nodes / b[entity].batch_size); wait += w
    except Exception as e:
        tr = model = opt = None; flush_loaders(); return dict(sec_step=float("nan"), nodes_seed=float("nan"), wait_frac=float("nan"), peak_gb=float("nan"), note=str(e)[:60])
    out = dict(sec_step=float(np.mean(ts)), nodes_seed=float(np.mean(nodes)), wait_frac=wait / sum(ts), peak_gb=(torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0)
    tr = model = opt = None; flush_loaders(); return out

PLAN_FANOUTS = [(), (16,), (16, 8), (16, 8, 4), (4, 2), (8, 4), (32, 16), (64, 32), (128, 64), (32, 4), (8, 16), (16, 8, 4, 4), (16, 8, 4, 4, 4, 4)]
PROBE = {f: probe("sage", f) for f in PLAN_FANOUTS}
_fin = [v["sec_step"] for v in PROBE.values() if v["sec_step"] == v["sec_step"]]
for f, v in PROBE.items():                      # a probe that OOMed gets a pessimistic cost (3x the slowest finite one) so the estimate stays finite
    if v["sec_step"] != v["sec_step"]: v["sec_step"] = 3 * max(_fin); print(f"  probe OOM/failed for fanout {fan_str(f)}: {v.get('note')}")
MULT = {m: probe(m, (16, 8))["sec_step"] / PROBE[(16, 8)]["sec_step"] for m in ["gat", "sum", "hgt"]}; MULT["sage"] = 1.0
pdf = pd.DataFrame(PROBE).T; pdf.index = [fan_str(f) for f in PLAN_FANOUTS]
steps_ep = P["n_train"] // P["bs"]
pdf["est_sec_per_epoch"] = pdf.sec_step * steps_ep + 0.35 * pdf.sec_step * (len(val_idx) / P["bs"]) / 2   # +eval pass (forward only, 2x batch)
print(f"probe (SAGE) | cost multipliers vs SAGE at (16,8): GAT x{MULT['gat']:.2f}, Sum x{MULT['sum']:.2f}, HGT x{MULT['hgt']:.2f}"); display(pdf.round(3))

# %% [markdown]
# ## 6. Experimental plan
# 
# **Stage 1: calibration.** (a) Learning-rate sweep per model at the reference structure; (b) *noise floor*: the reference config re-run with `nf_seeds` seeds -> sigma.
# 
# **Stage 2: OFAT sweeps around REF = 2 layers, fanout (16, 8), 64 channels, `uniform`, time-encoder on, no residual**, at each model's own best LR (seed 0):
# 
# | Factor | Levels | Question |
# |---|---|---|
# | `depth` | L0 (no-graph MLP), (16), (16,8), (16,8,4) | How much does each hop add? (H1, H8) |
# | `fanout` | (4,2) (8,4) (16,8) (32,16) (64,32) (128,64) | Where does width saturate vs. the bridge-row degree? (128,64) is RelBench's default width. (H2) |
# | `shape` | (32,4) (16,8) (8,16) at ~equal budget | Is information in the study's own rows (hop 1) or in the dimension nodes (hop 2)? |
# | `temporal` | uniform, last | Does recency-biased sampling matter? (H3) |
# | `time_enc` | on, off | Does the model use *when* things happened? (H4) |
# | `channels` | 32, 64, 128 | Capacity vs data (H7) |
# 
# **Stage 2b: depth probe beyond 3 layers (H9), with `deep_seeds` seeds.**
# 
# | Arm | Depths | Fanout | Why |
# |---|---|---|---|
# | plain | L=0..3 (shared with the depth sweep) + **L=4, L=6** | (16,8,4) extended by repeating its last fanout: (16,8,4,4), (16,8,4,4,4,4) | **Nested receptive fields**: an L=6 model sees a superset of what L=3 sees. L=4 is the first depth that reaches *other studies*; L=5-6 reach their outcomes. |
# | residual | L=3, L=6 | same | Control for optimisation: separates "no usable signal beyond 3 hops" from "deep stacks are hard to train". |
# 
# Because single runs are noisy here (sigma is large), the depth probe repeats **every depth** (including L=0..3) over `deep_seeds` seeds and compares **seed-paired means**; runs already done (seed 0 sweeps, noise-floor seeds at L=2) are reused. L=5 is skipped by default; add `(16, 8, 4, 4, 4)` to `DEEP_PLAIN` if you want it. Deep configs are not candidates for model selection.
# 
# `RUN` toggles let you skip whole stages. The printed estimate is per stage.

# %%
LRS = [3e-4, 1e-3, 3e-3]
SWEEPS = {   # name -> (cfg key, levels)
    "depth":    ("fanout",   [(), (16,), (16, 8), (16, 8, 4)]),
    "fanout":   ("fanout",   [(4, 2), (8, 4), (16, 8), (32, 16), (64, 32), (128, 64)]),
    "shape":    ("fanout",   [(32, 4), (16, 8), (8, 16)]),
    "temporal": ("temporal", ["uniform", "last"]),
    "time_enc": ("time_enc", [True, False]),
    "channels": ("channels", [32, 64, 128]),
}
def levels_of(name):
    key, lv = SWEEPS[name]
    if not P["mini"]: return lv
    other = [l for l in lv if l != REF[key]]
    return ([REF[key]] + other[:1]) if other else lv        # smoke profile: REF + one alternative per factor
if P["mini"]: LRS = [1e-3]

# ---- stage toggles and the depth probe
RUN = dict(deep=True, res_ablation=True, learning_curve=True)
DEEP_MODELS = list(MODELS)
DEEP_SEEDS = list(range(P["deep_seeds"]))
DEEP_PLAIN = [(16, 8, 4, 4), (16, 8, 4, 4, 4, 4)]           # L4, L6
DEEP_RES   = [(16, 8, 4), (16, 8, 4, 4, 4, 4)]              # L3, L6 with residual connections
if P["mini"]: DEEP_PLAIN, DEEP_RES = [(16, 8, 4, 4, 4, 4)], [(16, 8, 4, 4, 4, 4)]
PLAIN_FANS = sorted({tuple(f) for f in (levels_of("depth") if P["mini"] else SWEEPS["depth"][1]) + DEEP_PLAIN}, key=len)   # every plain depth in the probe

def cfg_for(m, key, lvl):                                   # L0 is model-agnostic: share the SAGE run
    return cfg_of("sage", **{key: lvl}) if (key == "fanout" and lvl == ()) else cfg_of(m, **{key: lvl})
def deep_cfg(m, f, s, res=False):
    return cfg_of("sage", fanout=(), seed=s) if len(f) == 0 else cfg_of(m, fanout=f, seed=s, res=res)

# ---- runtime estimate for the whole plan, per stage
def est_cfg(m, fanout):
    return PROBE[tuple(fanout)]["sec_step"] * steps_ep + 0.35 * PROBE[tuple(fanout)]["sec_step"] * (len(val_idx) / P["bs"]) / 2
def est_run(m, fanout):
    return est_cfg(m, fanout) * MULT.get(m, 1.0) * 0.8 * P["epochs"]            # assume ~80% of max epochs (early stop)
planned = {}
for m in MODELS:
    for lr in LRS: planned[cfg_key(cfg_of(m, lr=lr))] = (m, REF["fanout"])
    if not P["mini"]:
        for s in range(1, P["nf_seeds"]): planned[cfg_key(cfg_of(m, seed=s))] = (m, REF["fanout"])
    for name in SWEEPS:
        for lvl in levels_of(name):
            c = cfg_for(m, SWEEPS[name][0], lvl); planned[cfg_key(c)] = ("sage" if c["model"] == "sage" else m, c["fanout"])
deep_planned = {}
for s in DEEP_SEEDS:
    for m in DEEP_MODELS:
        for f in PLAIN_FANS: deep_planned[cfg_key(deep_cfg(m, f, s))] = ("sage" if len(f) == 0 else m, f)
        for f in DEEP_RES:   deep_planned[cfg_key(deep_cfg(m, f, s, res=True))] = (m, f)
deep_new = {k: v for k, v in deep_planned.items() if k not in planned}
fs = P["final_seeds"]; lc_frac = [0.5, 1] if P["mini"] else [0.125, 0.25, 0.5, 1]
STAGE_EST = {
    "1-2  calibration + OFAT sweeps": sum(est_run(m, f) for m, f in planned.values()),
    "2b   depth probe (all depths x deep_seeds)": sum(est_run(m, f) for m, f in deep_new.values()) if RUN["deep"] else 0.0,
    "3    finals (4 models + MLP) x seeds": 1.3 * fs * (sum(est_run(m, REF["fanout"]) for m in MODELS) + est_run("sage", ())),
    "3b   residual ablation x seeds": 1.3 * fs * sum(est_run(m, REF["fanout"]) for m in MODELS) if RUN["res_ablation"] else 0.0,
    "11   learning curve": sum(lc_frac) * (est_run("hgt", REF["fanout"]) + est_run("sage", ())) if RUN["learning_curve"] else 0.0,
    "12   cost micro-benchmark": 60.0 * len(MODELS),
}
est = pd.Series(STAGE_EST) / 3600; est["TOTAL"] = est.sum()
n_runs = len(planned) + len(deep_new) * RUN["deep"] + fs * (len(MODELS) + 1) + fs * len(MODELS) * RUN["res_ablation"]
print(f"~{n_runs} training runs planned. Rough runtime estimate (hours) for profile '{PROFILE}':"); display(est.round(2).to_frame("hours"))
print("Kaggle limit is 12 h per session; the notebook is resumable. Switch off stages in RUN or pick a smaller profile if TOTAL is too high.")

# %% [markdown]
# ### Stage 1a: learning rate per model

# %%
print("Stage 1a: LR sweep (REF structure, seed 0)")
for lr in LRS:
    for m in MODELS: run(cfg_of(m, lr=lr))
lr_tab = pd.DataFrame({m: {lr: get(cfg_of(m, lr=lr))["val_auc"] for lr in LRS} for m in MODELS}); lr_tab.index.name = "lr"
BEST_LR = {m: float(lr_tab[m].idxmax()) for m in MODELS}
display(lr_tab.round(4)); print("best LR per model:", BEST_LR)
for m in MODELS:
    if len(LRS) > 1 and BEST_LR[m] in (min(LRS), max(LRS)): print(f"  WARNING: {m}'s best LR is at the edge of the grid; its optimum may lie outside {LRS}.")
fig, ax = plt.subplots(figsize=(5, 3.2))
for m in MODELS: ax.plot(LRS, lr_tab[m].values, "o-", label=MODEL_NAME[m])
ax.set_xscale("log"); ax.set_xlabel("learning rate"); ax.set_ylabel("val AUC (subset)"); ax.legend(); ax.set_title("LR sensitivity"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### Stage 1b: noise floor
# sigma is the seed-to-seed standard deviation of the reference config over `nf_seeds` seeds (pooled across models). **Differences below ~2 sigma should not be interpreted.** On this small task sigma is expected to be large (the validation set has < 1k seeds), which is why more seeds are used than on rel-stack. Caveat: the training set is fixed, so sigma covers optimisation + sampling noise only.

# %%
NF = list(range(P["nf_seeds"]))
if not P["mini"] and len(NF) > 1:
    print(f"Stage 1b: noise floor (REF x seeds {NF})")
    for m in MODELS:
        for s in NF[1:]: run(cfg_of(m, seed=s))
    nf = pd.DataFrame({m: [get(cfg_of(m, seed=s))["val_auc"] for s in NF] for m in MODELS}, index=[f"seed{s}" for s in NF])
    SIGMA_M = nf.std(ddof=1); SIGMA = float(np.sqrt((SIGMA_M ** 2).mean()))
    display(pd.concat([nf, pd.DataFrame({m: {"mean": nf[m].mean(), "std (sigma)": SIGMA_M[m], "range": nf[m].max() - nf[m].min()} for m in MODELS})]).round(4))
else:
    SIGMA = 0.01; print("smoke profile: sigma fixed to 0.01 (placeholder)")
print(f"pooled sigma = {SIGMA:.4f}  -> treat |delta AUC| < {2*SIGMA:.4f} as indistinguishable from noise")

# %% [markdown]
# ### Stage 2: OFAT sweeps (level-major so models share sampler workers)

# %%
for name in ["depth", "fanout", "shape", "temporal", "time_enc", "channels"]:
    key, _ = SWEEPS[name]; print(f"\n== sweep: {name} ==")
    for lvl in levels_of(name):
        for m in MODELS:
            if key == "fanout" and lvl == () and m != "sage": continue
            run(cfg_for(m, key, lvl))
print("\nsweeps done:", len(RESULTS), "runs in store")

# %% [markdown]
# ### Stage 2b: depth probe beyond 3 layers (H9)

# %%
if RUN["deep"]:
    for s in DEEP_SEEDS:
        print(f"Stage 2b: depth probe, seed {s} (plain L{[len(f) for f in PLAIN_FANS]}, residual L{[len(f) for f in DEEP_RES]}; finished runs are reused)")
        for f in PLAIN_FANS:
            for m in (["sage"] if len(f) == 0 else DEEP_MODELS): run(deep_cfg(m, f, s))
        for f in DEEP_RES:
            for m in DEEP_MODELS: run(deep_cfg(m, f, s, res=True))
else:
    print("depth probe skipped (RUN['deep'] = False)")

# %% [markdown]
# ## 7. Reading the sweeps
# 
# Every point is one run (seed 0); error bars are +/- sigma from the noise floor. Cost panels show seconds/epoch, sampled nodes per seed and **sampler-wait fraction** (a high fraction means CPU sampling, not the GPU, is the bottleneck: on Kaggle's 4 vCPUs this is the usual reality for deep/wide configs).

# %%
lvl_str = lambda l: fan_str(l) if isinstance(l, tuple) else str(l)
def sweep_frame(name):
    key, _ = SWEEPS[name]; rows = []
    for lvl in levels_of(name):
        for m in MODELS:
            if key == "fanout" and lvl == () and m != "sage": rec = get(cfg_for("sage", key, lvl))
            else: rec = get(cfg_for(m, key, lvl))
            if rec is None or "error" in rec: continue
            rows.append(dict(factor=name, level=lvl_str(lvl), model=m, val_auc=rec["val_auc"], sec_epoch=rec["sec_per_epoch"], nodes_seed=rec["nodes_per_seed"],
                             wait=rec["wait_frac"], gpu_gb=rec["peak_gb"], best_ep=rec["best_epoch"], params=rec["params"]))
    return pd.DataFrame(rows)
SF = {n: sweep_frame(n) for n in SWEEPS}

fig, axs = plt.subplots(2, 3, figsize=(16, 7.5)); axs = axs.ravel()
for ax, name in zip(axs, SWEEPS):
    d = SF[name]
    if d.empty: continue
    lv = list(dict.fromkeys(d.level))
    for m in MODELS:
        dm = d[d.model == m]   # (the L0 no-graph run is model-agnostic: sweep_frame attaches the shared SAGE run to every model)
        dm = dm.set_index("level").reindex(lv)
        ax.errorbar(range(len(lv)), dm.val_auc.values, yerr=SIGMA, fmt="o-", capsize=3, label=MODEL_NAME[m])
    ax.set_xticks(range(len(lv))); ax.set_xticklabels(lv); ax.set_title(f"{name}"); ax.set_ylabel("val AUC"); ax.grid(alpha=.3)
axs[0].legend(); plt.suptitle("OFAT sweeps (val-subset AUC, error bars = +/- seed-noise sigma)"); plt.tight_layout(); plt.show()

# effect sizes in sigma units
rows = []
for name, d in SF.items():
    for _, r in d.iterrows():
        ref = get(cfg_of(r.model if r.level != "L0" else "sage"))["val_auc"]
        rows.append(dict(factor=name, level=r.level, model=r.model, val_auc=r.val_auc, delta_vs_REF=r.val_auc - ref, delta_in_sigma=(r.val_auc - ref) / SIGMA))
EFF = pd.DataFrame(rows)
print("Effect of every level relative to the model's own REF, in noise-sigma units (|z| < 2: not distinguishable from seed noise):")
display(EFF.pivot_table(index=["factor", "level"], columns="model", values="delta_in_sigma", sort=False).round(1))

fig, axs = plt.subplots(1, 3, figsize=(16, 3.8))
for ax, (col, ttl) in zip(axs, [("sec_epoch", "seconds / epoch"), ("nodes_seed", "sampled nodes per seed"), ("wait", "sampler-wait fraction")]):
    for name in ["depth", "fanout", "shape"]:
        d = SF[name]; d = d[d.model == "sage"]
        ax.plot(d.level, d[col], "o-", label=name) if name == "depth" else ax.scatter(d.level, d[col], label=name)
    ax.set_title(ttl); ax.tick_params(axis="x", rotation=45); ax.grid(alpha=.3)
axs[0].legend(); plt.suptitle("Cost side of depth / fanout / shape (SAGE)"); plt.tight_layout(); plt.show()

R = results_df(final=False)
fig, ax = plt.subplots(figsize=(7, 4.5))
for m, mk in zip(MODELS, ["o", "s", "^", "D"]): d = R[R.model == m]; ax.scatter(d.sec_per_epoch, d.val_auc, marker=mk, alpha=.7, label=MODEL_NAME[m])
ax.set_xscale("log"); ax.set_xlabel("seconds / epoch (log)"); ax.set_ylabel("val AUC"); ax.set_title("Cost-accuracy view of every sweep run"); ax.legend(); ax.grid(alpha=.3); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 7b. Does depth beyond 3 layers help? (H9)
# 
# Each point is the **mean over `deep_seeds` seeds** (error bars = standard error, or sigma if a single seed). Left: val AUC vs number of layers, plain (solid) and residual (dashed), dotted line at L=3. Middle/right: the price of depth.
# The verdict table compares every deep model (L >= 4) against **the best L <= 3 plain model of the same architecture**, using **seed-paired** differences: `z = mean paired delta / (sigma * sqrt(2 / n_seeds))`, i.e. the difference of two n-seed means in noise units. |z| < 2 = no detectable difference.
# 
# * Deep **higher training loss** than shallow -> harder to optimise (over-smoothing / vanishing signal); the residual arm should close it.
# * Deep **lower training loss, no better validation AUC** -> the extra hops (other studies and their outcomes) are fit as noise.
# * Both support H9. Only z >= 2, ideally in both arms, refutes it, and on rel-trial would point to a usable cross-study "track record" signal at hops 4-6.

# %%
rows = []
for s in DEEP_SEEDS:
    for m in DEEP_MODELS:
        for arm, fans in [("plain", PLAIN_FANS), ("residual", DEEP_RES)]:
            for f in fans:
                r = ok(deep_cfg(m, f, s, res=(arm == "residual")))
                if r is None: continue
                rows.append(dict(model=m, arm=arm, L=len(f), fanout=fan_str(f), seed=s, val_auc=r["val_auc"], best_epoch=r["best_epoch"],
                                 train_loss_best=_g(r, "train_loss_best"), train_s_ep=_g(r, "train_sec_per_epoch"), nodes_seed=r["nodes_per_seed"],
                                 peak_gb=r["peak_gb"], params=_g(r, "params_trainable")))
DP = pd.DataFrame(rows, columns=["model", "arm", "L", "fanout", "seed", "val_auc", "best_epoch", "train_loss_best", "train_s_ep", "nodes_seed", "peak_gb", "params"])
DPA = DP.groupby(["model", "arm", "L", "fanout"], as_index=False).agg(val_auc=("val_auc", "mean"), sd=("val_auc", "std"), n=("seed", "nunique"),
        train_loss_best=("train_loss_best", "mean"), train_s_ep=("train_s_ep", "mean"), peak_gb=("peak_gb", "mean"), nodes_seed=("nodes_seed", "mean"))
if len(DPA):
    t_ = DPA.pivot_table(index=["arm", "L"], columns="model", values="val_auc"); t_.columns = [MODEL_NAME[c] for c in t_.columns]
    print("mean val AUC over seeds:"); display(t_.round(4))

ver = []
for m in DEEP_MODELS:
    d = DPA[DPA.model == m]; sh = d[(d.arm == "plain") & d.L.between(1, 3)]
    if sh.empty: continue
    bs_ = sh.loc[sh.val_auc.idxmax()]
    b = DP[(DP.model == m) & (DP.arm == "plain") & (DP.L == bs_.L)].set_index("seed").val_auc
    for _, r in d[d.L >= 4].iterrows():
        a = DP[(DP.model == m) & (DP.arm == r.arm) & (DP.L == r.L)].set_index("seed").val_auc
        cm = a.index.intersection(b.index); n = len(cm)
        dl = float((a.loc[cm] - b.loc[cm]).mean()) if n else np.nan; z = dl / (SIGMA * np.sqrt(2.0 / n)) if n else np.nan
        l3 = DP[(DP.model == m) & (DP.arm == r.arm) & (DP.L == 3)].set_index("seed").val_auc; c3 = a.index.intersection(l3.index)
        z3 = float((a.loc[c3] - l3.loc[c3]).mean()) / (SIGMA * np.sqrt(2.0 / len(c3))) if len(c3) else np.nan
        ver.append({"model": MODEL_NAME[m], "deep run": f"L{r.L} {r.arm}", "best shallow": f"L{int(bs_.L)} plain ({bs_.fanout})", "paired seeds": n,
                    "AUC deep": r.val_auc, "AUC best shallow": bs_.val_auc, "paired delta": dl, "z": z, "z vs L3 same arm": z3,
                    "train_loss deep": r.train_loss_best, "train_loss shallow": bs_.train_loss_best, "cost x (s/epoch)": r.train_s_ep / bs_.train_s_ep,
                    "verdict": "deeper BETTER (refutes H9)" if z >= 2 else ("deeper WORSE" if z <= -2 else "no detectable gain")})
VER = pd.DataFrame(ver)
if len(VER):
    print("Deep vs best shallow (same architecture, seed-paired). |z| < 2 = indistinguishable from seed noise."); display(VER.round(4))
    n_ref = (VER.verdict == "deeper BETTER (refutes H9)").sum()
    print(f"H9 summary: {len(VER) - n_ref}/{len(VER)} deep runs show no gain over the best <=3-layer model; {n_ref} show a >2 sigma gain.")
else:
    print("no deep runs available (depth probe skipped or not finished)")

if len(DPA):
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.2))
    for m in DEEP_MODELS:
        for arm, ls in [("plain", "-"), ("residual", "--")]:
            d = DPA[(DPA.model == m) & (DPA.arm == arm)].sort_values("L")
            if d.empty: continue
            err = np.where(d.n > 1, d.sd.fillna(0) / np.sqrt(d.n), SIGMA); lab = f"{MODEL_NAME[m]} ({arm})"
            axs[0].errorbar(d.L, d.val_auc, yerr=err, fmt="o" + ls, color=COLOR[m], capsize=3, label=lab, alpha=1 if arm == "plain" else .7)
            axs[1].plot(d.L, d.train_s_ep, "o" + ls, color=COLOR[m], label=lab)
            axs[2].plot(d.L, d.peak_gb, "o" + ls, color=COLOR[m], label=lab)
    for ax, t in zip(axs, ["val AUC vs depth (mean over seeds)", "training seconds / epoch vs depth", "peak training VRAM (GB) vs depth"]):
        ax.axvline(3, ls=":", color="k", lw=1); ax.set_xlabel("layers (L)"); ax.set_title(t); ax.grid(alpha=.3)
    axs[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{FIG_DIR}/depth_probe.png", dpi=120); plt.show()

# %% [markdown]
# ## 8. Choosing each model's final configuration (rule, not eyeballing)
# 
# For `fanout`, `temporal`, `channels`: take the best val AUC, then pick the **cheapest level (lowest seconds/epoch) within 1 sigma of the best** (one-standard-error rule: with noisy scores the maximum is biased upward, so parsimony is the better estimator of the true optimum). L0 is excluded from the fanout choice (it is the baseline, not a candidate). `time_enc` stays **on** (it is an ablation of RelBench's standard input, not a tuning knob). Because OFAT ignores interactions, the *combined* config is itself an experiment: Stage 3 checks it on fresh seeds.

# %%
CAND = {"fanout": [l for n in ("depth", "fanout", "shape") for l in SWEEPS[n][1] if len(l) > 0], "temporal": SWEEPS["temporal"][1], "channels": SWEEPS["channels"][1]}
def pick(m):
    chosen = {}
    for key, lv in CAND.items():
        cs = []
        for l in dict.fromkeys(lv):
            rec = get(cfg_of(m, **{key: l}))
            if rec and "error" not in rec: cs.append((l, rec["val_auc"], rec["sec_per_epoch"]))
        if not cs: continue
        top = max(c[1] for c in cs); ok = [c for c in cs if c[1] >= top - SIGMA]; w = min(ok, key=lambda c: c[2])
        bestc = max(cs, key=lambda c: c[1]); chosen[key] = w[0]
        note = "(= best)" if w[0] == bestc[0] else f"(best was {lvl_str(bestc[0])} at {bestc[1]:.4f}; {lvl_str(w[0])} is within 1 sigma and cheaper)"
        print(f"  {m:4s} {key:8s} -> {lvl_str(w[0]):8s} val={w[1]:.4f} {w[2]:.0f}s/ep {note}")
    return cfg_of(m, **chosen)
BEST_CFG = {m: pick(m) for m in MODELS}
display(pd.DataFrame({m: dict(fanout=fan_str(c["fanout"]), channels=c["channels"], temporal=c["temporal"], lr=c["lr"], time_enc=c["time_enc"]) for m, c in BEST_CFG.items()}).T)

# %% [markdown]
# ## 9. Stage 3: final comparison (fresh seeds, full validation set, **test touched here**)
# 
# Each model's selected config x `final_seeds` seeds, plus the **no-graph MLP (L=0)** as the reference. The L=0 baseline uses SAGE's selected channels. Predictions and checkpoints are saved for the explainability analyses below.

# %%
MLP_CFG = lambda s: dict(BEST_CFG["sage"], fanout=(), seed=s, final=True)
FINAL = {m: [dict(BEST_CFG[m], seed=s, final=True) for s in range(P["final_seeds"])] for m in MODELS}
FINAL["mlp"] = [MLP_CFG(s) for s in range(P["final_seeds"])]
print("Stage 3: final runs")
for s in range(P["final_seeds"]):
    for m in ["mlp"] + MODELS: run(FINAL[m][s], save_extra=True)

F_ = results_df(final=True); F_ = F_[~F_.res.astype(bool)]           # residual-ablation runs are analysed separately (9b)
F_["name"] = F_.apply(lambda r: "mlp (L=0)" if r.L == 0 else MODEL_NAME[r.model], axis=1)
agg = F_.groupby("name", sort=False).agg(val_sub=("val_auc", "mean"), val_full=("val_full_auc", "mean"), test_mean=("test_auc", "mean"), test_std=("test_auc", "std"),
                                         params_M=("params_trainable", lambda x: x.mean() / 1e6), train_s_ep=("train_sec_per_epoch", "mean"),
                                         total_min=("sec_total", lambda x: x.mean() / 60), nodes_seed=("nodes_per_seed", "mean"), gpu_gb=("peak_gb", "max"),
                                         infer_test_s=("infer_sec_test", "mean"), infer_gb=("infer_peak_gb", "max"))
agg["gain_vs_mlp_test"] = agg.test_mean - agg.loc["mlp (L=0)", "test_mean"]
display(agg.round(4))

cmp = {}
for m in MODELS:
    ref_v = [get(cfg_of(m, seed=s))["val_auc"] for s in range(P["nf_seeds"]) if ok(cfg_of(m, seed=s))]
    fin_v = [get(FINAL[m][s])["val_auc"] for s in range(P["final_seeds"])]
    cmp[MODEL_NAME[m]] = dict(REF_mean=np.mean(ref_v), selected_mean=np.mean(fin_v), gain=np.mean(fin_v) - np.mean(ref_v), gain_in_sigma=(np.mean(fin_v) - np.mean(ref_v)) / SIGMA)
print("Did selection beat the default REF config? (val subset)"); display(pd.DataFrame(cmp).T.round(4))

# %% [markdown]
# ## 9b. Ablation: residual connections on each model's selected configuration (H10)
# 
# Same selected config, same seeds, same everything; the only change is `x <- x + layer(x)` around every message-passing layer (no extra parameters). Because the seeds are shared, plain and residual runs are **paired by seed**. Reported: mean over seeds on the full validation set and on test, the paired difference (in sigma units for validation), how many seeds improved, and a paired bootstrap CI on test (seed 0) for test-set sampling noise. The training-cost columns show that a residual is essentially free in compute, so this is purely an accuracy/optimisation question.

# %%
FINAL_RES = {m: [dict(BEST_CFG[m], seed=s, final=True, res=True) for s in range(P["final_seeds"])] for m in MODELS}
if RUN["res_ablation"]:
    print("Stage 3b: residual ablation on each model's selected config")
    for s in range(P["final_seeds"]):
        for m in MODELS: run(FINAL_RES[m][s], save_extra=True)

def boot_delta(y, pa, pb, B=200, seed=0):
    r_ = np.random.default_rng(seed); d = []
    for _ in range(B):
        i = r_.integers(0, len(y), len(y)); d.append(auc(y[i], pb[i]) - auc(y[i], pa[i]))
    d = np.array(d); return float(np.nanmean(d)), float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))

rows = []
for m in MODELS:
    A = [ok(c) for c in FINAL[m]]; Bv = [ok(c) for c in FINAL_RES[m]]
    if not all(A) or not all(Bv): continue
    dv = np.array([b["val_full_auc"] - a["val_full_auc"] for a, b in zip(A, Bv)]); dt = np.array([b["test_auc"] - a["test_auc"] for a, b in zip(A, Bv)])
    za, zb = np.load(f"{PRED_DIR}/{A[0]['name']}.npz"), np.load(f"{PRED_DIR}/{Bv[0]['name']}.npz")
    _, lo, hi = boot_delta(za["test_y"], za["test_p"], zb["test_p"])
    rows.append({"model": MODEL_NAME[m], "L": len(BEST_CFG[m]["fanout"]), "fanout": fan_str(BEST_CFG[m]["fanout"]),
                 "val_full plain": np.mean([a["val_full_auc"] for a in A]), "val_full +res": np.mean([b["val_full_auc"] for b in Bv]),
                 "delta val_full": dv.mean(), "delta val / sigma": dv.mean() / SIGMA,
                 "test plain": np.mean([a["test_auc"] for a in A]), "test +res": np.mean([b["test_auc"] for b in Bv]), "delta test": dt.mean(),
                 "seeds res better (test)": f"{int((dt > 0).sum())}/{len(dt)}", "test CI low (s0)": lo, "test CI high (s0)": hi,
                 "train s/ep plain": np.mean([_g(a, "train_sec_per_epoch") for a in A]), "train s/ep +res": np.mean([_g(b, "train_sec_per_epoch") for b in Bv]),
                 "best epoch plain": np.mean([a["best_epoch"] for a in A]), "best epoch +res": np.mean([b["best_epoch"] for b in Bv])})
RES_T = pd.DataFrame(rows).set_index("model") if rows else pd.DataFrame()
if len(RES_T):
    display(RES_T.round(4))
    fig, ax = plt.subplots(figsize=(8, 3.6)); xs = np.arange(len(RES_T)); w = 0.38
    for j, (col, lab) in enumerate([("test plain", "plain"), ("test +res", "+ residual")]):
        key = "res" if j else "plain"
        sd = [np.std([ok(c)["test_auc"] for c in (FINAL_RES if j else FINAL)[m]], ddof=1) if P["final_seeds"] > 1 else 0 for m in MODELS if MODEL_NAME[m] in RES_T.index]
        ax.bar(xs + (j - .5) * w, RES_T[col], w, yerr=sd, capsize=3, label=lab, alpha=.85)
    ax.set_xticks(xs); ax.set_xticklabels(RES_T.index, rotation=10); ax.set_ylim(RES_T[["test plain", "test +res"]].values.min() - .03, RES_T[["test plain", "test +res"]].values.max() + .02)
    ax.set_ylabel("test AUC (mean over seeds)"); ax.set_title("Residual ablation at each model's selected config"); ax.legend(); ax.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/residual_ablation.png", dpi=120); plt.show()
else:
    print("residual ablation not available (RUN['res_ablation'] = False or runs missing)")

# %% [markdown]
# ## 9c. Save the best model of each architecture as a reusable file
# 
# For each architecture the **best run is chosen by full-validation AUC** (never test) among its final seeds, both plain and residual. Each is written to `best_models_rel-trial_<profile>/<model>_best.pt` as a *bundle*: weights + full config (fanout, temporal strategy, channels, residual flag, ...) + the graph spec the encoders need (node/edge types, column names and column statistics) + stored metrics. `relgnn_models.py` is copied next to them, plus `manifest.csv`. The no-graph MLP is saved too (`mlp_best.pt`) as the reference.
# 
# To reuse in another notebook: rebuild the graph `data` exactly as in Section 1 (same text embedder), then `model, bundle = load_bundle(path, device)` and build a `NeighborLoader` with `bundle["cfg"]["fanout"]` and `bundle["cfg"]["temporal"]` (Section 13 does exactly this and checks the AUC).

# %%
shutil.copy(os.path.join(os.getcwd(), "relgnn_models.py"), BEST_DIR)
cand_sets = {m: FINAL[m] + (FINAL_RES[m] if RUN["res_ablation"] else []) for m in MODELS}; cand_sets["mlp"] = FINAL["mlp"]
MANIFEST = []
for m, cands in cand_sets.items():
    cands = [c for c in cands if ok(c)]
    if not cands: continue
    c = max(cands, key=lambda c: ok(c)["val_full_auc"]); r = ok(c)
    model = build_model(c); model.load_state_dict(torch.load(f"{CKPT_DIR}/{r['name']}.pt", map_location=device))
    metrics = {k: r.get(k) for k in ["val_auc", "val_full_auc", "test_auc", "best_epoch", "params", "params_trainable", "train_sec_per_epoch",
                                     "sec_total", "peak_gb", "infer_sec_test", "infer_ms_per_1k", "infer_peak_gb"]}
    path = f"{BEST_DIR}/{m}_best.pt"
    save_bundle(path, model, c, SPEC, metrics, extra=dict(run_name=r["name"], profile=PROFILE, test_eval_cap=P["eval_cap"],
                                                          selection="highest full-val AUC among final seeds (plain and residual)"))
    MANIFEST.append(dict(model=m, file=path, run=r["name"], L=len(c["fanout"]), fanout=fan_str(c["fanout"]), channels=c["channels"], temporal=c["temporal"],
                         res=bool(c.get("res", False)), seed=c["seed"], lr=c["lr"], val_full_auc=r["val_full_auc"], test_auc=r["test_auc"],
                         params_trainable=r.get("params_trainable"), size_mb=os.path.getsize(path) / 2**20))
    del model
MAN = pd.DataFrame(MANIFEST); MAN.to_csv(f"{BEST_DIR}/manifest.csv", index=False)
print("saved best-model bundles in", BEST_DIR); display(MAN.round(4))

# %% [markdown]
# ## 10. Explainability analyses (on the final checkpoints, plain configs)
# 
# | Analysis | Question | Hypothesis |
# |---|---|---|
# | A. Relation knock-out | Which foreign-key relations does each trained model actually rely on? | which signals carry engagement |
# | B. Stratified AUC + heuristic baseline | Where does the graph help, and does it beat "count recent activity"? | H8 |
# | C. GATv2 attention statistics | Does attention learn anything beyond a mean? Does it prefer recent events? | H6, H3 |
# | C2. HGT relation-level attention | Does HGT's cross-relation softmax re-weight relations, and does that match the knock-out ranking? | H11 |
# | D. Agreement, ensembling and uncertainty | Do the architectures learn the same function? Are gaps larger than test-set noise? | H5, H11 |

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
# ### B. Where does the graph help? Stratified AUC by relational context, and a degree heuristic
# Test studies are split into **quartiles of relational context size**: the number of rows linked to the study (over all relations into `studies`) that are visible at the seed time. Two things to look for: (1) whether the gain over the no-graph MLP grows with context size (H8), and (2) how close a one-line heuristic gets to the GNNs. The heuristic is the **degree along the single relation whose degree best ranks the validation labels** (chosen on validation, sign included, never on test), next to the total context size. If a GNN barely beats it, the model is mostly counting. With < 1k test studies, per-quartile AUCs are noisy (~200 studies each): look at the pattern across quartiles, not single cells.

# %%
tid = TI["test"].nodes[1].numpy()[TEST_IDX]; tts = TI["test"].time.numpy()[TEST_IDX]
DEG_TE = {rel_of(et): temporal_deg(et, tid, tts) for et in in_ets}
ctx_total = sum(DEG_TE.values())
vid_f, vts_f = TI["val"].nodes[1].numpy()[VALFULL_IDX], TI["val"].time.numpy()[VALFULL_IDX]; vy_f = TI["val"].target.numpy()[VALFULL_IDX]
VAL_H = {rel_of(et): auc(vy_f, temporal_deg(et, vid_f, vts_f)) for et in in_ets}
VAL_H = {k: v for k, v in VAL_H.items() if v == v}
best_rel = max(VAL_H, key=lambda r: abs(VAL_H[r] - 0.5)) if VAL_H else None
sign = 1.0 if (best_rel is None or VAL_H[best_rel] >= 0.5) else -1.0
print("validation AUC of each single-relation degree as a score (0.5 = useless; < 0.5 means 'more rows -> less likely'):"); display(pd.Series(VAL_H).round(3).to_frame("val AUC"))
heur = sign * DEG_TE[best_rel] if best_rel else ctx_total
HNAME = f"heuristic: {'-' if sign < 0 else ''}deg[{best_rel}]"

PRED = {"mlp (L=0)": [np.load(f"{PRED_DIR}/{get(FINAL['mlp'][s])['name']}.npz") for s in range(P["final_seeds"])]}
for m in MODELS: PRED[MODEL_NAME[m]] = [np.load(f"{PRED_DIR}/{get(FINAL[m][s])['name']}.npz") for s in range(P["final_seeds"])]
y_te = PRED["mlp (L=0)"][0]["test_y"]; assert np.array_equal(y_te, TI["test"].target.numpy()[TEST_IDX])

qs = np.unique(np.quantile(ctx_total, [0, .25, .5, .75, 1.0]))
if len(qs) < 2: qs = np.array([ctx_total.min(), ctx_total.min() + 1])
bidx = np.clip(np.searchsorted(qs, ctx_total, side="right") - 1, 0, len(qs) - 2)
labels = [f"{int(qs[i])}-{int(qs[i + 1])} rows" for i in range(len(qs) - 1)]
rows = []
for i, lab in list(enumerate(labels)) + [(-1, "ALL")]:
    mk_ = np.ones(len(y_te), bool) if i < 0 else (bidx == i)
    row = dict(bucket=lab, n=int(mk_.sum()), pos_rate=y_te[mk_].mean(), **{HNAME: auc(y_te[mk_], heur[mk_]), "heuristic: total context size": auc(y_te[mk_], ctx_total[mk_])})
    for name, zs in PRED.items(): row[name] = np.mean([auc(y_te[mk_], z["test_p"][mk_]) for z in zs])
    rows.append(row)
SB = pd.DataFrame(rows).set_index("bucket"); display(SB.round(4))
gain = SB[[MODEL_NAME[m] for m in MODELS]].sub(SB["mlp (L=0)"], axis=0)
fig, ax = plt.subplots(1, 2, figsize=(15, 3.8))
SB.drop("ALL")[[HNAME, "mlp (L=0)"] + [MODEL_NAME[m] for m in MODELS]].plot(kind="bar", ax=ax[0], rot=0); ax[0].set_ylim(0.3, 1.0); ax[0].set_ylabel("test AUC within bucket"); ax[0].set_title("AUC by relational-context quartile"); ax[0].legend(fontsize=7)
gain.drop("ALL").plot(kind="bar", ax=ax[1], rot=0); ax[1].axhline(0, color="k", lw=.8); ax[1].set_ylabel("AUC gain over MLP"); ax[1].set_title("Gain from the graph, by context quartile"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### C. GATv2 attention: is it doing anything beyond a mean?
# For every destination node with >= 2 incoming edges of one type we measure the **normalised entropy** of its attention distribution, `H / ln(degree)`: **1.0 = perfectly uniform attention** (GAT would then behave like SAGE-mean), lower = peaked. We also report the largest attention weight versus the uniform value `1/degree`, and the **Spearman correlation between (attention x degree) and event recency** (age = seed time - event time). A *negative* correlation means the model attends more to *recent* events. Layer 0 is the outermost layer (sees all hops); the last layer only sees edges into the seed studies.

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
# ### D. Do the architectures learn the same function? Ensembling and uncertainty
# * **Rank agreement:** Spearman correlation of test predictions (seed 0). Near 1.0 = interchangeable models.
# * **Ensembles:** rank-averaging seeds of one model estimates how much of the error is *variance*; rank-averaging *across* architectures estimates how much is *diversity*.
# * **Uncertainty:** paired bootstrap over test studies for AUC differences (seed 0, model B - model A). If the 95% CI contains 0, the test set cannot separate the two. This quantifies test-set sampling noise only; seed-to-seed noise is in the mean +/- std table above.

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
pairs = list(combinations(gnn, 2)) + [("mlp (L=0)", MODEL_NAME["sage"])]
tab = {f"{b} - {a}": dict(zip(["delta_AUC", "ci_low", "ci_high"], paired_ci(PRED[a][0]["test_p"], PRED[b][0]["test_p"]))) for a, b in pairs}
T = pd.DataFrame(tab).T; T["separable_by_test_set"] = (T.ci_low > 0) | (T.ci_high < 0); print("Paired bootstrap (seed 0), AUC difference B - A:"); display(T.round(4))

# %% [markdown]
# ## 11. Learning curve: are we data-limited or capacity-limited? (H7)
# The best final model (by validation AUC) is re-trained on nested prefixes (1/8, 1/4, 1/2, all) of the training permutation, next to the **no-graph MLP** on the same subsets. With only ~12k labelled studies, a curve still rising at "all" means more labelled trials (not more model) is what would help.

# %%
if RUN["learning_curve"]:
    best_m = max(MODELS, key=lambda m: agg.loc[MODEL_NAME[m], "val_full"])
    fr = [0.5, 1] if P["mini"] else [0.125, 0.25, 0.5, 1]
    sizes = sorted({int(min(N_TR, P["n_train"] * f)) for f in fr}); print("learning curve for", MODEL_NAME[best_m], "at n_train =", sizes)
    for n in sizes:
        run(dict(BEST_CFG[best_m], n_train=n)); run(dict(BEST_CFG["sage"], fanout=(), n_train=n))
    lc = pd.DataFrame({MODEL_NAME[best_m]: {n: get(dict(BEST_CFG[best_m], n_train=n))["val_auc"] for n in sizes},
                       "mlp (L=0)": {n: get(dict(BEST_CFG["sage"], fanout=(), n_train=n))["val_auc"] for n in sizes}})
    display(lc.round(4))
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for c in lc: ax.errorbar(lc.index, lc[c], yerr=SIGMA, fmt="o-", capsize=3, label=c)
    ax.set_xscale("log"); ax.set_xlabel("training seeds"); ax.set_ylabel("val AUC"); ax.legend(); ax.grid(alpha=.3); ax.set_title("Learning curve (error bars = sigma)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 12. Computational cost of accuracy (H12)
# 
# Three complementary views, because "cost" on Kaggle has two very different sources: **CPU neighbour sampling** (4 vCPUs) and **GPU compute**.
# 
# | View | What it isolates | Source |
# |---|---|---|
# | **(a) Controlled micro-benchmark** | Pure *architecture* cost: every model runs on the **identical cached subgraphs** already on the GPU, untrained weights (cost does not depend on weight values), at the REF config and at depths 1-6. Reports GPU ms per training step (forward + backward + optimiser), GPU ms per inference batch, microseconds per seed, and peak VRAM (model + optimiser + activations, the resident batches are subtracted). No sampler, no early stopping, no noise from other processes. | measured here |
# | **(b) Realised cost at the common REF config** | What training actually costs end-to-end at identical hyper-parameters (noise-floor seeds): seconds/epoch split into **sampler wait**, **compute** and **evaluation**, total time, throughput, peak VRAM. | run logs |
# | **(c) Cost of the accuracy actually achieved** | Each model at its *selected* config (and with residuals): test AUC, trainable params, train s/epoch, total training minutes, **minutes to reach a common target AUC**, **end-to-end inference latency** on the full test set (incl. sampling) and ms per 1k seeds, peak training and inference VRAM, and AUC gain over the MLP per extra minute of training / per extra 100k parameters. | final-run logs |
# 
# Notes: "peak VRAM" is `torch.cuda.max_memory_allocated` (tensors actually allocated); the PyTorch caching allocator reserves somewhat more (`peak_reserved_gb` in the CSV). The time-to-target uses the lowest of the four models' final validation-subset AUCs as the target, so every GNN reaches it; it is epoch-granular.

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
if len(_r2) and "train_ms_step" in _r2:
    print("Relative GPU cost at REF (SAGE = 1.0):"); display(pd.DataFrame({"train step": _r2.train_ms_step / _r2.loc["sage", "train_ms_step"],
                  "inference": _r2.infer_ms_batch / _r2.loc["sage", "infer_ms_batch"], "train VRAM": _r2.train_peak_mb / _r2.loc["sage", "train_peak_mb"]}).rename(index=MODEL_NAME).round(2))

# %%
# ---- (b) realised cost at the common REF config (noise-floor seeds) and (c) at each model's selected config
rows = []
for label, m, cfgs in [("mlp (L=0)", "mlp", [cfg_of("sage", fanout=())])] + [(MODEL_NAME[m], m, [cfg_of(m, seed=s) for s in range(P["nf_seeds"])]) for m in MODELS]:
    recs = [r for r in (ok(c) for c in cfgs) if r]
    if not recs: continue
    mn = lambda k: float(np.nanmean([_g(r, k) for r in recs]))
    rows.append(dict(model=label, seeds=len(recs), val_auc=mn("val_auc"), params_trainable=mn("params_trainable"), params_message_passing=mn("params_mp"),
                     train_s_epoch=mn("train_sec_per_epoch"), sampler_s_epoch=mn("sampler_sec_per_epoch"), compute_s_epoch=mn("train_sec_per_epoch") - mn("sampler_sec_per_epoch"),
                     eval_s_epoch=mn("eval_sec_per_epoch"), sampler_wait_frac=mn("wait_frac"), seeds_per_s=mn("seeds_per_sec_train"),
                     total_train_min=mn("sec_total") / 60, train_peak_gb=mn("peak_gb"), nodes_seed=mn("nodes_per_seed")))
COST_REF = pd.DataFrame(rows).set_index("model")
print("(b) Realised cost at the common REF config (2 layers, (16,8), 64 channels, uniform, no residual):"); display(COST_REF.round(3))

gnn_final_val = {m: np.mean([ok(c)["val_auc"] for c in FINAL[m] if ok(c)]) for m in MODELS}
TARGET = float(min(gnn_final_val.values()))
def time_to(rec, tgt):
    for h in rec["history"]:
        if h["val_auc"] >= tgt - 1e-12: return h["t"]
    return np.nan
groups = [("mlp (L=0)", "mlp", FINAL["mlp"])] + [(MODEL_NAME[m], m, FINAL[m]) for m in MODELS] + [(MODEL_NAME[m] + " +res", m, FINAL_RES[m]) for m in MODELS]
rows = []
for label, m, cfgs in groups:
    recs = [r for r in (ok(c) for c in cfgs) if r]
    if not recs: continue
    c0 = cfgs[0]; mn = lambda k: float(np.nanmean([_g(r, k) for r in recs]))
    rows.append(dict(model=label, key=m, res=label.endswith("+res"), config=f"L{len(c0['fanout'])} {fan_str(c0['fanout'])} c{c0['channels']} {c0['temporal']}", seeds=len(recs),
                     test_auc=mn("test_auc"), test_std=float(np.std([r["test_auc"] for r in recs], ddof=1)) if len(recs) > 1 else np.nan, val_full_auc=mn("val_full_auc"),
                     params_trainable=mn("params_trainable"), params_message_passing=mn("params_mp"), train_s_epoch=mn("train_sec_per_epoch"),
                     sampler_s_epoch=mn("sampler_sec_per_epoch"), epochs_run=mn("epochs_run"), total_train_min=mn("sec_total") / 60, min_to_best=mn("sec_to_best") / 60,
                     min_to_target=float(np.nanmean([time_to(r, TARGET) for r in recs])) / 60, train_peak_gb=mn("peak_gb"),
                     infer_test_s=mn("infer_sec_test"), infer_ms_per_1k_seeds=mn("infer_ms_per_1k"), infer_peak_gb=mn("infer_peak_gb")))
COST_BEST = pd.DataFrame(rows).set_index("model")
if "mlp (L=0)" in COST_BEST.index:
    mlp = COST_BEST.loc["mlp (L=0)"]
    COST_BEST["gain_vs_mlp"] = COST_BEST.test_auc - mlp.test_auc
    COST_BEST["gain_per_extra_train_min"] = COST_BEST.gain_vs_mlp / (COST_BEST.total_train_min - mlp.total_train_min)
    COST_BEST["gain_per_extra_100k_params"] = COST_BEST.gain_vs_mlp / ((COST_BEST.params_trainable - mlp.params_trainable) / 1e5)
    COST_BEST.loc["mlp (L=0)", ["gain_per_extra_train_min", "gain_per_extra_100k_params"]] = np.nan
print(f"(c) Cost of the accuracy achieved (selected configs, mean over {P['final_seeds']} seed(s); time-to-target AUC = {TARGET:.4f} on the val subset):")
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
    d = Fall[(Fall.model == m) & (Fall.L > 0) & (~Fall.res.astype(bool))]
    if len(d): ax.errorbar(d.params_trainable.mean(), d.val_auc.mean(), yerr=d.val_auc.std() if len(d) > 1 else 0, marker=mk[m], color=COLOR[m], ms=11, mec="k", capsize=3, label=MODEL_NAME[m])
d = Rall[Rall.L == 0]; ax.scatter(d.params_trainable, d.val_auc, marker="x", color=COLOR["mlp"], s=40, label="no-graph MLP (L=0)")
ax.set_xscale("log"); ax.set_xlabel("trainable parameters (log)"); ax.set_ylabel("val AUC (subset)"); ax.set_title("Accuracy vs #params\n(faint: every sweep/deep run; big: selected config, mean +/- sd)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
# 2) test AUC vs total training time
ax = axs[1]
for lab, r in COST_BEST.iterrows():
    m = r.key; ax.errorbar(r.total_train_min, r.test_auc, yerr=0 if np.isnan(r.test_std) else r.test_std, marker=("x" if m == "mlp" else mk[m]), color=COLOR[m],
                           mfc="none" if r.res else COLOR[m], ms=10, capsize=3, ls="none", label=lab)
ax.set_xlabel("total training time per run (min)"); ax.set_ylabel("test AUC"); ax.set_title("Accuracy vs training time (selected configs)\nfilled = plain, hollow = +residual"); ax.legend(fontsize=7); ax.grid(alpha=.3)
# 3) where the epoch goes (REF)
ax = axs[2]; cr = COST_REF
ax.bar(cr.index, cr.sampler_s_epoch, label="sampler wait (CPU)", color="0.6")
ax.bar(cr.index, cr.compute_s_epoch, bottom=cr.sampler_s_epoch, label="compute (GPU + Python)", color="C0")
ax.bar(cr.index, cr.eval_s_epoch, bottom=cr.sampler_s_epoch + cr.compute_s_epoch, label="validation pass", color="C1", alpha=.6)
ax.set_ylabel("seconds / epoch"); ax.set_title("Realised time per epoch at REF config"); ax.tick_params(axis="x", rotation=15); ax.legend(fontsize=8); ax.grid(alpha=.3, axis="y")
# 4) inference latency: end-to-end (selected configs) vs GPU-only (REF, micro-benchmark)
ax = axs[3]; cb = COST_BEST[~COST_BEST.res]
ax.bar(cb.index, cb.infer_ms_per_1k_seeds, color=[COLOR[k] for k in cb.key])
for i, v in enumerate(cb.infer_test_s): ax.text(i, cb.infer_ms_per_1k_seeds.iloc[i], f"{v:.0f}s total", ha="center", va="bottom", fontsize=8)
ax.set_ylabel("ms per 1k seeds (end-to-end, incl. sampling)"); ax.set_title(f"Inference latency on the test set ({len(TEST_IDX):,} seeds)"); ax.tick_params(axis="x", rotation=15); ax.grid(alpha=.3, axis="y")
if "infer_us_per_seed" in BENCH:
    ax2 = ax.twinx(); br = BENCH[BENCH.fanout == fan_str(REF["fanout"])].set_index("model")
    ax2.plot([MODEL_NAME[m] for m in MODELS if m in br.index], [br.loc[m, "infer_us_per_seed"] for m in MODELS if m in br.index], "k*--", ms=10, label="GPU-only us/seed at REF")
    ax2.set_ylabel("GPU-only us per seed (REF, micro-benchmark)"); ax2.legend(fontsize=7, loc="upper left")
# 5) peak VRAM train vs inference (selected configs)
ax = axs[4]; xs = np.arange(len(cb)); w = .38
ax.bar(xs - w / 2, cb.train_peak_gb * 1024, w, label="training peak"); ax.bar(xs + w / 2, cb.infer_peak_gb * 1024, w, label="inference peak")
ax.set_xticks(xs); ax.set_xticklabels(cb.index, rotation=15); ax.set_ylabel("MB (max_memory_allocated)"); ax.set_title("Peak GPU memory (selected configs)"); ax.legend(); ax.grid(alpha=.3, axis="y")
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
    L_.append(f"**Cheapest to train per epoch (selected configs):** {cb.train_s_epoch.idxmin()} ({cb.train_s_epoch.min():.1f} s) vs most expensive {cb.train_s_epoch.idxmax()} ({cb.train_s_epoch.max():.1f} s).")
    L_.append(f"**Fastest to the common target AUC {TARGET:.3f}:** {cb.min_to_target.idxmin()} ({cb.min_to_target.min():.1f} min).")
    L_.append(f"**Lowest end-to-end inference latency:** {cb.infer_ms_per_1k_seeds.idxmin()} ({cb.infer_ms_per_1k_seeds.min():.0f} ms per 1k seeds; full test set {cb.loc[cb.infer_ms_per_1k_seeds.idxmin(), 'infer_test_s']:.0f} s).")
    L_.append(f"**Lowest / highest peak training VRAM:** {cb.train_peak_gb.idxmin()} ({1024 * cb.train_peak_gb.min():.0f} MB) / {cb.train_peak_gb.idxmax()} ({1024 * cb.train_peak_gb.max():.0f} MB).")
    if "gain_per_extra_train_min" in cb: L_.append(f"**Best accuracy per extra training minute:** {cb.gain_per_extra_train_min.idxmax()}; **per extra 100k parameters:** {cb.gain_per_extra_100k_params.idxmax()}.")
if len(COST_REF) and "sampler_wait_frac" in COST_REF:
    L_.append(f"**Sampler share of training time at REF:** {100 * COST_REF.drop(index='mlp (L=0)', errors='ignore').sampler_wait_frac.mean():.0f}% on average (a high share means the CPU, not the architecture, sets the wall-clock cost).")
enc_share = 100 * (1 - COST_REF.params_message_passing / COST_REF.params_trainable).drop(index="mlp (L=0)", errors="ignore")
if len(enc_share): L_.append(f"**Share of parameters in the shared encoder + head (REF):** {enc_share.min():.0f}-{enc_share.max():.0f}%, so differences in #params between architectures are small relative to the total.")
if "train_ms_step" in BENCH:
    br = BENCH[BENCH.fanout == fan_str(REF["fanout"])].set_index("model")
    if "sage" in br.index: L_.append("**Pure GPU training-step cost at REF relative to SAGE:** " + ", ".join(f"{MODEL_NAME[m]} x{br.loc[m, 'train_ms_step'] / br.loc['sage', 'train_ms_step']:.2f}" for m in MODELS if m in br.index) + ".")
    dd = BENCH.dropna(subset=["train_ms_step"]); lmax = dd.L.max(); lmin = 2 if 2 in dd.L.values else dd.L.min()
    if lmax > lmin: L_.append(f"**Depth {lmin} -> {lmax} multiplies the GPU step time by** " + ", ".join(f"{MODEL_NAME[m]} x{dd[(dd.model == m) & (dd.L == lmax)].train_ms_step.mean() / dd[(dd.model == m) & (dd.L == lmin)].train_ms_step.mean():.1f}" for m in MODELS) + ".")
display(Markdown("### Cost report: summary\n" + "\n".join(f"* {l}" for l in L_)))

# %% [markdown]
# ## 13. Reload the saved best models and evaluate them (round-trip check)
# 
# Rebuilds every saved bundle **from the file only** (`load_bundle`), samples the test set with the bundle's own fanout and temporal strategy, and compares the AUC with the stored one. Small differences (~1e-3) are expected with `uniform` temporal sampling, because the sampled neighbourhoods are random; `last` is essentially deterministic.
# 
# **In a new notebook**, the minimum is:
# ```python
# # 1) rebuild `data`, `task`, `TI` exactly as in Section 1 (same HashTextEmbedder, same rel-trial version)
# # 2) load
# import sys; sys.path.insert(0, "/kaggle/input/<your-saved-output>/best_models_rel-trial_standard")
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
# ## 14. Export

# %%
allr = results_df(final=False); finr = results_df(final=True)
allr.to_csv(f"{WORK}/all_sweep_runs_{TAG}.csv", index=False); finr.to_csv(f"{WORK}/final_runs_{TAG}.csv", index=False)
OUT = {"effect_sizes": EFF, "relation_knockout": ko.reset_index(), "stratified_auc": SB.reset_index(), "attention_gat": ATT,
       "attention_hgt": HATT, "attention_hgt_entropy": HENT, "depth_probe": DP, "depth_probe_mean": DPA, "depth_verdict": VER,
       "residual_ablation": RES_T.reset_index() if len(RES_T) else None, "cost_microbenchmark": BENCH,
       "cost_ref": COST_REF.reset_index(), "cost_selected": COST_BEST.reset_index(), "reload_check": RELOAD}
for nme, df_ in OUT.items():
    if df_ is not None and len(df_): df_.to_csv(f"{WORK}/{nme}_{TAG}.csv", index=False)
print("saved CSVs + results jsonl + preds + checkpoints + figures in", WORK, "| best-model bundles in", BEST_DIR)

# %% [markdown]
# ## How to read the outputs (map from hypothesis to evidence)
# 
# | Hypothesis | Where to look | What would *support* it | What would *contradict* it |
# |---|---|---|---|
# | H1 relational signal | sweep `depth`; final table `gain_vs_mlp_test` | L0 -> L1 the largest step; modest total gain over the MLP | no gain at any depth (graph unused), or L3 clearly better than L2 |
# | H2 fanout saturation | sweep `fanout` + truncation tables (Section 1a) | curve flattens where `% truncated` becomes small | monotone gains up to (128,64) |
# | H3 recency | sweep `temporal`; attention `spearman(attn, age)` | `last` >= `uniform` mostly at small k; negative attention-age correlation | `uniform` >= `last` everywhere |
# | H4 time encoding | sweep `time_enc` | clear drop when off | |delta| < 2 sigma |
# | H5 aggregator | final table, paired-bootstrap table, `fanout` sweep per model | sum > mean ~ attention, gap smaller at small k | no separation, or mean > sum |
# | H6 attention ~ uniform | section C `norm_entropy` | values close to 1 | strongly peaked attention with GAT > SAGE |
# | H7 capacity vs data | `channels` sweep; learning curve | flat in channels, rising learning curve | rising in channels, flat curve |
# | H8 where graphs help | section B | gain over MLP rises with relational-context quartile; GNN > degree heuristic | flat gain across quartiles, or GNN ~ degree heuristic (the model is just counting) |
# | **H9 depth > 3** | Section 7b verdict table (seed-paired z) and depth plot | every L4/L6 run (plain and residual) has z < 2 vs the best L<=3; cost rising steeply | z >= 2 for L4/L6, especially in both arms: cross-study history (hops 4-6) is predictive |
# | **H10 residuals** | Section 9b table; residual arm of 7b | |delta val| < 2 sigma at the selected configs; residual-L6 >= plain-L6 | residual clearly better at shallow configs (then the plain models were under-optimised) |
# | **H11 HGT** | final table, bootstrap table, C2 | HGT ~ GAT within noise; attention ratios rank relations like the knock-out | HGT clearly best (type-aware attention matters), or attention ranking unrelated to knock-out |
# | **H12 cost** | Section 12 | encoder holds most parameters; sampler a large share of wall time; GAT/HGT highest GPU ms and VRAM; cost grows with depth | architecture dominates wall time; params differ a lot |
# 
# ## Known limitations (so you can judge how far to trust a pattern)
# * **Small validation and test sets (< 1k seeds each).** AUC differences of ~0.02 can be pure evaluation noise; the bootstrap CIs show this. Sweeps are seed 0 only; the noise floor, finals and depth probe use several seeds. sigma covers optimisation and sampling noise only; use the `|z| < 2` rule.
# * **Selection and early stopping use the whole validation set**, so validation AUCs of selected configs are optimistically biased; only test AUC is clean.
# * **Depth probe uses fixed REF hyper-parameters** (LR, channels, dropout). Deeper models might want a different LR; the residual arm is the partial control for that. Fanout beyond hop 3 is 4 per edge type, a small sample of the other studies reachable through high-degree dimension nodes, so a weak 'track record' signal could be missed (raise the tail fanout to test that).
# * **OFAT** misses interactions; Stage 3 tests the combined config but does not search around it. The residual ablation is done *at* the selected config only.
# * **HGT** here is a faithful re-implementation of the HGT layer inside the shared block (no built-in gated skip, shared temporal encoder instead of RTE), not the exact original model; conclusions are about the operator.
# * **Sampling confounds `sum`:** with fanout k a sampled sum only sees `min(deg, k)` neighbours.
# * **Cost numbers are hardware- and load-dependent** (Kaggle T4/P100, 4 vCPUs, shared machines). Compare architectures within one session; the controlled micro-benchmark is the most reproducible view, end-to-end latency the most practical one. End-to-end inference time includes starting the sampler workers.
# * **Hash text embedder** (16 dims): rel-trial is text-heavy, so absolute AUCs are below text-aware baselines; text-related conclusions are out of scope.
# * **Short, capped training**: rankings of models with different convergence speed may change with longer training.
# * **Knock-out** is a reliance measure, not a causal effect; attention weights are not guaranteed to be faithful explanations.
