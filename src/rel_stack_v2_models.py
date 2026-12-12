"""Relational GNN models for RelBench (rel-stack study, v2).
Self-contained: copy this file next to a saved bundle and call `load_bundle(path)` to rebuild a trained model."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATv2Conv, LayerNorm
from torch_geometric.utils import trim_to_layer, scatter, softmax as pyg_softmax
from relbench.modeling.nn import HeteroEncoder, HeteroTemporalEncoder

MODEL_NAME = {"sage": "SAGE (mean)", "gat": "GATv2 (attention)", "sum": "Sum (GIN-style)", "hgt": "HGT (transformer)", "mlp": "no-graph MLP (L=0)"}
HEADS = 4


def EKEY(et):
    return "__".join(et)


def rel_of(et):
    """Relation name shared by the forward and reverse edge type of one foreign key, e.g. 'votes.PostId'."""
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
