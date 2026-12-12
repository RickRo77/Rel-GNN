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

