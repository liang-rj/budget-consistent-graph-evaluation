from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
import hashlib
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph, subgraph

__all__ = ["DCMixConfig", "DCMixSampler"]


@dataclass
class DCMixConfig:
    hop: int = 1
    rho: float = 0.1
    min_pool: int = 2
    pool_mode: str = "boundary"
    budget_mode: str = "prop_rho"
    total_intra: int = 30
    total_inter: int = 10
    inter_weight: str = "sum_rho"
    lam_mode: str = "half"
    alpha: float = 0.2
    proposal: str = "uniform"
    similarity_threshold: float = 0.3
    sim_tau: float = 0.1
    max_product: int = 4_000_000
    min_subgraph_size: int = 5
    detach_x: bool = True

    def to_dict(self):
        return asdict(self)


def _largest_remainder(weights: np.ndarray, total: int, caps: Optional[np.ndarray] = None,
                       floor: int = 0) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    k = w.size
    if total < floor * k:
        raise ValueError(f"总预算 {total} 小于下界 {floor}×{k}")
    w = np.clip(w, 0.0, None)
    if w.sum() <= 0:
        w = np.ones(k)
    caps_arr = np.full(k, np.inf) if caps is None else np.asarray(caps, dtype=np.float64)
    caps_arr = np.maximum(caps_arr, floor)

    n = np.full(k, floor, dtype=np.int64)
    remaining = total - floor * k
    if remaining <= 0:
        return n

    room = np.minimum(caps_arr - n, remaining)
    if room.sum() < remaining:
        raise ValueError(f"容量不足：可分配 {int(room.sum())} < 需要 {remaining}")
    quota = remaining * (w / w.sum())
    quota = np.minimum(quota, room)
    base = np.floor(quota).astype(np.int64)
    n += base
    left = remaining - int(base.sum())
    if left > 0:
        frac = quota - base
        order = np.argsort(-frac, kind="stable")
        for i in order:
            if left == 0:
                break
            if n[i] < caps_arr[i]:
                n[i] += 1
                left -= 1
        if left > 0:
            for i in range(k):
                if left == 0:
                    break
                take = int(min(left, caps_arr[i] - n[i]))
                n[i] += take
                left -= take
    if n.sum() != total:
        raise AssertionError("最大余额法分配失败")
    return n


def _pair_capacity(pool_size: int) -> int:
    return max(1, pool_size * (pool_size - 1) // 2)


class DCMixSampler:
    def __init__(self, config: Optional[DCMixConfig] = None, seed: int = 0,
                 num_domains: Optional[int] = None):
        self.cfg = config or DCMixConfig()
        self.seed = int(seed)
        self._num_domains = num_domains
        self.rng = np.random.default_rng(self.seed)
        self.gen = torch.Generator().manual_seed(self.seed)
        self.pools: Dict[int, torch.Tensor] = {}
        self.pool_scores: Dict[int, torch.Tensor] = {}
        self.centers: Dict[int, torch.Tensor] = {}
        self._graphs = None
        self.skipped: List[dict] = []
        self.n_domains = 0
        self.alloc: Dict[str, object] = {}


    def fit(self, domain_graphs: Dict[int, Data]) -> "DCMixSampler":
        ids = sorted(domain_graphs.keys())
        if len(ids) < 2:
            raise ValueError("至少需要 2 个域")
        self.n_domains = len(ids)
        self._graphs = domain_graphs
        if self._num_domains is None:
            self._num_domains = self.n_domains

        feats: Dict[int, torch.Tensor] = {}
        for k in ids:
            x = domain_graphs[k].x
            if x is None:
                raise ValueError(f"domain {k} 缺少节点特征 x")
            feats[k] = F.normalize(x.float(), dim=1, p=2)
            self.centers[k] = feats[k].mean(dim=0)

        C = torch.stack([self.centers[k] for k in ids])
        for k in ids:
            N = int(feats[k].shape[0])
            if N < 3:
                raise ValueError(f"domain {k} 只有 {N} 个节点，无法构造边界池")
            D = torch.cdist(feats[k].unsqueeze(0), C.unsqueeze(0)).squeeze(0)
            own_idx = ids.index(k)
            own = D[:, own_idx]
            other = D.clone()
            other[:, own_idx] = float("inf")
            score = other.min(dim=1).values - own
            if self.cfg.pool_mode == "all":
                self.pools[k] = torch.arange(N, dtype=torch.long, device=feats[k].device)
                self.pool_scores[k] = score
                continue
            if self.cfg.pool_mode != "boundary":
                raise ValueError(f"未知 pool_mode={self.cfg.pool_mode}")
            n_b = int(round(self.cfg.rho * N))
            n_b = max(self.cfg.min_pool, min(n_b, N - 1))
            order = torch.argsort(score, stable=True)
            self.pools[k] = order[:n_b].clone()
            self.pool_scores[k] = score
        return self

    def set_adaptive_weights(self, weights) -> None:
        self.adaptive_w = np.asarray(weights, dtype=np.float64)

    def pool_table(self, domain_graphs: Dict[int, Data]) -> List[dict]:
        rows = []
        for k in sorted(self.pools):
            N = int(domain_graphs[k].num_nodes)
            nb = int(self.pools[k].numel())
            rows.append({"domain": k, "n_nodes": N, "pool": nb,
                         "ratio": nb / N, "capacity": _pair_capacity(nb),
                         "cfg_rho": self.cfg.rho})
        return rows


    def allocate(self, domain_graphs: Dict[int, Data]) -> Dict[str, object]:
        ids = sorted(domain_graphs.keys())
        pool_n = np.array([int(self.pools[k].numel()) for k in ids], dtype=np.float64)
        rho = pool_n / np.array([int(domain_graphs[k].num_nodes) for k in ids], dtype=np.float64)

        if self.cfg.budget_mode == "uniform":
            w = np.ones_like(rho)
        elif self.cfg.budget_mode == "prop_rho":
            w = rho.copy()
        elif self.cfg.budget_mode == "prop_n":
            w = np.array([float(domain_graphs[k].num_nodes) for k in ids], dtype=np.float64)
        elif self.cfg.budget_mode == "neyman":
            sig = np.array([float(self.pool_scores[k][self.pools[k]].std(unbiased=False))
                            for k in ids], dtype=np.float64)
            w = rho * np.maximum(sig, 1e-30)
        elif self.cfg.budget_mode == "adaptive":
            aw = getattr(self, "adaptive_w", None)
            if aw is None:
                w = np.ones_like(rho)
            else:
                aw = np.asarray(aw, dtype=np.float64)
                if aw.shape[0] != len(ids):
                    raise ValueError(f"adaptive_w 长度 {aw.shape[0]} != 域数 {len(ids)}")
                aw = np.maximum(aw, 1e-12)
                w = aw / aw.sum()
        else:
            raise ValueError(f"未知 budget_mode={self.cfg.budget_mode}")

        caps = np.array([_pair_capacity(int(n)) for n in pool_n], dtype=np.float64)
        if self.cfg.total_intra == 0:
            n_intra = np.zeros(len(ids), dtype=np.int64)
        else:
            if caps.sum() < self.cfg.total_intra or len(ids) > self.cfg.total_intra:
                raise ValueError(
                    f"同域预算 {self.cfg.total_intra} 无法分配：域数 {len(ids)}，"
                    f"总容量 {int(caps.sum())}")
            n_intra = _largest_remainder(w, self.cfg.total_intra, caps=caps, floor=1)

        pair_list = [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]]
        if self.cfg.inter_weight == "uniform":
            pw = np.ones(len(pair_list))
        elif self.cfg.inter_weight == "sum_rho":
            pw = np.array([rho[ids.index(a)] + rho[ids.index(b)] for a, b in pair_list])
        elif self.cfg.inter_weight == "size":
            pw = np.array([float(domain_graphs[a].num_nodes + domain_graphs[b].num_nodes)
                           for a, b in pair_list], dtype=np.float64)
        else:
            raise ValueError(f"未知 inter_weight={self.cfg.inter_weight}")
        n_inter = _largest_remainder(pw, self.cfg.total_inter, floor=0)

        self.alloc = {
            "ids": ids,
            "rho": rho,
            "intra": {k: int(v) for k, v in zip(ids, n_intra)},
            "inter": {p: int(v) for p, v in zip(pair_list, n_inter)},
            "budget_mode": self.cfg.budget_mode,
            "total_intra": self.cfg.total_intra,
            "total_inter": self.cfg.total_inter,
        }
        return self.alloc


    def _feat(self, domain_graphs, k):
        return F.normalize(domain_graphs[k].x.float(), dim=1, p=2)

    def _cap_pools(self, a, b):
        pa, pb = self.pools[a], self.pools[b]
        na, nb = int(pa.numel()), int(pb.numel())
        if na * nb <= self.cfg.max_product:
            return pa, pb
        cap = max(self.cfg.min_pool, int(np.floor(np.sqrt(self.cfg.max_product))))
        sa, sb = self.pool_scores[a][pa], self.pool_scores[b][pb]
        oa = torch.argsort(sa, stable=True)[:cap]
        ob = torch.argsort(sb, stable=True)[:cap]
        return pa[oa], pb[ob]

    def _admissible(self, domain_graphs, a, b, pa, pb):
        xa = self._feat(domain_graphs, a)[pa]
        xb = self._feat(domain_graphs, b)[pb]
        S = xa @ xb.t()
        mask = S > self.cfg.similarity_threshold
        ii, jj = mask.nonzero(as_tuple=True)
        sims = S[ii, jj].detach()
        pairs = torch.stack([pa[ii], pb[jj]], dim=1)
        return pairs, sims

    def _proposal_q(self, sims: torch.Tensor) -> np.ndarray:
        m = int(sims.numel())
        if self.cfg.proposal == "uniform":
            return np.full(m, 1.0 / m)
        if self.cfg.proposal == "sim_softmax":
            s = sims.detach().cpu().double()
            z = (s - float(s.max())) / max(self.cfg.sim_tau, 1e-12)
            p = torch.softmax(z, dim=0).numpy()
            return p / p.sum()
        raise ValueError(f"未知 proposal={self.cfg.proposal}")

    def sample_intra_pairs(self) -> List[dict]:
        out: List[dict] = []
        for k, n_k in self.alloc["intra"].items():
            if n_k <= 0:
                continue
            pool = self.pools[k]
            n = int(pool.numel())
            if n_k > _pair_capacity(n):
                raise ValueError(f"domain {k}: 请求 {n_k} 对超过容量 {_pair_capacity(n)}")
            seen = set()
            for _ in range(n_k):
                v = u = 0
                for _try in range(2000):
                    v = int(self.rng.integers(0, n))
                    u = int(self.rng.integers(0, n - 1))
                    if u >= v:
                        u += 1
                    if (v, u) not in seen:
                        break
                seen.add((v, u))
                out.append({
                    "is_cross": 0, "domain_i": k, "domain_j": k,
                    "node_i": int(pool[v]), "node_j": int(pool[u]),
                    "q": 1.0 / (n * (n - 1)),
                    "similarity": float("nan"),
                })
        return out

    def sample_inter_pairs(self, domain_graphs) -> List[dict]:
        out: List[dict] = []
        for (a, b), n in self.alloc["inter"].items():
            if n <= 0:
                continue
            pa, pb = self._cap_pools(a, b)
            pairs, sims = self._admissible(domain_graphs, a, b, pa, pb)
            if pairs.numel() == 0:
                self.skipped.append({"domain_i": a, "domain_j": b,
                                     "reason": "admissible_empty",
                                     "threshold": self.cfg.similarity_threshold})
                continue
            q = self._proposal_q(sims)
            m = pairs.shape[0]
            idx = self.rng.choice(m, size=min(n, m), replace=False, p=q)
            for j in np.atleast_1d(idx):
                out.append({
                    "is_cross": 1, "domain_i": a, "domain_j": b,
                    "node_i": int(pairs[j, 0]), "node_j": int(pairs[j, 1]),
                    "q": float(q[j]), "similarity": float(sims[j]),
                })
        return out


    def log_weights(self, pairs: List[dict]) -> np.ndarray:
        N = max(1, len(pairs))
        w = np.array([1.0 / (N * max(float(p["q"]), 1e-300)) for p in pairs],
                     dtype=np.float64)
        if w.size == 0:
            return w
        mean = w.mean()
        return w / (mean if mean > 0 else 1.0)


    def draw_lambda(self, similarity: float) -> float:
        if self.cfg.lam_mode == "half":
            return 0.5
        if self.cfg.lam_mode == "beta":
            return float(self.rng.beta(self.cfg.alpha, self.cfg.alpha))
        raise ValueError(f"未知 lam_mode={self.cfg.lam_mode}")

    def sample(self, domain_graphs=None) -> List[dict]:
        if not self.pools:
            raise RuntimeError("请先调用 fit(domain_graphs)")
        dg = domain_graphs if domain_graphs is not None else self._graphs
        if dg is None:
            raise ValueError("未提供 domain_graphs，且 fit() 时也未记录")
        self.allocate(dg)
        self.skipped = []
        pairs = self.sample_intra_pairs() + self.sample_inter_pairs(dg)
        w = self.log_weights(pairs)
        for p, wi in zip(pairs, w):
            p["lam"] = self.draw_lambda(p["similarity"])
            p["weight"] = float(wi)
        return pairs

    def audit(self, pairs: List[dict]) -> dict:
        pools = {k: set(int(v) for v in self.pools[k].tolist()) for k in self.pools}
        n = len(pairs)
        slots = 2 * n
        hit = sum(int(p["node_i"] in pools[p["domain_i"]]) +
                  int(p["node_j"] in pools[p["domain_j"]]) for p in pairs)
        both = sum(1 for p in pairs
                   if p["node_i"] in pools[p["domain_i"]]
                   and p["node_j"] in pools[p["domain_j"]])
        intra = [p for p in pairs if p["is_cross"] == 0]
        inter = [p for p in pairs if p["is_cross"] == 1]
        lam = [float(p["lam"]) for p in pairs]
        w = [float(p["weight"]) for p in pairs]

        def _row(p):
            return ",".join(str(int(p[k])) for k in ("is_cross", "domain_i", "domain_j",
                                                     "node_i", "node_j"))
        rows = [_row(p) for p in pairs]
        pairset_md5 = hashlib.md5(("\n".join(sorted(rows)) + "\n").encode("utf-8")).hexdigest()
        pairs_md5 = hashlib.md5(("\n".join(rows) + "\n").encode("utf-8")).hexdigest()
        return {
            "n_pairs": n,
            "n_intra": len(intra),
            "n_inter": len(inter),
            "pi_bdry": (hit / slots) if slots else float("nan"),
            "both_in_bdry": (both / n) if n else float("nan"),
            "lam_unique": sorted({round(x, 12) for x in lam}),
            "weight_mean": float(np.mean(w)) if w else float("nan"),
            "weight_std": float(np.std(w)) if w else float("nan"),
            "n_skipped_pairs": len(self.skipped),
            "pairset_md5": pairset_md5,
            "pairs_md5": pairs_md5,
            "pool_mode": self.cfg.pool_mode,
            "per_domain_intra": {str(k): sum(1 for p in intra if p["domain_i"] == k)
                                 for k in sorted(self.alloc.get("intra", {}))},
        }


    def _k_hop(self, graph: Data, node: int, domain_id: int) -> dict:
        x = graph.x
        ei = graph.edge_index
        if x is not None and x.device != ei.device:
            x = x.to(ei.device)
        dev = ei.device
        node_idx = torch.tensor([node], dtype=torch.long, device=dev)
        label = int(graph.y[node].item()) if graph.y is not None else None
        sub_nodes, sub_edges, mapping, _ = k_hop_subgraph(
            node_idx=node_idx, num_hops=self.cfg.hop, edge_index=ei,
            relabel_nodes=True, num_nodes=graph.num_nodes)
        if sub_nodes.numel() < self.cfg.min_subgraph_size and label is not None:
            need = self.cfg.min_subgraph_size - int(sub_nodes.numel())
            pos = torch.argwhere(graph.y.view(-1) == label).view(-1).detach().cpu().numpy()
            cand = np.setdiff1d(pos, sub_nodes.detach().cpu().numpy())
            cand = np.sort(cand)[:need]
            if cand.size:
                sub_nodes = torch.cat([sub_nodes,
                                       torch.from_numpy(cand).long().to(dev)])
        if not torch.is_tensor(mapping) or mapping.numel() == 0:
            center_idx = int((sub_nodes == node).nonzero(as_tuple=True)[0][0].item())
        else:
            center_idx = int(mapping.view(-1)[0].item())
        sub_edges, _ = subgraph(sub_nodes, ei, relabel_nodes=True)
        return {"nodes": sub_nodes, "edge_index": sub_edges, "x": x[sub_nodes],
                "center_idx": center_idx, "center_orig": int(node), "domain_id": domain_id}

    def materialize(self, domain_graphs, pairs: List[dict], cache: bool = True,
                    device=None) -> List[Data]:
        dev = torch.device(device) if device is not None else None
        if dev is None:
            for _k in sorted(domain_graphs.keys()):
                _x = getattr(domain_graphs[_k], "x", None)
                if torch.is_tensor(_x):
                    dev = _x.device
                    break
        if dev is None:
            dev = torch.device("cpu")
        out: List[Data] = []
        cache_d: Dict[tuple, dict] = {} if cache else None
        for p in pairs:
            key_i = (p["domain_i"], p["node_i"])
            key_j = (p["domain_j"], p["node_j"])
            si = cache_d.get(key_i) if cache_d is not None else None
            if si is None:
                si = self._k_hop(domain_graphs[p["domain_i"]], p["node_i"], p["domain_i"])
                if cache_d is not None:
                    cache_d[key_i] = si
            sj = cache_d.get(key_j) if cache_d is not None else None
            if sj is None:
                sj = self._k_hop(domain_graphs[p["domain_j"]], p["node_j"], p["domain_j"])
                if cache_d is not None:
                    cache_d[key_j] = sj

            data = mix_subgraphs(si, sj, lam=float(p["lam"]),
                                 num_domains=self.n_domains,
                                 is_cross=bool(p["is_cross"]), device=dev)
            if data is None:
                continue
            data.dc_q = torch.tensor([float(p["q"])], dtype=torch.float64, device=dev)
            data.dc_weight = torch.tensor([float(p["weight"])], dtype=torch.float32,
                                          device=dev)
            data.dc_similarity = torch.tensor([float(p["similarity"])],
                                              dtype=torch.float32, device=dev)
            data.dc_domain_i = torch.tensor([int(p["domain_i"])], dtype=torch.long,
                                            device=dev)
            data.dc_domain_j = torch.tensor([int(p["domain_j"])], dtype=torch.long,
                                            device=dev)
            out.append(data)
        return out



def mix_subgraphs(si: dict, sj: dict, lam: float, num_domains: int,
                  is_cross: bool,
                  device: Optional[torch.device] = None) -> Optional[Data]:
    xi, ei, ci = si["x"], si["edge_index"], si["center_idx"]
    xj, ej, cj = sj["x"], sj["edge_index"], sj["center_idx"]
    if xi is None or xj is None:
        return None
    if not (0 <= ci < xi.shape[0] and 0 <= cj < xj.shape[0]):
        return None

    dev = xi.device if device is None else torch.device(device)
    xi, xj = xi.to(dev), xj.to(dev)
    if ei is not None:
        ei = ei.to(dev)
    if ej is not None:
        ej = ej.to(dev)

    ni = int(xi.shape[0])
    keep_j = [t for t in range(xj.shape[0]) if t != cj]
    nj = len(keep_j)
    keep_j_t = torch.tensor(keep_j, dtype=torch.long, device=dev)

    x = torch.zeros((ni + nj, xi.shape[1]), dtype=xi.dtype, device=dev)
    x[:ni] = xi
    x[ci] = lam * xi[ci] + (1.0 - lam) * xj[cj]
    if nj:
        x[ni:] = xj[keep_j_t]

    lut = torch.empty(xj.shape[0], dtype=torch.long, device=dev)
    lut[cj] = ci
    if keep_j:
        lut[keep_j_t] = torch.arange(ni, ni + nj, device=dev)

    parts = []
    if ei is not None and ei.numel():
        parts.append(ei)
    if ej is not None and ej.numel():
        parts.append(lut[ej])
    e = torch.cat(parts, dim=1) if parts else torch.empty((2, 0), dtype=torch.long,
                                                           device=dev)
    n = int(x.shape[0])
    if e.numel():
        ok = (e[0] >= 0) & (e[0] < n) & (e[1] >= 0) & (e[1] < n)
        e = e[:, ok]

    di, dj = int(si["domain_id"]), int(sj["domain_id"])
    comp = torch.zeros(num_domains, dtype=torch.float32, device=dev)
    if is_cross:
        comp[di] = float(lam)
        comp[dj] = float(1.0 - lam)
        dlist = torch.tensor([di, dj], dtype=torch.long, device=dev)
    else:
        comp[di] = 1.0
        dlist = None

    return Data(
        x=x, edge_index=e, domain_list=dlist,
        domain_i=torch.tensor([di], dtype=torch.long, device=dev),
        domain_j=torch.tensor([dj], dtype=torch.long, device=dev),
        center_node_i=torch.tensor([si["center_orig"]], dtype=torch.long, device=dev),
        center_node_j=torch.tensor([sj["center_orig"]], dtype=torch.long, device=dev),
        lam=torch.tensor([float(lam)], dtype=torch.float32, device=dev),
        y=comp, center_id=int(ci),
        is_cross=torch.tensor([1 if is_cross else 0], dtype=torch.long, device=dev),
    )


def _synthetic_domains(n_domains=6, n_nodes=600, n_feats=50, n_classes=5, seed=100):
    graphs = {}
    for i in range(n_domains):
        g = torch.Generator().manual_seed(seed + i)
        y = torch.arange(n_nodes) % n_classes
        y = y[torch.randperm(n_nodes, generator=g)]
        cen = torch.randn(n_classes, n_feats, generator=g)
        x = cen[y] + (0.6 + 0.3 * i) * torch.randn(n_nodes, n_feats, generator=g)
        m = int(n_nodes * 2.5)
        src = torch.randint(0, n_nodes, (m,), generator=g)
        dst = torch.randint(0, n_nodes, (m,), generator=g)
        ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])], dim=0)
        graphs[i] = Data(x=x, edge_index=ei, y=y.long())
    return graphs


def main(argv=None) -> int:
    import argparse
    import json
    import sys

    for _s in (sys.stdout, sys.stderr):
        try:
            if not _s.isatty():
                _s.reconfigure(encoding="utf-8", errors="replace")
            elif (_s.encoding or "").lower().replace("-", "") in ("utf8", "gbk", "cp936", "gb18030"):
                _s.reconfigure(errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="DCMix 采样器自检")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_domains", type=int, default=6)
    ap.add_argument("--total_intra", type=int, default=30)
    ap.add_argument("--total_inter", type=int, default=10)
    ap.add_argument("--budget_mode", default="prop_rho",
                    choices=["uniform", "prop_rho", "prop_n", "neyman"])
    ap.add_argument("--proposal", default="uniform", choices=["uniform", "sim_softmax"])
    ap.add_argument("--lam_mode", default="half", choices=["half", "beta"])
    ap.add_argument("--rho", type=float, default=0.1)
    args = ap.parse_args(argv)

    graphs = _synthetic_domains(n_domains=args.n_domains)
    cfg = DCMixConfig(rho=args.rho, budget_mode=args.budget_mode,
                      proposal=args.proposal, lam_mode=args.lam_mode,
                      total_intra=args.total_intra, total_inter=args.total_inter)
    s = DCMixSampler(cfg, seed=args.seed).fit(graphs)

    print("== 边界池 P^B_k（确定性定义）==")
    print(f"{'domain':>7}{'|V|':>8}{'|P^B|':>8}{'ratio':>9}{'capacity':>10}")
    for r in s.pool_table(graphs):
        print(f"{r['domain']:>7}{r['n_nodes']:>8}{r['pool']:>8}"
              f"{r['ratio']:>9.4f}{r['capacity']:>10}")

    pairs = s.sample()
    a = s.audit(pairs)

    print("\n== 预算分配（应精确等于 total_intra / total_inter）==")
    print("  intra:", dict(s.alloc["intra"]),
          "sum =", sum(s.alloc["intra"].values()))
    print("  inter:", {f"{k}-{m}": v for (k, m), v in s.alloc["inter"].items() if v > 0},
          "sum =", sum(s.alloc["inter"].values()))

    print("\n== 一致性审计 ==")
    print(json.dumps(a, ensure_ascii=False, indent=2))
    print("\n> 定理要求 pi_bdry = 1.0、both_in_bdry = 1.0、lam 恒 0.5 —— 三者都应成立。")

    graphs_dc = s.materialize(graphs, pairs)
    sizes = [int(d.x.shape[0]) for d in graphs_dc]
    if sizes:
        print(f"\n== 物化 ==\n  混合图 {len(graphs_dc)}/{len(pairs)} 个，"
              f"节点数 min/mean/max = {min(sizes)}/{sum(sizes) / len(sizes):.2f}/{max(sizes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())