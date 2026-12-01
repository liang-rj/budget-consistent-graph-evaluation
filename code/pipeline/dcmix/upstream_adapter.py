from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence
import torch
from torch_geometric.data import Data

__all__ = [
    "AdapterReport", "DCMixUpstreamAdapter",
    "upstream_consume", "build_domain_centers", "validate_batch",
]

@dataclass
class AdapterReport:
    num_domains: int
    n_subgraphs: int
    n_positive: int
    n_negative: int
    labels_shape: List[int]
    domain_labels_shape: List[int]
    domain_indices: List[float]
    domains_covered: List[int]
    domains_missing: List[int]
    domains_backfilled: List[int]
    domain_center_rows: int
    row_domain_ids: List[int]
    shuffle_seed: Optional[int]
    problems: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d

def upstream_consume(subgraph_list: Sequence[Data], num_domains: int,
                     device=None, shuffle_seed: Optional[int] = None) -> dict:
    if not subgraph_list:
        raise ValueError("subgraph_list 为空：无法构造训练 batch")

    ys, cs = [], []
    for idx, sg in enumerate(subgraph_list):
        if getattr(sg, "y", None) is None:
            raise ValueError(f"subgraph[{idx}] 缺少 y（域组成权重向量）")
        y = sg.y.reshape(1, -1)
        if y.shape[1] != num_domains:
            raise ValueError(
                f"subgraph[{idx}].y 长度 {y.shape[1]} != num_domains {num_domains}"
                "（y 应是域组成权重，长度为域数）")
        if getattr(sg, "is_cross", None) is None:
            raise ValueError(f"subgraph[{idx}] 缺少 is_cross")
        c = sg.is_cross.reshape(1, -1)
        if c.shape[1] != 1:
            raise ValueError(f"subgraph[{idx}].is_cross 元素数 {c.shape[1]} != 1")
        ys.append(y)
        cs.append(c)

    labels = torch.cat(ys, dim=0)
    domain_labels = torch.cat(cs, dim=0)
    domain_indices = torch.sum(labels, dim=0)

    n = int(labels.shape[0])
    if shuffle_seed is None:
        order = torch.randperm(n)
    else:
        gen = torch.Generator().manual_seed(int(shuffle_seed))
        order = torch.randperm(n, generator=gen)

    if device is not None:
        labels = labels.to(device)
        domain_labels = domain_labels.to(device)
        order = order.to(device)

    return {
        "subgraph_list": list(subgraph_list),
        "labels_sorted": labels,
        "domain_labels_sorted": domain_labels,
        "domain_indices": domain_indices,
        "order": order,
        "labels": labels[order],
        "domain_labels": domain_labels[order],
        "merge_graph_list": [subgraph_list[int(i)] for i in order],
    }


def build_domain_centers(domain_graphs: Dict[int, Data], domain_indices: torch.Tensor,
                         num_domains: int, backfill: bool = True,
                         device=None) -> dict:
    ids = sorted(int(k) for k in domain_graphs)
    if len(ids) != num_domains:
        raise ValueError(f"域图数量 {len(ids)} != num_domains {num_domains}")
    if int(domain_indices.numel()) != num_domains:
        raise ValueError(f"domain_indices 长度 {int(domain_indices.numel())} != num_domains {num_domains}")

    covered = [i for i in ids if float(domain_indices[i]) > 0.0]
    covered_set = set(covered)
    missing = [i for i in ids if i not in covered_set]

    rows = ids if backfill else covered
    if not rows:
        raise ValueError("没有任何域被采样覆盖：无法构造 domain_center")
    for i in rows:
        if domain_graphs[i].x is None:
            raise ValueError(f"域 {i} 的 x 为 None：无法计算域中心")

    centers = torch.cat([domain_graphs[i].x.mean(0).reshape(1, -1) for i in rows], dim=0)
    if device is not None:
        centers = centers.to(device)
    return {"centers": centers, "row_domain_ids": rows, "covered": covered,
            "missing": missing, "backfilled": (missing if backfill else [])}


def validate_batch(batch: dict, num_domains: int, expect_row_domain_ids: bool = True) -> List[str]:
    p: List[str] = []
    labels, dl = batch["labels"], batch["domain_labels"]
    if labels.dim() != 2 or int(labels.shape[1]) != num_domains:
        p.append(f"labels 形状 {tuple(labels.shape)} 不是 (S, {num_domains})")
    if dl.dim() != 2 or int(dl.shape[1]) != 1 or dl.shape[0] != labels.shape[0]:
        p.append(f"domain_labels 形状 {tuple(dl.shape)} 与 labels 不匹配")
    di = batch["domain_indices"]
    if int(di.numel()) != num_domains:
        p.append(f"domain_indices 长度 {int(di.numel())} != num_domains {num_domains}")
    elif not bool((di > 0).all()):
        zero = [int(i) for i in torch.nonzero(di <= 0, as_tuple=False).view(-1).tolist()]
        p.append(f"域 {zero} 的 domain_indices == 0（该域未被采样覆盖，上游会静默丢中心）")
    centers = batch.get("domain_centers")
    if centers is None:
        p.append("缺少 domain_centers")
    else:
        if centers.dim() != 2 or int(centers.shape[0]) != num_domains:
            p.append(f"domain_centers 行数 {int(centers.shape[0])} != num_domains {num_domains}")
        if expect_row_domain_ids and batch.get("center_row_domain_ids") != list(range(num_domains)):
            p.append(f"domain_centers 行号未与域 id 对齐：{batch.get('center_row_domain_ids')}")
    if len(batch["merge_graph_list"]) != int(labels.shape[0]):
        p.append("merge_graph_list 长度与 labels 行数不一致")
    if int(labels.shape[0]) > 0:
        s = labels.sum(dim=1)
        bad = int((~torch.isclose(s, torch.ones_like(s), atol=1e-5)).sum())
        if bad:
            p.append(f"{bad} 个样本的域组成权重和 != 1")
        v = dl.reshape(-1)
        if not bool(((v == 0) | (v == 1)).all()):
            p.append("is_cross 取值不在 {0,1}")
    return p


class DCMixUpstreamAdapter:
    def __init__(self, sampler, num_domains: int, device=None,
                 backfill_centers: bool = True, strict: bool = True):
        self.sampler = sampler
        self.num_domains = int(num_domains)
        self.device = device
        self.backfill_centers = bool(backfill_centers)
        self.strict = bool(strict)
        n = getattr(sampler, "n_domains", None)
        if n is not None and int(n) != self.num_domains:
            raise ValueError(f"sampler.n_domains={int(n)} != num_domains={self.num_domains}")

    def build_batch(self, domain_graphs=None, pairs=None, shuffle_seed=None,
                    audit: bool = True) -> dict:
        dg = domain_graphs if domain_graphs is not None else getattr(self.sampler, "_graphs", None)
        if dg is None:
            raise ValueError("未提供 domain_graphs，且 sampler 未在 fit() 时记录")
        if pairs is None:
            pairs = self.sampler.sample(dg)
        subgraphs = self.sampler.materialize(dg, pairs, device=self.device)
        if not subgraphs:
            raise ValueError("materialize 未产出任何混合图")

        batch = upstream_consume(subgraphs, self.num_domains,
                                 device=self.device, shuffle_seed=shuffle_seed)
        info = build_domain_centers(dg, batch["domain_indices"], self.num_domains,
                                    backfill=self.backfill_centers, device=self.device)
        batch["domain_centers"] = info["centers"]
        batch["center_row_domain_ids"] = info["row_domain_ids"]
        batch["pairs"] = pairs

        n_pos = sum(1 for g in subgraphs if int(g.is_cross.item()) == 0)
        report = AdapterReport(
            num_domains=self.num_domains,
            n_subgraphs=len(subgraphs),
            n_positive=n_pos,
            n_negative=len(subgraphs) - n_pos,
            labels_shape=list(batch["labels"].shape),
            domain_labels_shape=list(batch["domain_labels"].shape),
            domain_indices=[round(float(v), 6) for v in batch["domain_indices"].tolist()],
            domains_covered=info["covered"],
            domains_missing=info["missing"],
            domains_backfilled=info["backfilled"],
            domain_center_rows=int(info["centers"].shape[0]),
            row_domain_ids=info["row_domain_ids"],
            shuffle_seed=shuffle_seed,
        )
        if audit:
            report.problems = validate_batch(batch, self.num_domains,
                                             expect_row_domain_ids=self.backfill_centers)
            if self.strict and report.problems:
                raise RuntimeError("DCMix 契约自检失败：" + "；".join(report.problems))
        batch["report"] = report
        return batch


def main(argv=None) -> int:
    import argparse
    import json
    import sys as _sys
    from pathlib import Path

    _repo = Path(__file__).resolve().parents[1]
    if str(_repo) not in _sys.path:
        _sys.path.insert(0, str(_repo))

    for _s in (_sys.stdout, _sys.stderr):
        try:
            if not _s.isatty():
                _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="DCMix 适配器冒烟（合成图，无需网络/GPU）")
    ap.add_argument("--n_domains", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from dcmix.sampler import DCMixConfig, DCMixSampler, _synthetic_domains

    graphs = _synthetic_domains(n_domains=args.n_domains)
    cfg = DCMixConfig(total_intra=5 * args.n_domains, total_inter=10)
    sampler = DCMixSampler(cfg, seed=args.seed).fit(graphs)
    adapter = DCMixUpstreamAdapter(sampler, num_domains=args.n_domains)
    batch = adapter.build_batch(graphs, shuffle_seed=args.seed)

    print("== AdapterReport ==")
    print(json.dumps(batch["report"].as_dict(), ensure_ascii=False, indent=2))
    print(f"\nlabels={tuple(batch['labels'].shape)} "
          f"domain_labels={tuple(batch['domain_labels'].shape)} "
          f"domain_centers={tuple(batch['domain_centers'].shape)}")
    print(f"merge_graph_list={len(batch['merge_graph_list'])} 张混合图")
    return 0 if batch["report"].ok else 1


if __name__ == "__main__":
    raise SystemExit(main())