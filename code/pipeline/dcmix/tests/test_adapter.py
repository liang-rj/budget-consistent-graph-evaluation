from __future__ import annotations
import json
import sys
from pathlib import Path
import torch
from torch_geometric.data import Batch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from dcmix.sampler import DCMixConfig, DCMixSampler, _synthetic_domains
from dcmix.upstream_adapter import (DCMixUpstreamAdapter,
                                    build_domain_centers, upstream_consume,
                                    validate_batch)


def _graphs(n_domains=4, n_nodes=300):
    return _synthetic_domains(n_domains=n_domains, n_nodes=n_nodes)


def _sampler(graphs, seed=0, **kw):
    n = len(graphs)
    cfg = DCMixConfig(total_intra=5 * n, total_inter=10, **kw)
    return DCMixSampler(cfg, seed=seed).fit(graphs)


def _mdgmix_stub_consume(subgraph_list, data_list, num_domains, shuffle_seed=None):
    labels = []
    domain_labels = []
    for subgraph in subgraph_list:
        label = subgraph.y
        labels.append(label.reshape(1, -1))
        domain_lb = subgraph.is_cross
        domain_labels.append(domain_lb.reshape(1, -1))
    labels = torch.cat(labels, dim=0)
    domain_labels = torch.cat(domain_labels, dim=0)
    domain_indices = torch.sum(labels, dim=0)

    domain_centers = []
    for i, data in data_list.items():
        x = data.x
        domain_center = x.mean(0).reshape(1, -1)
        if domain_indices[i] > 0:
            domain_centers.append(domain_center)
    domain_centers = torch.cat(domain_centers, dim=0)

    num_graph = labels.shape[0]
    if shuffle_seed is None:
        mask = torch.randperm(num_graph)
    else:
        mask = torch.randperm(
            num_graph, generator=torch.Generator().manual_seed(int(shuffle_seed)))
    return {"labels": labels[mask],
            "domain_labels": domain_labels[mask],
            "domain_indices": domain_indices,
            "domain_centers": domain_centers,
            "mask": mask,
            "merge_graph_list": [subgraph_list[i] for i in mask]}



def test_materialized_schema_matches_upstream():
    graphs = _graphs()
    s = _sampler(graphs, seed=0)
    subs = s.materialize(graphs, s.sample())
    assert subs, "materialize 应有产出"
    for g in subs:
        assert g.y is not None and int(g.y.numel()) == len(graphs)
        assert abs(float(g.y.sum()) - 1.0) < 1e-5, "组成权重之和应为 1"
        assert tuple(g.is_cross.shape) == (1,)
        assert tuple(g.lam.shape) == (1,)
        assert g.x.dim() == 2 and g.edge_index.dim() == 2
        assert int(g.edge_index.max()) < int(g.x.shape[0]), "边索引不得越界"
        for attr in ("domain_i", "domain_j", "center_node_i", "center_node_j", "center_id"):
            assert hasattr(g, attr), f"缺少上游字段 {attr}"
    pos = [g for g in subs if int(g.is_cross.item()) == 0]
    neg = [g for g in subs if int(g.is_cross.item()) == 1]
    assert pos and neg
    for g in pos:
        assert abs(float(g.y.max()) - 1.0) < 1e-6, "同域样本的组成权重应是 one-hot"
    for g in neg:
        assert 0.0 < float(g.y.max()) < 1.0


def test_budget_is_per_domain():
    graphs = _graphs(n_domains=5)
    s = _sampler(graphs, seed=0)
    per = {}
    for p in s.sample():
        if p["is_cross"] == 0:
            per[p["domain_i"]] = per.get(p["domain_i"], 0) + 1
    assert sum(per.values()) == s.cfg.total_intra, "Σn_k 必须精确等于总预算"
    assert set(per) == set(graphs), "每个域都必须拿到同域对（上游只有首域拿满 5 个）"
    for k, n in per.items():
        assert n == s.alloc["intra"][k], f"domain {k}: 实测 {n} != 分配 {s.alloc['intra'][k]}"


def test_domain_centers_rows_and_alignment():
    graphs = _graphs(n_domains=5)
    s = _sampler(graphs, seed=0)
    batch = DCMixUpstreamAdapter(s, num_domains=len(graphs)).build_batch(graphs, shuffle_seed=0)
    c = batch["domain_centers"]
    assert c.shape == (len(graphs), graphs[0].x.shape[1])
    assert batch["center_row_domain_ids"] == list(range(len(graphs))), "第 i 行必须对应域 i"
    for i in range(len(graphs)):
        assert torch.allclose(c[i], graphs[i].x.mean(0))
    assert validate_batch(batch, len(graphs)) == []


def test_missing_domain_backfill_vs_upstream():
    graphs = _graphs(n_domains=4)
    s = _sampler(graphs, seed=0)
    subs = s.materialize(graphs, s.sample())
    for g in subs:
        y = g.y.clone()
        y[2] = 0.0
        y[3] = 0.0
        tot = float(y.sum())
        g.y = y / tot if tot > 0 else torch.zeros_like(y)
    di = torch.sum(torch.cat([g.y.reshape(1, -1) for g in subs], 0), 0)
    assert float(di[2]) == 0.0 and float(di[3]) == 0.0

    stub_like = build_domain_centers(graphs, di, 4, backfill=False)
    assert int(stub_like["centers"].shape[0]) == 2, "上游语义：中心只剩 2 行"
    assert stub_like["missing"] == [2, 3]
    problems = validate_batch({"labels": torch.ones(1, 4) * 0.25,
                               "domain_labels": torch.zeros(1, 1),
                               "domain_indices": di, "domain_centers": stub_like["centers"],
                               "center_row_domain_ids": stub_like["row_domain_ids"],
                               "merge_graph_list": [None]},
                              4, expect_row_domain_ids=False)
    assert any("domain_centers 行数" in x for x in problems), problems

    fixed = build_domain_centers(graphs, di, 4, backfill=True)
    assert int(fixed["centers"].shape[0]) == 4
    assert fixed["row_domain_ids"] == [0, 1, 2, 3]
    assert fixed["backfilled"] == [2, 3]


def test_lambda_half_mode_and_composition_consistency():
    graphs = _graphs()
    s = _sampler(graphs, seed=0, lam_mode="half")
    batch = DCMixUpstreamAdapter(s, num_domains=len(graphs)).build_batch(graphs, shuffle_seed=1)
    lam = torch.cat([g.lam.reshape(1) for g in batch["merge_graph_list"]]).reshape(-1)
    assert torch.allclose(lam, torch.full_like(lam, 0.5)), "half 模式 λ 应恒为 0.5"
    v = batch["domain_labels"].reshape(-1)
    assert set(v.tolist()) == {0, 1}
    assert int((v == 1).sum()) == batch["report"].n_negative
    assert int((v == 0).sum()) == batch["report"].n_positive


def test_batch_assembly_with_unequal_subgraph_sizes():
    graphs = _graphs()
    batch = DCMixUpstreamAdapter(_sampler(graphs, 0), num_domains=len(graphs)).build_batch(
        graphs, shuffle_seed=0)
    mg = batch["merge_graph_list"]
    sizes = {int(g.x.shape[0]) for g in mg}
    assert len(sizes) > 1, "子图节点数本就不相等（上游即如此，探针 P8 已确认可 batch）"
    b = Batch.from_data_list(mg)
    assert int(b.num_graphs) == len(mg)
    assert int(b.x.shape[0]) == sum(int(g.x.shape[0]) for g in mg)


def test_shuffle_reproducible_and_global_rng_untouched():
    graphs = _graphs()
    ad = DCMixUpstreamAdapter(_sampler(graphs, 0), num_domains=len(graphs))
    th_state = torch.random.get_rng_state()
    b1 = ad.build_batch(graphs, shuffle_seed=7)
    b2 = ad.build_batch(graphs, shuffle_seed=7)
    b3 = ad.build_batch(graphs, shuffle_seed=8)
    assert torch.equal(b1["order"], b2["order"]), "同 seed 应同序"
    assert not torch.equal(b1["order"], b3["order"]), "不同 seed 应不同序"
    assert torch.equal(torch.random.get_rng_state(), th_state), "不应触碰全局 RNG"
    assert all(b1["merge_graph_list"][i] is b1["subgraph_list"][int(b1["order"][i])]
               for i in range(len(b1["order"]))), "merge_graph_list 必须与 labels 同序"


def test_matches_upstream_stub_bitexact():
    graphs = _graphs(n_domains=4)
    s = _sampler(graphs, seed=0)
    pairs = s.sample()
    subs = s.materialize(graphs, pairs)
    batch = DCMixUpstreamAdapter(s, num_domains=len(graphs)).build_batch(
        graphs, pairs=pairs, shuffle_seed=3)
    stub = _mdgmix_stub_consume(subs, graphs, len(graphs), shuffle_seed=3)
    assert torch.equal(batch["labels"], stub["labels"])
    assert torch.equal(batch["domain_labels"], stub["domain_labels"])
    assert torch.equal(batch["domain_indices"], stub["domain_indices"])
    assert torch.equal(batch["order"], stub["mask"])
    # 本场景下每域都被覆盖 → 上游中心行数也恰好等于 num_domains（故隐患是"条件性"的）
    assert int(stub["domain_centers"].shape[0]) == len(graphs)
    assert int(batch["domain_centers"].shape[0]) == len(graphs)


def test_strict_mode_raises_on_broken_contract():
    graphs = _graphs(n_domains=3)
    s = _sampler(graphs, seed=0)
    subs = s.materialize(graphs, s.sample())
    subs[0].y = torch.zeros(5)              # 长度应为 num_domains=3
    try:
        upstream_consume(subs, 3)
    except ValueError as e:
        assert "num_domains" in str(e)
    else:
        raise AssertionError("y 长度不符时应抛 ValueError（上游会一路静默走到维度不匹配）")


def test_report_serializable():
    graphs = _graphs()
    rep = DCMixUpstreamAdapter(_sampler(graphs, 0), num_domains=len(graphs)).build_batch(
        graphs, shuffle_seed=0)["report"]
    assert "domain_indices" in json.dumps(rep.as_dict(), ensure_ascii=False)
    assert rep.ok and rep.problems == []
    assert rep.n_positive == 5 * len(graphs)
    assert rep.n_subgraphs == rep.n_positive + rep.n_negative
    assert rep.domain_center_rows == len(graphs)
    assert rep.domains_backfilled == []


def _run_all() -> int:
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    bad = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as e:
            bad += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - bad}/{len(fns)} 通过")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())