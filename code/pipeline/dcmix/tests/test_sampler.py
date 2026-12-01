from __future__ import annotations
import copy
import random
import sys
from pathlib import Path
from unittest import SkipTest
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from dcmix.sampler import (DCMixConfig, DCMixSampler, _largest_remainder,
                           _synthetic_domains, mix_subgraphs)
from dcmix.gate_stats import gate_stats, kl_per_row, loss_rows



def test_largest_remainder_exact():
    rng = np.random.default_rng(0)
    for _ in range(200):
        k = int(rng.integers(2, 12))
        w = rng.random(k) * 10
        total = int(rng.integers(k, 200))
        n = _largest_remainder(w, total, floor=1)
        assert n.sum() == total, (n, total)
        assert (n >= 1).all()
    caps = np.array([3, 3, 3])
    n = _largest_remainder(np.array([1.0, 1.0, 1.0]), 9, caps=caps, floor=0)
    assert n.tolist() == [3, 3, 3]
    try:
        _largest_remainder(np.array([1.0, 1.0]), 5, caps=np.array([1, 1]), floor=0)
    except ValueError:
        pass
    else:
        raise AssertionError("容量不足时应抛错")


def test_pool_deterministic_and_size():
    graphs = _synthetic_domains(n_domains=4, n_nodes=300)
    cfg = DCMixConfig(rho=0.1)
    a = DCMixSampler(cfg, seed=0).fit(graphs)
    b = DCMixSampler(cfg, seed=12345).fit(graphs)
    for k in graphs:
        assert torch.equal(a.pools[k], b.pools[k]), f"domain {k} 边界池不确定"
        n = int(graphs[k].num_nodes)
        expect = max(cfg.min_pool, min(int(round(cfg.rho * n)), n - 1))
        assert int(a.pools[k].numel()) == expect
        assert int(a.pools[k].max()) < n



def test_protocol_invariants():
    graphs = _synthetic_domains(n_domains=6, n_nodes=600)
    cfg = DCMixConfig(rho=0.1, total_intra=30, total_inter=10)
    s = DCMixSampler(cfg, seed=0).fit(graphs)
    pairs = s.sample()

    assert sum(s.alloc["intra"].values()) == cfg.total_intra
    assert sum(s.alloc["inter"].values()) == cfg.total_inter
    per = {}
    for p in pairs:
        if p["is_cross"] == 0:
            per[p["domain_i"]] = per.get(p["domain_i"], 0) + 1
    for k, n in per.items():
        assert n == s.alloc["intra"][k], f"domain {k}: 实际 {n} != 分配 {s.alloc['intra'][k]}"
    assert len(per) == len(graphs), "每个域都应贡献同域对（上游只有首域拿满）"

    pools = {k: set(int(v) for v in s.pools[k].tolist()) for k in s.pools}
    for p in pairs:
        assert p["node_i"] in pools[p["domain_i"]], "中心节点 i 不在 P^B_i 中"
        assert p["node_j"] in pools[p["domain_j"]], "中心节点 j 不在 P^B_j 中"
    a = s.audit(pairs)
    assert a["pi_bdry"] == 1.0
    assert a["both_in_bdry"] == 1.0



def test_lambda_modes():
    graphs = _synthetic_domains(n_domains=4, n_nodes=300)
    s = DCMixSampler(DCMixConfig(lam_mode="half"), seed=0).fit(graphs)
    assert {p["lam"] for p in s.sample()} == {0.5}
    s2 = DCMixSampler(DCMixConfig(lam_mode="beta", alpha=0.2), seed=0).fit(graphs)
    lams = [p["lam"] for p in s2.sample()]
    assert all(0.0 < x < 1.0 for x in lams)
    assert any(abs(x - 0.5) > 1e-9 for x in lams), "beta 模式应偏离 0.5"



def _sig(pairs):
    return sorted((p["is_cross"], p["domain_i"], p["domain_j"], p["node_i"], p["node_j"])
                  for p in pairs)


def test_reproducible_and_seed_sensitive():
    graphs = _synthetic_domains(n_domains=5, n_nodes=400)
    cfg = DCMixConfig(total_intra=20, total_inter=8)
    p1 = DCMixSampler(cfg, seed=7).fit(graphs).sample()
    p2 = DCMixSampler(cfg, seed=7).fit(graphs).sample()
    p3 = DCMixSampler(cfg, seed=8).fit(graphs).sample()
    assert _sig(p1) == _sig(p2), "同种子应完全一致"
    assert _sig(p1) != _sig(p3), "不同种子应产生不同配对"


def test_no_global_rng_pollution():
    graphs = _synthetic_domains(n_domains=4, n_nodes=300)
    py_state = random.getstate()
    np_state = np.random.get_state()
    th_state = torch.random.get_rng_state()
    DCMixSampler(DCMixConfig(), seed=99).fit(graphs).sample()
    assert random.getstate() == py_state
    cur = np.random.get_state()
    assert cur[0] == np_state[0] and np.array_equal(cur[1], np_state[1])
    assert torch.equal(torch.random.get_rng_state(), th_state)



def test_uniform_proposal_weights_are_one():
    graphs = _synthetic_domains(n_domains=5, n_nodes=400)
    s = DCMixSampler(DCMixConfig(proposal="uniform", total_inter=0), seed=0).fit(graphs)
    pairs = s.sample()
    w = np.array([p["weight"] for p in pairs])
    q = np.array([p["q"] for p in pairs])
    assert np.allclose(w, 1.0), (float(w.min()), float(w.max()))

    s2 = DCMixSampler(DCMixConfig(proposal="uniform", similarity_threshold=-1.0),
                      seed=0).fit(graphs)
    p2 = s2.sample()
    w2 = np.array([p["weight"] for p in p2])
    q2 = np.array([p["q"] for p in p2])
    prod = w2 * q2
    assert np.std(prod) / np.mean(prod) < 1e-9, "权重必须严格 ∝ 1/q"


def test_sim_softmax_prefers_high_similarity():
    graphs = _synthetic_domains(n_domains=5, n_nodes=400)
    cfg = DCMixConfig(proposal="sim_softmax", similarity_threshold=-1.0,
                      sim_tau=0.05, total_inter=12, total_intra=0)
    s = DCMixSampler(cfg, seed=3).fit(graphs)
    pairs = [p for p in s.sample()
             if p["is_cross"] == 1 and not np.isnan(p["similarity"])]
    assert pairs, "应能抽到跨域对"
    w = np.array([p["weight"] for p in pairs])
    assert float(np.std(w)) > 0, "非均匀提议下权重应非平凡"
    sims = np.array([p["similarity"] for p in pairs])
    a, b = s.alloc["ids"][0], s.alloc["ids"][1]
    _, all_sims = s._admissible(graphs, a, b, s.pools[a], s.pools[b])
    assert float(sims.max()) >= float(all_sims.mean()), "softmax 提议应偏向高相似度"


def test_mix_subgraphs_lut_no_cascade():
    """回归：上游 `ej[ej == old] = new` 在 old/new 互相覆盖时会级联错映射。"""
    si = {"x": torch.randn(3, 4), "edge_index": torch.tensor([[0], [1]]),
          "center_idx": 1, "center_orig": 10, "domain_id": 0}
    sj = {"x": torch.randn(2, 4), "edge_index": torch.tensor([[0, 1], [1, 0]]),
          "center_idx": 0, "center_orig": 20, "domain_id": 1}
    d = mix_subgraphs(si, sj, lam=0.5, num_domains=2, is_cross=True)
    assert d is not None
    assert d.x.shape[0] == 3 + 1
    assert torch.allclose(d.x[1], 0.5 * si["x"][1] + 0.5 * sj["x"][0])
    assert torch.allclose(d.x[3], sj["x"][1])
    edges = {(int(u), int(v)) for u, v in d.edge_index.t().tolist()}
    assert (1, 3) in edges and (3, 1) in edges, edges
    assert int(d.edge_index.max()) < int(d.x.shape[0])
    assert int(d.is_cross.item()) == 1
    assert abs(float(d.lam.item()) - 0.5) < 1e-12
    assert abs(float(d.y.sum()) - 1.0) < 1e-6


def test_empty_admissible_is_recorded_not_silently_relaxed():
    graphs = _synthetic_domains(n_domains=4, n_nodes=300)
    s = DCMixSampler(DCMixConfig(similarity_threshold=2.0), seed=0).fit(graphs)
    pairs = s.sample()
    assert all(p["is_cross"] == 0 for p in pairs), "门槛不可能满足时不应产出跨域对"
    assert len(s.skipped) > 0, "应显式记录被跳过的域对"
    assert all(r["reason"] == "admissible_empty" for r in s.skipped)


def test_mix_subgraphs_device_consistency():
    seen = []
    real = {n: getattr(torch, n) for n in ("zeros", "empty", "tensor", "arange")}

    def spy(name):
        def wrapper(*args, **kwargs):
            seen.append((name, kwargs.get("device")))
            return real[name](*args, **kwargs)
        return wrapper

    si = {"x": torch.randn(3, 4), "edge_index": torch.tensor([[0], [1]]),
          "center_idx": 1, "center_orig": 10, "domain_id": 0}
    sj = {"x": torch.randn(2, 4), "edge_index": torch.tensor([[0, 1], [1, 0]]),
          "center_idx": 0, "center_orig": 20, "domain_id": 1}
    try:
        for name in real:
            setattr(torch, name, spy(name))
        d = mix_subgraphs(si, sj, lam=0.5, num_domains=2, is_cross=True)
    finally:
        for name, fn in real.items():
            setattr(torch, name, fn)

    assert d is not None
    assert seen, "未捕获到任何新建张量，测试失效"
    missing = [n for n, dv in seen if dv is None]
    assert not missing, f"以下新建张量未显式指定 device=（会退回隐式默认设备）：{missing}"
    assert all(torch.device(dv).type == si["x"].device.type for _, dv in seen)

    for name in ("x", "edge_index", "y", "lam", "is_cross", "domain_i", "domain_j",
                 "center_node_i", "center_node_j"):
        t = getattr(d, name, None)
        assert t is None or t.device.type == si["x"].device.type, (name, t.device)

    d2 = mix_subgraphs(si, sj, lam=0.5, num_domains=2, is_cross=False,
                       device=torch.device("cpu"))
    assert d2.x.device.type == "cpu" and d2.edge_index.device.type == "cpu"

    if torch.cuda.is_available():
        cdev = torch.device("cuda:0")
        si_c = {"x": torch.randn(3, 4, device=cdev),
                "edge_index": torch.tensor([[0], [1]], device=cdev),
                "center_idx": 1, "center_orig": 10, "domain_id": 0}
        sj_c = {"x": torch.randn(2, 4, device=cdev),
                "edge_index": torch.tensor([[0, 1], [1, 0]], device=cdev),
                "center_idx": 0, "center_orig": 20, "domain_id": 1}
        d3 = mix_subgraphs(si_c, sj_c, lam=0.5, num_domains=2, is_cross=True)
        assert d3.x.device.type == "cuda" and d3.edge_index.device.type == "cuda"

        si_hybrid = {"x": torch.randn(3, 4),          # 刻意留在 CPU
                     "edge_index": torch.tensor([[0], [1]], device=cdev),
                     "center_idx": 1, "center_orig": 10, "domain_id": 0}
        d4 = mix_subgraphs(si_hybrid, sj_c, lam=0.5, num_domains=2, is_cross=True)
        assert d4.x.device == d4.edge_index.device, "混合设备输入必须统一到同一设备"
        assert d4.x.device.type == si_hybrid["x"].device.type, "未显式指定时应跟随 si 的 x"

    graphs = _synthetic_domains(n_domains=3, n_nodes=200)
    s = DCMixSampler(DCMixConfig(total_intra=6, total_inter=6), seed=0).fit(graphs)
    sub = s.materialize(graphs, s.sample())
    assert sub, "materialize 应产出混合图"
    for g in sub:
        assert g.x.device == graphs[0].x.device
        assert g.edge_index.device == graphs[0].x.device
        assert g.dc_q.device == graphs[0].x.device
        assert g.dc_weight.device == graphs[0].x.device


def test_pool_mode_all():
    graphs = _synthetic_domains(n_domains=4, n_nodes=200)
    cfg_all = DCMixConfig(total_intra=8, total_inter=6, pool_mode="all")
    s = DCMixSampler(cfg_all, seed=0).fit(graphs)
    for k in graphs:
        assert int(s.pools[k].numel()) == int(graphs[k].num_nodes), \
            "pool_mode=all 时 P^B_k 必须等于整域 V_k"
    pairs = s.sample()
    a = s.audit(pairs)
    assert sum(s.alloc["intra"].values()) == cfg_all.total_intra
    assert a["pi_bdry"] == 1.0 and a["both_in_bdry"] == 1.0, a
    assert a["lam_unique"] == [0.5], a["lam_unique"]
    assert a["pool_mode"] == "all"
    s2 = DCMixSampler(DCMixConfig(total_intra=8, total_inter=6), seed=0).fit(graphs)
    a2 = s2.audit(s2.sample())
    assert int(s2.pools[0].numel()) < int(graphs[0].num_nodes)
    assert a2["pairset_md5"] != a["pairset_md5"]
    try:
        DCMixSampler(DCMixConfig(pool_mode="nope"), seed=0).fit(graphs)
    except ValueError:
        pass
    else:
        raise AssertionError("未知 pool_mode 应抛 ValueError")


def test_audit_fingerprint():
    graphs = _synthetic_domains(n_domains=3, n_nodes=120)
    cfg = DCMixConfig(total_intra=6, total_inter=4)
    s0 = DCMixSampler(cfg, seed=0).fit(graphs)
    s0b = DCMixSampler(cfg, seed=0).fit(graphs)      # 同 seed ⇒ 完全可复现
    s1 = DCMixSampler(cfg, seed=1).fit(graphs)       # 不同 seed ⇒ 互异
    p0, p0b, p1 = s0.sample(), s0b.sample(), s1.sample()
    A, B, C = s0.audit(p0), s0b.audit(p0b), s1.audit(p1)
    assert A["pairs_md5"] == B["pairs_md5"]
    assert A["pairset_md5"] == B["pairset_md5"]
    assert C["pairs_md5"] != A["pairs_md5"], "不同 seed 的配对指纹不应相同"
    assert len(A["pairs_md5"]) == 32 and len(A["pairset_md5"]) == 32
    # 指纹语义：pairset 与顺序无关；pairs 与顺序有关
    R = s0.audit(list(reversed(p0)))
    assert R["pairset_md5"] == A["pairset_md5"], "pairset_md5 应忽略配对顺序"
    assert R["pairs_md5"] != A["pairs_md5"], "pairs_md5 应对配对顺序敏感"
    assert A["pool_mode"] == "boundary"


def _utf8_console() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            if not s.isatty():
                s.reconfigure(encoding="utf-8", errors="replace")
                continue
            enc = (getattr(s, "encoding", "") or "").lower().replace("-", "")
            if enc in ("utf8", "gbk", "cp936", "gb18030"):
                s.reconfigure(errors="replace")
            else:
                s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _run_all() -> int:
    _utf8_console()
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    bad = skipped = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except SkipTest as e:
            skipped += 1
            print(f"  SKIP  {fn.__name__}: {e}")
        except Exception as e:
            bad += 1
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    tail = f"，{skipped} 跳过" if skipped else ""
    print(f"\n{len(fns) - bad - skipped}/{len(fns)} 通过{tail}")
    return 1 if bad else 0


def _tiny_forward_inputs():
    try:
        from preprompt import MDGMIX as _MDGMIX
    except Exception as e:                       # 本机可能缺 munkres 等依赖
        raise SkipTest(f"无法导入 preprompt（{type(e).__name__}: {e}）")
    graphs = _synthetic_domains(n_domains=3, n_nodes=60, n_feats=8, n_classes=3, seed=7)
    s = DCMixSampler(DCMixConfig(total_intra=6, total_inter=4), seed=0).fit(graphs)
    sub = s.materialize(graphs, s.sample())
    assert sub, "物化失败，测试无效"
    labels = torch.stack([g.y.view(-1) for g in sub]).float()
    dl = torch.stack([g.is_cross.view(-1) for g in sub]).long()
    model = _MDGMIX(input_dim=8, hidden_dim=16, num_domains=3,
                    domain_center=torch.zeros(3, 8), device=torch.device("cpu"))
    model.eval()                                  # 关 dropout ⇒ 重算可比
    return model, sub, labels, dl


def _ref_forward_pieces(model, sub, labels):
    with torch.no_grad():
        ge = torch.cat([torch.mean(model.gnn(copy.deepcopy(g)), dim=0).reshape(1, -1)
                        for g in sub], dim=0)
        preds = model.pre_proj(ge)
        pm = torch.argmax(preds, dim=1)
        probs = model.composition_predictor(model.grl.apply(ge, 1.0))
        per = torch.nn.functional.kl_div(torch.log(probs + 1e-8), labels,
                                         reduction="none").sum(dim=-1)
    return preds, pm, probs, per


def test_gate_stats_matches_batchmean():
    model, sub, labels, dl = _tiny_forward_inputs()
    for mode in ("index", "boolean"):
        with torch.no_grad():
            total = float(model(sub, labels, dl, gate_mask=mode).item())
        st = model.last_stats
        preds, pm, probs, per = _ref_forward_pieces(model, sub, labels)
        rows = pm.bool() if mode == "boolean" else pm
        n_rows = int(rows.sum().item()) if mode == "boolean" else int(rows.numel())

        assert st["gate_mask"] == mode
        assert st["n_graphs"] == len(sub)
        assert st["n_true_cross"] == int(dl.sum().item())
        assert st["n_pred_pos"] == int((pm == 1).sum().item())
        assert st["n_kl_terms"] == st["n_pred_pos"], \
            "旧字段的口径 = n_pred_pos（不再是'进 KL 的样本数'）"
        assert st["n_rows_used"] == n_rows, (st["n_rows_used"], n_rows)
        if mode == "index":
            assert st["n_rows_used"] == len(sub), "index：进入 KL 的行数恒 = 批大小"
            assert st["n_distinct_rows"] <= 2, "argmax ∈ {0,1} ⇒ 只能索引到批内前两行"
            assert st["n_distinct_rows"] == int(pm.unique().numel())
        else:
            assert st["n_distinct_rows"] == n_rows
        assert sum(sum(r) for r in st["gate"]) == len(sub), "2×2 门控表应覆盖全部样本"
        true = dl.view(-1)
        for a in (0, 1):
            for b in (0, 1):
                assert st["gate"][a][b] == int(((true == a) & (pm == b)).sum().item())
        assert abs(float(per.mean().item()) - st["kl_all"]) < 1e-6

        ref_kl = float(model.loss(probs[rows], labels[rows]).item()) if n_rows else 0.0
        if n_rows:
            assert st["empty_kl"] is False
            assert st["kl_masked"] is not None and st["kl_masked"] == st["kl_masked"], \
                f"{mode}: kl_masked 不得为 nan"
            assert abs(ref_kl - st["kl_masked"]) < 1e-6, (mode, ref_kl, st["kl_masked"])
        else:
            assert st["empty_kl"] is True and st["kl_masked"] is None, st
        dom = float(model.criterion(preds, dl.squeeze(1)).item())
        assert abs(ref_kl + dom - total) < 1e-6, (mode, ref_kl, dom, total)


def test_weighted_kl_arm_d():
    model, sub, labels, dl = _tiny_forward_inputs()
    ones = torch.ones(len(sub))
    for mode in ("index", "boolean"):
        with torch.no_grad():
            base = float(model(sub, labels, dl, gate_mask=mode).item())
            w1 = float(model(sub, labels, dl, ones, gate_mask=mode).item())
        assert abs(base - w1) < 1e-6, "权重恒 1 时，加权 KL 必须与未加权一致"
        preds, pm, probs, per = _ref_forward_pieces(model, sub, labels)
        rows = pm.bool() if mode == "boolean" else pm
        n_rows = int(rows.sum().item()) if mode == "boolean" else int(rows.numel())
        w = torch.linspace(0.5, 1.5, len(sub))
        with torch.no_grad():
            lw = float(model(sub, labels, dl, w, gate_mask=mode).item())
        if n_rows:
            exp_kl = float((w[rows] * per[rows]).sum() / w[rows].sum())
        else:
            exp_kl = 0.0
        exp_total = exp_kl + float(model.criterion(preds, dl.squeeze(1)).item())
        assert abs(exp_total - lw) < 1e-6, (mode, exp_total, lw)



def _toy_gate_batch(B=12, K=3, seed=1):
    torch.manual_seed(seed)
    p = torch.rand(B, K)
    p = p / p.sum(dim=1, keepdim=True)
    y = torch.zeros(B, K)
    y[:, 2] = 1.0
    y[0, :] = 0.0
    y[0, 0], y[0, 1] = 0.4, 0.6
    dl = torch.zeros(B, 1, dtype=torch.long)
    return p, y, dl, kl_per_row(torch.log(p + 1e-8), y)


def test_gate_kl_identity_pure_torch():
    for i in range(50):
        p, y, _, _ = _toy_gate_batch(B=11, K=4, seed=i)
        lp = torch.log(p + 1e-8)
        a = float(torch.nn.KLDivLoss(reduction="batchmean")(lp, y))
        b = float(kl_per_row(lp, y).mean())
        assert abs(a - b) < 1e-6, (i, a, b)
        assert not bool(torch.isnan(kl_per_row(lp, y)).any()), \
            "one-hot 里的 0 元不会产生 nan ⇒ nan 只可能来自空集合"


def test_gate_mask_semantics_pure_torch():
    p, y, dl, per = _toy_gate_batch()
    B = p.shape[0]
    pred = torch.zeros(B, dtype=torch.long)
    pred[1] = 1
    pred[4] = 1

    st_i = gate_stats(pred, dl, y, p, "index")
    assert st_i["n_rows_used"] == B, "index：行数恒 = 批大小（gather）"
    assert st_i["n_distinct_rows"] == int(pred.unique().numel()) == 2, st_i
    assert abs(st_i["kl_masked"] - float(per[pred].mean().item())) < 1e-6
    assert st_i["n_pred_pos"] == 2 and st_i["n_kl_terms"] == 2

    st_b = gate_stats(pred, dl, y, p, "boolean")
    assert st_b["n_rows_used"] == 2 == int((pred == 1).sum().item())
    assert st_b["n_distinct_rows"] == 2 and st_b["empty_kl"] is False
    assert abs(st_b["kl_masked"] - float(per[pred.bool()].mean().item())) < 1e-6

    assert loss_rows(pred, "index").dtype == torch.long, "index 语义必须仍是整型索引"
    assert loss_rows(pred, "boolean").dtype == torch.bool, "boolean 语义必须返回布尔掩码"
    for bad in (lambda: loss_rows(pred, "mask?"), lambda: gate_stats(pred, dl, y, p, "mask?")):
        try:
            bad()
            raise AssertionError("非法 gate_mask 必须抛 ValueError（不得静默降级）")
        except ValueError:
            pass


def test_gate_stats_empty_and_quirk_pure_torch():
    p, y, dl, per = _toy_gate_batch()
    B = p.shape[0]
    zeros = torch.zeros(B, dtype=torch.long)

    st_i = gate_stats(zeros, dl, y, p, "index")
    assert st_i["n_rows_used"] == B and st_i["n_distinct_rows"] == 1
    assert st_i["n_pred_pos"] == 0 and st_i["empty_kl"] is False
    assert st_i["kl_masked"] is not None and st_i["kl_masked"] == st_i["kl_masked"], \
        "index：门控全 0 也必须给出有限值（旧实现这里是 nan）"
    assert abs(st_i["kl_masked"] - float(per[0].item())) < 1e-6, "gather 全 0 ⇒ 只吃第 0 行"

    st_b = gate_stats(zeros, dl, y, p, "boolean")
    assert st_b["n_rows_used"] == 0 and st_b["n_distinct_rows"] == 0
    assert st_b["empty_kl"] is True and st_b["kl_masked"] is None, "空集合 ⇒ None（不是 nan）"

    assert sum(sum(r) for r in st_i["gate"]) == B, "2x2 门控表应覆盖全部样本"


if __name__ == "__main__":
    raise SystemExit(_run_all())