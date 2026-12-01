from __future__ import annotations
import sys
import torch
import torch.nn.functional as F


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


GATE_MASKS = ("index", "boolean", "all")

def kl_per_row(log_input, target):
    return F.kl_div(log_input, target, reduction="none").sum(dim=-1)


def loss_rows(pred_mask, gate_mask="index"):
    if gate_mask not in GATE_MASKS:
        raise ValueError(f"gate_mask 必须是 {GATE_MASKS} 之一，收到 {gate_mask!r}")
    pm = pred_mask.detach().view(-1)
    if gate_mask == "all":
        return torch.ones_like(pm, dtype=torch.bool)
    return pm.bool() if gate_mask == "boolean" else pm.long()


def count_rows(rows) -> int:
    return int(rows.sum().item()) if rows.dtype == torch.bool else int(rows.numel())


@torch.no_grad()
def gate_stats(pred_mask, domain_labels, labels, comp_probs, gate_mask="index") -> dict:
    if gate_mask not in GATE_MASKS:
        raise ValueError(f"gate_mask 必须是 {GATE_MASKS} 之一，收到 {gate_mask!r}")
    pred = pred_mask.detach().long().view(-1)
    true = domain_labels.detach().long().view(-1)
    rows = loss_rows(pred_mask, gate_mask)

    per = kl_per_row(torch.log(comp_probs.detach() + 1e-8), labels.detach())
    sel = per[rows]

    n_rows = count_rows(rows)
    n_distinct = n_rows if rows.dtype == torch.bool else int(rows.unique().numel())
    n_pred_pos = int((pred == 1).sum().item())

    gate = [[int(((true == a) & (pred == b)).sum().item()) for b in (0, 1)] for a in (0, 1)]
    kl_cell = [[None, None], [None, None]]
    for a in (0, 1):
        for b in (0, 1):
            m = (true == a) & (pred == b)
            if int(m.sum().item()) > 0:
                kl_cell[a][b] = float(per[m].mean().item())

    return {
        "n_graphs": int(pred.numel()),
        "n_rows_used": n_rows,
        "n_distinct_rows": n_distinct,
        "n_pred_pos": n_pred_pos,
        "n_kl_terms": n_pred_pos,
        "n_true_cross": int((true == 1).sum().item()),
        "gate": gate,
        "kl_cell": kl_cell,
        "kl_masked": float(sel.mean().item()) if n_rows else None,
        "kl_all": float(per.mean().item()) if per.numel() else None,
        "empty_kl": bool(n_rows == 0),
        "gate_mask": gate_mask,
    }


def selfcheck() -> int:
    _utf8_console()
    torch.manual_seed(0)
    ok = 0
    for _ in range(20):
        p = torch.rand(13, 5)
        p = p / p.sum(dim=1, keepdim=True)
        y = torch.zeros(13, 5)
        for i in range(13):
            if i % 3:
                y[i, int(torch.randint(0, 5, (1,)).item())] = 1.0
            else:
                y[i, 0], y[i, 2] = 0.4, 0.6
        lp = torch.log(p + 1e-8)
        a = float(torch.nn.KLDivLoss(reduction="batchmean")(lp, y))
        b = float(kl_per_row(lp, y).mean())
        assert abs(a - b) < 1e-6, (a, b)
        assert not bool(torch.isnan(kl_per_row(lp, y)).any()),
        ok += 1
    print(f"  [1] batchmean ≡ kl_per_row().mean()：{ok}/20 组随机张量一致")

    K, B = 6, 9
    p = torch.rand(B, K)
    p = p / p.sum(dim=1, keepdim=True)
    y = torch.zeros(B, K)
    y[:, 0] = 1.0
    dl = torch.zeros(B, 1, dtype=torch.long)

    per = kl_per_row(torch.log(p + 1e-8), y)
    st = gate_stats(torch.zeros(B, dtype=torch.long), dl, y, p, "index")
    assert st["n_rows_used"] == B, st
    assert st["n_distinct_rows"] == 1, st
    assert st["n_pred_pos"] == 0 and st["empty_kl"] is False
    assert st["kl_masked"] is not None
    assert abs(st["kl_masked"] - float(per[0].item())) < 1e-6, (st, per)
    assert abs(st["kl_masked"] - st["kl_all"]) > 1e-6, "诊断值必须与全批均值可区分"
    print(f"  [2] index 全 0：n_rows_used={st['n_rows_used']}（=B={B}）"
          f" n_distinct_rows={st['n_distinct_rows']} n_pred_pos={st['n_pred_pos']}"
          f" kl_masked={st['kl_masked']:.6f} == per[0]（有限，非 nan）"
          f" | kl_all={st['kl_all']:.6f}（不同）")

    st_b = gate_stats(torch.zeros(B, dtype=torch.long), dl, y, p, "boolean")
    assert st_b["n_rows_used"] == 0 and st_b["empty_kl"] is True
    assert st_b["kl_masked"] is None, st_b
    print(f"  [3] boolean 全 0：n_rows_used={st_b['n_rows_used']}"
          f" empty_kl={st_b['empty_kl']} kl_masked={st_b['kl_masked']}（None，非 nan）")

    pred = torch.tensor([0, 0, 1, 1, 1, 0, 1, 0, 1], dtype=torch.long)
    st_b2 = gate_stats(pred, dl, y, p, "boolean")
    st_i2 = gate_stats(pred, dl, y, p, "index")
    assert st_b2["n_rows_used"] == int((pred == 1).sum().item()) == 5, st_b2
    assert st_b2["n_pred_pos"] == 5 and st_b2["n_kl_terms"] == 5
    assert st_i2["n_rows_used"] == B and st_i2["n_distinct_rows"] == 2, st_i2
    print(f"  [4] pred=1 有 5 个：boolean 行数={st_b2['n_rows_used']} |"
          f" index 行数={st_i2['n_rows_used']} 不同行={st_i2['n_distinct_rows']}（gather 退化）")

    assert sum(sum(r) for r in st_i2["gate"]) == B, "2×2 门控表必须覆盖全部样本"
    print(f"  [5] gate 表覆盖全部样本 ✔  gate={st_i2['gate']}")
    print("\n全部自检通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(selfcheck())
