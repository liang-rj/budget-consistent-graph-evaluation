# 数据集说明

本仓库**不含**原始数据集。全部数据可按下述公开来源获取。

## 数据来源

| 数据集 | 规模 | 获取方式 | 说明 |
|---|---|---|---|
| Cora / Citeseer / Pubmed | 15.5 / 48.2 / 47.5 MB | PyG 自动下载 | `torch_geometric.datasets.Planetoid` |
| Photo / Computers | 41.8 / 78.3 MB | PyG 自动下载 | `torch_geometric.datasets.Amazon` |
| chameleon / squirrel | 31.3 / 67.8 MB | PyG 自动下载 | `torch_geometric.datasets.WikipediaNetwork` |

`code/pipeline/datasets.py` 中的调用方式（首次运行自动下载）：

```python
from torch_geometric.datasets import Planetoid, Amazon, WikipediaNetwork

dataset = Planetoid(root=path, name="Cora")          # Cora / Citeseer / Pubmed
dataset = Amazon(root=path, name="Photo")            # Photo / Computers
dataset = WikipediaNetwork(root=path, name="chameleon")  # chameleon / squirrel
```

## 本地目录结构（下载后）

```
_data/
  Cora/processed/data.pt
  Citeseer/processed/data.pt
  Pubmed/processed/data.pt
  Photo/processed/data.pt
  Computers/processed/data.pt
  chameleon/geom_gcn/processed/data.pt
  squirrel/geom_gcn/processed/data.pt
  fewshot_*/node/            # 由 make_fewshot_splits.py 生成的少样本划分
```

## 少样本划分

论文使用的划分不依赖随机种子重跑，指纹已固化在 `results/splits/*.json`：

```bash
python code/tools/make_fewshot_splits.py --data-root _data --out-dir results/splits
```

重新生成后应与仓库内的指纹文件逐字节一致；不一致说明数据版本不同，不能直接对比论文数字。

## 许可以及再分发

* Cora / Citeseer / Pubmed：Planetoid 基准数据，请遵循其原始来源的使用条款，仅作研究用途。
* chameleon / squirrel：来自 Rozemberczki 等公开仓库（MIT 许可）。
* Photo / Computers：Amazon 共购网络，仅作研究用途。
