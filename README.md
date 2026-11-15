# VolcFracSynth 3D+2D

火山岩显微 CT 裂缝分割的**物理约束合成数据生成器**：三维 Fisher 裂缝面体给出跨切片连通性、倾角与期次切割，二维算子给出方位场、缝壁粗糙度、开度谱与 CT 成像退化，最后用立方律、Darcy 流、逾渗贯通簇与 REV 做拒绝采样门禁。

> A physics-gated 3D+2D synthetic data generator for volcanic-rock micro-CT fracture segmentation. Labels come from the construction process; no manual gold standard and no real CT slices are shipped.

本仓库是从一篇完整论文项目中**单独抽出的可复现代码**：只保留合成数据生成、物理门禁、Darcy 求解与校验工具，去掉了训练、评测、绘图和稿件脚本，也不需要原项目的任何路径或数据。

---

## 1. 这套代码解决什么

真实火山岩显微 CT 的裂缝标注成本高、多期次世代混杂、暗色开启缝与亮色矿物充填脉在灰度上极性相反。直接拿自然图像裂缝数据集做预训练会把「亮背景 + 粗裂缝」的先验带进来。本生成器用可审计的构造过程产出预训练样本：

| 环节 | 3D 面体提供 | 2D 算子提供 | 物理门禁 |
|---|---|---|---|
| 几何 | 三维粗糙裂缝面、倾角、世代切割、切片间连续 | von Mises 方位场、GRF 缝壁扰动、幂律迹长、对数正态开度 | 前景率区间、贯通簇 |
| 岩相 | 带状气孔、杏仁体、斑晶椭球 | 多倍频 Perlin 基质织构、杏仁体暗环 | REV 变异系数 |
| 成像 | 多矿物线性衰减系数场 | Beer–Lambert 投影、泊松计数噪声、PSF、环形伪影 | 立方律导纳 + Darcy 等效 K |
| 域对齐 | — | 真实域灰度经验 CDF 直方图匹配 | — |

三个裂缝世代：G1 冷凝收缩节理（近共轭、集中度高）、G2 构造破裂缝（单一优势方位、迹长最大、充填比例最高）、G3 风化微裂隙（近各向同性、短而密）。

生成样例（灰度 / 标签 / 红色叠加 / 开度图，两行两张切片）：

![生成样例](docs/assets/pipeline_preview.png)

---

## 2. 安装

```bash
git clone <your-repo-url> geosyn-volc-3d2d
cd geosyn-volc-3d2d
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9+。生成阶段**不需要 GPU、不需要 torch**；只有调用 `admittance_torch()` 时才按需导入 torch。

## 3. 快速开始

```bash
# 冒烟：5 张切片，约 30 秒（CPU）
python -m geosyn.generate fused --n-train 5 --n-val 0 --out data/smoke

# 论文正式集：240 训练 + 60 验证，共 300 张
python -m geosyn.generate fused --n-train 240 --n-val 60 --out data/synthetic_volc

# 导出可编辑的默认配置，改完用 --config 传回
python -m geosyn.generate fused --print-config > my_config.json
python -m geosyn.generate fused --config my_config.json --n-train 240 --n-val 60 --out data/custom

# 旧二维 GeoSyn-2D 基线（对照用，无三维连通性与物理门禁）
python -m geosyn.generate legacy --n-train 240 --n-val 60 --out data/synthetic_2d
```

`python -m geosyn.fused --help` 与 `python -m geosyn.generate --help` 都可查看全部参数；安装后可等价使用 `geosyn-volc` 命令。

## 4. 输出格式

```
data/synthetic_volc/
├── params.json        # 完整配置 + 命令行参数，可审计
├── metadata.json      # 每张切片的质检与物理报告
├── preview.png        # 灰度 / 掩膜 / 叠加 / 开度四列预览
├── train/  └── val/
│   ├── images/        # 00000.png  uint8 灰度 CT
│   ├── masks/         # 00000.png  uint8 0/255，线状不连续面
│   ├── masks_open/    # 00000.png  开启缝（暗、导水）
│   ├── masks_filled/  # 00000.png  矿物充填脉（亮、封堵）
│   ├── adm/           # 00000.npy  float32 开度图
│   └── fill/          # 00000.npy  float32 充填分数图
```

`masks = masks_open | masks_filled`，气孔与斑晶**不是**标签。详见 [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)。

## 5. 复现性（已实测）

把开源版生成的样本与论文归档的正式合成集逐字节比对：

| 通道 | 训练前 5 张 | 验证前 3 张 |
|---|---:|---:|
| `images` | 5 / 5 | 3 / 3 |
| `masks` | 5 / 5 | 3 / 3 |
| `adm` | 5 / 5 | 3 / 3 |
| `metadata.json` 的 `physics`、`orientation`、前景率、灰度均值 | 全部相同 | — |

开源版额外写出 `masks_open`、`masks_filled`、`fill` 三个物理通道；论文归档集只保留 `images/masks/adm` 三个通道，共有部分完全一致。所有随机性由 `numpy.random.default_rng(seed)` 控制，同一 seed 可完全复算；`scripts/check_determinism.py` 会做两次生成并逐字节比较。

灰度 CDF 来自 W21 训练段的 40 张真实 CT 切片，但仓库只发布 **256 个聚合分位点**（`configs/gray_cdf_w21.json`），不含任何原始像素。要换成自有岩心，用 `core.cdf_from_images()` 重算即可。版本与数值细节见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。

## 6. 校验与测试

```bash
python scripts/verify_dataset.py --root data/smoke --strict
python scripts/check_determinism.py --n 2
python -m pytest -q
```

`verify_dataset.py` 检查目录完整性、图像／掩膜尺寸与二值性、`open|filled == mask`、开度与充填图形状、前景率区间、每条记录的物理门禁报告与有限 K。CI 在 Ubuntu + Python 3.11 上跑全部单测。

## 7. 边界（不要误读）

- `K_mean` 是两点通量有限体积解出的**相对等效导纳**（基质 = 1），不是岩心驱替实测渗透率，不能换算绝对渗透率。
- 标签由构造过程给出，不是人工金标准；真实岩心评测用的参考分割来自 Fiji/ImageJ 的 TWS 软件，不在本仓库内。
- 本仓库只发布生成器，不发布真实 CT 数据、模型权重、训练代码与论文结果表。
- 关于「本生成算法是否优于其他合成生成器」，只在与旧二维 GeoSyn-2D 的同协议头对头对照中验证过；未跑同协议的外部生成器不宣称更优。

## 8. 目录

```
geosyn/
  core.py         三世代地质先验、圆周统计、灰度 CDF 对齐
  physics.py      立方律 / 逾渗 / REV / Beer-Lambert / 拒绝采样门禁
  darcy.py        稳态单相 Darcy 有限体积求解器（纯 numpy + scipy）
  fused.py        3D+2D 正式生成器与配置系统
  legacy2d.py     旧二维基线
  admittance.py   开启缝 / 充填脉区分的导纳场
  generate.py     命令行入口
configs/          默认参数与真实域灰度 CDF
scripts/          数据集校验、确定性复核
tests/            单元测试
docs/             算法、数据格式、复现说明
```

## 9. 发布到 GitHub

仓库已初始化（`main` 分支）且全部源码已暂存，本地 Git 未配置提交身份，因此没有代做提交。按下面三步完成：

```bash
git config user.name "你的名字"
git config user.email "你的 GitHub 邮箱"
git commit -m "Initial release: GeoSyn-Volc 3D+2D synthetic generator"
```

在 GitHub 网页端新建一个空仓库（不要勾选初始化 README），然后：

```bash
git remote add origin https://github.com/<用户名>/geosyn-volc-3d2d.git
git push -u origin main
```

推送前可再跑一次 `python -m pytest -q`。`data/`、`*.npy`、模型权重与虚拟环境都已在 `.gitignore` 中，不会被提交；仓库只含源码、配置、文档、单测和一张 127 KB 的样例图。

## 10. 许可

本仓库自有代码采用 [MIT](LICENSE)。第三方参考实现的归属与限制见 [NOTICE.md](NOTICE.md)。
