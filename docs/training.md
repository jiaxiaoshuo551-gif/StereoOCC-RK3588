# 数据、训练与复评

## 训练数据

| 阶段 | 训练 | 验证 | 测试 |
| --- | ---: | ---: | ---: |
| 首阶段 | 68,637 | 7,267 | 3,299 |
| 第三批合并后 | 76,280 | 7,267 | 3,299 |

先在原划分训练至第 49 轮，随后在保持验证集和测试集的前提下加入 7,643 对训练数据。继承优化器和调度状态，重置早停计数，最终在第 59 轮停止。仓库只提供模型参数、配置、划分和指标，不包含原始训练集或历史优化器快照。从合并集重新训练的结果可能不同。

## 魔搭分片恢复

优先使用 [公开 StereoOCC-GRScenes](https://www.modelscope.cn/datasets/jxs123/StereoOCC-GRScenes)（129 个分片）。请保留其自带的 split.json，避免用完整实验清单覆盖。公开版的 2,092 帧测试集与完整实验使用的 3,299 帧不同。

有权限时也可从 [私有 StereoOCC-Indoor](https://www.modelscope.cn/datasets/jxs123/StereoOCC-Indoor) 下载到独立目录。完整库约需 267 GB 解压空间，另留压缩包及临时文件空间。请确认已获得相应访问权限。若尚未出现 manifest.json，表示上传仍在进行。

在下载目录使用 Python 3.12 安装 zstandard，运行以下命令。将 /path/to/project 替换为本仓库的实际路径。

```bash
python -m pip install zstandard
python restore.py --out /path/to/project/data
```

只做评估可下载根目录文件和全部 shards/test-*.tar.zst，运行时追加 `--split test`。脚本先核对各分片 SHA-256 再逐个解压。已恢复 split.json 时无需重新生成清单。测试以实际下载的划分为准。

## 训练与评估

使用支持 BF16 的 NVIDIA GPU 和匹配的 PyTorch CUDA 版本。所有命令从仓库根目录执行。以下恢复清单命令只用于已持有原始完整数据的情况，魔搭下载用户直接从 train.py --check 开始。将原始数据置于 `data/`，按下方脚本恢复合并后的清单。自建数据可以替换清单，在 train、val、test 中分别提供相对目录数组，在 camera 中填写与样本对应的内参、基线和图像大小。不同集合应按场景隔离。

```bash
python -c "import gzip,pathlib; p=pathlib.Path('data'); p.mkdir(exist_ok=True); (p/'split.json').write_bytes(gzip.decompress(pathlib.Path('reports/expanded_split.json.gz').read_bytes()))"
python train.py --check
python train.py --config configs/occ.yaml
tensorboard --logdir runs/occ192/tb
python evaluate.py --weights weights/last.pt --split data/split.json --data data --out runs/eval59.json
```

每个样本目录需提供以下文件。

- `left.png` 和 `right.png` 为 640×360 已校正双目 RGB。
- `depth.npz` 含 left_z_m、left_depth_status 和 left_geometry_trusted。深度沿左相机光轴，单位 m。
- `bev_left_origin.npz` 中 origin 为 rectified_left_camera。surface_class、evidence、semantic_class 的形状为 [100,100,32]。左目空闲与表面证据分别使用位掩码 1 和 2。裁剪前向 0:64、横向 10:90 后，未观测区域标为 255。

模型使用 Small ×1 双目初始化。前 5 轮冻结双目，随后联合训练并逐渐加大难例损失。默认 batch 16，OCC 学习率 3e-4，双目学习率 3e-5。原输出目录有 last.pt 时自动继续该次训练，仅使用自己生成的可信断点。另开实验请先改 output。验证集选 best_fp 时要求召回率至少 82%。评估统计见 [主说明](../README.md)。

## 双目预训练

直接训练 OCC 可使用自带的 weights/small_x1_e85.pt。单独训练双目时，准备 Scene Flow finalpass 图片和左视差 PFM，并在 data/SceneFlow/mirror/prepared 下放置 train.csv 与 test.csv。至少需要 subset、sequence、left_image、right_image、left_disparity 五列，路径相对 data/SceneFlow/data。

```bash
python stereo_depth/train.py --config stereo_depth/experiments/msca_compare/msca_fused_inverted_cost.yaml
```

独立预训练入口不依赖早期实验权重。训练集和原始模型的初始化过程不同，建议从提供的双目参数开始 OCC 训练。

## 仿真工具

[simulation](../simulation/) 中保留 Isaac Sim 4.5 采集、场景布置、质量检查、语义映射与左目体素化脚本。使用独立 Linux 环境。场景 USD、外部材质、资产目录和人工审核记录需自行准备。运行批量计划前需将 JSON/YAML 内的历史场景引用更新为本地实际路径，检查 scene_pool_v2 配置及机位。采集入口为 scripts/capture.py，指定 --environment-usd、--width 640、--output 与 --frames。采集后还需完成语义映射与左目体素化，单独的渲染输出不能直接用于训练。
批量布置需另备 simulation/config/editor_library.json（assets 数组，每项包括 id、asset 和 dimensions_m）。脚本涉及外部场景、资产和历史环境，随附源码供移植，无需执行即可进行双目推理。
