# StereoOCC · RK3588

**从一对室内双目图像，预测相机前方 1.92 m 内的三维语义占用。**  
共享 MobileNetV2 提取左右图特征，双目代价聚合提供几何信息。LSS 将左图特征、表面概率与空闲证据投影到体素网格，二维 BEV 编码器输出五类语义。

![低机位双目实拍与彩色体素叠加](docs/media/preview.gif)

[公开数据集 · ModelScope](https://www.modelscope.cn/datasets/jxs123/StereoOCC-GRScenes) · [实机演示](#实机演示) · [快速推理](#快速推理) · [训练与数据](docs/training.md) · [RK3588 部署](deploy/rk3588/README.md) · [评估记录](reports/test_report.json)

| 输入 | 感知范围（前 × 横 × 高） | 分辨率 | 语义 |
| --- | --- | --- | --- |
| 已校正双目 RGB，各 640 × 360 | 1.92 × 2.40 × 0.96 m | 3 cm，64 × 80 × 32 | 空闲、地面、固定结构、家具设备、散放物品 |

## 数据集

[StereoOCC-GRScenes](https://www.modelscope.cn/datasets/jxs123/StereoOCC-GRScenes) · **64,663 组双目观测，78 个场景**。公开版仅包含 GRScenes 原布局衍生数据，含校正双目图、光轴深度、语义体素和标定。训练 / 验证 / 测试分别为 57,361 / 5,210 / 2,092 组。基于 [GRScenes](https://huggingface.co/datasets/InternRobotics/GRScenes) 渲染并生成标签，按 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 共享。

[完整实验备份 · 私有](https://www.modelscope.cn/datasets/jxs123/StereoOCC-Indoor) 共 86,846 组，包含额外场景与道具。下文评估基于完整实验测试集，不能直接作为公开子集成绩。

分片数据以 `manifest.json` 为完整标志。下载及恢复步骤见 [数据准备](docs/training.md#魔搭分片恢复)。

## 实机演示

视频左侧为室内低机位实拍画面，右侧为体素叠加。点击预览图查看完整 MP4，可下载后播放。视频用于展示，具体检查点未在原视频内标明。

| 地面与障碍物 · 10 s | 障碍物叠加 · 30 s | 彩色语义体素 · 68 s |
| --- | --- | --- |
| [![地面和障碍](docs/media/demo1.jpg)](docs/media/demo1.mp4) | [![障碍叠加](docs/media/demo2.jpg)](docs/media/demo2.mp4) | [![语义类别](docs/media/demo3.jpg)](docs/media/demo3.mp4) |

## 快速推理

在仓库根目录使用 Python 3.10 或 3.11。权重已包含在仓库中。CPU 示例无需连接相机或下载训练集。

```bash
python -m pip install -r requirements.txt
python predict.py
python -m unittest -v test_project
```

![双目网络结构](docs/Stereo_OCC.png)

[可编辑 SVG](docs/Stereo_OCC.svg) · [示例左图](examples/left.png) · [右图](examples/right.png) · [俯视图](examples/bev.png)

```bash
python predict.py --left examples/left.png --right examples/right.png --weights weights/last.pt --device cpu --out runs/last
```

输出目录包含俯视图 `bev.png` 和 `occ.npz`。图中白色为空闲预测，青色为地面，蓝色为固定结构，橙色为家具设备，紫色为散放物品。

| 数组 | 维度 | 解释 |
| --- | --- | --- |
| occupancy | 32 × 64 × 80 | 空闲 0、地面 1、障碍 2 |
| semantic | 32 × 64 × 80 | 先合并障碍概率做几何判别，再将障碍分为 2、3、4 |
| disparity_px | 360 × 640 | 左目参考的视差，单位 px |
| depth_probability | 65 × 90 × 160 | 64 个米制深度桶及超范围概率 |

原点为校正左目光心，数组轴序为高度、前向、左向。范围为高度 [−0.48, 0.48)、前向 [0, 1.92)、横向 [−1.2, 1.2) m。样例相机基线约 64.15 mm，投影使用[固定标定](deploy/rk3588/camera.json)。换相机时仅缩放图片无法保证几何正确。输出没有未知类别，未观测空间不可直接解释为安全通道。

### Windows 双目相机预览

运行 `python deploy/windows/server.py` 后打开 http://127.0.0.1:8793 。提供的 NPZ 仅适用于原始相机。可以用 --calibration 指定自己的标定文件，用 --sample 提供左右拼接的原图。摄像头使用 DirectShow 或 MSMF。

## 最终模型与评估

| 权重 | 用途 | 仿真障碍 IoU | 召回率 | 每帧误报面积 | 近场纯空地 P95 |
| --- | --- | ---: | ---: | ---: | ---: |
| [best_fp.pt](weights/best_fp.pt) · 第 45 轮 | 默认推理与原部署基线 | 62.88% | 88.70% | 0.1138 m² | 24 格 |
| [last.pt](weights/last.pt) · 第 59 轮 | 加入第三批数据后的最终模型 | 63.52% | 88.36% | 0.0904 m² | 15 格 |

表中采用同一轮批量复评的 3,299 帧仿真独立测试集。相较第 45 轮，续训末轮平均误报面积下降约 20.5%，召回率下降约 0.34 个百分点。薄障碍列漏检率从 12.93% 升至 14.97%。应结合避障需求选择权重。板端预编译产物未随第 59 轮重新转换。

- 三维指标仅统计具有可靠左目几何证据的体素。三类几何 logits 取 Argmax，未知 GT 255 忽略。
- 将有效障碍沿高度合并后统计误报面积。纯空地指标剔除距真实障碍水平距离不超过 6 cm 的网格，近场取前向 0–0.99 m、横向 ±1.2 m，包含零误报帧。
- [原始复评报告](reports/test_report.json) 保留原字段，包含另一个验证集 IoU 检查点的统计。[历史单次评估](reports/initial_test.json)对第 45 轮曾给出 64.51% IoU 和 15 格近场 P95。权重文件哈希一致，差异原因尚未确认，未混用历史指标。
- [报告目录](reports/) 中的逐帧计数按原始全域、近场、正前方及对应的三种纯空地区域排列。正前方横向取 ±0.30 m。

## 目录

| 路径 | 内容 |
| --- | --- |
| [stereo_depth](stereo_depth/) · [occ](occ/) | 分组相关、倒残差代价聚合、MSCA、DepthNet、几何投影和 BEV 头 |
| [simulation](simulation/) · [training](training/) | Isaac Sim 采集脚本、左目标签生成、难例挖掘与联合监督 |
| [train.py](train.py) · [evaluate.py](evaluate.py) | 训练、断点续训与测试集评估 |
| [export_onnx.py](export_onnx.py) · [deploy/rk3588](deploy/rk3588/) | 两段式 ONNX、RKNN、投影表、C++ 推理与本地网页 |
| [weights](weights/) | 两份 OCC 权重与双目预训练初始化，均不含优化器状态 |

项目限于近场感知。导航、定位和碰撞安全验证不包含在内。场景资产及原始数据需自行按来源授权准备。第三方依赖和引用见 [NOTICE](NOTICE.md)。
