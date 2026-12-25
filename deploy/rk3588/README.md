# RK3588 实机推理

预编译文件对应 1.92 m 部署流程。双目网络与 BEV 头在 RKNN 上执行，体素查表、概率累积和合并分类由 CPU 完成。仅凭模型文件无法确认历史转换时全部算子的实际精度。current_speed.csv 为历史时延记录，未计入采集到显示的完整延迟。

## 板端编译

在 Linux ARM64 的本目录安装与驱动相容的 librknnrt、rknn_api.h、C++17、OpenMP、FFmpeg、Python 和 Pillow。若头文件和库没有安装到系统路径，需要给 g++ 加上相应的 -I 和 -L。

```bash
g++ -std=c++17 -O3 -fopenmp live.cpp -lrknnrt -o occ_live
python3 serve.py --camera /dev/video0 --port 8794
```

在板端打开 http://127.0.0.1:8794 。默认监听回环地址，远程访问可通过 SSH 转发 8794 端口。脚本使用 CPU 4–7 和 MJPEG 2560×720 左右拼接输入，设备参数不同需调整 serve.py。map1.bin、map2.bin 为原机左右校正查表。更换相机需要重新标定和检查深度尺度。

## 重新导出

在项目根目录运行以下命令，确认使用匹配版本的 RKNN-Toolkit2 单独执行第二步。

```bash
python export_onnx.py --weights weights/last.pt --out runs/onnx
python deploy/rk3588/build_fp16.py runs/onnx/stereo runs/onnx/bev
```

新生成的 stereo.rknn、bev.rknn 与 projection.bin 应配套使用。编译示例使用 FP16，不含 INT8 校准。部署前先保留原版，在板端复核两段模型的输出顺序、几何及精度。运行 prepare_maps.py 需提供包含 image_size、K1、D1、K2、D2、R、T 的标定 NPZ 和包含 camera.json 的输出目录，平移单位为毫米。
