"""生成与参考网页相同的校正图，使用模型记录的左目内参。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

calibration, out = map(Path, sys.argv[1:])
camera = json.loads((out / "camera.json").read_text())
size = tuple(camera["image_size"])
target = np.array(camera["K_rectified"], dtype=np.float64)
with np.load(calibration) as data:
    native = tuple(map(int, data["image_size"]))
    assert native == (1280, 720) and size == (640, 360)
    r1, r2, _, p2, *_ = cv2.stereoRectify(
        data["K1"], data["D1"], data["K2"], data["D2"], native, data["R"], data["T"],
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0, newImageSize=size)
    np.testing.assert_allclose(-p2[0, 3] / p2[0, 0] / 1000, camera["baseline_m"], rtol=1e-4)
    for eye, rotation in enumerate((r1, r2), 1):
        x, y = cv2.initUndistortRectifyMap(data[f"K{eye}"], data[f"D{eye}"], rotation,
                                          target, size, cv2.CV_32FC1)
        np.stack((x, y), axis=-1).astype("<f4").tofile(out / f"map{eye}.bin")
