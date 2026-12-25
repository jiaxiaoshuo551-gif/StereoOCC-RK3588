"""RKNN Toolkit2 非量化构建。"""
from pathlib import Path
import sys

from rknn.api import RKNN

for name in sys.argv[1:]:
    rknn = RKNN()
    try:
        for status in (rknn.config(target_platform="rk3588", float_dtype="float16"),):
            if status:
                raise SystemExit(status)
        if rknn.load_onnx(model=str(Path(name).with_suffix(".onnx"))):
            raise SystemExit(1)
        if rknn.build(do_quantization=False):
            raise SystemExit(1)
        if rknn.export_rknn(str(Path(name).with_suffix(".rknn"))):
            raise SystemExit(1)
    finally:
        rknn.release()
