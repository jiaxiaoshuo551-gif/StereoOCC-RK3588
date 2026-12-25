"""导出 1.92 m 固定几何的双目和 BEV 子图，生成 CPU 体素索引。"""
import argparse
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import onnx
from onnx import helper,numpy_helper
from predict import load_model

class Features(nn.Module):
    def __init__(self, stereo):
        super().__init__()
        self.stereo = stereo

    def forward(self, left, right):
        matching, left8, left16 = self.stereo.features(torch.cat((left,right)), return_context=True)
        return matching, left8[:1], left16[:1]

class Depth(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.stereo, self.context, self.depth = model.stereo, model.context, model.arm.depth

    def forward(self, corr, left, left8, left16):
        s = self.stereo
        # 拼接两行零以对应 PyTorch 原模型的代价体补齐。
        padded = torch.cat((corr, corr.new_zeros(1, 128, 2, 160)), 2)
        fine = s.msca[0](s.stem(padded), left)
        middle = s.msca[1](s.down1(fine), left8)
        coarse = s.msca[2](s.down2(middle), left16)
        middle = s.up1(torch.cat((F.interpolate(coarse, scale_factor=2), middle), 1))
        fine = s.up0(torch.cat((F.interpolate(middle, scale_factor=2), fine), 1))
        return self.context(left), self.depth(fine[:, :, :90])

def bev_logits(base, bev):
    # 直接导出同一个分类器的五类原始分数，障碍三类的合并在 CPU 完成。
    fine = base.layer1(base.fuse(bev))
    middle = base.layer2(fine)
    coarse = base.layer3(middle)
    context = F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
    combined = torch.cat((fine, context), dim=1)
    if base.middle is None:
        feature = base.neck(combined)
    else:
        skip = F.interpolate(base.middle(middle), size=fine.shape[-2:], mode="bilinear", align_corners=False)
        feature = base.neck[1](base.neck[0](combined) + skip)
    return base.classifier(feature)

class StereoDepth(nn.Module):
    def __init__(self, model, chunk):
        super().__init__()
        self.features = Features(model.stereo)
        self.depth = Depth(deepcopy(model))
        # Split 后按 [视差, 组] 排列，离线重排入口卷积输入通道。
        columns = torch.arange(160)
        positions = columns[None, :] - torch.arange(32)[:, None]
        self.register_buffer("right_index", torch.where(positions >= 0, positions, 160).reshape(32 // chunk, -1))
        self.register_buffer("left_index", columns.repeat(chunk))
        kernel = torch.ones(4, 8, 1, 1)
        self.register_buffer("sum_kernel", kernel)
        self.register_buffer("norm_kernel", kernel.repeat_interleave(8, dim=0))
        order = torch.arange(128).reshape(4, 32).T.flatten()
        first = self.depth.stereo.stem.expand[0]
        first.weight.copy_(first.weight[:, order])

    def normalize(self, value):
        total = F.conv2d(value * value, self.norm_kernel, groups=4)
        return value / total.sqrt().clamp_min(1e-12)

    def correlate(self, left, right):
        lhs = self.normalize(left).index_select(3, self.left_index)
        rhs = self.normalize(right)
        rhs = torch.cat((rhs, rhs.new_zeros(1, 32, 90, 1)), dim=3)
        costs = []
        for index in self.right_index.unbind(0):
            shifted = rhs.index_select(3, index)
            dot = F.conv2d(lhs * shifted, self.sum_kernel, groups=4)
            costs.extend(dot.split(160, dim=3))
        return torch.cat(costs, 1)

    def forward(self, left, right):
        matching, left8, left16 = self.features(left, right)
        return self.depth(self.correlate(matching[:1], matching[1:]), matching[:1], left8, left16)

def replace_backbone_resize(path):
    model = onnx.load(path)
    graph = model.graph
    resizes = [node for node in graph.node if node.op_type == "Resize"][:2]
    sizes = ((12, 20, 23, 40), (23, 40, 45, 80))
    assert len(resizes) == 2
    replacement = {}
    for index, (node, dims) in enumerate(zip(resizes, sizes)):
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        assert attrs["mode"] == b"linear" and attrs["coordinate_transformation_mode"] == b"half_pixel"
        replacement[node.name] = interpolation(graph, node.input[0], node.output[0],
                                               f"fixed_resize_{index}", *dims)
    nodes = [part for node in graph.node for part in replacement.get(node.name, [node])]
    live, used = [], {node.name for node in graph.output}
    for node in reversed(nodes):
        if used.intersection(node.output):
            live.append(node)
            used.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(live))
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)

def samples(length, output):
    coordinate = (np.arange(output, dtype=np.float64) + 0.5) * length / output - 0.5
    low = np.floor(coordinate).astype(np.int64)
    weights = (coordinate - low).astype(np.float32)
    return np.clip(low, 0, length - 1), np.clip(low + 1, 0, length - 1), weights

def interpolation(graph, source, target, prefix, height, width, out_height, out_width, native_width=False):
    nodes = []

    def initializer(name, array):
        name = f"{prefix}/{name}"
        graph.initializer.append(numpy_helper.from_array(array, name))
        return name

    def op(kind, name, *inputs, output=None, **attrs):
        name = f"{prefix}/{name}"
        tensor = output or name
        nodes.append(helper.make_node(kind, list(inputs), [tensor], name=name, **attrs))
        return tensor

    # 先沿高、再沿宽各做一次线性插值，中间保持 NCHW 四维形状。
    for name, axis, length, out in (("h", 2, height, out_height), ("w", 3, width, out_width)):
        if axis == 3 and native_width:
            assert out_width == 2 * width
            scales = initializer("width_scales", np.array([1, 1, 1, 2], np.float32))
            op("Resize", "width_x2", source, "", scales, output=target,
               mode="linear", coordinate_transformation_mode="half_pixel")
            break
        low, high, weight = samples(length, out)
        shape = [1, 1, 1, 1]
        shape[axis] = out
        a = op("Gather", f"{name}/low", source, initializer(f"{name}/low_idx", low), axis=axis)
        b = op("Gather", f"{name}/high", source, initializer(f"{name}/high_idx", high), axis=axis)
        a = op("Mul", f"{name}/weighted_low", a, initializer(f"{name}/left_weight", (1 - weight).reshape(shape)))
        b = op("Mul", f"{name}/weighted_high", b, initializer(f"{name}/right_weight", weight.reshape(shape)))
        source = op("Add", f"{name}/blend", a, b, output=target if axis == 3 else None)
    return nodes

class Bev(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, lift):
        return bev_logits(self.head, lift)


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',default='weights/best_fp.pt')
    parser.add_argument('--out',type=Path,default=Path('runs/onnx'))
    args=parser.parse_args()
    torch.set_num_threads(4)
    net=load_model(args.weights,'cpu')
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    bundle=SimpleNamespace(stereo=net.stereo,context=net.context,arm=SimpleNamespace(depth=net.depth_net))
    stereo=StereoDepth(bundle,8).eval()
    torch.manual_seed(42)
    pair=(torch.rand(1,3,360,640),torch.rand(1,3,360,640))
    st=net.stereo(*pair,return_cost_features=True)
    ctx,logits=stereo(*pair)
    torch.testing.assert_close(ctx,net.context(st[3]),atol=.0001,rtol=.0001)
    torch.testing.assert_close(logits,net.depth_net(st[4]),atol=.001,rtol=.001)
    lift=net.pool(ctx,logits)
    for name,model,inputs,keys,results in [
        ('stereo',stereo,pair,['left','right'],['context','logits']),
        ('bev',Bev(net.head).eval(),(lift,),['lift'],['five_logits'])]:
        path=out/(name+'.onnx')
        torch.onnx.export(model,inputs,path,opset_version=16,input_names=keys,output_names=results)
        if name=='stereo':
            replace_backbone_resize(path)
        onnx.checker.check_model(str(path))
        print(path)
    src,dst=net.pool.source.numpy(),net.pool.dest.numpy()
    offsets=np.r_[0,np.cumsum(np.bincount(dst,minlength=32*64*80))]
    np.concatenate((offsets,src[np.argsort(dst,kind='stable')])).astype('<i4').tofile(out/'projection.bin')

if __name__=='__main__':
    main()
