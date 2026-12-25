"""Geometry and visible-surface labels, independent of Isaac Sim."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda fn: fn


def scaled_intrinsics(calibration, size):
    width, height = size
    native_w, native_h = calibration['image_size']
    sx, sy = width / native_w, height / native_h
    k = np.asarray(calibration['P1'], dtype=np.float64)[:, :3].copy()
    k[0, 0] *= sx
    k[1, 1] *= sy
    k[0, 2] = (k[0, 2] + 0.5) * sx - 0.5
    k[1, 2] = (k[1, 2] + 0.5) * sy - 0.5
    return k


def optical_to_bev():
    # Optical: right, down, forward. BEV: forward, left, up.
    return np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def camera_extrinsics(baseline, *, left_origin=False):
    transforms = []
    origins = (0., -baseline) if left_origin else (baseline / 2, -baseline / 2)
    for lateral in origins:
        transform = np.eye(4)
        transform[:3, :3] = optical_to_bev()
        transform[1, 3] = lateral
        transforms.append(transform)
    return np.stack(transforms)


def depth_endpoints(depth, k, transform, semantics=None):
    h, w = depth.shape
    v, u = np.indices((h, w), dtype=np.float64)
    valid = np.isfinite(depth) & (depth > 0.01)
    z = depth[valid].astype(np.float64)
    points = np.column_stack(((u[valid]-k[0, 2])*z/k[0, 0],
                              (v[valid]-k[1, 2])*z/k[1, 1], z))
    points = points @ transform[:3, :3].T + transform[:3, 3]
    classes = np.full(len(points), 2, dtype=np.uint8) if semantics is None else semantics[valid]
    return points, classes


@njit(cache=True, nogil=True)
def _integrate(endpoints, classes, origin, minimum, shape, voxel, evidence, semantic, free_bit, hit_bit):
    maximum = minimum + shape * voxel
    for ray in range(len(endpoints)):
        endpoint = endpoints[ray]
        direction = endpoint - origin
        # Surface hits have priority over any free ray in either view.
        endpoint_cell = np.floor((endpoint-minimum)/voxel).astype(np.int64)
        hit_inside = True
        for axis in range(3):
            if endpoint_cell[axis] < 0 or endpoint_cell[axis] >= shape[axis]:
                hit_inside = False
        if hit_inside:
            ix, iy, iz = endpoint_cell
            evidence[ix, iy, iz] |= hit_bit
            if classes[ray] == 2:
                semantic[ix, iy, iz] = 2
            elif classes[ray] == 1 and semantic[ix, iy, iz] != 2:
                semantic[ix, iy, iz] = 1
            elif classes[ray] != 1 and semantic[ix, iy, iz] == 0:
                semantic[ix, iy, iz] = 255

        enter, leave = 0.0, 1.0
        intersects = True
        for axis in range(3):
            if abs(direction[axis]) < 1e-12:
                if origin[axis] < minimum[axis] or origin[axis] >= maximum[axis]:
                    intersects = False
                    break
            else:
                ta = (minimum[axis]-origin[axis])/direction[axis]
                tb = (maximum[axis]-origin[axis])/direction[axis]
                enter = max(enter, min(ta, tb))
                leave = min(leave, max(ta, tb))
        if not intersects or leave <= enter:
            continue
        position = origin + (enter+1e-10)*direction
        cell = np.floor((position-minimum)/voxel).astype(np.int64)
        step = np.zeros(3, dtype=np.int64)
        tmax = np.full(3, np.inf)
        tdelta = np.full(3, np.inf)
        for axis in range(3):
            if direction[axis] > 1e-12:
                step[axis] = 1
                tmax[axis] = (minimum[axis]+(cell[axis]+1)*voxel-origin[axis])/direction[axis]
                tdelta[axis] = voxel/direction[axis]
            elif direction[axis] < -1e-12:
                step[axis] = -1
                tmax[axis] = (minimum[axis]+cell[axis]*voxel-origin[axis])/direction[axis]
                tdelta[axis] = -voxel/direction[axis]
        # A grid ray can cross at most sum(shape) cells, plus boundary ties.
        for _ in range(shape.sum()+3):
            ix, iy, iz = cell
            if ix < 0 or iy < 0 or iz < 0 or ix >= shape[0] or iy >= shape[1] or iz >= shape[2]:
                break
            if hit_inside and ix == endpoint_cell[0] and iy == endpoint_cell[1] and iz == endpoint_cell[2]:
                break
            evidence[ix, iy, iz] |= free_bit
            next_t = min(tmax[0], tmax[1], tmax[2])
            if next_t >= leave-1e-12:
                break
            # Step all tied axes; do not carve cells touched only at an edge.
            for axis in range(3):
                if tmax[axis] <= next_t+1e-12:
                    cell[axis] += step[axis]
                    tmax[axis] += tdelta[axis]


def make_labels(depths, semantics, k, transforms, grid, workers=1):
    shape = np.asarray(grid['shape'], dtype=np.int64)
    minimum = np.asarray(grid['minimum_m'], dtype=np.float64)
    voxel = float(grid['voxel_m'])
    evidence = np.zeros(tuple(shape), dtype=np.uint8)
    semantic = np.zeros(tuple(shape), dtype=np.uint8)
    # 多线程写入各自独立网格，最后按障碍物 > 地面 > 未知的规则合并，无写竞争。
    def integrate(task):
        eye, points, classes = task
        local_evidence = np.zeros(tuple(shape), dtype=np.uint8)
        local_semantic = np.zeros(tuple(shape), dtype=np.uint8)
        _integrate(points, classes, transforms[eye, :3, 3], minimum, shape, voxel,
                   local_evidence, local_semantic, np.uint8(1 << (eye*2)), np.uint8(2 << (eye*2)))
        return local_evidence, local_semantic

    if workers == 1:
        for eye in range(2):
            points, classes = depth_endpoints(depths[eye], k, transforms[eye], semantics[eye])
            _integrate(points, classes, transforms[eye, :3, 3], minimum, shape, voxel,
                       evidence, semantic, np.uint8(1 << (eye*2)), np.uint8(2 << (eye*2)))
    else:
        tasks = []
        for eye in range(2):
            points, classes = depth_endpoints(depths[eye], k, transforms[eye], semantics[eye])
            splits = np.linspace(0, len(points), max(1, workers // 2) + 1).astype(int)
            tasks.extend((eye, points[a:b], classes[a:b]) for a, b in zip(splits[:-1], splits[1:]))
        with ThreadPoolExecutor(workers) as pool:
            for local_evidence, local_semantic in pool.map(integrate, tasks):
                evidence |= local_evidence
                obstacle = (semantic == 2) | (local_semantic == 2)
                floor = (semantic == 1) | (local_semantic == 1)
                unknown = (semantic == 255) | (local_semantic == 255)
                semantic[:] = np.where(obstacle, 2, np.where(floor, 1, np.where(unknown, 255, 0)))
    hits = (evidence & 10) != 0
    free = (evidence & 5) != 0
    labels = np.full(tuple(shape), 255, dtype=np.uint8)
    labels[free] = 0
    labels[hits] = 1
    semantic[labels == 255] = 255
    semantic[labels == 0] = 0
    return labels, semantic, evidence


def fov_masks(k, transforms, grid, size):
    shape = tuple(grid['shape'])
    index = np.indices(shape).reshape(3, -1).T
    centers = np.asarray(grid['minimum_m']) + (index+.5)*grid['voxel_m']
    masks = []
    for transform in transforms:
        point = (centers-transform[:3, 3]) @ transform[:3, :3]
        z = point[:, 2]
        denominator = np.maximum(z, 1e-9)
        u = k[0, 0]*point[:, 0]/denominator+k[0, 2]
        v = k[1, 1]*point[:, 1]/denominator+k[1, 2]
        masks.append(((z > 0) & (u >= -.5) & (u < size[0]-.5) &
                      (v >= -.5) & (v < size[1]-.5)).reshape(shape))
    return np.stack(masks)
