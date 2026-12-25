"""在同一采集点比较多个方向的可见结构。"""

from collections import Counter, defaultdict
import math
from pathlib import Path
import re
import sys

import numpy as np

from anomalous_panels import is_anomalous_panel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cache/asset_tools'))
from capture_regions import excluded_camera, excluded_rays, excluded_view
from plan_collection_2000 import camera_inside_solid, floor_visible_below, sphere_clear, support
from grscenes_semantic_occ import ASSET, named_category

VIEW_POLICY = 'furniture_and_props_v5'
TARGET_CLASSES = {'furniture', 'equipment', 'plant', 'small_object'}
ARCHITECTURE_CLASSES = {'wall', 'door', 'window'}


# 将同一物体的多个网格归到同一实例，避免把一排柜板或门框当成多个拍摄目标。
def face_group_classifier(classes, wall_like_assets=()):
    aliases = {alias: row['name'] for row in classes['classes'] for alias in row['source']}
    legacy_aliases = dict(aliases)
    legacy_aliases.update(sofa_leather='furniture', sofaleather='furniture', cushion='small_object')
    instances = {}

    def classify(path):
        asset = ASSET.search(path)
        category, asset_id = named_category(path, aliases, False)
        if is_anomalous_panel(path):
            return -2
        kind = aliases.get(category)
        if not asset:
            for segment in reversed(path.split('/')):
                key = re.sub(r'[_-]?\d.*$', '', re.sub(r'^(sm|obj)_', '', segment.lower())).rstrip('_')
                if key in legacy_aliases:
                    kind = legacy_aliases[key]
                    break
        if kind in ARCHITECTURE_CLASSES or asset_id in wall_like_assets:
            return -1
        if kind in TARGET_CLASSES:
            return instances.setdefault(path[:asset.end()] if asset else path, len(instances) + 1)
        return 0

    return classify


# 以地面三角面积产生随机点，分轮遍历地面分区。在同一区域继续取点前，先检查其他区域。
def distributed_points(floor, rng, capacity, spacing, bounds):
    count = capacity * 5
    if bounds:
        low, high = np.asarray(bounds)
        points = rng.uniform(low, high, size=(count, 2))
    else:
        areas = floor.area_faces
        triangles = floor.triangles[rng.choice(len(areas), size=count, p=areas / areas.sum())]
        points = np.einsum('ij,ijk->ik', rng.dirichlet([1, 1, 1], size=count), triangles)[:, :2]
    buckets = defaultdict(list)
    for point in points:
        key = tuple(np.floor(point / spacing).astype(int))
        if len(buckets[key]) < 4:
            buckets[key].append(point)
    order = list(buckets.values())
    rng.shuffle(order)
    return np.asarray([bucket[i] for i in range(4) for bucket in order if i < len(bucket)])


# 用实际将要渲染的高度、偏航和俯仰发射视线，记录前方三米的可见结构。
def visible_directions(mesh, position, ground, angles, pitches, minimum_forward, exclusions, composition,
                       excluded_views=()):
    horizontal, vertical = np.meshgrid(np.array([-.48, -.24, 0., .24, .48]), np.array([-.29, 0., .29]))
    ray_count = horizontal.size
    yaw = angles[:, None] + horizontal.ravel()
    elevation = vertical.ravel() - np.deg2rad(pitches[:, None])
    rays = np.stack((np.cos(yaw) * np.cos(elevation), np.sin(yaw) * np.cos(elevation),
                     np.sin(elevation)), axis=-1).reshape(-1, 3)
    hits, indices, faces = mesh.ray.intersects_location(
        np.broadcast_to(position, rays.shape).copy(), rays, multiple_hits=False)
    distances = np.linalg.norm(hits - position, axis=1)
    views = []
    for i, (angle, pitch) in enumerate(zip(angles, pitches)):
        if excluded_view(position, np.rad2deg(angle), excluded_views):
            continue
        selected = indices // ray_count == i
        points, local_rays, depths = hits[selected], indices[selected] % ray_count, distances[selected]
        center = np.flatnonzero(local_rays == ray_count // 2)
        if len(points) < 8 or not len(center) or depths[center[0]] < minimum_forward:
            continue
        if excluded_rays(position, points, exclusions):
            continue
        center_index = center[0]
        normal = mesh.face_normals[faces[selected][center_index]]
        normals = mesh.face_normals[faces[selected]]
        flat_vertical = abs(normal[2]) < .2
        same_plane = (np.abs(normals @ normal) > .985) & (np.abs((points - points[center_index]) @ normal) < .03)
        if depths[center_index] < 1. and flat_vertical and same_plane.sum() >= 11:
            continue
        groups = mesh.capture_face_groups[faces[selected]]
        targets = groups[(groups > 0) & (depths < 3.)]
        if np.count_nonzero(groups == -2) >= composition['anomalous_panel_ray_limit']:
            continue
        architecture_in_roi = (groups < 0) & (depths <= composition['architecture_distance_m'])
        columns = local_rays % horizontal.shape[1]
        center_columns = (columns > 0) & (columns < horizontal.shape[1] - 1)
        central_objects = (groups > 0) & center_columns & (depths <= composition['architecture_distance_m'])
        # 指定场景只保留中心能看到家具或道具、且墙门占比受限的方向。
        if (np.count_nonzero(central_objects) < composition.get('minimum_center_object_rays', 0)
                or np.count_nonzero(architecture_in_roi & center_columns)
                > composition.get('maximum_center_architecture_rays', ray_count)):
            continue
        if architecture_in_roi[center_index] and not central_objects.any():
            continue
        if len(targets) <= 1 and np.count_nonzero(architecture_in_roi) >= composition['architecture_ray_limit']:
            continue
        lateral = np.array([-math.sin(angle), math.cos(angle), 0.])
        eyes = [position + side * .032075 * lateral for side in (-1, 1)]
        if any(not sphere_clear(mesh, eye, .06) or camera_inside_solid(mesh, eye) for eye in eyes):
            continue
        within = (depths < 3.) & (depths >= minimum_forward)
        above_ground = within & (points[:, 2] > ground + .05)
        structure = {tuple(cell) for cell in np.floor(points[above_ground] / .30).astype(int)}
        views.append((angle, pitch, float(depths[center_index]), structure, len(set(targets)), len(targets)))
    return views


# 同一点优先挑新的可见表面。空旷位置保留一组，垂直变化也须提供新的结构。
def choose_views(views, limit, seen=(), additional=False):
    seen = set(seen)
    chosen = []
    for _ in range(limit):
        if not views:
            break
        def priority(view):
            new_count = len(view[3] - seen)
            novel = new_count >= max(2, .35 * len(view[3]))
            return not (chosen or additional) or novel, view[4], view[5], new_count

        best = max(range(len(views)), key=lambda i: priority(views[i]))
        view = views.pop(best)
        new = view[3] - seen
        if (chosen or additional) and (len(new) < 2 or len(new) < .35 * len(view[3])):
            break
        chosen.append(view)
        seen.update(view[3])
    return chosen


# 正式批采使用同一套区域与环视规划。只写可重复生成的机位清单，不调用渲染器。
def coverage_poses(geometry, entry, family, seed, capacity, camera, coverage, register_pose):
    mesh, floor, _, _, rugs, _ = geometry
    rng = np.random.default_rng(seed)
    previous = [view['pose'] for view in entry.get('views', []) if view.get('pose')]
    levels = [p['position_m'][2] - p['height_above_support_m'] for p in previous
              if 'height_above_support_m' in p]
    ground_level = float(np.median(levels)) if family == 'legacy' and levels else 0.
    offset = floor.triangles.mean(axis=1)[:, 2] - ground_level
    low, high = (-.06, .06) if family == 'legacy' else (-.06, .18)
    faces = np.flatnonzero((np.abs(floor.face_normals[:, 2]) > .9) & (offset >= low) & (offset <= high))
    assert len(faces), 'No reviewed support layer for bulk capture'
    floor = floor.submesh([faces], append=True)
    points = distributed_points(floor, rng, capacity, coverage['position_cell_m'], entry.get('audit_xy_bounds'))
    exclusions = entry.get('capture_exclusions', [])
    excluded_views = entry.get('excluded_pose_views', [])
    bands = camera['height_coverage_bands_m']
    composition = {**coverage['composition'], **entry.get('pose_composition', {})}
    minimum = camera['minimum_forward_clearance_m']
    headings = np.arange(coverage['headings_per_point']) * (2 * np.pi / coverage['headings_per_point'])
    rejected = Counter()
    grouped = []
    planned = 0
    for start in range(0, len(points), 24):
        batch = points[start:start + 24]
        for point, ground in zip(batch, support(floor, batch, rugs)):
            if not np.isfinite(ground):
                rejected['no_support'] += 1
                continue
            height = float(rng.uniform(*bands[1]))
            position = np.r_[point, ground + height]
            if (excluded_camera(position, exclusions) or camera_inside_solid(mesh, position)
                    or not sphere_clear(mesh, position, .12) or not floor_visible_below(mesh, position, ground)):
                rejected['camera_clearance'] += 1
                continue
            angles = headings + rng.uniform(0., 2 * np.pi)
            pitches = rng.uniform(-2, 8, size=len(headings))
            main = choose_views(visible_directions(mesh, position, ground, angles, pitches, minimum, exclusions,
                                                   composition, excluded_views),
                                coverage['max_views_per_point'])
            if not main:
                rejected['no_valid_direction'] += 1
                continue
            options = [(position, height, view) for view in main]
            if rng.random() < coverage['height_variant_probability']:
                band = bands[int(rng.choice([0, 2]))]
                alternate_height = float(rng.uniform(*band))
                alt = np.r_[point, ground + alternate_height]
                if (abs(alternate_height - height) >= .05 and not excluded_camera(alt, exclusions)
                        and not camera_inside_solid(mesh, alt) and sphere_clear(mesh, alt, .12)
                        and floor_visible_below(mesh, alt, ground)):
                    angles = np.asarray([view[0] for view in main])
                    pitches = rng.uniform(*camera['pitch_down_deg'], size=len(main))
                    alternate = visible_directions(mesh, alt, ground, angles, pitches, minimum, exclusions,
                                                   composition, excluded_views)
                    seen = set().union(*(view[3] for view in main))
                    options.extend((alt, alternate_height, view)
                                   for view in choose_views(alternate, 1, seen, additional=True))
            grouped.append(options)
            planned += len(options)
        if planned >= capacity and len(grouped) >= math.ceil(capacity / 2):
            break
    # 先为每个位置登记一组，再补第二、第三个方向，预算优先分给位置覆盖。
    poses, used = [], set()
    for rank in range(max(map(len, grouped), default=0)):
        available = [(anchor, options[rank]) for anchor, options in enumerate(grouped) if rank < len(options)]
        available.sort(key=lambda row: row[1][2][5] > 0, reverse=True)
        for anchor, (position, height, view) in available:
            angle, pitch, center, structure, target_count, target_rays = view
            yaw = (math.degrees(angle) + 180) % 360 - 180
            if not register_pose(position, yaw):
                rejected['similar_pose'] += 1
                continue
            poses.append({'position_m': position.tolist(), 'height_above_support_m': height,
                          'yaw_deg': yaw, 'pitch_down_deg': float(pitch), 'roll_deg': 0.,
                          'view_sampling_policy': VIEW_POLICY,
                          'preflight_center_distance_m': center, 'anchor_index': anchor,
                          'visible_structure_cells': len(structure), 'visible_object_instances': target_count,
                          'object_ray_hits': target_rays})
            used.add(anchor)
            if len(poses) == capacity:
                break
        if len(poses) == capacity:
            break
    return poses, {'candidate_count': len(poses), 'anchors': len(used), 'valid_anchors': len(grouped),
                   'rejected_preflight': dict(rejected), 'support_height_m': ground_level}
