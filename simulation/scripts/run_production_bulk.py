"""首批验收完成后，按场景依次采集并更新正式数据的有效清单。"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import ctypes
import fcntl
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

# 小批量几何查询使用少量 BLAS 线程。Embree 安装在项目缓存，可缺省回退。
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cache/planner_dependencies'))

import numpy as np
import yaml

from capture_regions import excluded_camera
from capture_quality import load_quality_config
from plan_bulk_views import VIEW_POLICY, coverage_poses, face_group_classifier
from trimesh import ray
from plan_collection_2000 import ASSETS, load_geometry, support, triangle_box_clear
from review_production_first_batch import audit_settings, inspect_sample, review_scene
from run_production_first_batch import COLLECTION_PLAN, CONFIG, OUT, ROOT, index_samples, save_json


BULK = OUT / 'bulk'
PROP_POLICY = 'spatial_view_visible_props_v3'


# 同一场景的原始样本和新增布局共用位姿登记，避免只靠调光扩充。
class PoseRegistry:
    def __init__(self, thresholds):
        self.horizontal_m = thresholds['horizontal_m']
        self.vertical_m = thresholds['vertical_m']
        self.yaw_deg = thresholds['yaw_deg']
        self.cells = defaultdict(list)

    def add(self, position, yaw):
        position = np.asarray(position)
        key = np.floor(position[:2] / self.horizontal_m).astype(int)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for previous, previous_yaw in self.cells[(key[0] + dx, key[1] + dy)]:
                    if (np.linalg.norm(position[:2] - previous[:2]) < self.horizontal_m
                            and abs(position[2] - previous[2]) < self.vertical_m
                            and abs((yaw - previous_yaw + 180) % 360 - 180) < self.yaw_deg):
                        return False
        self.cells[tuple(key)].append((position, yaw))
        return True


# 仅用已经选定的机位作放置提议，检查与场景相交、实际支撑和机位安全距离。
def prop_recipe(poses, geometry, rng, exclusions, desired, distance_m, warehouse, usage, *, dense=False):
    mesh, floor, _, _, rugs, _ = geometry
    recipe = {'anchor_world_m': [0, 0, 0], 'forward_yaw_deg': 0, 'objects': []}
    assets = ('box', 'box-alt', 'carton', 'chair-simple', 'chair', 'trash',
              'book-open', 'book', 'bottle', 'bottle-b', 'plastic-cup', 'pencil-cup')
    weights = ([20, 20, 30, 18, 14, 12, 4, 4, 4, 4, 3, 3] if warehouse
               else [20, 18, 6, 15, 8, 12, 9, 5, 11, 11, 9, 5])
    if dense:
        assets += ('armchair', 'books', 'binder')
        weights += [14, 6, 5]
    available = {}
    for asset, weight in zip(assets, weights):
        source = (ROOT / ASSETS[asset]['asset'].removeprefix('../')).resolve()
        if source.is_file():
            available[str(source)] = (asset, weight)
    positions = np.asarray([pose['position_m'] for pose in poses])
    placed = []
    # 优先照顾近处结构很少的视角，同时给同一布局保留自然过渡。
    indices = rng.permutation(len(poses))
    indices = sorted(indices, key=lambda i: poses[i]['visible_structure_cells'])
    if dense:
        indices = list(indices) + list(rng.permutation(indices)) * 5
    for index in indices:
        pose = poses[index]
        spread = 23 if dense else 18
        yaw = np.deg2rad(pose['yaw_deg'] + rng.uniform(-spread, spread))
        xy = positions[index, :2] + rng.uniform(*distance_m) * np.array([np.cos(yaw), np.sin(yaw)])
        if not available:
            break
        sources = list(available)
        counts = np.array([usage[source] for source in sources])
        # 常出现的源模型降低权重。同一布局内每个源模型最多放一次。
        probabilities = np.array([available[source][1] for source in sources], dtype=float)
        probabilities /= 1. + counts - counts.min()
        source = str(rng.choice(sources, p=probabilities / probabilities.sum()))
        asset = available[source][0]
        scale_range = (.80, 1.20) if asset in ('box', 'box-alt', 'carton') else (.93, 1.07)
        scale, angle = float(rng.uniform(*scale_range)), float(rng.uniform(0, 360))
        dims = scale * np.asarray(ASSETS[asset]['dimensions_m'])
        radius = float(np.linalg.norm(dims[:2]) / 2)
        if (np.any(np.linalg.norm(positions[:, :2] - xy, axis=1) < radius + .23)
                or any(np.linalg.norm(xy - other) < radius + other_radius + .08
                       for other, other_radius in placed)):
            continue
        theta = np.deg2rad(angle)
        rotation = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        corners = xy + (np.array([[0, 0], [-1, -1], [-1, 1], [1, -1], [1, 1]]) * dims[:2] / 2) @ rotation
        heights = support(floor, corners, rugs)
        if not np.isfinite(heights).all() or np.ptp(heights) > .006:
            continue
        position = np.r_[xy, heights.max() + .002]
        support_z = positions[index, 2] - pose['height_above_support_m']
        if abs(position[2] - support_z) > .08 or excluded_camera(position, exclusions):
            continue
        if not triangle_box_clear(mesh, position + [0, 0, dims[2] / 2], dims / 2, angle):
            continue
        # 检查目标点落在实际俯仰的视野内，并从两个光心检查原场景遮挡。
        forward = np.array([np.cos(np.deg2rad(pose['yaw_deg'])), np.sin(np.deg2rad(pose['yaw_deg'])), 0.])
        lateral = np.array([-forward[1], forward[0], 0.])
        target = position + [0, 0, min(dims[2] * .55, .35)]
        eyes = positions[index] + np.array([-.032075, .032075])[:, None] * lateral
        rays = target - eyes
        distances = np.linalg.norm(rays, axis=1)
        elevation = np.degrees(np.arctan2(rays[:, 2], rays @ forward)) + pose['pitch_down_deg']
        if np.any(np.abs(elevation) > 16.):
            continue
        hits, ray_ids, _ = mesh.ray.intersects_location(eyes, rays / distances[:, None], multiple_hits=False)
        if np.any(np.linalg.norm(hits - eyes[ray_ids], axis=1) < distances[ray_ids] - .015):
            continue
        # 道具命名沿用语义类别，实例映射可以直接索引对应训练标签。
        category = {'box-alt': 'box', 'chair-simple': 'chair', 'book-open': 'book',
                    'bottle-b': 'bottle', 'plastic-cup': 'cup', 'pencil-cup': 'cup'}.get(asset, asset)
        recipe['objects'].append({
            'name': f'{category}_{len(placed):02d}', 'kind': 'asset', 'asset': str(source),
            'semantic_kind': category, 'local_bottom_center_m': position.tolist(),
            'yaw_deg': angle, 'uniform_scale': scale,
            'target_anchor_index': pose['anchor_index'],
        })
        placed.append((xy, radius))
        usage[source] += 1
        del available[source]
        if len(placed) >= desired:
            break
    return recipe


# 从已生成的布局记录恢复道具用量，采集重启后继续轮换。
def planned_prop_usage(exclude):
    usage = Counter()
    for manifest in sorted(BULK.glob('*/poses.json')):
        if manifest == exclude:
            continue
        # 已入库场景按入镜频率降权，尚未入库的场景按布局用量估计。
        accepted = manifest.parent / 'accepted.json'
        if accepted.is_file():
            visibility = json.loads(accepted.read_text()).get('prop_visible_pairs_by_asset')
            if visibility is not None:
                usage.update({asset: count / 15 for asset, count in visibility.items()})
                continue
        poses = json.loads(manifest.read_text())['poses']
        recipes = {row['_scene_edits'] for row in poses if row.get('_scene_edits')}
        for recipe in recipes:
            objects = json.loads(Path(recipe).read_text())['objects']
            usage.update(row['asset'] for row in objects if row['kind'] == 'asset')
    return usage


# 候选规模随可用楼面和机位筛查结果变化，同一源 USD 的布局在一个渲染进程里处理。
def plan_scene(scene, index, scenes, catalog, plan, limit=None, pilot=False, diagnostics=False,
               warehouse_supplement=False, props_supplement=None):
    scene_id = scene['id']
    spp_weights = [0.2, 0.4, 0.4]
    if scene.get('direct_expansion_capture') and not (pilot or warehouse_supplement or props_supplement):
        spp_weights = plan.get('production_throughput', {}).get('direct_expansion_spp_weights', spp_weights)
    quality_config = load_quality_config()
    pose_composition = quality_config.get('scene_pose_composition', {}).get(scene_id, {})
    wall_like_assets = quality_config.get('scene_stereo_texture', {}).get(scene_id, {}).get('wall_like_assets', ())
    output = (OUT / 'first_batch_supplement' if pilot else BULK) / scene_id
    if diagnostics:
        output = OUT / 'diagnostics' / 'bulk_plan' / scene_id
    if warehouse_supplement:
        output = OUT / 'bulk_props_supplement' / scene_id
    if props_supplement:
        output = OUT / 'bulk_dense_props' / scene_id
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'poses.json'
    if path.exists():
        existing = json.loads(path.read_text())
        # 已预约渲染的清单是续采凭证，提前生成且尚未使用的旧清单可以更新。
        if ((existing.get('view_sampling_policy') == VIEW_POLICY and existing.get('prop_policy') == PROP_POLICY
                and existing.get('pose_composition', {}) == pose_composition)
                or (output / 'plan_in_use.json').exists() or (output / 'run.json').exists()):
            return path
        save_json(output / 'poses_before_coverage.json', existing)
    source = Path(scene['usd'])
    started = time.perf_counter()
    print(scene_id, 'plan_geometry_start', 'embree' if ray.has_embree else 'trimesh', flush=True)
    classes = json.loads((CONFIG / 'semantic_classes.json').read_text(encoding='utf-8'))
    geometry = load_geometry(source, face_groups=face_group_classifier(classes, wall_like_assets))
    geometry_seconds = time.perf_counter() - started
    first = OUT / 'first_batch'
    registry = PoseRegistry(plan['diversity_policy']['pose_deduplication'])
    for related in scenes:
        if related['group'] != scene['group']:
            continue
        for base in (first, OUT / 'first_batch_supplement', BULK, OUT / 'bulk_props_supplement'):
            existing = base / related['id'] / 'poses.json'
            if existing.is_file() and existing != path:
                for pose in json.loads(existing.read_text())['poses']:
                    registry.add(pose['position_m'], pose['yaw_deg'])
    _, floor, _, _, _, _ = geometry
    flat = np.abs(floor.face_normals[:, 2]) > .95
    area = float(floor.area_faces[flat].sum())
    capacity = int(np.clip(math.ceil(area * 14), 120, 3400)) if limit is None else limit
    seed = (486000 if props_supplement else 386000 if warehouse_supplement else 186000 if pilot else 286000) + index
    # 规划时读取最新标记，续采旧机位清单则由渲染入口跳过这些视角。
    excluded_views = quality_config.get('excluded_pose_views', {}).get(scene_id, [])
    entry = {**catalog.get(scene_id, {}), 'excluded_pose_views': excluded_views,
             'pose_composition': pose_composition}
    poses, preflight = coverage_poses(
        geometry, entry, scene['family'], seed, capacity, plan['camera'],
        plan['diversity_policy']['per_point_coverage'], registry.add)
    coverage_finished = time.perf_counter()
    print(scene_id, 'plan_views_ready', len(poses), 'seconds', round(coverage_finished - started, 1), flush=True)
    rng = np.random.default_rng(seed + 100000)
    prop_policy = plan['layout_targets']['bulk_prop_placement']
    warehouse = scene_id == 'warehouse'
    grscenes = scene['family'] == 'grscenes'
    original = len(poses)
    if not pilot and len(poses) >= 48:
        fraction = .2 if warehouse else .50
        if grscenes:
            low, high = prop_policy['grscenes_original_fraction']
            sparse = np.mean([pose['object_ray_hits'] <= 1 for pose in poses])
            fraction = high - (high - low) * sparse
        original = int(len(poses) * fraction)
        # 稀疏机位优先进入新增布局，也给原始布局保留一部分开阔视角。
        poses.sort(key=lambda pose: (pose['visible_object_instances'], pose['object_ray_hits'] + rng.uniform(0., 1.)),
                   reverse=True)
        open_views = [pose for pose in poses[original:]
                      if not pose['object_ray_hits'] and pose['visible_structure_cells'] <= 1]
        reserve = min(len(open_views), max(1, original // 8))
        if reserve:
            retained = {id(pose) for pose in open_views[-reserve:]}
            poses = open_views[-reserve:] + [pose for pose in poses if id(pose) not in retained]
    if warehouse_supplement:
        original = 0
    if props_supplement:
        original = 0
    batches = [poses[:original]]
    additions = poses[original:]
    layout_size = prop_policy['candidates_per_layout']
    if grscenes and additions:
        layout_size = prop_policy['grscenes_candidates_per_layout']
        cell_m = prop_policy['grscenes_layout_cell_m']
        # 让同一布局内的相机位置尽量接近，使新增道具更容易从多个方向看到。
        additions.sort(key=lambda pose: tuple(math.floor(x / cell_m) for x in pose['position_m'][:2]))
    if props_supplement:
        layout_size = props_supplement['candidates_per_layout']
        cell_m = props_supplement['layout_cell_m']
        additions.sort(key=lambda pose: (*[math.floor(x / cell_m) for x in pose['position_m'][:2]],
                                         math.floor((pose['yaw_deg'] + 180) / 60)))
    batches.extend(additions[start:start + layout_size] for start in range(0, len(additions), layout_size))
    combined = []
    prop_usage = planned_prop_usage(path) if len(batches) > 1 else Counter()
    scene_width = 60000 if props_supplement else 30000 if warehouse_supplement else 10000 if pilot else 20000
    for layout_index, batch in enumerate(batches):
        edits = None
        if layout_index:
            count_key = 'warehouse_count_range' if warehouse else 'grscenes_count_range' if grscenes else 'count_range'
            low, high = prop_policy[count_key]
            distance = prop_policy['distance_m']
            if props_supplement:
                low, high = props_supplement['count_range']
                distance = props_supplement['distance_m']
            desired = int(rng.integers(low, high + 1))
            recipe = prop_recipe(batch, geometry, rng, entry.get('capture_exclusions', []),
                                 desired, distance, warehouse, prop_usage, dense=bool(props_supplement))
            minimum_placed = props_supplement['minimum_placed'] if props_supplement else 1
            if (warehouse_supplement or props_supplement) and len(recipe['objects']) < minimum_placed:
                continue
            if recipe['objects']:
                edits = output / f'props_{layout_index:03d}.json'
                save_json(edits, recipe)
        collection = {
            'batch_id': ('production_v1_dense_props' if props_supplement else 'production_v1_props_supplement' if warehouse_supplement
                         else 'production_v1_supplement' if pilot else 'production_v1_bulk'),
            'scene_family': scene_id, 'layout_id': f'{scene_id}_{layout_index:03d}',
            'stratum': 'light_additions' if edits else 'original',
            'added_object_count': len(recipe['objects']) if edits else 0,
            'view_sampling_policy': VIEW_POLICY,
        }
        for pose_index, pose in enumerate(batch):
            gain = .88 if rng.random() < .1 else 1.
            spp = int(rng.choice([32, 64, 128], p=spp_weights))
            pose.update(
                _scene_id=scene_width + 100 * index + layout_index,
                _pose_index=pose_index, _collection=collection,
                lighting={'id': 'normal' if gain == 1 else 'mild_dim',
                          'environment_gain': gain, 'interior_gain': gain},
                comparison={'profile': {'spp': spp, 'bounces': 12, 'denoiser': True,
                                        'label_workers': 1, 'async_write': True}},
            )
            if edits:
                pose['_scene_edits'] = str(edits)
            combined.append(pose)
    preflight['timings_s'] = {
        'geometry': round(geometry_seconds, 2),
        'views_and_registry': round(coverage_finished - started - geometry_seconds, 2),
        'layouts': round(time.perf_counter() - coverage_finished, 2),
    }
    preflight['prop_layouts'] = len({pose['_scene_edits'] for pose in combined if '_scene_edits' in pose})
    preflight['prop_layout_candidates'] = sum('_scene_edits' in pose for pose in combined)
    preflight['object_focused_candidates'] = sum(pose['object_ray_hits'] > 0 for pose in combined)
    save_json(path, {'seed': seed, 'scene_family': scene_id, 'view_sampling_policy': VIEW_POLICY,
                     'pose_composition': pose_composition,
                     'prop_policy': PROP_POLICY, 'referenced_scene_snapshots': grscenes and bool(preflight['prop_layouts']),
                     'preflight': preflight, 'poses': combined})
    return path


# 每个源场景使用一个持续渲染进程，已有结果保存在独立目录供续采。
def render(scene, manifest, pose_ids=()):
    output = manifest.parent
    if not json.loads(manifest.read_text())['poses']:
        return
    capture_log = output / 'capture.log'
    # 如果渲染完成后质检重试，直接读取已有归档。诊断只渲染指定机位时走原路径。
    if not pose_ids and capture_log.is_file() and (output / 'plan_in_use.json').is_file():
        with capture_log.open('rb') as stream:
            stream.seek(max(0, capture_log.stat().st_size - 40_000))
            if f'\nCAPTURE_COMPLETE {output}\n'.encode() in stream.read():
                return
    environment = os.environ.copy()
    environment.pop('PYTHONPATH', None)
    if scene.get('mdl_system_path'):
        environment['MDL_SYSTEM_PATH'] = scene['mdl_system_path']
    elif scene['id'] == 'commercial':
        environment['MDL_SYSTEM_PATH'] = str(ROOT / 'assets/grscenes_commercial/commercial_scenes/Materials')
    elif scene['family'] == 'grscenes':
        environment['MDL_SYSTEM_PATH'] = str(ROOT / 'cache/grscenes_gallery/home_scenes/Materials')
    command = [
        'flock', str(ROOT / 'cache/grscenes_gallery/render.lock'), 'bash', 'run.sh',
        '--environment-usd', scene['usd'], '--pose-manifest', str(manifest), '--output', str(output),
        '--width', '640', '--renderer', 'PathTracing', '--samples-per-pixel', '64',
        '--max-bounces', '12', '--denoiser', '--preview-every', '0', '--reject-lower-void',
        '--minimum-median-luma', '40', '--scene-snapshot-format', 'usdc', '--reuse-environment',
    ]
    if (output / 'run.json').exists():
        command.append('--resume')
    if pose_ids:
        command.extend(['--pose-ids', *map(str, pose_ids)])
    with capture_log.open('a') as log:
        subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


# 首批余量优先用于覆盖已过审场景，后处理剔除近距离纯墙和几乎无有效体素的样本。
def review_first_batch(scenes, classes, quality, calibration):
    clean = []
    results = {}
    for scene in scenes:
        scene_id = scene['id']
        for root in ('first_batch', 'first_batch_supplement'):
            folder = OUT / root / scene_id
            if not (folder / 'accepted.json').exists():
                continue
            if scene['source_scene'] in classes.get('verified_legacy_carpet_planes', {}):
                # 旧样本复用深度和实例修正地毯粗标签，灯光和渲染无需重跑。
                accepted, rejected = index_samples(scene, folder, classes)
                previous = json.loads((folder / 'accepted.json').read_text(encoding='utf-8'))
                sample_ids = {row['sample'] for row in previous['samples']}
                save_json(folder / 'accepted.json', {
                    'samples': [row for row in accepted if row['sample'] in sample_ids],
                    'extra': [row for row in accepted if row['sample'] not in sample_ids],
                    'rejected': rejected,
                })
            report = review_scene(folder, quality, calibration, include_extra=True)
            failures = {row['id'] for row in report['failures']}
            source = json.loads((folder / 'accepted.json').read_text(encoding='utf-8'))
            extra = {row['sample'] for row in source['extra']}
            for row in report['metrics']:
                if row['id'] not in failures and has_visible_structure(row):
                    clean.append({'scene': scene_id, 'path': str(folder / row['id']),
                                  'extra': row['id'] in extra})
            results[f'{root}/{scene_id}'] = report
    clean.sort(key=lambda row: row['extra'])
    return clean, results


# 保留正常阴影，剔除大块近全黑区域、纯墙近景和几乎没有可用体素的画面。
def has_visible_structure(row):
    return (row['observed_voxels'] >= 3200 and not row['flat_wall_review']
            and row['largest_dark_fraction'] < .25)


# 仅统计在任一眼实际占到一定像素面积的新增资产。
def visible_prop_assets(sample, *, both_eyes=False):
    metadata = json.loads((sample / 'metadata.json').read_text())
    props = {item['prim']: item['asset'] for item in metadata['scene'].get('edits', {}).get('items', [])
             if 'asset' in item}
    if not props:
        return []
    mappings = json.loads((sample / 'annotation_mappings.json').read_text())
    visible = []
    with np.load(sample / 'annotations.npz') as annotation:
        for eye in ('left', 'right'):
            labels = mappings[eye]['instance']['idToLabels']
            by_instance = {}
            for key, path in labels.items():
                if isinstance(path, str) and path.startswith('/World/Scene/Edits/'):
                    root = '/'.join(path.split('/')[:5])
                    if root in props:
                        by_instance[int(key)] = root
            if not by_instance:
                visible.append(set())
                continue
            ids, counts = np.unique(annotation[eye + '_instance_id'], return_counts=True)
            pixels = Counter()
            for ident, count in zip(ids, counts):
                if ident in by_instance:
                    pixels[by_instance[ident]] += int(count)
            visible.append({root for root, count in pixels.items() if count >= 16})
    shown = set.intersection(*visible) if both_eyes else set.union(*visible)
    return sorted(props[root] for root in shown)


# 批采有效清单继续检查语义与双目重投影，并执行全局纯空旷上限。
def admit_scene(scene, output, classes, quality, calibration, open_left, require_visible_props=False,
                composition=None, minimum_binocular_props=0, review_workers=1):
    candidates, rejected = index_samples(scene, output, classes)
    accepted, open_count = [], 0
    prop_frames = Counter()

    # 逐组检查可以并行。主线程按原顺序决定是否入库，保留全局空旷样本预算。
    def inspect(row):
        sample = output / row['sample']
        try:
            return sample, inspect_sample(sample, quality, calibration, composition=composition), None
        except (OSError, KeyError, ValueError) as exc:
            return sample, None, str(exc)

    executor = ThreadPoolExecutor(max_workers=review_workers) if review_workers > 1 else nullcontext()
    with executor as pool:
        reviews = pool.map(inspect, candidates) if pool else map(inspect, candidates)
        for sample, result, error in reviews:
            if error is not None:
                rejected.append({'sample': sample.name, 'reason': error})
                continue
            try:
                agreement = result['stereo_agreement']
                if result['quality_reject'] or (result['comparable_stereo_pixels'] >= 128 and agreement < .70):
                    raise ValueError('rgb_or_stereo_geometry')
                if not has_visible_structure(result):
                    raise ValueError('insufficient_visible_structure')
                if result.get('near_architecture_dominant'):
                    raise ValueError('wall_or_door_without_visible_objects')
                pure_open = result['floor_fraction'] > .70 and result['obstacle_voxels'] < 150
                if pure_open and open_count >= open_left:
                    raise ValueError('pure_open_budget')
                visible_props = visible_prop_assets(sample)
                if require_visible_props and not visible_props:
                    raise ValueError('no_added_prop_visible')
                if minimum_binocular_props and len(visible_prop_assets(sample, both_eyes=True)) < minimum_binocular_props:
                    raise ValueError('too_few_added_props_visible_in_both_eyes')
                open_count += int(pure_open)
                prop_frames.update(visible_props)
                accepted.append({'sample': sample.name, 'pure_open': pure_open,
                                 'carpet_voxels': result['carpet_voxels'], 'classes': result['classes'],
                                 'visible_prop_assets': visible_props})
            except (OSError, KeyError, ValueError) as exc:
                rejected.append({'sample': sample.name, 'reason': str(exc)})
    save_json(output / 'accepted.json', {'samples': accepted, 'rejected': rejected, 'extra': [],
                                        'prop_visible_pairs_by_asset': dict(prop_frames)})
    return len(accepted), open_count


# 在餐厅先确认两个布局能在同一个 Kit 进程完成，并读回两种布局的标签。
def check_layout_switch(scenes, catalog, plan, classes, quality, calibration):
    index, scene = next((i, row) for i, row in enumerate(scenes) if row['id'] == 'dining')
    manifest = plan_scene(scene, index, scenes, catalog, plan, limit=60, diagnostics=True)
    output = manifest.parent
    success = output / 'render_verified.json'
    if success.exists():
        return
    poses = json.loads(manifest.read_text())['poses']
    grouped = defaultdict(list)
    for frame, pose in enumerate(poses):
        grouped[pose['_scene_id']].append(frame)
    pose_ids = [frame for frames in grouped.values() for frame in frames[:4]]
    render(scene, manifest, pose_ids)
    accepted, _ = admit_scene(scene, output, classes, quality, calibration, 8)
    indexed = json.loads((output / 'accepted.json').read_text())['samples']
    captured_layouts = {int(row['sample'][1:6]) for row in indexed}
    if len(grouped) < 2 or captured_layouts != set(grouped):
        raise RuntimeError('Layout switch smoke test did not produce valid pairs from both layouts')
    save_json(success, {'accepted': accepted, 'layout_count': len(captured_layouts)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only')
    parser.add_argument('--wait-first-batch', action='store_true')
    parser.add_argument('--direct-expansion-only', action='store_true',
                        help='仅正式采集已明确批准跳过预览的扩展场景')
    parser.add_argument('--sequential-planning', action='store_true',
                        help='当前场景采集结束后才加载下一场景，降低大场景的内存峰值')
    args = parser.parse_args()
    plan = yaml.safe_load(COLLECTION_PLAN.read_text(encoding='utf-8'))
    scenes = json.loads((CONFIG / 'scenes.json').read_text(encoding='utf-8'))
    classes = json.loads((CONFIG / 'semantic_classes.json').read_text(encoding='utf-8'))
    catalog = {row['id']: row for row in json.loads((ROOT / 'scene_library/catalog.json').read_text())['scenes']}
    catalog['office']['capture_exclusions'] = json.loads(
        (ROOT / 'config/audit20_v1/office_capture_exclusions.json').read_text())['regions']
    os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / 'cache/numba'))
    if args.plan_only:
        index, scene = next((index, scene) for index, scene in enumerate(scenes) if scene['id'] == args.plan_only)
        print(plan_scene(scene, index, scenes, catalog, plan, limit=60, diagnostics=True), flush=True)
        return
    with (OUT / 'bulk.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_file = OUT / 'status.json'
        phase = json.loads(status_file.read_text())['phase']
        save_json(OUT / 'handoff.json', {'phase': 'waiting_for_first_batch' if phase == 'first_batch'
                 else 'reviewing_first_batch', 'estimated_additional_pair_range': plan['estimated_additional_pair_range']})
        print('handoff', phase, flush=True)
        while args.wait_first_batch and phase == 'first_batch':
            time.sleep(45)
            phase = json.loads(status_file.read_text())['phase']
            if phase == 'first_batch':
                with (OUT / 'worker.lock').open('a') as worker:
                    try:
                        fcntl.flock(worker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    phase = json.loads(status_file.read_text())['phase']
                    if phase == 'first_batch':
                        raise RuntimeError('First batch worker exited before completing its queue')
        if phase != 'first_batch_review':
            raise RuntimeError(f'Unexpected first batch phase: {phase}')
        quality, calibration = audit_settings()
        required = plan['first_batch_reference_pairs']
        quality_path = OUT / 'first_batch_quality.json'
        cached = json.loads(quality_path.read_text()) if (BULK / 'status.json').is_file() and quality_path.is_file() else {}
        use_cached = cached.get('passed') and cached.get('qualified_pairs', 0) >= required
        if use_cached:
            # 已进入正式队列的恢复沿用验收结果，避免每次切换采集进程都重算全部首批。
            clean, reviewed = cached['samples'], cached['scenes']
            qualified_pairs = cached['qualified_pairs']
        else:
            clean, reviewed = review_first_batch(scenes, classes, quality, calibration)
            qualified_pairs = len(clean)
        if qualified_pairs < required:
            counts = Counter(row['scene'] for row in clean)
            order = sorted(enumerate(scenes), key=lambda item: (abs(counts[item[1]['id']] - 24), item[0]))
            for index, scene in order:
                try:
                    manifest = plan_scene(scene, index, scenes, catalog, plan,
                                          limit=min(100, max(35, (required - len(clean)) * 2)), pilot=True)
                    folder = manifest.parent
                    if not (folder / 'accepted.json').exists():
                        render(scene, manifest)
                        accepted, rejected = index_samples(scene, folder, classes)
                        save_json(folder / 'accepted.json', {'samples': accepted, 'extra': [], 'rejected': rejected})
                except (OSError, ValueError, AssertionError, KeyError, subprocess.CalledProcessError) as exc:
                    print(scene['id'], 'supplement_error', str(exc), flush=True)
                    continue
                report = review_scene(folder, quality, calibration)
                invalid = {row['id'] for row in report['failures']}
                clean.extend({'scene': scene['id'], 'path': str(folder / row['id']), 'extra': False}
                             for row in report['metrics'] if row['id'] not in invalid
                             and has_visible_structure(row))
                reviewed[f'first_batch_supplement/{scene["id"]}'] = report
                if len(clean) >= required:
                    break
            qualified_pairs = len(clean)
        if not use_cached:
            save_json(quality_path, {
                'passed': qualified_pairs >= required, 'qualified_pairs': qualified_pairs, 'required_pairs': required,
                'samples': clean[:required], 'scenes': reviewed,
            })
        if qualified_pairs < required:
            raise RuntimeError(f'Only {qualified_pairs} pilot samples cleared review')
        print('first_batch_quality_pass', qualified_pairs, flush=True)
        save_json(OUT / 'handoff.json', {'phase': 'first_batch_passed', 'qualified_pairs': qualified_pairs,
                 'estimated_additional_pair_range': plan['estimated_additional_pair_range']})
        check_layout_switch(scenes, catalog, plan, classes, quality, calibration)
        BULK.mkdir(exist_ok=True)
        status_path = BULK / 'status.json'
        state = json.loads(status_path.read_text()) if status_path.exists() else {'scenes': {}}
        state.update(phase='capturing', estimated_additional_pair_range=plan['estimated_additional_pair_range'])
        first_open = sum('possible_open_floor' in row['flags'] for result in reviewed.values()
                         for row in result['flagged'])
        open_left = max(0, plan['pure_open_samples']['maximum_stereo_pairs'] - first_open)
        open_left -= sum(row.get('pure_open', 0) for row in state['scenes'].values())
        cleared_scenes = {row['scene'] for row in clean}
        cleared_scenes.update(row['id'] for row in scenes if row.get('expansion_preview_approved'))
        cleared_scenes.update(row['id'] for row in scenes if row.get('direct_expansion_capture'))
        # 首批选用清单可能省去同一来源的余量，保留通过验收的场景覆盖。
        for key, report in reviewed.items():
            failed = {row['id'] for row in report['failures']}
            if any(row['id'] not in failed and has_visible_structure(row) for row in report['metrics']):
                cleared_scenes.add(key.split('/', 1)[1])
        enabled = {entry['id'] for entry in scenes if not entry.get('excluded_from_dataset')}
        composition = plan['diversity_policy']['per_point_coverage']['composition']
        queue = [(index, scene) for index, scene in enumerate(scenes)
                 if scene['id'] in enabled and scene['id'] in cleared_scenes
                 and (not args.direct_expansion_only or scene.get('direct_expansion_capture'))
                 and state['scenes'].get(scene['id'], {}).get('state') != 'complete']
        if args.direct_expansion_only:
            queue.sort(key=lambda entry: 'commercial_scenes' not in Path(entry[1]['usd']).parts)
            print('direct_expansion_queue', [scene['id'] for _, scene in queue], flush=True)
        print('bulk_queue', len(queue), 'direct_expansion_only', args.direct_expansion_only, flush=True)
        # 只提前规划一个独立源场景，避免同组的布局绕过跨场景位姿登记。
        with ThreadPoolExecutor(max_workers=1) as planner:
            pending = None
            for slot, (index, scene) in enumerate(queue):
                scene_id = scene['id']
                state['current_scene'] = scene_id
                save_json(status_path, state)
                next_scene = queue[slot + 1] if slot + 1 < len(queue) else None
                try:
                    current_plan, pending = pending, None
                    manifest = current_plan.result() if current_plan else plan_scene(scene, index, scenes, catalog, plan)
                    if not args.sequential_planning and next_scene and next_scene[1]['group'] != scene['group']:
                        next_index, next_entry = next_scene
                        pending = planner.submit(plan_scene, next_entry, next_index, scenes, catalog, plan)
                    if args.sequential_planning:
                        # 把机位规划释放后仍由 glibc 缓存的内存归还给渲染进程。
                        gc.collect()
                        ctypes.CDLL('libc.so.6').malloc_trim(0)
                    render(scene, manifest)
                    review_started = time.perf_counter()
                    review_workers = (plan.get('production_throughput', {}).get('review_workers', 1)
                                      if scene.get('direct_expansion_capture') else 1)
                    accepted, pure_open = admit_scene(scene, manifest.parent, classes, quality, calibration, open_left,
                                                      composition=composition, review_workers=review_workers)
                    print(scene_id, 'scene_review_complete', 'workers', review_workers,
                          'seconds', round(time.perf_counter() - review_started, 1), flush=True)
                    open_left -= pure_open
                    state['scenes'][scene_id] = {'state': 'complete', 'accepted': accepted, 'pure_open': pure_open}
                except (OSError, ValueError, AssertionError, KeyError, subprocess.CalledProcessError) as exc:
                    state['scenes'][scene_id] = {'state': 'error', 'reason': str(exc)}
                state['accepted'] = sum(row.get('accepted', 0) for key, row in state['scenes'].items() if key in enabled)
                save_json(status_path, state)
                print(scene_id, state['scenes'][scene_id], flush=True)
        state.update(phase='queue_exhausted', current_scene=None)
        save_json(status_path, state)


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as exc:
        if '--wait-first-batch' in os.sys.argv:
            save_json(OUT / 'handoff.json', {'phase': 'blocked', 'reason': str(exc)})
        raise
