"""正式采集首批。复用已审查的场景、机位检查与双目标签生成。"""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import yaml

from archive_utils import verify_integrity
from expand_scene_library import ROOT, low_poses
from collect_audit20 import candidate_poses
from grscenes_semantic_occ import convert
from publish_grscenes_audit import sufficiently_lit


CONFIG = ROOT / 'config/production_v1'
OUT = ROOT / 'data/production_v1'
QUOTA = 30
COLLECTION_PLAN = ROOT / 'config/scene_pool_v2/collection_draft_v1.yaml'


# 原子保存队列进度和固定机位，便于失败后继续运行。
def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


# 使用场景几何重新采样。灯光、俯角与 SPP 在本轮机位间随机分配。
def plan_scene(scene, index, catalog, path):
    if path.exists():
        return json.loads(path.read_text())
    seed = 90600 + index
    source = Path(scene['usd'])
    if scene['family'] == 'legacy':
        poses, details = candidate_poses(source, catalog[scene['id']], seed, count=QUOTA * 2)
    else:
        poses, details = low_poses(source, seed, count=QUOTA * 2, floor_height=0., production=True)
    rng = np.random.default_rng(seed + 100000)
    for pose in poses:
        pitch = rng.uniform(-2, 4) if rng.random() < .75 else rng.uniform(4, 9)
        gain = .88 if rng.random() < .10 else 1.
        pose.update(pitch_down_deg=float(pitch), lighting={
            'id': 'mild_dim' if gain < 1 else 'normal', 'environment_gain': gain,
            'interior_gain': gain, 'interior_color_gain': [1., 1., 1.],
        })
        spp = int(rng.choice([32, 64, 128], p=[.2, .4, .4]))
        pose['comparison'] = {'profile': {'spp': spp, 'bounces': 12, 'denoiser': True,
                                          'label_workers': 1, 'async_write': True}}
    plan = {'poses': poses, 'preflight': details, 'batch_id': 'production_v1',
            'scene_family': scene['id'], 'layout_id': f'{scene["id"]}_original',
            'stratum': 'original', 'added_object_count': 0, 'seed': seed}
    save_json(path, plan)
    return plan


# 提前计算少量排队场景的机位，只向队列发布完整且尚不存在的清单。
def preplan(count):
    scenes = json.loads((CONFIG / 'scenes.json').read_text())
    catalog = {row['id']: row for row in json.loads((ROOT / 'scene_library/catalog.json').read_text())['scenes']}
    catalog['office']['capture_exclusions'] = json.loads(
        (ROOT / 'config/audit20_v1/office_capture_exclusions.json').read_text())['regions']
    status_path = OUT / 'status.json'
    jobs = json.loads(status_path.read_text())['jobs']
    queue = [(index, scene) for index, scene in enumerate(scenes)
             if jobs[scene['id']]['state'] == 'queued'
             and not (OUT / 'first_batch' / scene['id'] / 'poses.json').exists()]
    with (OUT / 'preplan.lock').open('a') as lock, TemporaryDirectory(dir=OUT, prefix='.preplan-') as temp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index, scene in queue[:count]:
            scene_id = scene['id']
            staged = Path(temp) / f'{scene_id}.json'
            print(scene_id, 'preplanning', flush=True)
            try:
                plan = plan_scene(scene, index, catalog, staged)
            except (OSError, KeyError, ValueError, AssertionError) as exc:
                print(scene_id, 'preplan_failed', str(exc), flush=True)
                continue
            current = json.loads(status_path.read_text())['jobs'][scene_id]['state']
            if current == 'queued':
                target = OUT / 'first_batch' / scene_id / 'poses.json'
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(staged, target)
                except FileExistsError:
                    print(scene_id, 'plan_already_present', flush=True)
                else:
                    print(scene_id, 'plan_ready', len(plan['poses']), flush=True)


# 验证左右图亮度、文件哈希和语义与占用的一致性，再登记有效样本。
def index_samples(scene, output, classes):
    accepted, rejected = [], []
    for integrity in sorted(output.glob('s*_p*/integrity.json')):
        sample = integrity.parent
        if (output / '.deleted_samples' / sample.name).is_dir():
            continue
        try:
            verify_integrity(sample)
            if not sufficiently_lit(sample):
                raise ValueError('dark_rgb')
            midpoint = sample / 'labels.npz'
            if midpoint.is_file():
                result, _ = convert(sample, scene['source_scene'], classes)
                with np.load(midpoint) as raw:
                    occupancy = raw['occupancy']
            else:
                # 单独存档的左眼标签已包含验收所需数组。
                with np.load(sample / 'bev_left_origin.npz') as raw:
                    result = {key: raw[key] for key in ('semantic_class', 'left_semantic_class', 'carpet')}
                    occupancy = raw['occupancy']
            semantic = result['semantic_class']
            if (not np.array_equal(semantic == classes['free_id'], occupancy == 0)
                    or np.any((occupancy == 255) & (semantic != classes['ignore_index']))):
                raise ValueError('invalid_semantic_geometry')
            if midpoint.is_file():
                target = sample / 'semantic_occ.npz'
                temp = target.with_suffix('.tmp')
                with temp.open('wb') as stream:
                    np.savez_compressed(stream, **result)
                temp.replace(target)
            ground = float(np.mean(result['left_semantic_class'] == 1))
            accepted.append({'sample': sample.name, 'left_ground_fraction': ground,
                             'carpet_voxels': int(result['carpet'].sum())})
        except (OSError, KeyError, ValueError, AssertionError) as exc:
            rejected.append({'sample': sample.name, 'reason': str(exc)})
    return accepted, rejected


# 每个场景连续渲染一批，保存质检结果和恢复所需的同一份机位清单。
def capture_scene(scene, index, catalog, classes, row, publish_status):
    output = OUT / 'first_batch' / scene['id']
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'poses.json'
    plan = plan_scene(scene, index, catalog, plan_path)
    row.update(state='capturing', candidates=len(plan['poses']))
    publish_status()
    environment = os.environ.copy()
    environment.pop('PYTHONPATH', None)
    if scene['id'] == 'commercial':
        environment['MDL_SYSTEM_PATH'] = str(ROOT / 'assets/grscenes_commercial/commercial_scenes/Materials')
    elif scene['family'] == 'grscenes':
        environment['MDL_SYSTEM_PATH'] = str(ROOT / 'cache/grscenes_gallery/home_scenes/Materials')
    command = ['flock', str(ROOT / 'cache/grscenes_gallery/render.lock'), 'bash', 'run.sh',
               '--environment-usd', scene['usd'], '--pose-manifest', str(plan_path),
               '--output', str(output), '--scene-id', str(90000 + index), '--width', '640',
               '--renderer', 'PathTracing', '--samples-per-pixel', '64', '--max-bounces', '12',
               '--denoiser', '--preview-every', '0', '--reject-lower-void', '--save-rejected-previews',
               '--minimum-median-luma', '40', '--scene-snapshot-format', 'usdc']
    accepted, rejected = index_samples(scene, output, classes)
    for attempt in range(2):
        if len(accepted) >= QUOTA:
            break
        existing = sum(1 for _ in output.glob('s*_p*/integrity.json'))
        if existing >= len(plan['poses']):
            break
        # 续跑时渲染器把已写盘样本也算入上限，先加上这部分再设新增预算。
        limit = existing + QUOTA - len(accepted) + (6 if existing == 0 else 0)
        resume = ['--resume'] if (output / 'run.json').exists() else []
        with (output / 'capture.log').open('a') as log:
            run = subprocess.run(command + ['--max-saved-samples', str(limit)] + resume,
                                 cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        accepted, rejected = index_samples(scene, output, classes)
        row.update(renderer_exit=run.returncode, attempts=attempt + 1)
    row.update(accepted=min(len(accepted), QUOTA), rejected_after_render=len(rejected))
    save_json(output / 'accepted.json', {'samples': accepted[:QUOTA], 'extra': accepted[QUOTA:],
                                        'rejected': rejected})
    if accepted:
        row['median_left_ground_fraction'] = float(np.median([item['left_ground_fraction'] for item in accepted[:QUOTA]]))
    row['state'] = 'complete' if len(accepted) >= QUOTA else 'shortfall'


# 首批按独立场景组登记。后续布局扩充读取同一份候选清单。
def main(continue_queue=False):
    os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / 'cache/numba'))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scenes = json.loads((CONFIG / 'scenes.json').read_text())
        catalog = {row['id']: row for row in json.loads((ROOT / 'scene_library/catalog.json').read_text())['scenes']}
        exclusions = json.loads((ROOT / 'config/audit20_v1/office_capture_exclusions.json').read_text())['regions']
        catalog['office']['capture_exclusions'] = exclusions
        classes = json.loads((CONFIG / 'semantic_classes.json').read_text(encoding='utf-8'))
        status_path = OUT / 'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else {
            'first_batch_target': QUOTA * len(scenes),
            'jobs': {row['id']: {'state': 'queued', 'accepted': 0, 'group': row['group']} for row in scenes},
        }

        def publish_status():
            status.pop('target', None)
            with COLLECTION_PLAN.open(encoding='utf-8') as stream:
                plan = yaml.safe_load(stream)
            status['formal_estimated_additional_pair_range'] = plan['estimated_additional_pair_range']
            status['first_batch_accepted'] = sum(row['accepted'] for row in status['jobs'].values())
            status['updated_unix_s'] = time.time()
            save_json(status_path, status)

        status['phase'] = 'first_batch'
        for index, scene in enumerate(scenes):
            if scene.get('excluded_from_dataset'):
                continue
            row = status['jobs'][scene['id']]
            if row['state'] == 'complete' or (continue_queue and row['state'] in ('shortfall', 'error')):
                continue
            row['state'] = 'planning'
            publish_status()
            print(scene['id'], 'planning', flush=True)
            try:
                capture_scene(scene, index, catalog, classes, row, publish_status)
            except (OSError, KeyError, ValueError, AssertionError) as exc:
                row.update(state='error', error=str(exc))
            publish_status()
            print(scene['id'], row, flush=True)
        status['phase'] = 'first_batch_review'
        publish_status()


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--preplan':
        preplan(int(sys.argv[2]))
    else:
        main(continue_queue=sys.argv[1:] == ['--continue-queue'])
