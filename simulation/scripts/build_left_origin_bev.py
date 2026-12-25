"""为已验收的正式双目样本补齐左眼坐标系 BEV。"""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np

from grscenes_semantic_occ import ROOT, convert


PRODUCTION = ROOT / 'data/production_v1'
CONFIG = ROOT / 'config/production_v1'
DESTINATION = 'bev_left_origin.npz'
VOXEL_KEYS = ('occupancy', 'surface_class', 'evidence', 'fov_left', 'fov_right',
              'semantic_class', 'carpet', 'carpet_known', 'origin', 'T_bev_from_optical',
              'T_world_from_bev', 'grid_minimum_m', 'voxel_m')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


# 只读取已完成验收的清单，正式采集中的样本等整场质检结束后再处理。
def accepted_samples(scenes, state):
    samples = {}
    for row in read(PRODUCTION / 'first_batch_quality.json')['samples']:
        if row['scene'] in scenes:
            samples[Path(row['path'])] = scenes[row['scene']]
    for batch in ('bulk', 'bulk_relight', 'bulk_props_supplement', 'bulk_dense_props'):
        for scene, source in scenes.items():
            if batch == 'bulk' and state['scenes'].get(scene, {}).get('state') != 'complete':
                continue
            folder = PRODUCTION / batch / scene
            index = folder / 'accepted.json'
            if index.is_file():
                for row in read(index)['samples']:
                    samples[folder / row['sample']] = source
    return [(sample, source) for sample, source in samples.items()
            if not deleted(sample) and (sample / 'integrity.json').is_file()]


def deleted(sample):
    return (sample.parent / '.deleted_samples' / sample.name).is_dir()


# 原子发布附加标签。如果删除操作先移走了整组样本，原目录不会被重建。
def build_sample(sample, source, classes):
    arrays, _ = convert(sample, source, classes, left_origin=True)
    occupancy, evidence, semantic = (arrays[key] for key in ('occupancy', 'evidence', 'semantic_class'))
    if (not np.array_equal(occupancy == 255, evidence == 0)
            or not np.array_equal(occupancy == 1, (evidence & 10) != 0)
            or not np.array_equal(occupancy == 0, semantic == classes['free_id'])
            or not np.all(semantic[occupancy == 255] == classes['ignore_index'])):
        raise ValueError(f'Left-origin label masks disagree for {sample.name}')
    with NamedTemporaryFile(dir=sample, prefix='.bev_left_origin.', suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **{key: arrays[key] for key in VOXEL_KEYS})
            stream.close()
            temporary.replace(sample / DESTINATION)
        finally:
            temporary.unlink(missing_ok=True)


def run(status_path, follow):
    classes = read(CONFIG / 'semantic_classes.json')
    errors = {}
    while True:
        scenes = {row['id']: row['source_scene'] for row in read(CONFIG / 'scenes.json')
                  if not row.get('excluded_from_dataset')}
        state = read(PRODUCTION / 'bulk/status.json')
        samples = accepted_samples(scenes, state)
        pending = [(p, source) for p, source in samples if not (p / DESTINATION).is_file()]
        errors = {p: errors[p] for p, _ in pending if p in errors}
        ready = len(samples) - len(pending)
        target = len(samples)

        def publish(phase):
            temporary = status_path.with_suffix('.tmp')
            temporary.write_text(json.dumps({'phase': phase, 'ready': ready, 'target': target,
                                             'errors': {str(p.relative_to(PRODUCTION)): row[1]
                                                        for p, row in errors.items()},
                                             'updated_at': time.time()}, ensure_ascii=False, indent=2),
                                 encoding='utf-8')
            temporary.replace(status_path)

        publish('building' if pending else 'caught_up')
        for count, (sample, source) in enumerate(pending, start=1):
            if deleted(sample):
                target -= 1
                errors.pop(sample, None)
            elif sample not in errors or time.monotonic() - errors[sample][0] >= 600:
                try:
                    build_sample(sample, source, classes)
                except (OSError, ValueError, KeyError) as exc:
                    if deleted(sample):
                        target -= 1
                    else:
                        errors[sample] = (time.monotonic(), str(exc))
                        print(f'{sample}: {exc}', flush=True)
                else:
                    ready += 1
                    errors.pop(sample, None)
            if count % 100 == 0:
                publish('building')
        if not follow or state['phase'] == 'queue_exhausted':
            publish('incomplete' if errors else 'complete')
            return bool(errors)
        publish('waiting_for_samples' if not errors else 'waiting_to_retry')
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true', help='继续处理后续通过正式验收的场景')
    args = parser.parse_args()
    status = PRODUCTION / 'diagnostics/left_origin_bev_status.json'
    status.parent.mkdir(parents=True, exist_ok=True)
    with status.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(status, args.follow)


if __name__ == '__main__':
    raise SystemExit(main())
