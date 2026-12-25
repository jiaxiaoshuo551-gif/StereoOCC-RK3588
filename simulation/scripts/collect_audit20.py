"""17项场景/布局各20组低机位场景检查，逐场景保存失败和候选机位记录。"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from expand_scene_library import ROOT, load_geometry, support, sphere_clear, camera_inside_solid, floor_visible_below
from audit20_preview import export_preview
from refine_scene_surfaces import ceiling_panel
from capture_regions import excluded_camera, excluded_rays
from pxr import Usd, UsdGeom, Gf, Sdf

CONFIG=ROOT/'config/audit20_v1';STATUS=CONFIG/'status.json'


# 状态随场景落盘，异常不冒充20组完成；源目录快照固定本轮所用版本。
def save(state):
    temp=STATUS.with_suffix('.tmp');temp.write_text(json.dumps(state,ensure_ascii=False,indent=2));temp.replace(STATUS)


# 基于已展示相机对应的真实支撑面选地面层，不误用floor命名的天花和墙体。
def candidate_poses(source,entry,seed,count=44,bulk_settings=None):
    mesh,floor,*rest=bulk_settings['geometry'] if bulk_settings else load_geometry(source)
    rugs=rest[2];targets=np.asarray(rest[3])
    previous=[v['pose'] for v in entry['views'] if v.get('pose')]
    ground_levels=[p['position_m'][2]-p['height_above_support_m'] for p in previous if 'height_above_support_m' in p]
    ground=float(np.median(ground_levels)) if ground_levels else 0.
    triangles=floor.triangles;flat=(abs(floor.face_normals[:,2])>.95)&(abs(triangles.mean(1)[:,2]-ground)<.06)
    assert flat.any(),'No reviewed horizontal support layer'
    floor=floor.submesh([np.flatnonzero(flat)],append=True);triangles=floor.triangles
    area=floor.area_faces;weights=area/area.sum();rng=np.random.default_rng(seed);poses=[];reasons={};attempts=0
    minimum_forward = bulk_settings['minimum_forward_clearance_m'] if bulk_settings else .55
    def reject(reason):reasons[reason]=reasons.get(reason,0)+1
    for attempts in range(bulk_settings['attempts'] if bulk_settings else 9000):
        triangle=triangles[int(rng.choice(len(triangles),p=weights))]
        xy=(triangle*rng.dirichlet([1,1,1])[:,None]).sum(0)[:2]
        if entry.get('audit_xy_bounds'):
            bounds=np.asarray(entry['audit_xy_bounds']);xy=rng.uniform(bounds[0],bounds[1])
        z=support(floor,xy,rugs)[0]
        if not np.isfinite(z):continue
        band=bulk_settings['height_bands'][int(rng.choice(3,p=[.18,.64,.18]))] if bulk_settings else (.18,.30)
        position=np.r_[xy,z+rng.uniform(*band)]
        if excluded_camera(position,entry.get('capture_exclusions',[])):reject('user_excluded_region');continue
        if not sphere_clear(mesh,position,.12) or camera_inside_solid(mesh,position) or not floor_visible_below(mesh,position,z):reject('camera_clearance');continue
        target=None
        if len(targets):
            distances=np.linalg.norm(targets[:,:2]-xy,axis=1);near=np.flatnonzero((distances>.8)&(distances<4.5))
            if len(near) and rng.random()<.8:target=targets[int(rng.choice(near))]
        yaw=math.atan2(*(target[:2]-xy)[::-1])+rng.uniform(-.18,.18) if target is not None else rng.uniform(-math.pi,math.pi)
        if not bulk_settings and any(np.linalg.norm(position-np.asarray(p['position_m']))<.45 and abs((math.degrees(yaw)-p['yaw_deg']+180)%360-180)<32 for p in poses):reject('similar_pose');continue
        forward=np.array([math.cos(yaw),math.sin(yaw),0.]);left=np.array([-math.sin(yaw),math.cos(yaw),0.])
        if any(not sphere_clear(mesh,position+side*.032075*left,.06) or camera_inside_solid(mesh,position+side*.032075*left) for side in [-1,1]):reject('eye_clearance');continue
        # 批采记录固定机位，前方的物体允许靠近，碰撞由机身和左右光心检查。
        if not bulk_settings and any(not sphere_clear(mesh,position+d*forward,.07) for d in [.12,.25,.4]):reject('near_occlusion');continue
        # 九条视线检查近墙占满画面；保留有地面/边界结构的空旷视角。
        directions=[]
        for vertical in [-.32,0.,.32]:
            for horizontal in [-.48,0.,.48]:
                horizontal_direction=math.cos(horizontal)*forward+math.sin(horizontal)*left
                directions.append(math.cos(vertical)*horizontal_direction+np.array([0.,0.,math.sin(vertical)]))
        hits,ray_ids,face_ids=mesh.ray.intersects_location(np.repeat(position[None],9,axis=0),np.asarray(directions),multiple_hits=False)
        if len(hits)<5:reject('insufficient_scene_geometry');continue
        if excluded_rays(position,hits,entry.get('capture_exclusions',[])):reject('view_into_user_excluded_region');continue
        distances=np.linalg.norm(hits-position,axis=1)
        center=np.flatnonzero(ray_ids==4)
        if not len(center) or distances[center[0]]<minimum_forward:reject('too_close_center');continue
        normals=mesh.face_normals[face_ids];reference=normals[center[0]]
        same_plane=(abs(normals@reference)>.985)&(abs((hits-hits[center[0]])@reference)<.03)
        if distances[center[0]]<1.0 and same_plane.sum()>=7:reject('near_plane_fills_view');continue
        if bulk_settings and not bulk_settings['register_pose'](position, math.degrees(yaw)):
            reject('similar_pose');continue
        poses.append({'position_m':position.tolist(),'height_above_support_m':float(position[2]-z),'yaw_deg':math.degrees(yaw),
                      'pitch_down_deg':float(rng.uniform(0,9)),'roll_deg':float(rng.uniform(-2,2)),
                      'lighting':{'id':'normal_audit','environment_gain':1.,'interior_gain':1.,'interior_color_gain':[1,1,1]},
                      'view_sampling_policy':'audit20_area_weighted_support_clearance_diversity_near_plane_check',
                      'preflight_center_distance_m':float(distances[center[0]])})
        if len(poses)==count:break
    if not bulk_settings:
        assert len(poses)>=20,f'Only {len(poses)} distinct viable poses; needs manual layout inspection'
    # 候选先均匀铺开，额外机位只在真实拒收后使用，采满20组即停止。
    for i,pose in enumerate(poses):
        gain=.85 if i%10==9 else 1.2 if i%5==3 else 1.
        pose['lighting'].update(id='mild_dim' if gain<1 else 'brighter_normal' if gain>1 else 'normal',environment_gain=gain,interior_gain=gain)
    return poses,{'candidate_count':len(poses),'attempts':attempts+1,'rejected_preflight':reasons,'support_height_m':ground}


# 原生Office的实例与地面标签单独准备；其他场景保持当前展示所用几何与材质。
def source_for(entry):
    if entry.get('audit_repaired_revision'):return Path(entry['audit_repaired_revision'])
    source=Path(entry['revision'])
    if entry['id']=='modern':
        floors=json.loads((ROOT/'config/scene_pool_v2/floor_status.json').read_text())
        variant=next(v for v in floors['variants'] if v['id']=='wood_floor');source=Path(variant['revision'])
    if entry['id']!='office':return source
    destination=ROOT/'assets/scene_library_v2/office_audit20_semantics_v1.usda'
    if destination.exists():return destination
    stage=Usd.Stage.CreateNew(str(destination));root=UsdGeom.Xform.Define(stage,'/Scene');stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().GetReferences().AddReference(os.path.relpath(source,destination.parent));UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
    while True:
        instances=[p for p in stage.Traverse() if p.IsInstance()]
        if not instances:break
        for prim in instances:prim.SetInstanceable(False)
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):continue
        bound=bounds.ComputeWorldBound(prim).ComputeAlignedRange();lo,hi=bound.GetMin(),bound.GetMax()
        is_floor=('floor' in str(prim.GetPath()).lower() or 'ground' in str(prim.GetPath()).lower()) and abs(hi[2])<.06 and abs(lo[2])<.06
        category='floor' if is_floor else 'obstacle'
        prim.CreateAttribute('stereo:surfaceClass',Sdf.ValueTypeNames.String).Set(category)
        prim.AddAppliedSchema('SemanticsAPI:Semantics')
        prim.CreateAttribute('semantic:Semantics:params:semanticType',Sdf.ValueTypeNames.String).Set('class')
        prim.CreateAttribute('semantic:Semantics:params:semanticData',Sdf.ValueTypeNames.String).Set(category)
    stage.GetRootLayer().Save();return destination


# 原办公室已知局部过暗；在实际房顶下按区域布固定灯，不使用相机随动补光。
def office_area_lighting(source,poses):
    destination=ROOT/'assets/scene_library_v2/office_audit20_lighting_v1.usda'
    if destination.exists():return destination
    mesh,*_=load_geometry(source);stage=Usd.Stage.CreateNew(str(destination));root=UsdGeom.Xform.Define(stage,'/Scene');stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().GetReferences().AddReference(os.path.relpath(source,destination.parent));UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z')
    fixtures=[]
    for pose in poses[:20]:
        origin=np.asarray(pose['position_m']);hits,_,_=mesh.ray.intersects_location(origin[None],np.array([[0.,0.,1.]]),multiple_hits=True)
        heights=sorted(float(p[2]) for p in hits if origin[2]+1.7<p[2]<origin[2]+4.)
        if not heights:continue
        position=np.r_[origin[:2],heights[0]-.12]
        if any(np.linalg.norm(position-np.asarray(p))<1.8 for p in fixtures):continue
        ceiling_panel(stage,'AuditArea'+str(len(fixtures)),tuple(position),14000.);fixtures.append(position.tolist())
    stage.GetRootLayer().Save();destination.with_suffix('.json').write_text(json.dumps({'fixed_ceiling_fixtures_m':fixtures,'intensity':14000.},indent=2));return destination


# 每场景独立Kit进程，避免跨源场景材质缓存相互影响；保存完整原始标注。
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--keys',nargs='*');args=parser.parse_args()
    CONFIG.mkdir(exist_ok=True,parents=True)
    snapshot=CONFIG/'source_catalog.json'
    if not snapshot.exists():snapshot.write_bytes((ROOT/'scene_library/catalog.json').read_bytes())
    catalog=json.loads(snapshot.read_text())
    state=json.loads(STATUS.read_text()) if STATUS.exists() else {'state':'collecting','target_per_scene':20,'target_total':340,'scenes':[], 'bulk_capture_started':False}
    if not state['scenes']:
        state['scenes']=[{'id':e['id'],'state':'pending','samples':0,'target':20,'output':str(ROOT/'data/audit20_v1'/e['id'])} for e in catalog['scenes']]
    save(state)
    for index,entry in enumerate(catalog['scenes']):
        if args.keys and entry['id'] not in args.keys:continue
        progress=next(s for s in state['scenes'] if s['id']==entry['id'])
        if progress.get('state')=='blocked_geometry':continue
        if progress.get('samples')==20:continue
        try:
            progress.pop('error',None)
            progress.update(state='planning',started_unix_s=time.time());save(state)
            source=source_for(entry);poses,report=candidate_poses(source,entry,2026120900+index)
            if entry['id']=='office' and not entry.get('audit_repaired_revision'):source=office_area_lighting(source,poses)
            posefile=CONFIG/(entry['id']+'_poses.json');posefile.write_text(json.dumps({'poses':poses},ensure_ascii=False,indent=2))
            progress.update(revision=str(source),preflight=report,state='rendering');save(state)
            log=ROOT/'logs'/('audit20_'+entry['id']+'.log');progress['log']=str(log)
            command=['bash','run.sh','--environment-usd',str(source),'--pose-manifest',str(posefile),'--output',progress['output'],
                     '--scene-id',str(86000+index),'--width','640','--renderer','PathTracing','--samples-per-pixel','128',
                     '--max-bounces','12','--denoiser','--preview-every','0','--save-rejected-previews','--max-saved-samples','20','--reject-lower-void']
            output=Path(progress['output'])
            if (output/'run.json').exists():command.append('--resume')
            with log.open('a') as stream:result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            samples=len(list(output.glob('s*_p*/metadata.json')));rejects=output/'rejected_poses.json'
            progress.update(samples=samples,rejected_count=len(json.loads(rejects.read_text())) if rejects.exists() else 0,
                            state='awaiting_review' if samples==20 and result.returncode==0 else 'needs_work',capture_exit_code=result.returncode)
            if samples:
                validation=subprocess.run(['/root/miniconda3/bin/python','scripts/validate_dataset.py',str(output)],cwd=ROOT,capture_output=True,text=True)
                progress['schema_integrity_passed']=validation.returncode==0
                if validation.returncode:progress.update(state='needs_work',validation_error=validation.stderr[-1500:])
            progress['finished_unix_s']=time.time()
        except Exception as error:progress.update(state='needs_work',error=str(error))
        save(state);export_preview(state);print('AUDIT20_SCENE',progress,flush=True)
    state['state']='collection_finished';save(state);export_preview(state)
    print('AUDIT20_FINISHED',sum(s.get('samples',0) for s in state['scenes']),flush=True)


if __name__=='__main__':main()
