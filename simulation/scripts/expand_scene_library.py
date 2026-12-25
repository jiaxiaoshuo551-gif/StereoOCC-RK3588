"""导入独立候选房间并制作真实低机位展示；按场景落盘失败，禁止冒充已验收。"""
import json
import math
import os
from collections import Counter
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'cache/asset_tools'))
from pxr import Usd,UsdGeom,UsdShade,UsdLux,Gf,Sdf
from plan_collection_2000 import load_geometry,support,sphere_clear,camera_inside_solid,floor_visible_below
from refine_scene_surfaces import ceiling_panel

STATUS=ROOT/'config/scene_pool_v2/expansion_status.json'


# 原子保存实际状态，单个候选失败后继续其他独立场景。
def save(state):
    temp=STATUS.with_suffix('.tmp');temp.write_text(json.dumps(state,ensure_ascii=False,indent=2));temp.replace(STATUS)


# 在源相机附近和真实地板上选点，偏向看家具；两光心和近场射线检查一起做。
def low_poses(scene,seed,preferred_xy=None,count=4,floor_height=None,excluded=(),production=False,
              bulk_settings=None):
    mesh,floor,lo,hi,rugs,targets=bulk_settings['geometry'] if bulk_settings else load_geometry(scene)
    rng=np.random.default_rng(seed);triangles=floor.triangles
    normals=floor.face_normals
    flat_mask=abs(normals[:,2])>.9
    if floor_height is not None:
        offset=triangles.mean(1)[:,2]-floor_height
        flat_mask &= ((offset>=-.06)&(offset<=.18)) if production else (abs(offset)<.04)
    flat=np.where(flat_mask)[0]
    assert len(flat),'No near-horizontal floor faces'
    if floor_height is not None:
        # 已指定地面层时，支撑射线也只查询该层，不能被名称含floor的天花板截住。
        floor=floor.submesh([flat],append=True)
        triangles=floor.triangles;flat=np.arange(len(triangles))
    # 批采按实际承托面积抽样，避免细分三角面较多的一小块地面占满候选。
    probabilities=(floor.area_faces[flat]/floor.area_faces[flat].sum()) if production else None
    chosen=[];checks=0;rejected=Counter()
    for attempt in range(bulk_settings['attempts'] if bulk_settings else 2500):
        if preferred_xy is not None and attempt<80:
            xy=np.array(preferred_xy)+rng.uniform(-1.,1.,2)
        else:
            triangle=triangles[int(rng.choice(flat,p=probabilities))]
            weights=rng.dirichlet([1,1,1] if bulk_settings else [2,2,2]);xy=(triangle*weights[:,None]).sum(0)[:2]
        ground=support(floor,xy,rugs)[0]
        if not np.isfinite(ground):
            rejected['no_support']+=1
            continue
        if floor_height is not None and not production and abs(ground-floor_height)>.06:
            rejected['support_height']+=1
            continue
        heights=bulk_settings['height_bands'] if bulk_settings else [(.18,.28)]
        band=heights[int(rng.choice(3,p=[.18,.64,.18]))] if bulk_settings else heights[0]
        position=np.r_[xy,ground+float(rng.uniform(*band))]
        if camera_inside_solid(mesh,position) or not sphere_clear(mesh,position,.12) or not floor_visible_below(mesh,position,ground):
            rejected['camera_clearance']+=1
            continue
        target=np.array(targets[int(rng.integers(len(targets)))]) if targets else np.r_[(lo[:2]+hi[:2])/2,ground+.2]
        delta=target[:2]-xy
        if production and (np.linalg.norm(delta)<.6 or rng.random()<.5):
            yaw=float(rng.uniform(-math.pi,math.pi))
            target=None
        else:
            if np.linalg.norm(delta)<.6:
                rejected['target_too_close']+=1
                continue
            yaw=math.atan2(delta[1],delta[0])+rng.uniform(-.25,.25)
        direction=np.array([math.cos(yaw),math.sin(yaw),0])
        lateral=np.array([-math.sin(yaw),math.cos(yaw),0])
        if any(not sphere_clear(mesh,position+side*.032075*lateral,.06) or camera_inside_solid(mesh,position+side*.032075*lateral) for side in [-1,1]):
            rejected['eye_clearance']+=1
            continue
        if not bulk_settings and any(not sphere_clear(mesh,position+distance*direction,.07) for distance in [.12,.25,.4]):
            rejected['forward_clearance']+=1
            continue
        ray_directions=np.array([direction,math.cos(.35)*direction+math.sin(.35)*lateral,math.cos(.35)*direction-math.sin(.35)*lateral])
        hits,index,_=mesh.ray.intersects_location(np.repeat(position[None],3,axis=0),ray_directions,multiple_hits=False)
        checks+=1
        distances=np.linalg.norm(hits-position,axis=1)
        # 批采允许中央视线命中近处家具，同时要求存在侧向结构。
        if production:
            minimum_forward = bulk_settings['minimum_forward_clearance_m'] if bulk_settings else .35
            bad_view=len(hits)<2 or not np.any((index==0)&(distances>=minimum_forward))
        else:
            bad_view=len(hits)<3 or np.any(distances<.5)
        if bad_view:
            rejected['front_view']+=1
            continue
        if bulk_settings:
            if not bulk_settings['register_pose'](position, math.degrees(yaw)):
                rejected['similar_pose']+=1
                continue
        elif any(np.linalg.norm(position-np.array(p['position_m']))<.5 and abs((math.degrees(yaw)-p['yaw_deg']+180)%360-180)<35 for p in (*excluded,*chosen)):
            rejected['similar_pose']+=1
            continue
        pose={'position_m':position.tolist(),'height_above_support_m':float(position[2]-ground),
                       'yaw_deg':math.degrees(yaw),'pitch_down_deg':float(rng.uniform(0,7)), 'roll_deg':float(rng.uniform(-1.5,1.5)),
                       'lighting':{'id':'normal_source_adaptation','environment_gain':1.,'interior_gain':1.,'interior_color_gain':[1,1,1]},
                       'view_sampling_policy':'production_support_area_v1' if production else 'source_floor_geometry_preflight_v1'}
        if target is not None:
            pose['target_world_m']=target.tolist()
        chosen.append(pose)
        if len(chosen)==count:break
    if not bulk_settings:
        assert len(chosen)>=2,f'Only {len(chosen)} viable preview poses; scene needs manual layout'
    return chosen,{'floor_bounds_m':[lo.tolist(),hi.tolist()],'candidate_ray_checks':checks,'actual_poses':len(chosen),
                   'attempts':attempt+1,'rejected_preflight':dict(rejected)}


# 独立房间源包转换，尺度来自源几何审查，保留原始许可和近似转换警告。
def convert_source(item,index):
    name=item['id'];folder=ROOT/'assets/scene_pool_v2'/name
    manifest=folder/'source_manifest.json';record=json.loads(manifest.read_text())
    xml=next((folder/'source').rglob('scene_v3.xml'));source=xml.parent
    dest=folder/'scene.usdc'
    scales={'bathroom2':.1,'staircase2':.35}
    floors={'bathroom':-.001,'bedroom':0.,'kitchen':-.0209,'living-room':0.,'staircase2':0.,'bathroom2':.11,'house':-1.155}
    env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'cache/asset_tools')
    if not dest.exists():
        command=[sys.executable,'scripts/convert_open_livingroom.py',str(source),'--output',str(dest),
                 '--source-manifest',str(manifest),'--scene-scale',str(scales.get(name,1.)),
                 '--source-floor-height',str(floors[name]),'--window-light','0','--light-gain','180','--environment-gain','850']
        result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True)
        if result.returncode:raise RuntimeError(result.stderr[-1600:])
    conversion=json.loads((folder/'conversion_manifest.json').read_text())
    poses,geometry=low_poses(dest,2026120710+index,conversion['source_camera_position_m'][:2])
    # 只为没有环境光的封闭房间添加固定天花灯具；不随相机移动，不修改成像曝光。
    stage=Usd.Stage.Open(str(dest));has_dome=any(p.IsA(UsdLux.DomeLight) for p in stage.Traverse())
    revision=ROOT/'assets/scene_library_v2'/('pool_'+name+'_preview_v1.usda')
    if not revision.exists():
        s=Usd.Stage.CreateNew(str(revision));root=UsdGeom.Xform.Define(s,'/Scene');root.GetPrim().GetReferences().AddReference(os.path.relpath(dest,revision.parent));s.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageMetersPerUnit(s,1.);UsdGeom.SetStageUpAxis(s,'Z')
        if not has_dome:
            bound=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
            top=float(bound.GetMax()[2]);z=min(top-.12,poses[0]['position_m'][2]+2.5)
            center=np.mean([p['position_m'][:2] for p in poses],axis=0)
            for j,xy in enumerate([center, np.array(poses[0]['position_m'][:2])]):ceiling_panel(s,'Ceiling'+str(j),(float(xy[0]),float(xy[1]),z),6500.)
        s.GetRootLayer().Save()
    return revision,poses,{'conversion':conversion,'geometry_preflight':geometry,'source_record':record,
                           'lighting':'source-light adaptation; fixed ceiling fixtures if no dome','source_scale':scales.get(name,1.)}


# 实际渲染RGB/深度/语义/体素后才列入展示，保留拒收和不足的机位记录。
def render(entry,scene,poses,sid):
    config=ROOT/'config/scene_pool_v2';posefile=config/(entry['id']+'_expanded_views.json')
    posefile.write_text(json.dumps({'poses':poses},ensure_ascii=False,indent=2))
    output=ROOT/'data/scene_library_v2'/entry['id'];entry.update(output=str(output),revision=str(scene),state='rendering')
    log=ROOT/'logs'/('expansion_'+entry['id']+'.log');entry['log']=str(log)
    args=['bash','run.sh','--environment-usd',str(scene),'--pose-manifest',str(posefile),'--output',str(output),
          '--scene-id',str(sid),'--width','640','--renderer','PathTracing','--samples-per-pixel','128','--max-bounces','12','--denoiser','--preview-every','1','--save-rejected-previews']
    existing=list(output.glob('s*_p*/metadata.json'))
    if existing:
        entry.update(samples=len(existing),state='awaiting_review' if len(existing)==len(poses) else 'needs_work',accepted=False)
        return
    with log.open('w') as stream:result=subprocess.run(args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    count=len(list(output.glob('s*_p*/metadata.json')))
    entry.update(samples=count,state='awaiting_review' if result.returncode==0 and count==len(poses) else 'needs_work',accepted=False)


def main():
    catalog=json.loads((ROOT/'config/scene_pool_v2/catalog.json').read_text())
    state={'status':'expanding','scenes':[],'bulk_capture_started':False,'started_unix_s':time.time()};save(state)
    order=['bedroom','kitchen','bathroom','living-room','staircase2','bathroom2','house']
    for i,name in enumerate(order):
        item=next(r for r in catalog['new_candidates'] if r['id']==name)
        entry={'id':'pool-'+name,'title':item['title'],'state':'importing','accepted':False,'source_url':item['source_page'],'license_url':item['license_url'],'source_id':name}
        state['scenes'].append(entry);save(state)
        try:
            scene,poses,report=convert_source(item,i);entry['import_report']=report;save(state)
            render(entry,scene,poses,85000+i)
        except Exception as error:
            entry.update(state='needs_work',error=str(error),samples=0)
        save(state);print('EXPANDED_SCENE',entry['id'],entry['state'],entry.get('samples',0),flush=True)
    for i,(key,title,relative) in enumerate([('office','办公室 · 工位与走廊','assets/isaac45/Isaac/Environments/Office/office.usd'),('warehouse','仓库 · 货架与托盘','assets/isaac45/Isaac/Environments/Simple_Warehouse/warehouse.usd')]):
        entry={'id':key,'title':title,'state':'importing','accepted':False,
               'source_url':'https://docs.isaacsim.omniverse.nvidia.com/4.5.0/assets/usd_assets_environments.html'}
        state['scenes'].append(entry);save(state)
        try:
            scene=ROOT/relative;poses,report=low_poses(scene,2026120750+i)
            entry['import_report']={'geometry_preflight':report};save(state);render(entry,scene,poses,85100+i)
        except Exception as error:entry.update(state='needs_work',error=str(error),samples=0)
        save(state);print('EXPANDED_SCENE',key,entry['state'],entry.get('samples',0),flush=True)
    state['status']='display_generation_finished';save(state)
    subprocess.run([sys.executable,'scripts/export_scene_library.py'],cwd=ROOT,check=True)


if __name__=='__main__':main()
