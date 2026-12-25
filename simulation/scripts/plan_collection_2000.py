"""Deterministic three-family collection planner with conservative geometry checks.

Run outside Kit with usd-core, trimesh, rtree, scipy and numpy. Fixed geometry is
checked against full visible mesh triangles. New objects use conservative OBB
clearance and ground support; no physics settling or robot navigation is claimed.
"""
import os,json,math,hashlib,sys,time
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation
import trimesh
from pxr import Usd,UsdGeom

ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
BATCH='three_rooms_2000_v1';OUT=ROOT/'config'/BATCH;OUT.mkdir(parents=True,exist_ok=True)
LIB=json.loads((ROOT/'config/editor_library.json').read_text())
ASSETS={a['id']:a for a in LIB['assets']}
SCENES=[
 {'id':'modern','environment':'assets/open_livingroom/living_room_daylight.usdc','quotas':[9,12,8,1]},
 {'id':'dining','environment':'assets/furnished_interiors/dining-room/scene_lit.usdc','quotas':[10,14,9,2]},
 {'id':'white','environment':'assets/furnished_interiors/living-room-2/scene_daylight.usdc','quotas':[11,14,8,2]}]
STRATA=['original','light_additions','local_clutter','hard_clutter'];NUMBERS=[(0,0),(1,3),(4,6),(7,10)]
LIGHTS=[{'id':'A','environment_gain':1.,'interior_gain':1.,'interior_color_gain':[1.,1.,1.]},
 {'id':'B','environment_gain':.55,'interior_gain':1.5,'interior_color_gain':[1.,.93,.82]}]
STEP=.075

def save(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def load_geometry(file, *, face_groups=None, query_bounds=None):
    stage=Usd.Stage.Open(str(file));chunks=[];ground=[];bounds=[];rug=[];targets=[];solids=[];camera_boxes=[]
    groups = []
    for p in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
        name=str(p.GetPath());lowname=name.lower()
        if p.IsA(UsdGeom.BasisCurves):
            b=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(p).ComputeAlignedRange()
            if 'rug' in lowname:rug.append((np.array(b.GetMin()),np.array(b.GetMax())))
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility()=='invisible':continue
        if p.HasAttribute('stereo:backgroundGeometry') and p.GetAttribute('stereo:backgroundGeometry').Get():continue
        explicit_class=p.GetAttribute('stereo:surfaceClass').Get() if p.HasAttribute('stereo:surfaceClass') else None
        is_floor=explicit_class=='floor' if explicit_class else any(k in lowname for k in ['floor','carpet','/rug'])
        m=UsdGeom.Mesh(p);pts=np.array(m.GetPointsAttr().Get(),float)
        # 外部场景可能用无顶点Mesh作层级容器，只对实际有面的几何建立机位查询。
        if pts.ndim!=2 or not len(pts):continue
        matrix=np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        pts=(np.c_[pts,np.ones(len(pts))]@matrix)[:,:3]
        lo=pts.min(0);hi=pts.max(0)
        # 局部机位规划只保留与查询范围相交的网格，碰撞体仍用完整网格判断。
        if query_bounds is not None and not np.any(((hi >= query_bounds[:, 0]) & (lo <= query_bounds[:, 1])).all(1)):
            continue
        ids=np.array(m.GetFaceVertexIndicesAttr().Get(),int);start=0;tri=[]
        for n in m.GetFaceVertexCountsAttr().Get():
            tri.extend([[ids[start],ids[start+j],ids[start+j+1]] for j in range(1,n-1)]);start+=n
        if not tri:continue
        t=pts[np.array(tri)];chunks.append(t)
        if face_groups is not None:
            groups.append(np.full(len(t), face_groups(name), dtype=np.int32))
        # 沙发/软垫模型可能拓扑不闭合；相机不得落入它们的体积包围盒。
        # 仅用于机位预检，不改几何，也不用包围盒生成训练标签。
        if any(k in lowname for k in ['sofaleather','cushion','/sofa_']):
            camera_boxes.append((lo-.01,hi+.01,name))
        if not is_floor and 'walls' not in lowname:
            solid=trimesh.Trimesh(vertices=pts,faces=np.array(tri),process=True)
            if solid.is_watertight:solids.append(solid)
        if is_floor:ground.append(t);bounds.append((lo,hi))
        elif lo[2]<.6 and hi[2]>.03 and hi[2]<2.5:
            targets.append([(lo[0]+hi[0])/2,(lo[1]+hi[1])/2,min(max((lo[2]+hi[2])/2,.06),.35)])
    def mesh(tri):return trimesh.Trimesh(vertices=tri.reshape(-1,3),faces=np.arange(tri.size//3).reshape(-1,3),process=False)
    full=mesh(np.concatenate(chunks));full.camera_solids=solids;full.camera_exclusion_boxes=camera_boxes
    if face_groups is not None:
        full.capture_face_groups = np.concatenate(groups)
    floor=mesh(np.concatenate(ground));lo=np.min([b[0] for b in bounds],0);hi=np.max([b[1] for b in bounds],0)
    return full,floor,lo,hi,rug,targets

def camera_inside_solid(mesh,point):
    for lo,hi,_ in getattr(mesh,'camera_exclusion_boxes',[]):
        if np.all(point>=lo) and np.all(point<=hi):return True
    for solid in getattr(mesh,'camera_solids',[]):
        if np.all(point>=solid.bounds[0]) and np.all(point<=solid.bounds[1]) and bool(solid.contains(np.asarray(point)[None])[0]):return True
    return False

def support(floor,xy,rugs):
    xy=np.atleast_2d(xy);orig=np.c_[xy,np.full(len(xy),3.5)];dirs=np.tile([0,0,-1.],(len(xy),1))
    loc,index,_=floor.ray.intersects_location(orig,dirs,multiple_hits=True);z=np.full(len(xy),np.nan)
    for i,p in zip(index,loc):z[i]=p[2] if not np.isfinite(z[i]) else max(z[i],p[2])
    for lo,hi in rugs:
        mask=np.all(xy>=lo[:2],1)&np.all(xy<=hi[:2],1)&np.isfinite(z)
        z[mask]=np.maximum(z[mask],hi[2]+.0015)
    return z

def triangle_box_clear(mesh,center,half,yaw):
    angle=np.deg2rad(yaw);rot=np.array([[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1.]])
    extent=np.abs(rot)@half;ids=list(mesh.triangles_tree.intersection(np.r_[center-extent,center+extent]))
    if not ids:return True
    t=(mesh.triangles[ids]-center)@rot
    separated=np.any((t.min(1)>half+1e-8)|(t.max(1)<-half-1e-8),axis=1)
    edges=[t[:,1]-t[:,0],t[:,2]-t[:,1],t[:,0]-t[:,2]]
    axes=[np.cross(edges[0],edges[1])]+[np.cross(e,axis) for e in edges for axis in np.eye(3)]
    for a in axes:
        projection=np.einsum('nij,nj->ni',t,a);radius=np.abs(a)@half
        separated|=(projection.min(1)>radius+1e-8)|(projection.max(1)<-radius-1e-8)
    return bool(separated.all())

def sphere_clear(mesh,p,r):
    ids=list(mesh.triangles_tree.intersection(np.r_[p-r,p+r]))
    if not ids:return True
    t=mesh.triangles[ids];closest=trimesh.triangles.closest_point(t,np.tile(p,(len(t),1)))
    return bool(np.linalg.norm(closest-p,axis=1).min()>=r)

def floor_visible_below(mesh,p,floor_z):
    loc,_,_=mesh.ray.intersects_location(np.array([p]),np.array([[0.,0.,-1.]]),multiple_hits=True)
    if not len(loc):return False
    top=loc[loc[:,2]<=p[2]+1e-7,2]
    return bool(len(top) and top.max()<=floor_z+.045)

def plan_scene(scene,scene_index):
    started=time.time();rng=np.random.default_rng(2026120600+scene_index)
    mesh,floor,lo,hi,rugs,furniture_targets=load_geometry(ROOT/scene['environment'])
    xs=np.arange(lo[0]+.10,hi[0]-.10,STEP);ys=np.arange(lo[1]+.10,hi[1]-.10,STEP)
    xx,yy=np.meshgrid(xs,ys,indexing='ij');xy=np.c_[xx.ravel(),yy.ravel()];zs=support(floor,xy,rugs);valid=np.isfinite(zs)
    # Ray below 1.15 m measures actual low furniture occupancy, including tabletops.
    loc,ix,_=mesh.ray.intersects_location(np.c_[xy,np.full(len(xy),1.15)],np.tile([0.,0.,-1.],(len(xy),1)),multiple_hits=True)
    top=np.full(len(xy),-np.inf);np.maximum.at(top,ix,loc[:,2]);occupied=(top>zs+.045)|~valid
    gx,gy=np.mgrid[-10:11,-10:11];kernel=((gx*STEP)**2+(gy*STEP)**2<=.8**2).astype(float);kernel/=kernel.sum()
    density=ndimage.convolve(occupied.reshape(xx.shape).astype(float),kernel,mode='constant',cval=1.).ravel()
    # Eroded free map is a conservative 45 cm corridor proxy.
    base_free=valid.reshape(xx.shape)&~occupied.reshape(xx.shape)
    base_route=ndimage.binary_erosion(base_free,iterations=3);lab,n=ndimage.label(base_route)
    base_largest=int(np.bincount(lab.ravel())[1:].max()) if n else 0
    places=np.flatnonzero(valid&~occupied);camera_cells=np.flatnonzero(valid)
    if len(places)<10:raise RuntimeError('No legal free ground in '+scene['id'])
    weights=np.where(density[places]<.15,1.,np.where(density[places]<.35,.35,.05));weights/=weights.sum()
    labels=[]
    for stratum,count in zip(STRATA,scene['quotas']):labels.extend([stratum]*count)
    # Interleave strata, starting with original and a light-added audit layout.
    order=[labels.pop(labels.index('original')),labels.pop(labels.index('light_additions'))]
    rng.shuffle(labels);order+=labels
    units=[]
    for unit_index,stratum in enumerate(order):
        local=np.random.default_rng(900000+scene_index*10000+unit_index)
        layout_id=f'{scene["id"]}_{unit_index:03d}_{stratum}';unitdir=OUT/layout_id;unitdir.mkdir(exist_ok=True)
        recipe={'description':'Density-weighted ground obstacles; conservative mesh/OBB support and clearance checked',
          'anchor_world_m':[0,0,0],'forward_yaw_deg':0,'objects':[]};boxes=[];objects=[]
        nmin,nmax=NUMBERS[STRATA.index(stratum)];wanted=int(local.integers(nmin,nmax+1))
        for number in range(wanted):
            placed=False
            for attempt in range(600):
                aid=str(local.choice(['box','box-alt','book-open','book','bottle','bottle-b','plastic-cup','cloth','cable'],p=[.16,.13,.13,.08,.11,.09,.10,.13,.07]))
                scale=float(local.uniform(.9,1.1));yaw=float(local.uniform(0,360))
                dims=np.array([.42,.30,.042]) if aid=='cloth' else np.array([.76,1.30,.008]) if aid=='cable' else np.array(ASSETS[aid]['dimensions_m'])
                dims*=scale;cell=int(local.choice(places,p=weights));point=xy[cell].copy()+local.uniform(-STEP/3,STEP/3,2)
                if density[cell]>=.35:continue
                if sum(np.linalg.norm(point-b['position'][:2])<.8 for b in boxes)>=(3 if density[cell]<.15 else 1):continue
                radius=float(np.linalg.norm(dims[:2])/2)
                if any(np.linalg.norm(point-b['position'][:2])<radius+b['radius']+.035 for b in boxes):continue
                angle=np.deg2rad(yaw);r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
                corners=np.array([[0,0],[-.5,-.5],[-.5,.5],[.5,-.5],[.5,.5]])*dims[:2];corners=corners@r.T+point
                ground=support(floor,corners,rugs)
                if not np.isfinite(ground).all() or np.ptp(ground)>.006:continue
                bottom=float(ground.max()+.002);p=np.r_[point,bottom]
                half=dims/2;center=p+np.array([0,0,half[2]])
                if not triangle_box_clear(mesh,center,half,yaw):continue
                occupied_next=occupied.reshape(xx.shape).copy()
                for b in boxes+[{'position':p,'radius':radius}]:occupied_next|=((xx-b['position'][0])**2+(yy-b['position'][1])**2)<b['radius']**2
                route=ndimage.binary_erosion(valid.reshape(xx.shape)&~occupied_next,iterations=3);lab,n=ndimage.label(route)
                if base_largest and (not n or np.bincount(lab.ravel())[1:].max()<.70*base_largest):continue
                record={'name':f'added_{number:02d}','kind':'asset','asset':str((ROOT/ASSETS[aid]['asset'].replace('../','',1)).resolve()) if aid not in ['cloth','cable'] else '',
                  'semantic_kind':aid,'local_bottom_center_m':p.tolist(),'yaw_deg':yaw,'uniform_scale':scale}
                if aid=='cloth':record={'name':record['name'],'kind':'cloth','local_center_m':p.tolist(),'size_m':dims[:2].tolist(),'height_scale':scale,'yaw_deg':yaw,'color':[.04,.07,.09],'roughness':.95}
                if aid=='cable':
                    points=np.array([[.8,-.65],[.92,-.49],[1.06,-.36],[1.12,-.2],[1.1,.03],[1.2,.16],[1.4,.13],[1.52,.02],[1.48,-.13],[1.32,-.12],[1.26,.04],[1.38,.26],[1.56,.34]])
                    points[:,0]-=1.18;points=points*scale@r.T+point
                    record={'name':record['name'],'kind':'cable','diameter_m':.008*scale,'local_points_m':np.c_[points,np.full(len(points),bottom+.004*scale)].tolist(),'color':[.015,.018,.02],'roughness':.65}
                recipe['objects'].append(record);boxes.append({'position':p,'radius':radius,'half':half,'center':center,'yaw':yaw})
                objects.append({'asset_id':aid,'position_m':p.tolist(),'dimensions_m':dims.tolist(),'yaw_deg':yaw,'scale':scale,'local_density':float(density[cell]),'placement_checks':'full-scene triangle vs OBB clear; five support samples; conservative new-object disk separation; corridor proxy'})
                placed=True;break
            if not placed:print('REDUCED_OBJECT_COUNT',layout_id,number,wanted,flush=True);break
        if stratum!='original' and not boxes:raise RuntimeError('No new obstacle accepted: '+layout_id)
        recipefile=unitdir/'scene_edits.json';save(recipefile,recipe)
        poses=[];posechecks=[]
        for pi in range(10):
            accepted=False
            for attempt in range(1000):
                targets=[b['position']+np.array([0,0,min(.20,b['half'][2])]) for b in boxes] if boxes and pi%5!=4 else furniture_targets
                target=np.array(targets[int(local.integers(len(targets)))])
                bin_index=int(local.choice(4,p=[.15,.30,.35,.20]));distance=float(local.uniform(*[(.25,.5),(.5,1),(1,2),(2,3)][bin_index]))
                angle=float(local.uniform(-np.pi,np.pi));point=target[:2]+distance*np.array([np.cos(angle),np.sin(angle)])
                if np.any(point<lo[:2]+.12) or np.any(point>hi[:2]-.12):continue
                g=support(floor,point,rugs)[0]
                if not np.isfinite(g):continue
                height=float(local.uniform(*([.18,.25] if pi<6 else [.12,.18] if pi<8 else [.25,.35])))
                position=np.r_[point,g+height]
                if camera_inside_solid(mesh,position) or not sphere_clear(mesh,position,.08) or not floor_visible_below(mesh,position,g):continue
                if any(np.linalg.norm(position[:2]-b['position'][:2])<b['radius']+.18 and position[2]<b['position'][2]+2*b['half'][2]+.08 for b in boxes):continue
                if any(np.linalg.norm(position[:2]-np.array(p['position_m'])[:2])<.10 for p in poses):continue
                yaw=math.degrees(math.atan2(target[1]-point[1],target[0]-point[0]))+float(local.uniform(-20,20))
                pitch=float(local.uniform(-2,3) if pi<5 else local.uniform(3,10) if pi<9 else local.choice([-1,1])*local.uniform(2,5))
                roll=float(local.uniform(-2,2) if pi<9 else local.uniform(-4,4))
                # Verify a short segment toward the intended region. This is not a full navigation path.
                forward=np.array([math.cos(math.radians(yaw)),math.sin(math.radians(yaw)),0])
                if not all(sphere_clear(mesh,position+forward*t,.08) for t in [0,.04,.08]):continue
                pose={'position_m':position.tolist(),'height_above_support_m':height,'yaw_deg':yaw,'pitch_down_deg':pitch,'roll_deg':roll,
                  'target_world_m':target.tolist(),'candidate_target_distance_m':distance,'candidate_distance_bin':bin_index,'view_group':pi//3,
                  'visibility_quota_status':'candidate geometry; actual visible depth distribution audited after rendering'}
                poses.append(pose);posechecks.append({'camera_radius_m':.08,'downward_support_visible':True,'short_forward_segment_m':.08})
                accepted=True;break
            if not accepted:raise RuntimeError('Could not find camera pose '+layout_id+' '+str(pi))
        manifest={'batch_id':BATCH,'scene_family':scene['id'],'layout_id':layout_id,'stratum':stratum,'split':'train','added_object_count':len(boxes),
          'environment_usd':scene['environment'],'scene_edits':str(recipefile),'requested_object_count':wanted,'objects':objects,'placement_preflight':posechecks,
          'poses':[{**pose,'lighting':lighting,'source_pose_index':pi} for lighting in LIGHTS for pi,pose in enumerate(poses)],
          'limits':'Static conservative placement; no physics settling; no robot-body or full trajectory planning. Distance bins are camera-to-target proposals pending pixel visibility audit.'}
        save(unitdir/'poses.json',manifest)
        unit={'layout_id':layout_id,'family':scene['id'],'stratum':stratum,'poses':str(unitdir/'poses.json'),'scene_edits':str(recipefile),
          'environment_usd':scene['environment'],'scene_id':20000+scene_index*1000+unit_index,'pairs':20,'added_object_count':len(boxes),'split':'train'}
        units.append(unit);print('PLANNED',layout_id,len(boxes),flush=True)
    random_units=[u for u in units if u['stratum']!='original'];holdout={'modern':2,'dining':3,'white':2}[scene['id']]
    permutation=rng.permutation(len(random_units))
    for split,indices in [('validation',permutation[:holdout]),('test',permutation[holdout:2*holdout])]:
        for j in indices:random_units[int(j)]['split']=split
    for u in units:
        path=Path(u['poses']);m=json.loads(path.read_text());m['split']=u['split'];save(path,m)
    print('SCENE_PLANNED',scene['id'],len(units),round(time.time()-started,1),'seconds',flush=True)
    return units

if __name__=="__main__":
    allunits=[]
    for i,scene in enumerate(SCENES):allunits.extend(plan_scene(scene,i))
    # An original plus one added layout per family is validated before the remaining queue.
    audit=[u for scene in SCENES for u in allunits if u['family']==scene['id']][:0]
    for scene in SCENES:
        for stratum in ['original','light_additions']:
            audit.append(next(u for u in allunits if u['family']==scene['id'] and u['stratum']==stratum and u['split']=='train'))
    order=audit+[u for u in allunits if u not in audit]
    plan={'batch_id':BATCH,'expected_pairs':2000,'image_size':[1280,720],'samples_per_pixel':256,'original_fraction':.30,
     'scene_pairs':{s['id']:sum(u['pairs'] for u in allunits if u['family']==s['id']) for s in SCENES},
     'stratum_pairs':{s:sum(u['pairs'] for u in allunits if u['stratum']==s) for s in STRATA},
     'audit_layouts':[u['layout_id'] for u in audit],'units':order,
     'depth_limits_m':[.01,100.],'schema_notes':'Full raw axial depth; 3x3m occupancy derivative; original units are pose blocks in shared geometry, not independent layouts.',
     'created_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    assert sum(u['pairs'] for u in order)==2000
    save(OUT/'batch_plan.json',plan);print('BATCH_PLAN_COMPLETE',len(order),'units',flush=True)
