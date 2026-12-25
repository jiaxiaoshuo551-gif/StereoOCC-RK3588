"""用户指定不采集的空间区域，同时限制机位与实际可见视线。"""
import numpy as np


# 仅排除标记位置附近朝向问题表面的视角，保留同一区域的其他朝向。
def excluded_view(position, yaw_deg, views):
    for view in views:
        dx = position[0] - view['xy_m'][0]
        dy = position[1] - view['xy_m'][1]
        yaw_diff = (yaw_deg - view['yaw_deg'] + 180) % 360 - 180
        if dx * dx + dy * dy <= view['radius_m'] ** 2 and abs(yaw_diff) <= view['yaw_tolerance_deg']:
            return True
    return False


# 相机本身不能落在禁采区域的XY范围，边界含在区域内。
def excluded_camera(position, regions):
    point=np.asarray(position)
    return any(np.all(point[:2]>=np.asarray(r['minimum_m'])[:2]) and
               np.all(point[:2]<=np.asarray(r['maximum_m'])[:2]) for r in regions)


# 线段与包围盒相交：止于首个几何表面，避免误排被实体墙完全遮挡的区域。
def excluded_rays(origins, endpoints, regions):
    origins=np.broadcast_to(np.asarray(origins),np.asarray(endpoints).shape)
    delta=np.asarray(endpoints)-origins
    for region in regions:
        lo=np.asarray(region['minimum_m']);hi=np.asarray(region['maximum_m'])
        parallel=abs(delta)<1e-10;outside=parallel&((origins<lo)|(origins>hi))
        safe=np.where(parallel,1.,delta)
        t0=(lo-origins)/safe;t1=(hi-origins)/safe
        near=np.where(parallel,-np.inf,np.minimum(t0,t1)).max(1)
        far=np.where(parallel,np.inf,np.maximum(t0,t1)).min(1)
        if np.any((~outside.any(1))&(np.maximum(near,0)<=np.minimum(far,1))):return True
    return False


# 从保存的左右轴向深度反投影视线，检查已有样本是否看入禁采区。
def excluded_sample(meta, depth, regions):
    if excluded_camera(meta['collection']['pose']['position_m'],regions):return True
    k=np.asarray(meta['K_rectified'])
    for eye,transform in zip(['left','right'],meta['T_world_from_optical']):
        z=depth[eye+'_z_m'][::10,::10];v,u=np.indices(z.shape);u=u*10;v=v*10
        valid=np.isfinite(z)&(z>0);points=np.stack(((u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z),-1)[valid]
        t=np.asarray(transform);endpoints=points@t[:3,:3].T+t[:3,3]
        if excluded_rays(t[:3,3],endpoints,regions):return True
    return False
