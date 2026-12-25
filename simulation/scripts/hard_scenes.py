"""Procedural challenge prototypes, not a photorealistic asset collection.

Records semantic kind and material risks. Glass has an opaque companion pass
for geometric truth; its opacity appearance is a stress-test approximation,
not a validated physical model of refraction, glare or real stereo failure.
"""
import numpy as np
from pxr import UsdGeom, UsdShade, UsdLux, Sdf, Gf


def add_challenges(stage, rng, profile, material, box, semantics):
    objects, overrides = [], []
    prefix = '/World/Scene/Challenge'
    UsdGeom.Xform.Define(stage, prefix)

    def mark(geom, kind, risks=()):
        prim = geom.GetPrim()
        semantics(prim, 'obstacle')
        semantics(prim, kind, type_label='kind', suffix='Kind')
        objects.append({'prim':str(prim.GetPath()),'kind':kind,'risks':list(risks)})

    def mesh(name, vertices, triangles, mat, kind, risks=()):
        geom=UsdGeom.Mesh.Define(stage,prefix+'/'+name)
        geom.CreatePointsAttr([tuple(map(float,v)) for v in vertices])
        geom.CreateFaceVertexCountsAttr([3]*len(triangles))
        geom.CreateFaceVertexIndicesAttr(np.asarray(triangles).reshape(-1).tolist())
        geom.CreateSubdivisionSchemeAttr('none')
        geom.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
        mark(geom,kind,risks)
        return geom

    # Uniform white wall; do not add synthetic texture to make matching easy.
    wallmat=material(prefix+'/Materials/White',(.93,.93,.91),.9)
    geom=box(prefix+'/WhiteWall',(2.8,-1.15,.55),(.10,.8,1.1),wallmat)
    geom.AddRotateZOp().Set(float(rng.uniform(-18,18)))
    mark(geom,'white_wall',['weak_texture'])

    # Irregular low stones generated from a triangulated perturbed closed sphere.
    from scipy.spatial import ConvexHull
    for i in range(8):
        directions=rng.normal(size=(28,3))
        directions/=np.linalg.norm(directions,axis=1,keepdims=True)
        points=directions*rng.uniform(.7,1.2,(28,1))
        points*=rng.uniform([.03,.03,.02],[.13,.11,.07])
        points[:,2]-=points[:,2].min()
        points+=np.array([rng.uniform(.35,2.6),rng.uniform(-1.1,1.1),0.])
        hull=ConvexHull(points)
        mat=material(prefix+f'/Materials/Rock{i}',rng.uniform(.1,.6,3),rng.uniform(.5,1.))
        mesh(f'Rock{i}',points,hull.simplices,mat,'irregular_stone',['small_obstacle'])

    # Uneven cloth-like sheet: wrinkles, open surface, not a closed solid volume.
    vertices=[]
    for i in range(11):
        for j in range(9):
            x=.8+i*.022;y=-.65+j*.022
            z=.005+.012*(1+np.sin(i*1.3+j*.8)) + rng.uniform(0,.008)
            vertices.append([x,y,z])
    faces=[]
    for i in range(10):
        for j in range(8):
            a=i*9+j;faces.extend([[a,a+9,a+1],[a+1,a+9,a+10]])
    mat=material(prefix+'/Materials/Cloth',rng.uniform(.15,.8,3),.95)
    mesh('Cloth',vertices,faces,mat,'wrinkled_cloth',['thin_surface'])

    # Randomly rotated small objects rather than an aligned row of boxes.
    for i in range(5):
        dims=rng.uniform([.04,.03,.025],[.25,.12,.09])
        geom=box(prefix+f'/Debris{i}',(rng.uniform(.35,2.5),rng.uniform(-1.25,1.25),dims[2]/2),dims,
                 material(prefix+f'/Materials/Debris{i}',rng.uniform(.05,.8,3),rng.uniform(.15,.95)))
        geom.AddRotateZOp().Set(float(rng.uniform(-180,180)))
        mark(geom,'rotated_debris',['clutter'])

    # Orange ball with dark seams. Geometry is spherical, not a cube proxy.
    center=np.array([1.9,-.65,.12]);radius=.12
    ball=UsdGeom.Sphere.Define(stage,prefix+'/Ball')
    ball.CreateRadiusAttr(radius)
    ball.AddTranslateOp().Set(Gf.Vec3d(*center))
    ballmat=material(prefix+'/Materials/Ball',(.65,.21,.025),.8)
    UsdShade.MaterialBindingAPI.Apply(ball.GetPrim()).Bind(ballmat)
    mark(ball,'basketball',['curved_surface'])
    dark=material(prefix+'/Materials/Seam',(.025,.025,.025),.85)
    for plane in range(3):
        verts=[];tri=[]
        for n in range(96):
            angle=2*np.pi*n/96
            for offset in [-.008,.008]:
                p=np.array([np.cos(angle)*np.cos(offset),np.sin(angle)*np.cos(offset),np.sin(offset)])*(radius+.0003)
                if plane==1:p=p[[0,2,1]]
                if plane==2:p=p[[2,1,0]]
                verts.append(p+center)
        for n in range(96):
            a=2*n;b=2*((n+1)%96)
            tri.extend([[a,b,a+1],[a+1,b,b+1]])
        mesh(f'BallSeam{plane}',verts,tri,dark,'basketball',['curved_surface'])

    if profile=='clutter':
        # Hollow cup: outer wall, inner wall, rim, and bottom with thickness.
        mat=material(prefix+'/Materials/Glass',(.90,.97,1.),.04)
        shader=UsdShade.Shader.Get(stage,prefix+'/Materials/Glass/Surface')
        opacity=shader.CreateInput('opacity',Sdf.ValueTypeNames.Float)
        opacity.Set(.18)
        shader.CreateInput('ior',Sdf.ValueTypeNames.Float).Set(1.5)
        overrides.append((opacity,.18))
        verts=[];faces=[];n=64
        center=np.array([.95,.10,0.])
        for r,z in [(.045,0),(.045,.13),(.041,.13),(.041,.004)]:
            for i in range(n):
                a=2*np.pi*i/n;verts.append(center+np.array([r*np.cos(a),r*np.sin(a),z]))
        for ring0,ring1 in [(0,1),(1,2),(2,3),(3,0)]:
            for i in range(n):
                a=ring0*n+i;b=ring0*n+(i+1)%n;c=ring1*n+i;d=ring1*n+(i+1)%n
                faces.extend([[a,b,c],[b,d,c]])
        # Bottom disk remains, top is open.
        bottom=len(verts);verts.append(center+np.array([0,0,.002]))
        for i in range(n):faces.append([bottom,i,(i+1)%n])
        mesh('GlassCup',verts,faces,mat,'glass_cup',['transparent','appearance_geometry_mismatch'])
    else:
        # Outdoor prototype: broad grass patch, varied blades and sun direction.
        grassmat=material(prefix+'/Materials/Grass',(.10,.24,.035),.95)
        verts=[];faces=[]
        for i in range(700):
            x=rng.uniform(.8,2.8);y=rng.uniform(.5,1.4)
            height=rng.uniform(.035,.25);half=rng.uniform(.002,.007)
            yaw=rng.uniform(0,np.pi);dx=half*np.cos(yaw);dy=half*np.sin(yaw)
            a=len(verts)
            verts.extend([[x-dx,y-dy,.001],[x+dx,y+dy,.001],
                          [x+rng.uniform(-.04,.04),y+rng.uniform(-.04,.04),height]])
            faces.append([a,a+1,a+2])
        mesh('Grass',verts,faces,grassmat,'grass',['thin_surface','nonrigid_in_real','repetitive_texture'])
        sun=UsdLux.DistantLight.Define(stage,prefix+'/Sun')
        sun.CreateIntensityAttr(float(rng.uniform(1000,3500)))
        sun.CreateAngleAttr(.53)
        sun.AddRotateXYZOp().Set(Gf.Vec3f(float(rng.uniform(-70,-25)),0,float(rng.uniform(-180,180))))
        # Existing prototype walls are hidden; saved scene reflects this change.
        for name in ['BackWall','LeftWall','RightWall']:
            UsdGeom.Imageable(stage.GetPrimAtPath('/World/Scene/'+name)).MakeInvisible()

    return objects,overrides
