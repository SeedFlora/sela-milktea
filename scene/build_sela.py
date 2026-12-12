"""Original Sela milk tea for the local Three.js viewer.
Blender 5.1: blender -b --factory-startup -P build_sela.py
Append -- --preview path.png to render a small CPU preview after export.
No downloaded textures, fonts or assets are needed.
"""
from pathlib import Path
from math import sin, cos, pi, exp, sqrt, atan2, radians
import random
import sys
import bpy
from mathutils import Matrix, Vector, Euler

ROOT = Path(__file__).resolve().parent
rng = random.Random(217)
tau = 2*pi
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'

def rgb(hexcode):
    def srgb(v):
        x = int(v,16)/255.
        return x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4
    return tuple(srgb(hexcode[i:i+2]) for i in (0,2,4))

def mat(name, hexcode, rough=.4, alpha=1., metallic=0., two_sided=False, vertex=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = (*rgb(hexcode),alpha)
    m.use_backface_culling = not two_sided
    nodes = m.node_tree.nodes
    p = nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = (*rgb(hexcode),1.)
    p.inputs['Metallic'].default_value = metallic
    p.inputs['Roughness'].default_value = rough
    p.inputs['Alpha'].default_value = alpha
    if alpha<1.:
        m.surface_render_method='BLENDED'
        m.use_transparency_overlap = False
    if vertex:
        vc = nodes.new('ShaderNodeVertexColor')
        vc.layer_name = 'Tint'
        m.node_tree.links.new(vc.outputs['Color'], p.inputs['Base Color'])
    return m

# Exterior is thin tinted PET. Alpha blending keeps the GLB usable without a
# transmission render target or screen-space refraction in the browser.
tea  = mat('01 Milk tea • vertex tint','FFFFFF',.39,vertex=True)
boba = mat('02 Tapioca • black sugar','23131A',.20)
boba2= mat('03 Tapioca • cocoa','351920',.226)
jelly= mat('04 Brown sugar jelly','71351B',.26)
drip = mat('05 Caramel ribbon','B7652B',.34)
lightdrip=mat('06 Toffee ribbon','DE9548',.32)
cream= mat('07 Cream foam','FADCA7',.43)
cup  = mat('08 PET • cup','FFF7EA',.145,.097)
lip  = mat('09 PET • edges','F3FAE9',.135,.45, .035)
lid  = mat('10 PET • dome','FAFFFA',.122,.165)
drop = mat('11 Condensation','FFFEF4',.1,.42)
ice1 = mat('12 Honey ice','FABE6C',.16,.80,.025,True)
ice2 = mat('13 Clear ice','FFE3A0',.18,.78,.015,True)
ice3 = mat('14 Amber ice','D58630',.18,.84,.015,True)
straw= mat('15 Straw • tea green','0F4637',.29)
tube = mat('16 Straw • inner wall','08231C',.54)
sleeve=mat('17 Natural paper','FFF0CF',.84)
edge=mat('18 Pressed paper edge','DCAA68',.57)
ink =mat('19 Sela • forest ink','104839',.54)
leaf=mat('20 Sela • sage ink','5D8347',.55)
glint=mat('21 Water highlights','FFFDF0',.22,.72)
milk=mat('22 Milk at the glass','E7A45C',.35,.155)
base=mat('23 Milk tea base','C97A39',.38)
stripe=mat('24 Glass reflection','FFFDF2',.25,.34)
rear=mat('25 Amber syrup lining','FFFFFF',.42,vertex=True)
batch={}

def add(m,vs,fs,cols=None):
    vertices,faces,colors = batch.setdefault(m,([],[],[]))
    k = len(vertices)
    vertices.extend(vs)
    faces.extend(tuple(i+k for i in f) for f in fs)
    if cols: colors.extend(cols)

def mesh_object(name,vs,fs,m,cols=()):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(vs,[],fs)
    mesh.materials.append(m)
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth=True
    if cols:
        att=mesh.color_attributes.new('Tint','FLOAT_COLOR','POINT')
        for i,c in enumerate(cols):
            att.data[i].color=(*c,1.)
        mesh.color_attributes.active_color=att
    ob=bpy.data.objects.new(name,mesh)
    scene.collection.objects.link(ob)
    return ob

def pt(a,r,z):
    return (sin(a)*r,-cos(a)*r,z)

def wall(z):
    return .718+.106*z

def lathe(m,profile,N=80,loop=False,color=None,M=None):
    vs=[]; fs=[]; cs=[]
    for j,(r,z) in enumerate(profile):
        for i in range(N):
            a=i*tau/N
            v=pt(a,r,z)
            vs.append(tuple(M@Vector(v)) if M is not None else v)
            if color: cs.append(color(a,z))
        if j:
            for i in range(N):
                u=(j-1)*N+i
                v=(j-1)*N+(i+1)%N
                fs.append((u,v,v+N,u+N))
    if loop:
        k=(len(profile)-1)*N
        fs.extend((k+i,k+(i+1)%N,(i+1)%N,i) for i in range(N))
    add(m,vs,fs,cs)

def ring(m,r,z,w,h=None,n=80,k=8,M=None):
    lathe(m,[(r+w*cos(tau*i/k),z+(h or w)*sin(tau*i/k)) for i in range(k)],n,True,M=M)

def sphere(m,center,scale,ax=0,n=12,steps=8):
    vs=[];fs=[]
    for j in range(1,steps):
        t=pi*(j/steps-.5)
        for i in range(n):
            phi=tau*i/n
            x,y,z=cos(t)*cos(phi)*scale[0],cos(t)*sin(phi)*scale[1],sin(t)*scale[2]
            vs.append((center[0]+cos(ax)*x-sin(ax)*y,center[1]+sin(ax)*x+cos(ax)*y,center[2]+z))
            if j>1:
                p=(j-2)*n+i
                q=(j-2)*n+(i+1)%n
                fs.append((p,q,q+n,p+n))
    b=len(vs)
    vs.extend([(center[0],center[1],center[2]-scale[2]),(center[0],center[1],center[2]+scale[2])])
    k=b-n
    for i in range(n):
        j=(i+1)%n
        fs.extend([(b,j,i),(b+1,k+i,k+j)])
    add(m,vs,fs)

def mix(a,b,t):
    return tuple(p+(q-p)*t for p,q in zip(a,b))

# The inner tea core is surrounded by a layer of milky, amber syrup.
# An opaque rear surface and bottom fill every view through the glass.
def radius(z):
    return wall(z)-.018-.135*max(0,min(1,(1.07-z)/.18))
stops=[(.02,'B06429'),(.11,'C7823C'),(.29,'EBAD61'),(.52,'F6C780'),(.80,'F2BA74'),(1.08,'EFAF67'),
       (1.83,'ECAF65'),(1.98,'CD8244'),(2.09,'E39A53'),(2.46,'EDB366'),
       (2.61,'F2C47F'),(2.70,'F9D399'),(2.78,'EDAA58'),(2.82,'F7BD69')]
stops=[(t,rgb(v)) for t,v in stops]
def tint(a,z):
    u=z+.039*sin(6*a+2.7*z)+.023*sin(13*a-3*z)
    u=max(stops[0][0],min(stops[-1][0],u))
    for (x,p),(y,q) in zip(stops,stops[1:]):
        if u<=y:
            fac=1.+.046*cos(7*a+4*z)+.026*sin(16*a+2*z)
            return tuple(min(1,v*fac) for v in mix(p,q,(u-x)/(y-x)))
    return stops[-1][1]
profile=[(.001,.055),(.46,.055),(.562,.06)]
profile+=[(radius(z),z) for z in (.078,.12,.18,.24,.3,.38,.45,.52,.59,.66,.73,.80,.86,.9,.93,.96,
                                    1.,1.16,1.7,1.91,1.96,2.0,2.05,2.12,2.19,2.26,2.34,2.41,2.48,2.55,2.59,2.62,2.66,2.695,2.716)]
profile.extend([(.976,2.72),(.961,2.718),(.88,2.707),(.54,2.707),(.001,2.707)])
lathe(tea,profile,92,color=tint)
liquid=[(.648,.047),(.683,.054),(.698,.065)]+[(wall(z)-.023,z) for z in (.10,.24,.43,.61,.79,.96,1.061)]
lathe(rear,liquid[::-1],100,color=tint)
lathe(milk,liquid,100)
lathe(base,[(.001,.041),(.634,.041),(.667,.046),(.69,.054),(.697,.064),(.69,.078),(.001,.078)],96)
ring(lip,.712,.081,.019,.018)
# A ridged base and rolled lip add the highlights that make a clear cup read
# against a pale background.
lathe(cup,[(.56,.034),(.665,.028),(.70,.035),(.718,.06),(.73,.112),(wall(2.80),2.80),(1.033,2.835)])
ring(lip,.682,.037,.036,.036)
ring(lip,.715,.092,.013,.012)
ring(lip,.732,.119,.007,.007)
ring(lip,1.025,2.827,.042,.036)
ring(lip,1.027,2.811,.037,.015)
lathe(lip,[(1.019,2.745),(1.035,2.739),(1.051,2.751),(1.057,2.772),(1.055,2.817),(1.042,2.846),(1.015,2.858),(.981,2.855)])
ring(lip,1.054,2.777,.011,.01)

# Syrup trails run inside the plastic. The curves use independently changing
# widths and rounded ends, with occasional pale swirls of cream.
def ribbon(m,a,top,length,width,bend,flow,direction=-1):
    vs=[]; fs=[]
    for j in range(25):
        t=j/24
        z=top+direction*length*t
        angle=a+bend*(sin(flow+1.8*t)-sin(flow))+sin(flow+5*t)*.026
        w=width*(.25+.88*(1-t)**3+.20*exp(-((t-.92)/.08)**2))*min(1.,sqrt(1.-t)*4)
        w=max(.0003,w)
        for i in range(3):
            rr=radius(z)+(.004 if i==1 else .0015)
            vs.append(pt(angle+(i-1)*w,rr,z))
        if j:
            for i in range(2):
                k=(j-1)*3+i
                f=(k,k+1,k+4,k+3)
                fs.append(f if direction>0 else f[::-1])
    add(m,vs,fs)
for i in range(17):
    a=i*tau/17+rng.uniform(-.14,.1)
    ribbon(rng.choice([drip,lightdrip,lightdrip]),a,2.697,rng.uniform(.24,.82),
           rng.uniform(.038,.192),rng.uniform(-.25,.3),rng.uniform(0,tau))
for i in range(13):
    ribbon(rng.choice([drip,lightdrip]),i*tau/13,.12,rng.uniform(.4,.90),rng.uniform(.08,.21),
           rng.uniform(-.27,.28),rng.uniform(0,tau),1)

# Shared sphere geometry keeps the GLB compact. The viewer animates the
# named pearl nodes as two batches of instances inside a tapered boundary.
def bead_mesh(material):
    sphere(material,(0.,0.,0.),(1.,1.,1.),0.,18,11)
    vs,fs,cs=batch.pop(material)
    ob=mesh_object(material.name,vs,fs,material)
    geometry=ob.data
    bpy.data.objects.remove(ob,do_unlink=True)
    return geometry
pearl_meshes=[bead_mesh(boba),bead_mesh(boba2)]
for row,(z,N,rad) in enumerate([(.213,16,.099),(.437,15,.105),(.676,12,.098)]):
    for i in range(N):
        a=(i+.49*(row%2))*tau/N+rng.uniform(-.012,.012)
        j=z+rng.uniform(-.011,.011) if row<2 else z+rng.uniform(-.015,.049)
        size=rad*rng.uniform(.90,1.015)
        deep=wall(j)-size-rng.uniform(.039,.056)
        ob=bpy.data.objects.new(f'Pearl-{row}-{i:02d}',pearl_meshes[int(rng.random()<.34)])
        ob.location=pt(a,deep,j)
        ob.scale=(size,size,size)
        scene.collection.objects.link(ob)

# Softbox reflections stay inside the actual profile. A view-dependent edge
# light in the viewer complements these strips as the cup turns.
for phase,half in [(-1.234,.042),(-1.104,.011),(.94,.017),(1.20,.026)]:
    for low,high in [(.122,.94),(1.902,2.725)]:
        points=[];faces=[]
        for j in range(13):
            z=low+(high-low)*j/12
            w=half*(.74+.26*sin(j*pi/12))
            points.extend([pt(phase-w,wall(z)+.003,z),pt(phase+w,wall(z)+.003,z)])
            if j:faces.append((2*j-2,2*j-1,2*j+1,2*j))
        add(stripe,points,faces)

# Circumferential milk froth at the top of the brewed tea.
ring(cream,.967,2.692,.022,.027)
for i in range(108):
    a=rng.random()*tau
    z=rng.uniform(2.658,2.709)
    r=rng.uniform(.008,.026)
    sphere(cream,pt(a,.978,z),(r,r*.57,r*.87),a,7,4)

# Natural kraft paper band, gently rounded fold at each edge.
low=.895
high=1.941
lathe(sleeve,[(wall(low)+.003,low+.021),(wall(low)+.004,low),(wall(low)+.015,low-.008),
              (wall(low)+.024,low-.003),(wall(low)+.031,low+.008),(wall(low+.03)+.031,low+.03),
              (wall(high-.03)+.031,high-.03),(wall(high)+.031,high-.009),(wall(high)+.029,high),
              (wall(high)+.017,high+.009),(wall(high)+.002,high+.006),(wall(high)+.003,high-.019)],112,True)
for z in (low+.055,high-.055):
    ring(edge,wall(z)+.031,z,.0028,.004,104,5)

# Custom, hand-drawn wordmark and two botanical leaves. Coordinates are in
# the plane of the paper before wrapping each stroke on the curved sleeve.
def wrap(x,z,offset=.038):
    r=wall(z)+offset
    return pt(x/r,r,z)

def bezier(start,*segments,n=9):
    out=[start]
    for u,v,w in segments:
        x=out[-1]
        for j in range(1,n+1):
            t=j/n
            out.append(tuple((1-t)**3*x[i]+3*(1-t)**2*t*u[i]+3*(1-t)*t*t*v[i]+t**3*w[i] for i in range(2)))
    return out

def stroke(m,pts,r,offset=.038,cap=True):
    vs=[]; fs=[]
    for j,(x,z) in enumerate(pts):
        x1,z1=pts[max(0,j-1)]
        x2,z2=pts[min(j+1,len(pts)-1)]
        a=atan2(z2-z1,x2-x1)
        rr=r(j/len(pts)) if callable(r) else r
        vs.extend([wrap(x+sin(a)*rr,z-cos(a)*rr,offset),wrap(x-sin(a)*rr,z+cos(a)*rr,offset)])
        if j:
            k=2*j
            fs.append((k-2,k,k+1,k-1))
    add(m,vs,fs)
    if cap:
        for end,raw in ((pts[0],0),(pts[-1],1)):
            x,z=end
            rr=r(raw) if callable(r) else r
            vs=[wrap(x,z,offset)]+[wrap(x+rr*cos(tau*i/14),z+rr*sin(tau*i/14),offset) for i in range(14)]
            add(m,vs,[(0,i+1,(i+1)%14+1) for i in range(14)])

def brand(pts,width):
    stroke(ink,[(x*1.03,z+1.11) for x,z in pts],width)

brand(bezier((-.291,.372),((-.350,.437),(-.517,.424),(-.520,.312)),
              ((-.525,.206),(-.297,.239),(-.287,.121)),
              ((-.272,-.002),(-.461,-.037),(-.551,.055))),.035)
brand(bezier((.015,.148),((.012,.312),(-.209,.320),(-.214,.155)),
              ((-.226,-.001),(-.067,-.046),(.014,.039))),.032)
brand(bezier((-.205,.14),((-.124,.14),(-.029,.147),(.013,.148))),.025)
brand(bezier((.119,.428),((.119,.324),(.118,.197),(.118,.105)),
              ((.118,.042),(.125,.004),(.173,.004))),.036)
brand(bezier((.492,.146),((.487,.310),(.259,.314),(.249,.149)),
              ((.241,-.031),(.462,-.051),(.492,.093))),.034)
brand(bezier((.495,.265),((.495,.191),(.494,.10),(.495,.01))),.034)

def blade(m,base,path1,path2):
    left=bezier(base,path1,n=15); right=bezier(base,path2,n=15)
    vs=[];fs=[]
    for j,(a,b) in enumerate(zip(left,right)):
        vs.extend([wrap(*a,.039),wrap(*b,.039)])
        if j:
            k=2*j
            f=(k-2,k,k+1) if j==1 else ((k-2,k,k-1) if j==len(left)-1 else (k-2,k,k+1,k-1))
            u,v,w=(Vector(vs[i]) for i in f[:3])
            if (v-u).cross(w-u).y>0: f=f[::-1]
            fs.append(f)
    add(m,vs,fs)
blade(ink,(-.015,1.60),((.001,1.797),(.118,1.797),(.269,1.812)),
      ((.127,1.550),(.255,1.69),(.269,1.812)))
blade(leaf,(-.045,1.603),((-.175,1.566),(-.239,1.637),(-.274,1.754)),
      ((-.065,1.721),(-.157,1.782),(-.274,1.754)))
stroke(sleeve,bezier((-.013,1.599),((.036,1.65),(.093,1.70),(.181,1.754))),.006,.043)
stroke(sleeve,bezier((-.041,1.597),((-.083,1.624),(-.128,1.673),(-.201,1.706))),.005,.043)

# Translucent rounded ice pieces. The bevel modifier is evaluated in Blender
# and baked into the exported geometry. Randomized dimensions prevent tiling.
def cube(pos,size,rot,material):
    bpy.ops.mesh.primitive_cube_add(size=1,location=pos,rotation=rot)
    ob=bpy.context.object
    ob.name='Ice'
    ob.scale=size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bend=ob.modifiers.new('Soft frost bevel','BEVEL')
    bend.segments=3
    bend.width=.052
    bend.harden_normals=True
    ob.modifiers.new('Polished faces','WEIGHTED_NORMAL')
    ob.data.materials.append(material)
    for p in ob.data.polygons:p.use_smooth=True
    deps=bpy.context.evaluated_depsgraph_get()
    baked=ob.evaluated_get(deps)
    me=baked.to_mesh()
    add(material,[tuple(ob.matrix_world@v.co) for v in me.vertices],[tuple(p.vertices) for p in me.polygons])
    baked.to_mesh_clear()
    bpy.data.objects.remove(ob,do_unlink=True)
for j in range(10):
    a=tau*j/10+.13
    cube(pt(a,.696,2.777+rng.uniform(-.024,.047)),(rng.uniform(.273,.36),rng.uniform(.27,.36),rng.uniform(.28,.409)),
         (rng.uniform(-.45,.4),rng.uniform(-.51,.43),a+rng.uniform(-.7,.7)), [ice1,ice2,ice3,ice1,ice2][j%5])
for j in range(4):
    a=j*pi/2+.22
    cube(pt(a,.34,2.844+rng.uniform(-.027,.04)),(.36,.334,.404),
         (rng.uniform(-.25,.2),rng.uniform(-.39,.44),a+.75), [ice2,ice3,ice1,ice2][j])

# Transparent dome snaps over the cup lip. Center has a genuine straw opening.
lathe(lid,[(1.004,2.837),(.990,2.862),(.96,2.876),(.941,2.885),(.925,2.92),(.905,2.984),(.861,3.052),
           (.793,3.118),(.703,3.167),(.60,3.202),(.492,3.218),(.35,3.226),(.22,3.226),(.149,3.226),(.142,3.213)])
ring(lip,.955,2.879,.016,.014)
ring(lip,.926,2.92,.012,.013)
ring(lip,.607,3.202,.009,.009)
ring(lip,.141,3.222,.015,.012,60)
ring(lip,.156,3.222,.005,.004,60)
# Angled hollow straw with a rounded drinking edge.
M=Matrix.Translation((0.,0.,3.221))@Matrix.Rotation(radians(16),4,'Y')@Matrix.Rotation(radians(3),4,'X')
lathe(straw,[(.093,-.635),(.111,-.627),(.112,-.623),(.112,1.064),(.111,1.072),(.108,1.076),
             (.101,1.078),(.094,1.076),(.092,1.070)],48,M=M)
lathe(tube,[(.092,1.071),(.092,.552),(.092,-.635),(.001,-.635)],48,M=M)

# Beads use elongated geometry aligned to the curved wall. Tiny offset glints
# catch light at normal dashboard sizes even without a full HDR environment.
for i in range(115):
    a=rng.uniform(-pi,pi)
    z=rng.choice([rng.uniform(.145,.865),rng.uniform(1.98,2.647),rng.uniform(2.017,2.666)])
    r=.009+.034*rng.random()**3
    long=r*rng.uniform(1.,1.55)
    sphere(drop,pt(a,wall(z)+.001,z),(r,.59*r,long),a,8,5)
    if r>.019:
        sphere(glint,pt(a-r*.29,wall(z)+.54*r,z+long*.36),(r*.22,r*.09,r*.14),a,6,4)
for material,(vs,fs,cs) in batch.items():
    assert not cs or len(vs)==len(cs)
    mesh_object(material.name,vs,fs,material,cs)

# One mesh per material. No camera, world or lighting is embedded in the GLB.
bpy.ops.export_scene.gltf(filepath=str(ROOT/'sela.glb'), export_format='GLB',
                          export_yup=True,export_apply=True,export_texcoords=False,
                          export_tangents=False,export_normals=True,export_vertex_color='ACTIVE',
                          export_materials='EXPORT',export_cameras=False,export_lights=False,
                          export_animations=False, export_extras=False,export_draco_mesh_compression_enable=False)
print('Exported', (ROOT/'sela.glb').stat().st_size,'bytes')
if '--preview' in sys.argv:
    # Cycles renders both sides unless a shader explicitly culls them.
    # Match glTF's single-sided interior lining for the transparent poster.
    tree=rear.node_tree
    shader=tree.nodes.get('Principled BSDF')
    output=tree.nodes.get('Material Output')
    fac=tree.nodes.new('ShaderNodeNewGeometry')
    mixnode=tree.nodes.new('ShaderNodeMixShader')
    empty=tree.nodes.new('ShaderNodeBsdfTransparent')
    tree.links.new(fac.outputs['Backfacing'],mixnode.inputs[0])
    tree.links.new(shader.outputs[0],mixnode.inputs[1])
    tree.links.new(empty.outputs[0],mixnode.inputs[2])
    tree.links.new(mixnode.outputs[0],output.inputs[0])
    def aim(obj,at):
        obj.rotation_euler=(Vector(at)-obj.location).to_track_quat('-Z','Y').to_euler()
    def area(name,pos,size,energy,tint,ysize=None):
        lamp=bpy.data.lights.new(name,'AREA')
        lamp.shape='RECTANGLE' if ysize else 'DISK'
        lamp.size=size
        if ysize:lamp.size_y=ysize
        lamp.energy=energy
        lamp.color=rgb(tint)
        ob=bpy.data.objects.new(name,lamp)
        scene.collection.objects.link(ob)
        ob.location=pos
        aim(ob,(0,0,1.75))
    area('Key',(-3.8,-4.5,5.1),2.5,360,'FFF5EB',5)
    area('Rim',(3.,1.7,4.8),2.,470,'FFE5B7',4.)
    area('Fill',(4.1,-3.1,3.),1.4,120,'D7EFFB',3.)
    world=bpy.data.worlds.new('Warm studio')
    world.use_nodes=True
    world.node_tree.nodes['Background'].inputs['Color'].default_value=(*rgb('FFFCF2'),1.)
    world.node_tree.nodes['Background'].inputs['Strength'].default_value=.48
    scene.world=world
    bpy.ops.mesh.primitive_plane_add(size=300,location=(0,0,-.004))
    bpy.context.object.data.materials.append(mat('Studio set','E7E2CB',1.))
    bpy.ops.object.camera_add(location=(1.25,-8.9,3.69))
    scene.camera=bpy.context.object
    scene.camera.data.type='ORTHO'
    scene.camera.data.ortho_scale=4.92
    aim(scene.camera,(0,0,2.08))
    scene.cycles.samples=5
    scene.cycles.device='CPU'
    scene.cycles.use_denoising=True
    scene.cycles.transparent_max_bounces=16
    scene.render.threads_mode='FIXED'
    scene.render.threads=4
    scene.render.resolution_x=500
    scene.render.resolution_y=680
    scene.render.resolution_percentage=100
    scene.view_settings.view_transform='AgX'
    scene.view_settings.look='AgX - Medium High Contrast'
    scene.render.image_settings.file_format='PNG'
    scene.render.filepath=sys.argv[sys.argv.index('--preview')+1]
    bpy.ops.render.render(write_still=True)
