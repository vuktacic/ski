"""Continuous 1080p60 ride from exported Blender geometry and policy telemetry."""

import subprocess
import sys
from pathlib import Path

import moderngl as gl
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

from .descent_movie import Graphics

W, H = 1920, 1080
VERT = """#version 330
in vec3 pos,normal;
in vec3 color;
in float part;
uniform mat4 bones[32];
uniform int kind;
uniform mat4 vp;
out vec3 world,n,rgb;
void main(){
 world=pos;n=normal;rgb=color;
 if(kind==2){
 mat4 b=bones[int(part)];
 world=(b*vec4(pos,1)).xyz;
 n=normalize(transpose(inverse(mat3(b)))*normal);
 }
 gl_Position=vp*vec4(world,1);
}
"""
FRAG = """#version 330
in vec3 world,n,rgb;
uniform vec3 eye,light,skier;
uniform int kind;
uniform mat4 sun,nearSun;
uniform sampler2DShadow shade,closeShade;
uniform sampler2D marks;
out vec4 frag;
float hash(vec2 p){
 vec3 a=fract(vec3(p.xyx)*vec3(.1031,.11369,.13787));
 a+=dot(a,a.yzx+19.19);
 return fract((a.x+a.y)*a.z);
}
float noise(vec2 p){
 vec2 q=floor(p),f=smoothstep(0.,1.,fract(p));
 return mix(mix(hash(q),hash(q+vec2(1,0)),f.x),mix(hash(q+vec2(0,1)),hash(q+1.),f.x),f.y);
}
float shadow(mat4 m,sampler2DShadow tex,float bias){
 vec3 v=(m*vec4(world,1)).xyz*.5+.5;
 if(any(greaterThan(abs(v-.5),vec3(.5))))return 1.;
 v.z-=bias;
 return .25*(textureOffset(tex,v,ivec2(-1,-1))+textureOffset(tex,v,ivec2(1,-1))+
 textureOffset(tex,v,ivec2(-1,1))+textureOffset(tex,v,ivec2(1,1)));
}
void main(){
 vec3 N=normalize(n);
 float dist=length(eye-world);
 float direct=shadow(sun,shade,.00068);
 if(length(world.xy-skier.xy)<6.) direct*=shadow(nearSun,closeShade,.0007);
 float lit=max(0.,dot(light,N))*direct;
 vec3 c;
 if(kind==0){
 float textureSnow=.94+.048*noise(world.xy*2.)+.027*noise(world.xy*17.)+.028*noise(world.xy*.28);
 c=(vec3(.52,.646,.78)+vec3(.545,.405,.288)*lit)*textureSnow;
 c*=1.-.33*exp(-dot(world.xy-skier.xy,world.xy-skier.xy)*1.6);
 vec2 coord=(world.xy-skier.xy)/96.+.5;
 if(max(abs(coord.x-.5),abs(coord.y-.5))<.499){
 vec4 ink=texture(marks,coord);
 c=c*(1.-ink.a)+ink.rgb;
 }
 }else if(kind==1){
 float snow=smoothstep(.41,.65,noise(world.xy*.64+world.z*.44)+.2*(noise(world.yz*2.6)-.5))*smoothstep(.04,.34,abs(N.z));
 c=mix(vec3(.036,.115,.135)*(.72+.7*noise(world.xy*1.4)),vec3(.69,.8,.89),snow);
 c*=vec3(.56,.655,.77)+vec3(.64,.52,.4)*lit;
 }else{
 c=pow(rgb,vec3(.48))*(vec3(.74,.77,.81)+vec3(.48,.4,.31)*lit);
 c+=.11*pow(1.-abs(dot(N,normalize(eye-world))),3.);
 }
 float fog=1.-exp(-.000013*dist*dist);
 frag=vec4(mix(c,vec3(.79,.878,.95),fog),1.);
}
"""

LINE_VERT = """#version 330
in vec2 point;
in vec4 tint;
out vec4 paint;
void main(){gl_Position=vec4(point/48.,0.,1.);paint=tint;}
"""
LINE_FRAG = """#version 330
in vec4 paint;
out vec4 frag;
void main(){frag=vec4(paint.rgb*paint.a,paint.a);}
"""


def unit(a):
    return a / np.linalg.norm(a)


def view(eye, target):
    f = unit(target - eye)
    r = unit(np.cross(f, [0, 0, 1]))
    m = np.array([r * 1.52, np.cross(r, f) * (1.52 * 16 / 9), f * 1.0004, f])
    return np.c_[m, -m @ eye + [0, 0, -0.4, 0]]


def sunlight(light, center, width):
    x = unit(np.cross(light, [0, 0, 1]))
    m = np.array([x, np.cross(light, x), -light]) * 2 / width
    return np.vstack((np.c_[m, -m @ center], [0, 0, 0, 1]))


def markings(data, planned=(1, 1, 1), clear=None):
    f = data["poses"]
    v = f[:, 4:6]
    speed = np.linalg.norm(v, axis=1)
    yaw = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    # Signed horizontal curvature, smoothed over a fraction of a second.
    rate = gaussian_filter1d(np.gradient(yaw) * 60, 14)
    colors = np.array(
        [[0.02, 0.29, 0.97], [0, 0.79, 0.93], [1, 0.67, 0.04], [1, 0.15, 0.035]]
    )
    trail = np.array(
        [np.interp(speed, [6, 12, 14.1, 16], channel) for channel in colors.T]
    ).T
    rays = data["rays"]
    predictions = data["projection"]
    overrides = set(data["overrides"])

    def draw(i):
        origin = f[i, 1:3]
        strokes = []

        def line(xy, width, color, alpha=1):
            points = xy - origin
            tangent = np.gradient(points, axis=0)
            side = tangent[:, ::-1] * [-1, 1]
            side *= (
                0.5 * width / np.maximum(1e-6, np.linalg.norm(side, axis=1)[:, None])
            )
            q = np.empty((len(points), 2, 6), "f")
            q[:, 0, :2] = points + side
            q[:, 1, :2] = points - side
            q[:, :, 2:5] = np.broadcast_to(color, (len(points), 3))[:, None, :]
            q[:, :, 5] = alpha
            strip = q.reshape(-1, 6)
            strokes.extend((strip[:1], strip, strip[-1:]))

        def dash(xy, width, color, alpha):
            a, b = xy[:-1], xy[1:]
            tangent = b - a
            side = tangent[:, ::-1] * [-1, 1]
            side *= (
                0.5 * width / np.maximum(1e-6, np.linalg.norm(side, axis=1)[:, None])
            )
            q = np.empty((len(a), 6, 6), "f")
            end = a + 0.59 * tangent
            q[:, :, :2] = (
                np.stack(
                    [a + side, a + side, a - side, end + side, end - side, end - side],
                    axis=1,
                )
                - origin
            )
            q[:, :, 2:5] = color
            q[:, :, 5] = alpha
            strokes.append(q.reshape(-1, 6))

        navy = (0.015, 0.09, 0.18)
        # Each fan stays at its measured location, fading as the next one is sampled.
        j = i // 120
        a = f[j * 120, 1:3]
        fade = min(1, (120 - i % 120) / 42, (i % 120 + 1) / 7)
        for b in rays[j]:
            line(np.array([a, b]), 0.105, (0.045, 0.28, 0.43), 0.56 * fade)
            if np.linalg.norm(b - a) < 43:
                line(np.array([b - 0.34 * unit(b - a), b]), 0.32, (1, 0.3, 0.04), fade)
        if abs(rate[i]) > 0.08 and speed[i] > 4:
            radius = speed[i] / rate[i]
            alpha = np.clip((abs(rate[i]) - 0.08) / 0.19, 0, 1)
            theta = yaw[i]
            c = origin + radius * np.array([-np.sin(theta), np.cos(theta)])
            phi = theta + np.linspace(-10, 15, 64) / radius
            arc = c + radius * np.column_stack((np.sin(phi), -np.cos(phi)))
            line(arc, 0.21, navy, 0.92 * alpha)
            line(arc, 0.115, (0.49, 0.28, 1.0), alpha)
            dash(
                np.linspace(origin, c, 1 + int(abs(radius) / 0.85)),
                0.09,
                navy,
                alpha * 0.85,
            )
            ring = np.linspace(0, 2 * np.pi, 32)
            line(
                c + 0.44 * np.column_stack([np.sin(ring), np.cos(ring)]),
                0.17,
                navy,
                alpha,
            )
        if i >= 2:
            sl = slice(max(0, i - 600), i + 1)
            line(f[sl, 1:3], 0.52, navy, 0.76)
            line(f[sl, 1:3], 0.37, trail[sl])
        k = i // 12
        pred = np.vstack([f[k * 12, 1:3], predictions[k]])
        if clear is not None:  # hide the stretch already skied since this projection was made
            heading = np.array([np.cos(yaw[i]), np.sin(yaw[i])])
            pred = pred[(pred - origin) @ heading > clear]
            if len(pred) < 3:
                return np.vstack(strokes)
        dash(pred, 0.36, navy, 0.95)
        dash(pred, 0.20, (1, 0.38, 0.1) if k in overrides else planned, 1)
        return np.vstack(strokes)

    return draw


def render(folder, stills):
    ctx = gl.create_standalone_context(backend="egl")
    print(ctx.info["GL_RENDERER"], flush=True)
    scene = np.load(folder / "scene.npz")
    data = np.load(folder / "film.npz")
    poses = data["poses"]
    draw = markings(data)
    centers, eyes, bones = [scene[k] for k in ("centers", "eye", "bones")]
    p = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
    depth = ctx.program(
        vertex_shader=VERT, fragment_shader="#version 330\nvoid main(){}"
    )
    geometries = []
    for name in ("land", "forest", "actor"):
        buf = ctx.buffer(scene[name].astype("f"))
        idx = ctx.buffer(scene["faces"]) if name == "land" else None
        actor = name == "actor"
        fmt = (
            ("3f 3f 3f 1f", "pos", "normal", "color", "part")
            if actor
            else ("3f 3f", "pos", "normal")
        )
        dep = ("3f 24x 1f", "pos", "part") if actor else ("3f 12x", "pos")
        geometries.append(
            (
                ctx.vertex_array(p, [(buf, *fmt)], idx),
                ctx.vertex_array(depth, [(buf, *dep)], idx),
            )
        )

    def matrix(prog, key, m):
        prog[key].write(np.asarray(m.T, dtype="f").tobytes())

    def shadow(size, slot, key):
        z = ctx.depth_texture((size, size))
        z.repeat_x = z.repeat_y = False
        z.use(slot)
        p[key].value = slot
        return ctx.framebuffer(depth_attachment=z)

    light = unit(np.array([1.0, -0.36, 0.72]))
    p["light"].value = tuple(light)
    sun = sunlight(light, centers.mean(0), 1450)
    far = shadow(8192, 0, "shade")
    near = shadow(768, 1, "closeShade")
    far.use()
    far.clear()
    matrix(depth, "vp", sun)
    matrix(p, "sun", sun)
    ctx.enable(gl.DEPTH_TEST)
    for k in (0, 1):
        depth["kind"] = k
        geometries[k][1].render()
    ink = ctx.texture((2048, 2048), 4)
    ink.use(2)
    p["marks"] = 2
    resolved = ctx.framebuffer([ink])
    paper = ctx.simple_framebuffer((2048, 2048), components=4, samples=4)
    lines = ctx.program(vertex_shader=LINE_VERT, fragment_shader=LINE_FRAG)
    dynamic = ctx.buffer(reserve=1024 * 1024)
    strokes = ctx.vertex_array(lines, [(dynamic, "2f 4f", "point", "tint")])
    fb = ctx.simple_framebuffer((W, H), samples=4)
    screen = ctx.simple_framebuffer((W, H))
    ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA

    def frame(i):
        center = centers[i]
        eye = center + 0.83 * (eyes[i] - center)
        camera = view(eye, center + [0, 0, 0.86])
        paper.use()
        paper.clear()
        ctx.enable_only(gl.BLEND)
        q = draw(i)
        dynamic.write(q)
        strokes.render(gl.TRIANGLE_STRIP, vertices=len(q))
        ctx.copy_framebuffer(resolved, paper)
        ctx.enable_only(gl.DEPTH_TEST)
        near.use()
        near.clear()
        close = sunlight(light, center, 14)
        matrix(depth, "vp", close)
        matrix(p, "nearSun", close)
        depth["kind"] = 2
        matrices = np.zeros((32, 4, 4), "f")
        matrices[: bones.shape[1]] = bones[i].transpose(0, 2, 1)
        for prog in (depth, p):
            prog["bones"].write(matrices)
        geometries[2][1].render()
        fb.use()
        fb.clear(0.79, 0.878, 0.95)
        matrix(p, "vp", camera)
        p["eye"] = tuple(eye)
        p["skier"] = tuple(center)
        for k in (0, 1, 2):
            p["kind"] = k
            geometries[k][0].render()
        ctx.copy_framebuffer(screen, fb)
        return screen.read(components=3)

    if stills:
        for i in stills:
            Image.frombytes("RGB", (W, H), frame(i)).transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            ).save(folder / f"check-{i}.jpg", quality=95)
        return
    target = folder / "Black-Mountain-60fps.mp4"
    temp = target.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        "1920x1080",
        "-pix_fmt",
        "rgb24",
        "-r",
        "60",
        "-i",
        "-",
        "-vf",
        "vflip",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(len(poses)):
            proc.stdin.write(frame(i))
            if i % 180 == 0:
                print(i, flush=True)
        credit = (
            Graphics(poses, "Black Mountain", W)
            .end_card()
            .transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            .tobytes()
        )
        for _ in range(240):
            proc.stdin.write(credit)
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    temp.replace(target)


if __name__ == "__main__":
    render(Path(sys.argv[1]), list(map(int, sys.argv[2:])))
