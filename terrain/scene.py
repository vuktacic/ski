"""Blender scene for the Cypress environment. Geometry is surveyed. Snow, colour, tree
shapes, light and haze are illustrative and never move a terrain vertex.

python -m terrain.scene build                  save scene.blend
python -m terrain.scene still [NAME] [--quick]  render named views
python -m terrain.scene frames A B STEP         render flyover frames A..B-1, skipping finished ones
"""

import json
import math
import sys
from pathlib import Path

import bpy  # isort: skip  (bmesh and mathutils only exist after this)
import bmesh
import numpy as np
import rasterio
from mathutils import Matrix, Vector
from scipy.ndimage import binary_dilation, binary_erosion, find_objects, label, map_coordinates

from terrain import BOUNDS, CACHE, NODATA, ORIGIN, OUT
from terrain.raster import read
from terrain.path import FRAMES, VIEWS, flyover

NEAR, FAR = 2.5, 5.0  # metres between terrain vertices, sampled from the 1 m survey
CORE = (-1700, -1800, 1300, 1700)  # local west, south, east, north rendered at NEAR
SUN = (247.1, 16.3)  # grid azimuth and elevation, degrees: Cypress, 15 March 2026, 17:30 PDT
HAZE = (0.62, 0.66, 0.74)


def block_mean(z, factor):
    """Average to a coarser grid. Any nodata inside a block makes the block nodata."""
    n = z.shape[0] // factor * factor
    b = z[:n, :n].reshape(n // factor, factor, n // factor, factor)
    out = b.mean((1, 3))
    out[(b == NODATA).any((1, 3))] = NODATA
    return out


def vertex_grid(z, step):
    """Bilinear heights at a vertex lattice spanning pixel centres, in the local frame."""
    size = z.shape[0]
    p = np.arange(0.5, size, step)
    p = np.minimum(p, size - 0.5)
    r, c = np.meshgrid(p - 0.5, p - 0.5, indexing="ij")
    h = map_coordinates(z, [r, c], order=1)
    bad = map_coordinates((z == NODATA).astype(np.float32), [r, c], order=1) > 0
    x = BOUNDS[0] + c + 0.5 - ORIGIN[0]
    y = BOUNDS[3] - r - 0.5 - ORIGIN[1]
    return x.astype(np.float32), y.astype(np.float32), h, bad


def shrink(mask):
    return binary_erosion(mask, np.ones((3, 3)), iterations=2)


def grid_mesh(name, x, y, z, bad):
    rows, cols = z.shape
    i = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    a, b, c, d = i[1:, :-1], i[1:, 1:], i[:-1, 1:], i[:-1, :-1]
    keep = ~(bad[1:, :-1] | bad[1:, 1:] | bad[:-1, 1:] | bad[:-1, :-1])
    quads = np.stack([a[keep], b[keep], c[keep], d[keep]], 1)
    used = np.zeros(rows * cols, bool)
    used[quads.ravel()] = True
    remap = np.cumsum(used, dtype=np.int32) - 1
    quads = remap[quads]
    points = np.stack([x.ravel()[used], y.ravel()[used], z.ravel()[used]], 1).astype(np.float32)
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.ravel())
    mesh.loops.add(quads.size)
    mesh.loops.foreach_set("vertex_index", quads.ravel())
    mesh.polygons.add(len(quads))
    mesh.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), bool))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def image(name, pixels):
    """Data image from an (h, w, 3) north-up array."""
    h, w = pixels.shape[:2]
    img = bpy.data.images.new(name, w, h, float_buffer=False, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = pixels[::-1]
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


class Nodes:
    def __init__(self, material):
        material.use_nodes = True
        material.cycles.emission_sampling = "NONE"  # haze is not a light: millions of lit triangles exhaust memory
        self.tree = material.node_tree
        self.tree.nodes.clear()

    def add(self, kind, inputs=None, **props):
        node = self.tree.nodes.new(kind)
        for k, v in props.items():
            setattr(node, k, v)
        for k, v in (inputs or {}).items():
            if isinstance(v, bpy.types.NodeSocket):
                self.tree.links.new(v, node.inputs[k])
            else:
                node.inputs[k].default_value = v
        return node

    def math(self, op, a, b=0.0, clamp=False):
        return self.add("ShaderNodeMath", {0: a, 1: b}, operation=op, use_clamp=clamp).outputs[0]

    def mix(self, factor, a, b):
        n = self.add("ShaderNodeMix", data_type="RGBA")
        for socket, v in ((n.inputs[0], factor), (n.inputs[6], a), (n.inputs[7], b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.tree.links.new(v, socket)
            else:
                socket.default_value = v
        return n.outputs[2]

    def ramp(self, value, low, high):
        return self.add(
            "ShaderNodeMapRange", {"Value": value, "From Min": low, "From Max": high}, interpolation_type="SMOOTHSTEP"
        ).outputs[0]

    def finish(self, shader):
        """Distance haze: cheap, and applied identically to terrain, context and trees."""
        depth = self.add("ShaderNodeCameraData").outputs["View Distance"]
        fade = self.math("SUBTRACT", 1.0, self.math("POWER", math.e, self.math("DIVIDE", depth, -42000.0)))
        camera = self.add("ShaderNodeLightPath").outputs["Is Camera Ray"]
        glow = self.add("ShaderNodeEmission", {"Color": (*HAZE, 1), "Strength": 0.55})
        out = self.add("ShaderNodeMixShader", {0: self.math("MULTIPLY", fade, camera), 1: shader, 2: glow.outputs[0]})
        self.add("ShaderNodeOutputMaterial", {"Surface": out.outputs[0]})


def terrain_material(floor):
    m = bpy.data.materials.new("illustrative snow over surveyed ground")
    n = Nodes(m)
    pos = n.add("ShaderNodeNewGeometry").outputs["Position"]
    size = BOUNDS[2] - BOUNDS[0]
    uv = n.add(
        "ShaderNodeVectorMath",
        {0: pos, 1: (1 / size, 1 / size, 0), 2: ((ORIGIN[0] - BOUNDS[0]) / size, (ORIGIN[1] - BOUNDS[1]) / size, 0)},
        operation="MULTIPLY_ADD",
    ).outputs[0]
    normal = n.add("ShaderNodeNewGeometry").outputs["Normal"]
    up = n.add("ShaderNodeSeparateXYZ", {0: normal}).outputs[2]
    noise = n.add("ShaderNodeTexNoise", {"Vector": pos, "Scale": 0.045, "Detail": 3.0}).outputs[0]
    edge = n.math("ADD", up, n.math("MULTIPLY", n.math("SUBTRACT", noise, 0.5), 0.28))
    snow = n.ramp(edge, 0.60, 0.72)
    rock = n.mix(noise, (0.055, 0.052, 0.050, 1), (0.16, 0.15, 0.14, 1))
    trees = n.add("ShaderNodeTexImage", {"Vector": uv}, image=floor, extension="EXTEND").outputs[0]
    under = n.math("MULTIPLY", n.add("ShaderNodeSeparateColor", {0: trees}).outputs[0], 0.35)
    white = n.mix(under, (0.86, 0.89, 0.93, 1), (0.30, 0.33, 0.33, 1))
    bump = n.add("ShaderNodeBump", {
        "Normal": normal, "Strength": 0.12, "Distance": 0.4,
        "Height": n.add("ShaderNodeTexNoise", {"Vector": pos, "Scale": 0.35, "Detail": 3.0}).outputs[0],
    }).outputs[0]
    shader = n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": n.mix(snow, rock, white), "Roughness": 0.62, "Specular IOR Level": 0.25, "Normal": bump,
    })
    n.finish(shader.outputs[0])
    return m


def context_material():
    """Distant 30 m terrain: snow line and forest colour are elevation guesses."""
    m = bpy.data.materials.new("illustrative distant terrain")
    n = Nodes(m)
    geometry = n.add("ShaderNodeNewGeometry")
    z = n.add("ShaderNodeSeparateXYZ", {0: geometry.outputs["Position"]}).outputs[2]
    up = n.add("ShaderNodeSeparateXYZ", {0: geometry.outputs["Normal"]}).outputs[2]
    noise = n.add("ShaderNodeTexNoise", {"Vector": geometry.outputs["Position"], "Scale": 0.004, "Detail": 5.0}).outputs[0]
    wobble = n.math("ADD", z, n.math("MULTIPLY", n.math("SUBTRACT", noise, 0.5), 900.0))
    fine = n.add("ShaderNodeTexNoise", {"Vector": geometry.outputs["Position"], "Scale": 0.02, "Detail": 4.0}).outputs[0]
    open_snow = n.math("MULTIPLY", n.ramp(wobble, 1000.0, 1500.0), n.ramp(n.math("ADD", up, n.math("MULTIPLY", fine, 0.35)), 0.82, 1.02))
    dusted = n.math("MULTIPLY", n.ramp(wobble, 450.0, 1000.0), n.ramp(fine, 0.35, 0.65))
    forest = n.mix(dusted, (0.022, 0.034, 0.030, 1), (0.15, 0.18, 0.20, 1))
    land = n.mix(open_snow, forest, (0.82, 0.85, 0.90, 1))
    bump = n.add("ShaderNodeBump", {"Height": fine, "Strength": 0.8, "Distance": 45.0}).outputs[0]
    water = n.ramp(z, 1.5, 0.5)
    shader = n.add("ShaderNodeBsdfPrincipled", {
        "Base Color": n.mix(water, land, (0.012, 0.035, 0.055, 1)),
        "Roughness": n.math("SUBTRACT", 0.8, n.math("MULTIPLY", water, 0.55)), "Normal": bump,
    })
    n.finish(shader.outputs[0])
    return m


def tree_mesh(seed, sides=7, layers=6):
    """Unit-height snowy conifer: stacked drooping skirts. Shape is illustrative."""
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    for k in range(layers):
        t = k / layers
        top = min(1.0, t + 0.12 + 1.45 / layers)
        base = 0.07 + 0.93 * t
        radius = 0.5 * (1 - t) ** 0.85 * rng.uniform(0.88, 1.1)
        spin = rng.uniform(0, 6.28)
        tip = bm.verts.new((rng.normal(0, 0.012), rng.normal(0, 0.012), top))
        ring = []
        for s in range(sides * 2):
            a = spin + math.pi * s / sides
            r = radius * (1.0 if s % 2 else 0.62) * rng.uniform(0.85, 1.12)
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), base - (0.035 if s % 2 else 0) + rng.normal(0, 0.008))))
        for s in range(len(ring)):
            bm.faces.new((ring[s], ring[(s + 1) % len(ring)], tip))
    mesh = bpy.data.meshes.new(f"conifer {seed}")
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def tree_material():
    m = bpy.data.materials.new("illustrative snowy conifer")
    n = Nodes(m)
    geometry = n.add("ShaderNodeNewGeometry")
    up = n.add("ShaderNodeSeparateXYZ", {0: geometry.outputs["True Normal"]}).outputs[2]
    spot = n.add("ShaderNodeTexNoise", {"Vector": geometry.outputs["Position"], "Scale": 0.7, "Detail": 1.0}).outputs[0]
    each = n.add("ShaderNodeObjectInfo").outputs["Random"]
    cover = n.math("ADD", n.math("MULTIPLY", spot, 1.1), n.math("MULTIPLY", each, 0.18))
    snow = n.math("MULTIPLY", n.ramp(cover, 0.56, 0.72), n.ramp(n.math("ABSOLUTE", up), 0.05, 0.35))
    green = n.mix(each, (0.012, 0.026, 0.016, 1), (0.030, 0.045, 0.026, 1))
    shader = n.add("ShaderNodeBsdfPrincipled", {"Base Color": n.mix(snow, green, (0.80, 0.84, 0.90, 1)), "Roughness": 0.85})
    n.finish(shader.outputs[0])
    return m


def plant(trees):
    """Instance conifers at surveyed crown positions with surveyed heights."""
    collection = bpy.data.collections.new("conifers")
    material = tree_material()
    for seed in range(6):
        mesh = tree_mesh(seed)
        mesh.materials.append(material)
        collection.objects.link(bpy.data.objects.new(mesh.name, mesh))
    mesh = bpy.data.meshes.new("tree positions")
    mesh.vertices.add(len(trees))
    mesh.vertices.foreach_set("co", trees[:, :3].astype(np.float32).ravel())
    rng = np.random.default_rng(3)
    scale = np.stack([trees[:, 4], trees[:, 4], trees[:, 3]], 1).astype(np.float32)
    mesh.attributes.new("size", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", scale.ravel())
    turn = np.zeros((len(trees), 3), np.float32)
    turn[:, 2] = rng.uniform(0, 2 * math.pi, len(trees))
    mesh.attributes.new("turn", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", turn.ravel())
    obj = bpy.data.objects.new("trees", mesh)
    bpy.context.collection.objects.link(obj)

    g = bpy.data.node_groups.new("plant", "GeometryNodeTree")
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    new, link = g.nodes.new, g.links.new
    source, sink, put, pick = new("NodeGroupInput"), new("NodeGroupOutput"), new("GeometryNodeInstanceOnPoints"), new("GeometryNodeCollectionInfo")
    pick.inputs["Collection"].default_value = collection
    pick.inputs["Separate Children"].default_value = True
    pick.inputs["Reset Children"].default_value = True
    put.inputs["Pick Instance"].default_value = True
    link(source.outputs[0], put.inputs["Points"])
    link(pick.outputs[0], put.inputs["Instance"])
    for name, socket in (("size", "Scale"), ("turn", "Rotation")):
        attribute = new("GeometryNodeInputNamedAttribute")
        attribute.data_type = "FLOAT_VECTOR"
        attribute.inputs["Name"].default_value = name
        link(attribute.outputs[0], put.inputs[socket])
    link(put.outputs[0], sink.inputs[0])
    obj.modifiers.new("plant", "NODES").node_group = g


def add_context():
    """30 m national terrain around the survey: full detail within 12 km, every third post beyond."""
    with rasterio.open(CACHE / "mrdem_context.tif") as src:
        full, t = src.read(1), src.transform
    material = context_material()
    middle = ((BOUNDS[0] + BOUNDS[2]) / 2 - ORIGIN[0], (BOUNDS[1] + BOUNDS[3]) / 2 - ORIGIN[1])
    half = (BOUNDS[2] - BOUNDS[0]) / 2
    for name, step in (("30 m context", 1), ("30 m context, distant", 3)):
        z = full[::step, ::step]
        r, c = np.mgrid[: z.shape[0], : z.shape[1]]
        x = t.c + (c * step + 0.5) * t.a - ORIGIN[0]
        y = t.f + (r * step + 0.5) * t.e - ORIGIN[1]
        away = np.maximum(abs(x - middle[0]), abs(y - middle[1]))
        # Tucked under the survey edge, and lowered there, so no gap or overlap shows.
        hidden = away < half - 90 if step == 1 else away < 11_800
        if step == 1:
            hidden |= away > 12_000
            z = np.where(away < half + 150, z - 12, z)
        grid_mesh(name, x, y, z, hidden | (z < -500)).data.materials.append(material)


def cover_ponds(z, material):
    """Render-only lids over interior holes, at rim height. Most are mapped lakes. The asset keeps nodata."""
    parts, _ = label(z == NODATA)
    for i, box in enumerate(find_objects(parts), 1):
        r, c = box
        if min(r.start, c.start) == 0 or max(r.stop, c.stop) == z.shape[0]:
            continue
        rows, cols = slice(max(r.start - 12, 0), r.stop + 12), slice(max(c.start - 12, 0), c.stop + 12)
        hole = binary_dilation(parts[rows, cols] == i, iterations=9)
        rim = z[rows, cols][hole & (z[rows, cols] != NODATA)]
        yy, xx = np.mgrid[rows, cols]
        flat = np.full(hole.shape, np.percentile(rim, 20), np.float32)
        x, y = BOUNDS[0] + xx + 0.5 - ORIGIN[0], BOUNDS[3] - yy - 0.5 - ORIGIN[1]
        grid_mesh(f"unsurveyed pond cover {i}", x, y, flat, ~hole).data.materials.append(material)


def light(scene):
    azimuth, elevation = map(math.radians, SUN)
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    world.cycles.sampling_method, world.cycles.sample_map_resolution = "MANUAL", 512
    t = world.node_tree
    sky = t.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = False
    sky.sun_elevation = elevation
    sky.sun_rotation = azimuth
    sky.altitude = 1000
    t.links.new(sky.outputs[0], t.nodes["Background"].inputs[0])
    t.nodes["Background"].inputs[1].default_value = 0.10
    lamp = bpy.data.lights.new("sun", "SUN")
    lamp.energy = 6.0
    lamp.angle = math.radians(0.6)
    lamp.color = (1.0, 0.84, 0.66)
    obj = bpy.data.objects.new("sun", lamp)
    toward = Vector((math.sin(azimuth) * math.cos(elevation), math.cos(azimuth) * math.cos(elevation), math.sin(elevation)))
    obj.rotation_euler = toward.to_track_quat("Z", "Y").to_euler()
    bpy.context.collection.objects.link(obj)


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    z = read(OUT / "elevation_1m.tif")
    canopy = read(OUT / "canopy_height.tif")
    floor = np.clip(block_mean(np.maximum(canopy, 0), 4) / 8, 0, 1)[..., None].repeat(3, 2)
    del canopy
    material = terrain_material(image("canopy", floor))
    for name, step in (("surveyed terrain near", NEAR), ("surveyed terrain far", FAR)):
        x, y, h, bad = vertex_grid(z, step)
        core = (x > CORE[0]) & (x < CORE[2]) & (y > CORE[1]) & (y < CORE[3])
        # The levels overlap by up to one far cell, so there is no crack between them.
        ground = grid_mesh(name, x, y, h, bad | (~core if step == NEAR else shrink(core)))
        ground.data.materials.append(material)
    cover_ponds(z, material)
    del z, floor
    add_context()
    plant(np.load(OUT / "trees.npy"))
    light(scene)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.clip_start, camera.data.clip_end = 1, 80_000
    bpy.context.collection.objects.link(camera)
    scene.camera = camera
    scene["note"] = "Terrain vertices are surveyed. Snow, tree shapes, pond covers, light and haze are illustrative."
    bpy.ops.wm.save_as_mainfile(filepath=str((OUT / "scene.blend").resolve()), compress=True)


def setup(scene, width, height, samples):
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.use_persistent_data = True
    c = scene.cycles
    preferences = bpy.context.preferences.addons["cycles"].preferences
    preferences.compute_device_type = "CUDA"
    preferences.get_devices()
    gpu = [d for d in preferences.devices if d.type == "CUDA"]
    for d in preferences.devices:
        d.use = d.type == "CUDA"
    c.device = "GPU" if gpu else "CPU"
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.03
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_use_gpu = bool(gpu)
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces = 2, 2, 1
    c.seed = 0
    c.use_light_tree = False  # one sun and the sky: a tree over the terrain would only cost memory
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - High Contrast"
    scene.view_settings.exposure = 0.25
    r.image_settings.file_format = "PNG"


def aim(camera, position, target, lens):
    """Level camera: looks from position to target with world z up."""
    p, q = Vector(position), Vector(target)
    camera.matrix_world = Matrix.Translation(p) @ (q - p).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    camera.data.lens = lens


def main():
    command, *args = sys.argv[1:]
    if command == "build":
        return build()
    # A saved scene renders in far less memory than one still holding its build arrays.
    bpy.ops.wm.open_mainfile(filepath=str((OUT / "scene.blend").resolve()))
    scene = bpy.context.scene
    args = [a for a in args if not a.startswith("--")]
    folder = OUT / "render"
    folder.mkdir(parents=True, exist_ok=True)
    if command == "still":
        quick = "--quick" in sys.argv
        setup(scene, *((960, 540, 24) if quick else (1920, 1080, 96)))
        shots = [(name, VIEWS[name]) for name in args or VIEWS]
        names = [folder / f"{name}.png" for name, _ in shots]
        shots = [s for _, s in shots]
    else:
        first, last, step = map(int, args)
        setup(scene, 1280, 720, 24)
        path = flyover()
        numbers = range(first, min(last, len(path)), step)
        shots, names = [path[i] for i in numbers], [folder / FRAMES / f"{i:04d}.png" for i in numbers]
        (folder / FRAMES).mkdir(exist_ok=True)
    for shot, name in zip(shots, names):
        if Path(name).exists() and command != "still":
            continue
        aim(scene.camera, *shot)
        scene.render.filepath = str(name.resolve())
        bpy.ops.render.render(write_still=True)
        name.with_suffix(".json").write_text(json.dumps({"position": list(shot[0]), "target": list(shot[1]), "lens": shot[2]}))
        print("rendered", name, flush=True)


if __name__ == "__main__":
    main()
