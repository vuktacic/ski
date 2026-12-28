"""Film a saved 20 Hz autonomous run in the existing Cypress Blender scene."""

import argparse
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .scene import OUT, aim, grid_mesh, read, setup, vertex_grid


def material(name, color, roughness=0.48):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    shader = m.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = roughness
    return m


def skier():
    """Rounded articulated gear in the ski frame. Torso lean comes from the rollout."""
    shell = material("Vermilion", (1, 0.057, 0.005))
    navy = material("Insulated pants", (0.012, 0.028, 0.055))
    black = material("Graphite", (0.008, 0.012, 0.018))
    cyan = material("Glacier", (0.025, 0.68, 0.77), 0.23)
    white = material("Porcelain", (0.94, 0.97, 1))
    pieces = []

    def pose(p, basis, lean):
        counter = iter(range(100))

        def part(a, b, width, mat, depth=None, box=False):
            i = next(counter)
            if i == len(pieces):
                if box:
                    bpy.ops.mesh.primitive_cube_add()
                else:
                    bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12)
                    bpy.ops.object.shade_smooth()
                obj = bpy.context.object
                obj.data.materials.append(mat)
                pieces.append(obj)
            obj = pieces[i]
            a, b = Vector(a), Vector(b)
            z = (b - a).normalized()
            x = z.cross(Vector((0, 1, 0))).normalized()
            rot = Matrix((x, z.cross(x), z)).transposed()
            scale = Matrix.Diagonal((width, depth or width, (b - a).length / 2))
            obj.matrix_world = (
                Matrix.Translation(p + basis @ ((a + b) / 2))
                @ (basis @ rot @ scale).to_4x4()
            )

        tilt = Vector((0, np.sin(lean), np.cos(lean)))
        hip = Vector((-0.14, 0, 0.75)) + (tilt - Vector((0, 0, 1))) * 0.42
        shoulder = hip + tilt * 0.49 + Vector((0.23, 0, 0))
        part(hip - tilt * 0.14, shoulder + tilt * 0.11, 0.18, shell, 0.235)
        part(
            hip + Vector((-0.09, 0, 0.08)),
            shoulder + Vector((-0.17, 0, 0)),
            0.09,
            navy,
            0.14,
        )
        head = shoulder + tilt * 0.195 + Vector((0.095, 0, 0))
        part(shoulder, head, 0.102, black)
        part(head - tilt * 0.11, head + tilt * 0.17, 0.155, navy, 0.143)
        part(
            head - tilt * 0.016 + Vector((0.035, 0, 0)),
            head + tilt * 0.063 + Vector((0.035, 0, 0)),
            0.151,
            cyan,
            0.147,
        )
        part(head + tilt * 0.052, head + tilt * 0.18, 0.139, white, 0.129)
        for s in [-1, 1]:
            y = s * 0.19
            part((-0.8, y, 0.03), (0.82, y, 0.03), 0.019, navy, 0.057, True)
            part((0.81, y, 0.03), (0.99, y, 0.106), 0.018, cyan, 0.057, True)
            part((-0.8, y, 0.051), (0.76, y, 0.051), 0.006, cyan, 0.048, True)
            part((-0.13, y, 0.105), (0.2, y, 0.105), 0.071, black, 0.067, True)
            knee = Vector((0.16, y + 0.21 * tilt.y, 0.47))
            ankle = Vector((0, y, 0.12))
            part(ankle, knee + tilt * 0.095, 0.091, navy)
            part(ankle - tilt * 0.05, ankle + tilt * 0.19, 0.089, black)
            part(
                knee - tilt * 0.075, hip + Vector((-0.04, y * 0.59, 0.095)), 0.113, navy
            )
            elbow = shoulder + Vector((-0.12, 1.69 * y, -0.24))
            hand = elbow + Vector((0.29, 0.53 * y, -0.13))
            part(
                shoulder + Vector((0, 0.79 * y, 0.045)),
                elbow - tilt * 0.055,
                0.09,
                shell,
            )
            part(elbow - Vector((0.05, 0, 0)), hand, 0.077, shell)
            part(
                hand - Vector((0.065, 0, 0)),
                hand + Vector((0.09, 0, -0.055)),
                0.067,
                black,
            )
            tip = Vector((-0.92, 3.7 * y, 0.105))
            part(hand + tilt * 0.06, tip, 0.014, black, box=True)
            part(tip, tip + tilt * 0.023, 0.05, black)

    pose.pieces = pieces
    return pose


def local_scene(frames):
    """Cull distant geometry for the downward-facing chase camera. Keep original faces and tree attributes."""
    lo = frames[:, 1:3].min(0) - 375
    hi = frames[:, 1:3].max(0) + 375
    for obj in list(bpy.context.scene.objects):
        if obj.type != "MESH":
            continue
        if obj.name not in ("surveyed terrain near", "trees"):
            obj.hide_render = True
            continue
        old = obj.data
        xyz = np.empty((len(old.vertices), 3), np.float32)
        old.vertices.foreach_get("co", xyz.ravel())
        keep = ((xyz[:, :2] > lo) & (xyz[:, :2] < hi)).all(1)
        if obj.name == "trees":
            keep[keep] = cKDTree(frames[::8, 1:3]).query(xyz[keep, :2])[0] < 250
        mesh = bpy.data.meshes.new("local " + obj.name)
        faces = []
        if obj.name != "trees":
            q = np.empty((len(old.polygons), 4), np.int32)
            old.loops.foreach_get("vertex_index", q.ravel())
            faces = (keep.cumsum() - 1)[q[keep[q].all(1)]].tolist()
        mesh.from_pydata(xyz[keep].tolist(), [], faces)
        if obj.name == "trees":
            for name in ("turn", "size"):
                old.attributes[name].data.foreach_get("vector", xyz.ravel())
                mesh.attributes.new(name, "FLOAT_VECTOR", "POINT").data.foreach_set(
                    "vector", xyz[keep].ravel()
                )
        else:
            mesh.materials.append(old.materials[0])
            mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
        obj.data = mesh
    # A coarser backdrop continues the survey outside the detailed chase area.
    x, y, h, bad = vertex_grid(read(OUT / "elevation_1m.tif"), 20)
    inside = (x > lo[0] + 25) & (x < hi[0] - 25) & (y > lo[1] + 25) & (y < hi[1] - 25)
    backdrop = grid_mesh("Survey backdrop", x, y, h - 2, bad | inside)
    backdrop.data.materials.append(
        bpy.data.objects["surveyed terrain near"].data.materials[0]
    )
    bpy.context.view_layer.update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--frames", nargs="+", type=int)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--width", type=int, default=960)
    args = parser.parse_args()
    frames = np.array(json.loads(args.run.read_text())["frames"])
    folder = args.run.parent / args.run.stem / f"descent-{args.width}-{args.samples}"
    folder.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str((OUT / "scene.blend").resolve()))
    scene = bpy.context.scene
    setup(scene, args.width, args.width * 9 // 16, args.samples)
    scene.render.image_settings.compression = 10
    scene.camera.data.clip_start = 0.2
    ground = bpy.data.objects["surveyed terrain near"]
    local_scene(frames)
    scene.cycles.max_bounces = 1
    # Illustrative morning light from the east to illuminate Black Mountain.
    sun = bpy.data.objects["sun"]
    sun.rotation_euler = Vector((1, -0.36, 0.72)).to_track_quat("Z", "Y").to_euler()
    sun.data.energy = 4.6
    for node in scene.world.node_tree.nodes:
        if node.type == "TEX_SKY":
            node.sun_rotation = np.arctan2(1, -0.36)
            node.sun_elevation = np.arctan2(0.72, np.hypot(1, 0.36))
    pose = skier()

    def height(x, y):
        ok, q, _, _ = ground.ray_cast((x, y, 2000), (0, 0, -1))
        if not ok:
            raise ValueError("Trajectory outside near mesh")
        return q.z

    yaw = gaussian_filter1d(np.unwrap(np.radians(frames[:, 8])), 14)
    # Paint paired ski tracks on the Blender surface behind the moving skier.
    strips = []
    snow = material("Compressed snow", (0.54, 0.66, 0.79))
    for y0 in (-0.19, 0.19):
        vertices = []
        for f in frames:
            a = np.radians(f[8])
            for offset in [y0 - 0.052, y0 + 0.052]:
                x = f[1] - offset * np.sin(a)
                y = f[2] + offset * np.cos(a)
                vertices.append((x, y, height(x, y) + 0.012))
        mesh = bpy.data.meshes.new("Tracks")
        mesh.from_pydata(
            vertices,
            [],
            [(i, i + 1, i + 3, i + 2) for i in range(0, len(vertices) - 2, 2)],
        )
        mesh.materials.append(snow)
        obj = bpy.data.objects.new("Tracks", mesh)
        bpy.context.collection.objects.link(obj)
        obj.visible_shadow = False
        obj.visible_diffuse = False
        strips.append((mesh, np.array(vertices, dtype=np.float32)))
    for i in args.frames or range(len(frames)):
        path = folder / f"{i:04d}.png"
        if path.exists():
            continue
        f = frames[i]
        x, y = f[1:3]
        a = np.radians(f[8])
        u = Vector(
            (
                height(x - 0.65, y) - height(x + 0.65, y),
                height(x, y - 0.65) - height(x, y + 0.65),
                1.3,
            )
        ).normalized()
        side = u.cross(Vector((np.cos(a), np.sin(a), 0))).normalized()
        basis = Matrix((side.cross(u), side, u)).transposed()
        p = Vector((x, y, height(x, y)))
        pose(p, basis, np.radians(f[9]))
        for mesh, vertices in strips:
            co = vertices.copy()
            co[2 * i + 2 :] = vertices[2 * i]
            mesh.vertices.foreach_set("co", co.ravel())
            mesh.update()
        t = f[0]
        rise = 0.5 + 0.5 * np.cos(np.pi * min(t / 7, 1))
        rise += 0.5 - 0.5 * np.cos(np.pi * np.clip((t - frames[-1, 0] + 9) / 9, 0, 1))
        rise += 0.9 * np.exp(-(((t - 26) / 4.2) ** 2))
        angle = yaw[i] + (0.26 + 0.38 * rise) * np.cos(0.24 * t) * min(
            1, abs(t - 49) / 5
        )
        d = 5.6 + 10 * rise
        eye = p - Vector((np.cos(angle), np.sin(angle), 0)) * d
        eye.z = max(height(eye.x, eye.y) + 2.48 + 10 * rise, p.z + 3.45 + 13 * rise)
        aim(scene.camera, eye, p + Vector((0, 0, 1.15 + rise)), 25)
        scene.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
