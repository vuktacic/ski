"""Export the Blender scene and animated transforms for the 60 fps GPU pass."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from scipy.ndimage import gaussian_filter1d

from .descent import OUT, local_scene, skier


def coords(items, key):
    a = np.empty((len(items), 3), "f")
    items.foreach_get(key, a.ravel())
    return a


def mesh(m):
    return (
        coords(m.vertices, "co"),
        coords(m.vertices, "normal"),
        np.array([p.vertices[:] for p in m.loop_triangles], dtype="i"),
    )


def export(folder):
    frames = np.load(folder / "film.npz")["poses"]
    bpy.ops.wm.open_mainfile(filepath=str((OUT / "scene.blend").resolve()))
    local_scene(frames)
    terrain = bpy.data.objects["surveyed terrain near"]
    ground, normal, faces = mesh(terrain.data)
    trees = bpy.data.objects["trees"].data
    base = coords(trees.vertices, "co")
    size = coords(trees.attributes["size"].data, "vector")
    spin = coords(trees.attributes["turn"].data, "vector")[:, 2]
    forest = []
    for seed in range(6):
        v, _, idx = mesh(bpy.data.meshes[f"conifer {seed}"])
        select = slice(seed, None, 6)
        q = v[None, :, :] * size[select, None, :]
        c, s = np.cos(spin[select, None]), np.sin(spin[select, None])
        x, y, z = q.transpose(2, 0, 1)
        q = np.stack([x * c - y * s, x * s + y * c, z], axis=-1) + base[select, None, :]
        tri = q[:, idx, :].reshape(-1, 3, 3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None]
        forest.append(np.hstack([tri.reshape(-1, 3), n.repeat(3, axis=0)]))

    def height(x, y):
        hit, q, _, _ = terrain.ray_cast((x, y, 2000), (0, 0, -1))
        if not hit:
            raise ValueError("Outside scene")
        return q.z

    pose = skier()
    transforms = []
    centers = []
    for f in frames:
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
        p = Vector((x, y, height(x, y)))
        centers.append(tuple(p))
        pose(p, Matrix((side.cross(u), side, u)).transposed(), np.radians(f[9]))
        transforms.append([np.array(o.matrix_world) for o in pose.pieces])
    parts = []
    for i, obj in enumerate(pose.pieces):
        v, n, tri = mesh(obj.data)
        rgb = (
            obj.data.materials[0]
            .node_tree.nodes["Principled BSDF"]
            .inputs["Base Color"]
            .default_value[:3]
        )
        parts.append(
            np.c_[v, n, np.tile(rgb, (len(v), 1)), np.full(len(v), i)][tri.ravel()]
        )
    # Follow a smoothed heading, widening over the tightest bend.
    yaw = gaussian_filter1d(np.unwrap(np.radians(frames[:, 8])), 42)
    t = frames[:, 0]
    rise = 0.5 + 0.5 * np.cos(np.pi * np.minimum(t / 8, 1))
    rise += 0.5 - 0.5 * np.cos(np.pi * np.clip((t - t[-1] + 9) / 9, 0, 1))
    rise += 0.9 * np.exp(-(((t - 26) / 4.2) ** 2))
    yaw += (0.23 + 0.32 * rise) * np.cos(0.24 * t) * np.minimum(1, abs(t - 49) / 5)
    centers = np.array(centers)
    eye = centers.copy()
    eye[:, :2] -= (10 + 14 * rise)[:, None] * np.column_stack(
        [np.cos(yaw), np.sin(yaw)]
    )
    eye[:, 2] = np.maximum(
        np.array([height(x, y) for x, y in eye[:, :2]]) + 6 + 13 * rise,
        centers[:, 2] + 7 + 17 * rise,
    )
    eye = gaussian_filter1d(eye, 10, axis=0, mode="nearest")
    np.savez(
        folder / "scene.npz",
        land=np.c_[ground, normal],
        faces=faces,
        forest=np.vstack(forest),
        actor=np.vstack(parts).astype("f"),
        bones=np.asarray(transforms, "f"),
        centers=centers,
        eye=eye,
    )
    print(len(ground), len(faces), len(base), len(parts), flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
