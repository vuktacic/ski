from dataset.loader import connect, quality_windows
from dataset.quality import FROZEN
from terrain import ORIGIN, OUT
from terrain.surface import Terrain
import numpy as np, rasterio
from pyproj import Transformer

t = Terrain.load()
proj = Transformer.from_crs(4326, 3157, always_xy=True)
best = None
with (
    connect(FROZEN) as db,
    rasterio.open(OUT / "source.tif") as src,
    rasterio.open(OUT / "canopy_height.tif") as canopy,
):
    for run in db.execute(
        "select * from runs where resort='Cypress Mountain' and split='train'"
    ):
        for w in quality_windows(db, run["run_id"], size=21):
            xy = (
                np.array(proj.transform([r["lon"] for r in w], [r["lat"] for r in w])).T
                - ORIGIN
            )
            z = t.height(*xy.T)
            if not z[0] - z[-1] > 35:
                continue
            err = np.array([r["altitude_m"] for r in w]) - z
            score = np.ptp(err)
            if best and score >= best[0]:
                continue
            bounds = (*np.floor(xy.min(0) - 35), *np.ceil(xy.max(0) + 35))
            try:
                h, a, b = t.patch(*bounds)
            except ValueError:
                continue
            if len(set(v.item() for v in src.sample(xy + ORIGIN))) != 1:
                continue
            if max(v.item() for v in canopy.sample(xy + ORIGIN)) > 2:
                continue
            best = (
                score,
                run["day"],
                run["run_number"],
                w[0]["seq"],
                w[-1]["seq"],
                z[0] - z[-1],
                bounds,
                xy,
                z,
            )
print(best[:7])
import mujoco as m

h, a, b = t.patch(*best[6])
lo = h.min()
span = np.ptp(h)
model = m.MjModel.from_xml_string(
    f'<mujoco><asset><hfield name="h" nrow="{len(h)}" ncol="{h.shape[1]}" size="{(b[0] - a[0]) / 2} {(b[1] - a[1]) / 2} {span} 1"/></asset><worldbody><geom type="hfield" hfield="h" pos="{(a[0] + b[0]) / 2} {(a[1] + b[1]) / 2} {lo}"/></worldbody></mujoco>'
)
model.hfield_data[:] = ((h - lo) / span).ravel()
d = m.MjData(model)
m.mj_forward(model, d)
rays = np.array(
    [
        1700
        - m.mj_rayHfield(
            model, d, 0, np.array([x, y, 1700.0]), np.array([0.0, 0.0, -1.0])
        )
        for x, y in best[-2]
    ]
)
print(h.shape, np.percentile(abs(rays - best[-1]), [50, 100]))
