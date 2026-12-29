import subprocess
import numpy as np
from pyproj import Transformer
from dataset.loader import connect
from dataset.quality import FROZEN
from local_paths import ARTIFACTS

folder = ARTIFACTS / "terrain/cypress"
with connect(FROZEN) as db:
    rows = list(
        db.execute(
            "select run_id,lon,lat,altitude_m,time_s,observed from assessed join runs using(run_id) where resort='Cypress Mountain' and eligible order by run_id,seq"
        )
    )
ids, lon, lat, alt, t, obs = zip(*rows)
x, y = Transformer.from_crs(4326, 3157, always_xy=True).transform(lon, lat)
z = np.array(
    subprocess.check_output(
        ["gdallocationinfo", "-geoloc", "-valonly", str(folder / "pilot.tif")],
        input="".join(f"{a} {b}\n" for a, b in zip(x, y)),
        text=True,
    ).split(),
    dtype=float,
)
assert len(z) == len(rows)
print(len(rows), sum(obs), len(set(ids)), sum(z == -32767), z.min(), z.max())
m = np.array(obs, dtype=bool)
a = np.array(alt, dtype=float)
print("bias", np.percentile((a - z)[m & (z != -32767)], [10, 50, 90]))
diff = []
for rid in set(ids):
    k = np.flatnonzero((np.array(ids) == rid) & m & (z != -32767))
    for i, j in zip(k, k[10:]):
        if 9.8 <= t[j] - t[i] <= 10.2:
            diff.append(abs((a[j] - a[i]) - (z[j] - z[i])))
print("10s", len(diff), np.percentile(diff, [50, 90]))
print("valid obs", sum(m & (z != -32767)))
for missing in [True, False]:
    k = (z == -32767) == missing
    print(
        missing,
        len(set(np.array(ids)[k])),
        np.min(np.array(x)[k]),
        np.max(np.array(x)[k]),
        np.min(np.array(y)[k]),
        np.max(np.array(y)[k]),
    )
