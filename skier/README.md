# MuJoCo plane experiment

From the project root, install `mujoco==4.2.0` in the project environment, then run `python -m skier.plane` and `python -m unittest tests.test_skier_plane`.

The rigid body moves on a fixed incline. Pass signed in-plane curvature (left positive, 1/m) and braking (0–1) to `Skier.step`. MuJoCo applies gravity. The controller adds lateral force, braking, glide resistance and quadratic air drag. Braking takes priority within a shared grip limit. Parameters are illustrative. This model does not simulate individual skis or varying terrain.

## Cypress lateral demand

Run `python -m skier.demand` with NumPy, pyproj, rasterio, the private quality v1 archive and a north-up 1 m EPSG:3157 DTM at `internal-docs/artifacts/terrain/cypress/pilot.tif`. The pilot uses NRCan tile 147 cropped to 484100, 5470300, 486700, 5473400 (west, south, east, north). Contains information licensed under the Open Government Licence – Canada.

The module writes an interactive demand chart and interval CSV under `internal-docs/artifacts/physics/`. It uses measured train pairs only. The signed ratio is the lateral acceleration after gravity compensation divided by static normal acceleration on a fitted plane. The chart shows absolute values. This estimates interval demand, not maximum friction. The stricter view screens run-centered GPS elevation discrepancies and position versus velocity mismatch.

The demand chart also estimates longitudinal resistance in m/s². Adjust glide and drag to see how much residual deceleration remains. Positive residuals serve as a braking proxy when combining forces. Negative values are retained in the CSV. Chart controls do not change the simulator.

## Resistance quantiles

Install SciPy in the project environment. Run `python -m skier.demand` to generate the interval CSV including surface speed squared, then `python -m skier.quantiles`. Open `internal-docs/artifacts/physics/quantiles.html` for the chart. The accompanying JSON contains coefficients from all days together and each leave-one-day-out fit. The regression uses total inferred resistance before subtracting any drag or glide. Drag area is conditional on assumed mass and air density. Low percentiles can include sensor error and braking.

## Scripted replay

Run `python -m skier.replay` and open `internal-docs/artifacts/physics/replay.html`. Both skiers use the same feedback law on a synthetic 20° plane with explicit grip settings of 1.0 and 0.6. The 70 kg mass and provisional drag area of 0.4375 m² preserve the earlier drag area per kilogram. The replay is a controller test, not learned behavior.
