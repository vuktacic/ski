# MuJoCo plane experiment

From the project root, install `mujoco==4.2.0` in the project environment, then run `python -m skier.plane` and `python -m unittest tests.test_skier_plane`.

The rigid body moves on a fixed incline. Pass signed in-plane curvature (left positive, 1/m) and braking (0–1) to `Skier.step`. MuJoCo applies gravity. The controller adds lateral force, braking, glide resistance and quadratic air drag. Braking takes priority within a shared grip limit. Parameters are illustrative. This model does not simulate individual skis or varying terrain.
