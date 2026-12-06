---
venue: IROS
year: 2022
repo: meco-software__tasho
url: https://gitlab.kuleuven.be/meco-software/tasho
commit: b10d1ae
paper: "Tasho: A Python Toolbox for Rapid Prototyping and Deployment of Optimal Control Problem-Based Complex Robot Motion Skills"
languages: Python, Jupyter Notebook
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/demo/run_demo.sh, docker/demo/run_examples.py
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: bundled (robot models in repo + robot-models-meco v0.0.1 cloned at build)
demo: pytest (29 unit tests) + 5 bundled examples headless (hello world, Kinova P2P, SE(3) tunnel following, multi-stage bouncing ball, closed-loop MPC pick-up of a moving cube in PyBullet DIRECT) with IPOPT status, solve time and constraint-violation checks
run_command: docker build --progress=plain -t osrr/meco-software__tasho:demo . && docker run --rm --name osrr_tasho osrr/meco-software__tasho:demo
result: success
result_detail: pytest 29 passed; 5/5 examples Solve_Succeeded, max NLP constraint viol <= 2.1e-8 (P2P 104 ms/132 it, final EE err 0.000 mm/0.08 deg; tunnel 208 ms; ball 21 ms, x=10.000 after 5 bounces; MPC 97 steps, 26 ms/step, termination reached)
fixes: pin era versions (casadi 3.5.5, rockit-meco 0.1.30, robotsmeco v0.0.1, pybullet 3.2.5, numpy 1.22); bullseye-security 404 -> bookworm base; robotsmeco installed editable from clone because its pip package omits URDFs/meshes needed by PyBullet; MPC example run on temp copy with GUI->DIRECT, absolute /models paths fixed, missing 'cube_small copy.urdf' replaced by collision-free marker, ./models symlink in temp CWD
image_size: 1.59 GB
build_minutes: 4
work_minutes: 40
date: "2026-12-05"
---

## Summary

Tasho (KU Leuven MECO) is a pure-Python OCP/MPC task-specification toolbox on top of rockit and
CasADi. No upstream Dockerfile. A Python 3.8 image with paper-era pins (March 2022) builds
cleanly; the 29 upstream unit tests pass and the five maintained examples (including the
closed-loop MPC object pick-up, run in PyBullet DIRECT mode) solve successfully with IPOPT,
satisfying all hard constraints. Headless, CPU-only, ~10 s total runtime.

## Repository

- HEAD `b10d1ae` (2022-03-30, "wip notebooks"). Package `tasho/`, `tests/` (9 files, 29 tests),
  `examples/` (5 maintained + `wip/`, `deprecated/`, notebooks), `models/` (robot JSON/CasADi
  functions, object URDFs).
- Depends on `robotsmeco` (gitlab.kuleuven.be/meco-software/robot-models-meco, still reachable;
  tag v0.0.1 = 2022-02-15 used), `rockit-meco>=0.1.28`, `casadi<4`, pybullet.
- CI (`.gitlab-ci.yml`) ran nosetests and all non-wip examples; mirrored here with pytest.

## Steps

1. Read README/setup.py/CI. Chose versions of March 2022: casadi 3.5.5 (bundles IPOPT+MUMPS),
   rockit-meco 0.1.30 (2022-02-19), robotsmeco v0.0.1, pybullet 3.2.5 (cp38 wheel), numpy 1.22.3.
2. First build on `python:3.8-slim-bullseye`: `apt-get install` failed with
   `404 Not Found ... bullseye-security ... perl-base 5.32.1-4+deb11u5` -> switched to
   `python:3.8-slim-bookworm`; build OK (~1 min for pip layer).
3. `pytest tests`: 29 passed in 5 s (only a SyntaxWarning `is not` with literal in OCPGenerator).
4. Wrote `docker/demo/run_examples.py`: runs examples via runpy, then inspects
   `tc.sol.stats` (return_status, iter_count, t_wall_total) and evaluates
   `opti.g` vs `lbg/ubg` from rockit's internal Opti for the max constraint violation, plus
   task checks (FK of final configuration vs goal, path deviation, joint limits, bounce positions).
5. Tunnel example: first checked the 20 mm translational tunnel as a hard requirement and it
   "failed" (max deviation 109 mm). Verified with the solver's own expression
   `trans_error_SE3_traj_contouring_vs_goal` that this is the actual solution: in the
   `SE3Tunnel` template the tunnel is a *soft* L1-penalised constraint (weight 20), so it is now
   reported rather than required.
6. MPC example (`kinova_picking_obj_mpc.py`): by default it only solves the initial OCP; the MPC
   loop requires `visualizationBullet=True` with a PyBullet GUI. Run on a patched in-memory copy:
   GUI->DIRECT, `"/models/..."` absolute paths -> `/tasho/models/...`, missing
   `cube_small copy.urdf` -> generated collision-free copy of `cube_small.urdf`, temp CWD with
   `models` symlink (tasho/robot.py loads `./models/robots/*.json`).
   Errors along the way: `FileNotFoundError: ./models/robots/kinova.json` (CWD) and
   `URDF file .../robotsmeco/robots/Kinova/Gen3/kortex_description/urdf/JACO3_URDF_V11.urdf not found`
   (robotsmeco's MANIFEST.in only packages .json/.casadi) -> Dockerfile now clones v0.0.1 and
   installs it with `pip install -e`.
7. Rebuilt; default `docker run` -> `[demo] RESULT: PASS`.

## Result

```
[demo] python 3.8.20, casadi 3.5.5, rockit-meco 0.1.30
[demo] === unit tests (tests/) ===
29 passed, 1 warning in 4.95s
[demo] === examples (examples/*.py, headless) ===
[example] hello_world_AT (double integrator 0->1, N=10): PASS  ipopt=Solve_Succeeded iters=1 solve=1.0 ms n_con=24 max_viol=2.2e-16 | x(0)=0.00e+00 x(T)=1.000000
[example] P2P_AT (Kinova Gen3 point-to-point, N=10, T=3 s): PASS  ipopt=Solve_Succeeded iters=132 solve=112.7 ms n_con=375 max_viol=9.1e-09 | final EE pos err=0.000 mm rot err=0.081 deg joint pos/vel limit viol=0.0e+00 | |qd(T)|=0.0e+00
[example] pose_tunnel_AT (Kinova lemniscate SE(3) tunnel, N=30, T=3 s): PASS  ipopt=Solve_Succeeded iters=41 solve=223.9 ms n_con=1225 max_viol=8.9e-16 | progress 'prog_var_contouring' 0->1.000; soft trans tunnel (20 mm): 8/31 nodes inside, max dev=109.0 mm, mean dev=48.2 mm; joint limit viol=0.0e+00
[example] bouncing_ball (5-stage multi-stage OCP, free time): PASS  ipopt=Solve_Succeeded iters=21 solve=27.1 ms n_con=434 max_viol=5.0e-09 | x at bounces=1.401,4.100,6.393,8.343,10.000 (goal 10) stage durations=0.401,0.773,0.657,0.558,0.475 s
[example] kinova_picking_obj_mpc (MPC pick-up of moving cube, PyBullet DIRECT): PASS  initial OCP ipopt=Solve_Succeeded iters=15 solve=18.6 ms n_con=371 max_viol=2.1e-08 | MPC steps=97 (dt=0.05 s) termination monitor fired=True | MPC solve time mean=27.1 ms max=36.4 ms | final EE-to-goal err=18.4 mm, EE-to-cube centre (PyBullet)=58.1 mm
[examples] 5/5 passed
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/meco-software__tasho.git
cd meco-software__tasho
docker build --progress=plain -t osrr/meco-software__tasho:demo .
docker run --rm --name osrr_tasho osrr/meco-software__tasho:demo
# only tests / only examples
docker run --rm --name osrr_tasho osrr/meco-software__tasho:demo pytest -q tests
docker run --rm --name osrr_tasho osrr/meco-software__tasho:demo python3 docker/demo/run_examples.py
```

## Limitations / notes

- Solve times are IPOPT with MUMPS (HSL/ma27 not available); paper timings used other setups.
- The tunnel-following example leaves the 20 mm translational tunnel at 23/31 nodes (max 109 mm)
  because the tunnel is a soft L1 penalty in the template; hard constraints are satisfied.
- MPC example: the termination monitor (EE translation error < 20 mm to the predicted cube pose)
  fired after 97 steps (4.85 s sim); "EE-to-cube 58 mm" is measured from PyBullet link 7 origin to
  the cube centre (link frame differs from the gripper tip). Per-step MPC solves 26-37 ms, i.e.
  within the 50 ms sample time. PyBullet warns that `end_effector_link.STL` cannot be parsed (visual only).
- Code generation/JIT paths (`codegen=True`) and the Orocos/real-robot deployment were not exercised;
  `examples/wip`, `examples/deprecated` and notebooks not run. No ROS, no GPU needed.
