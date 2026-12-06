# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Tasho ("TAsk Specification with receding HOrizon control", IROS 2022) is a pure-Python toolbox
for specifying robot motion skills as optimal control problems (OCPs) and deploying them as MPC
controllers. Tasks are graphs of `Variable`s, `Expression`s and `ConstraintExpression`s
(`tasho/TaskModel.py`), composed from reusable templates (`tasho/templates/`: P2P, SE3_tunnel,
JointLimits, Regularization, BoxConstraint, ConstraintSE3), transcribed by `OCPGenerator` into a
rockit (`rockit-meco`) multiple-shooting OCP and solved with CasADi (IPOPT by default).
Robot kinematics/dynamics come as pre-generated CasADi functions (Pinocchio-derived) from either
`robotsmeco` (separate repo `meco-software/robot-models-meco`) or the bundled `tasho/robot.py`
+ `models/robots/*.json`.

## Build

```bash
pip install -e .   # deps: rockit-meco, casadi<4, numpy, scipy, matplotlib, networkx, pydot, pybullet, robotsmeco (git)
```

## Run

```bash
pytest tests                      # 29 unit tests (CI used nosetests)
python examples/hello_world_AT.py # double integrator
python examples/P2P_AT.py         # Kinova point-to-point (SIMULATE=True -> PyBullet GUI)
python examples/pose_tunnel_AT.py # SE(3) tunnel following (lemniscate)
python examples/bouncing_ball.py  # multi-stage OCP
python examples/kinova_picking_obj_mpc.py  # MPC; set visualizationBullet=True for the PyBullet loop
```

`tasho/robot.py` loads `./models/robots/<name>.json` relative to the CWD, so run from the repo
root. `examples/wip/` and `examples/deprecated/` are not maintained.

## Architecture

- `TaskModel.py` (Task graph, compose/substitute), `Variable.py`, `Expression.py`, `ConstraintExpression.py`
- `OCPGenerator.py`: Task -> `task_prototype_rockit.task_context` (rockit Ocp stages, multi-stage, free time)
- `task_prototype_rockit.py`: rockit wrapper; solver setup, monitors, `generate_MPC_component` (writes .casadi/.json)
- `MPC.py`: loads the generated JSON/CasADi functions and runs receding-horizon steps (Orocos-like ports)
- `WorldSimulator.py`, `environment.py`: PyBullet simulation (GUI or DIRECT)
- `TimeOptimal.py`, `utils/` (geometry, symlin, distance computation)

## Docker (replication)

`Dockerfile` (python:3.8-slim-bookworm, casadi 3.5.5, rockit-meco 0.1.30, robotsmeco v0.0.1
installed editable from a clone so its URDFs/meshes are available to PyBullet).
Default command `docker/demo/run_demo.sh` runs pytest and `docker/demo/run_examples.py`, which
executes the five maintained examples headless (the MPC example on a patched temp copy in
PyBullet DIRECT mode) and reports IPOPT status, iterations, solve time, max NLP constraint
violation and a task-level check, ending with `[demo] RESULT: PASS|FAIL`.

```bash
docker build --progress=plain -t osrr/meco-software__tasho:demo .
docker run --rm --name osrr_tasho osrr/meco-software__tasho:demo
```

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/meco-software__tasho:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/meco-software__tasho:demo osrr/meco-software__tasho:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).
