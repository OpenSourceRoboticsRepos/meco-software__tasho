#!/usr/bin/env python3
"""Headless runner for Tasho's bundled examples (replication helper, not upstream).

Each example is executed unchanged with runpy (except kinova_picking_obj_mpc.py, whose
PyBullet part is switched from GUI to DIRECT mode on a temporary copy). After each run the
rockit/CasADi solution is inspected: IPOPT return status, iterations, wall time, max violation
of the NLP constraints (lbg <= g <= ubg) and a task-level check (goal reached, tunnel kept, ...).
Prints one "[example] <name>: PASS|FAIL ..." line per example and exits non-zero on any FAIL.
"""
import io, os, re, sys, time, runpy, contextlib, tempfile, traceback
import numpy as np
import casadi as cs

ROOT = "/tasho"
os.chdir(ROOT)
sys.path.insert(0, ROOT)
TOL = 1e-6  # constraint violation tolerance (IPOPT default constr_viol_tol is 1e-4)
results = []


def nlp_report(tc):
    sol = tc.sol
    st = sol.stats
    opti = tc.ocp._method.opti
    g = np.array(sol.sol.value(opti.g)).ravel()
    lb = np.array(sol.sol.value(opti.lbg)).ravel()
    ub = np.array(sol.sol.value(opti.ubg)).ravel()
    viol = float(max(0.0, np.max(lb - g, initial=0.0), np.max(g - ub, initial=0.0)))
    return dict(status=st["return_status"], success=bool(st["success"]), iters=st["iter_count"],
                t=st["t_wall_total"], n_g=g.size, viol=viol)


def run(path, src=None):
    """Execute an example, swallowing IPOPT's verbose output; return its globals."""
    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        if src is None:
            g = runpy.run_path(path, run_name="__main__")
        else:
            g = {"__name__": "__main__", "__file__": path}
            exec(compile(src, path, "exec"), g)
    return g, time.time() - t0, buf.getvalue()


def record(name, ok, msg):
    results.append(ok)
    print(f"[example] {name}: {'PASS' if ok else 'FAIL'}  {msg}", flush=True)


def fmt(r):
    return (f"ipopt={r['status']} iters={r['iters']} solve={r['t']*1e3:.1f} ms "
            f"n_con={r['n_g']} max_viol={r['viol']:.1e}")


def ex_hello():
    g, wall, _ = run("examples/hello_world_AT.py")
    r = nlp_report(g["OCP_gen"].tc)
    y = np.array(g["y_sol"])
    err = abs(y[-1, 0] - 1.0) + abs(y[0, 0]) + abs(y[0, 1])
    ok = r["success"] and r["viol"] < TOL and err < 1e-6
    record("hello_world_AT (double integrator 0->1, N=10)", ok,
           f"{fmt(r)} | x(0)={y[0,0]:.2e} x(T)={y[-1,0]:.6f}")


def joint_limit_viol(robot, q, qd):
    lb, ub = np.array(robot.joint_lb).ravel(), np.array(robot.joint_ub).ravel()
    vl, vu = np.array(robot.joint_vel_lb).ravel(), np.array(robot.joint_vel_ub).ravel()
    return float(max(np.max(lb - q, initial=0), np.max(q - ub, initial=0),
                     np.max(vl - qd, initial=0), np.max(qd - vu, initial=0), 0))


def ex_p2p():
    g, wall, _ = run("examples/P2P_AT.py")
    r = nlp_report(g["OCP_gen"].tc)
    robot, q, qd = g["robot"], np.array(g["qsol"]), np.array(g["q_dot_sol"])
    T = np.array(robot.fk(q[-1])[g["link_name"]])
    goal = np.array(g["goal_pose"].x) if not isinstance(g["goal_pose"].x, (cs.MX, cs.SX)) else None
    goal = np.array([[0, 1, 0, 0.6], [1, 0, 0, 0.0], [0, 0, -1, 0.25], [0, 0, 0, 1]])
    pos_err = np.linalg.norm(T[:3, 3] - goal[:3, 3])
    R = T[:3, :3].T @ goal[:3, :3]
    rot_err = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    jl = joint_limit_viol(robot, q, qd)
    ok = r["success"] and r["viol"] < TOL and pos_err < 1e-3 and rot_err < 1.0 and jl < 1e-6
    record("P2P_AT (Kinova Gen3 point-to-point, N=10, T=3 s)", ok,
           f"{fmt(r)} | final EE pos err={pos_err*1e3:.3f} mm rot err={rot_err:.3f} deg "
           f"joint pos/vel limit viol={jl:.1e} | |qd(T)|={np.linalg.norm(qd[-1]):.1e}")


def ex_tunnel():
    g, wall, _ = run("examples/pose_tunnel_AT.py")
    tc = g["OCP_gen"].tc
    r = nlp_report(tc)
    robot, q, qd = g["robot"], np.array(g["qsol"]), np.array(g["q_dot_sol"])
    st = g["OCP_gen"].stage_tasks[0]
    s_name = [k for k in st.variables if k.endswith("prog_var") or k.startswith("prog_var")]
    _, s = tc.sol_sample(st.variables[s_name[0]].x) if s_name else (None, None)
    path_fun = g["SE3_path_fun"]
    errs = []
    for k in range(q.shape[0]):
        T = np.array(robot.fk(q[k])[g["link_name"]])
        P = np.array(cs.DM(path_fun(float(np.array(s).ravel()[k]))))
        errs.append(np.linalg.norm(T[:3, 3] - P[:3, 3]))
    errs = np.array(errs)
    jl = joint_limit_viol(robot, q, qd)
    s_end = float(np.array(s).ravel()[-1])
    tun = g["trans_tunnel_size"]
    inside = int(np.sum(errs <= tun + 1e-4))
    # the tunnel is a *soft* (L1-penalised) constraint in the SE3Tunnel template, so it is reported,
    # not required; PASS = IPOPT success, hard constraints satisfied, progress 0->1, joint limits kept
    ok = r["success"] and r["viol"] < 1e-5 and abs(s_end - 1) < 1e-6 and jl < 1e-6
    record("pose_tunnel_AT (Kinova lemniscate SE(3) tunnel, N=30, T=3 s)", ok,
           f"{fmt(r)} | progress '{s_name[0]}' 0->{s_end:.3f}; soft trans tunnel ({tun*1e3:.0f} mm): "
           f"{inside}/{len(errs)} nodes inside, max dev={errs.max()*1e3:.1f} mm, mean dev={errs.mean()*1e3:.1f} mm; "
           f"joint limit viol={jl:.1e}")


def ex_ball():
    g, wall, _ = run("examples/bouncing_ball.py")
    tc, gen = g["OCP_gen"].tc, g["OCP_gen"]
    r = nlp_report(tc)
    xs, ts = [], []
    for i in range(g["number_bounces"]):
        t, x = tc.sol_sample(gen.stage_tasks[i].variables["pos_x"].x, stage=i)
        _, y = tc.sol_sample(gen.stage_tasks[i].variables["pos_y"].x, stage=i)
        xs.append((float(x[-1]), float(y[-1]), float(np.min(y))))
        ts.append(float(t[-1] - t[0]))
    ok = r["success"] and r["viol"] < TOL and abs(xs[-1][0] - g["goal_x"]) < 1e-6 and min(v[2] for v in xs) > -1e-6
    record("bouncing_ball (5-stage multi-stage OCP, free time)", ok,
           f"{fmt(r)} | x at bounces=" + ",".join(f"{v[0]:.3f}" for v in xs) +
           f" (goal {g['goal_x']}) stage durations=" + ",".join(f"{t:.3f}" for t in ts) + " s")


def ex_mpc():
    path = "examples/kinova_picking_obj_mpc.py"
    src = open(path).read()
    # headless: enable the PyBullet closed loop but in DIRECT mode; fix absolute model paths and
    # the missing 'cube_small copy.urdf' (marker cube for the predicted position, no collision)
    marker = os.path.join(ROOT, "models/objects/cube_small_marker.urdf")
    u = open(os.path.join(ROOT, "models/objects/cube_small.urdf")).read()
    open(marker, "w").write(re.sub(r"<collision>.*?</collision>", "", u, flags=re.S))
    src = src.replace("visualizationBullet = False", "visualizationBullet = True")
    src = src.replace("bullet_gui=True", "bullet_gui=False")
    src = src.replace('"/models/objects/cube_small copy.urdf"', repr(marker))
    src = src.replace('"/models/', '"' + ROOT + '/models/')
    src = src.replace("obj.end_simulation()", "_ee = p.getLinkState(kinovaID, 7)[0]; _cube = p.getBasePositionAndOrientation(cubeID)[0]\n    obj.end_simulation()")
    wd = tempfile.mkdtemp()
    os.symlink(os.path.join(ROOT, "models"), os.path.join(wd, "models"))  # tasho.robot loads ./models/robots
    cwd = os.getcwd(); os.chdir(wd)
    try:
        g, wall, out = run(os.path.join(ROOT, path), src)
    finally:
        os.chdir(cwd)
    r = nlp_report(g["tc"])
    M = g["MPC_component"]
    steps = len(g["q_log"])
    terminated = "termination_criteria_true" in M.event_output_port
    st = np.array(M.solver_times[1:] if len(M.solver_times) > 1 else M.solver_times)
    pred = np.array(g["predicted_pos_log"][-1]).ravel()
    q_last = np.array(g["q_log"][-1]).ravel()
    T = np.array(g["robot"].fk(q_last)[7])
    d_pred = np.linalg.norm(T[:3, 3] - (pred + np.array([0, 0, 0.05])))
    d_cube = np.linalg.norm(np.array(g["_ee"]) - np.array(g["_cube"]))
    ok = r["success"] and terminated and steps < g["horizon_size"] * 100
    record("kinova_picking_obj_mpc (MPC pick-up of moving cube, PyBullet DIRECT)", ok,
           f"initial OCP {fmt(r)} | MPC steps={steps} (dt={g['t_mpc']} s) termination monitor fired={terminated} "
           f"| MPC solve time mean={st.mean()*1e3:.1f} ms max={st.max()*1e3:.1f} ms | final EE-to-goal err="
           f"{d_pred*1e3:.1f} mm, EE-to-cube centre (PyBullet)={d_cube*1e3:.1f} mm")


for f in [ex_hello, ex_p2p, ex_tunnel, ex_ball, ex_mpc]:
    try:
        f()
    except Exception:
        traceback.print_exc()
        record(f.__name__, False, "exception")

print(f"[examples] {sum(results)}/{len(results)} passed", flush=True)
sys.exit(0 if all(results) else 1)
