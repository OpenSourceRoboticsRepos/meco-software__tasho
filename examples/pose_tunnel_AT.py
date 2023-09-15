# Shows an example of how two tasks (tunnel following by a dis-embodied end effector and a point-to-point motion by kinova)
# can be composed after slight modifications to quickly program a tunnel following robot motion planner


import casadi as cs
from time import sleep
from tasho import TaskModel
from tasho.templates.P2P import P2P
from tasho.templates.SE3_tunnel import SE3Tunnel
from robotsmeco import Robot as rob
from tasho.OCPGenerator import OCPGenerator
import numpy as np


# Use the SIMULATE variable to enable simulation on PyBullet
SIMULATE = True

vel_limit = cs.DM(0.5) #m/s
acc_limit = cs.DM(2.0) #m/s^2

trans_tunnel_size = cs.DM(0.02)
rot_tunnel_size = cs.DM(30/3.14159/180)

case = 1

if case == 1:
    robot = rob.Robot("kinova")
    link_name = 7
    a_p = 0.2
    z_p = 0.1
    SE3_path_fun = lambda s : cs.vertcat(
                        cs.horzcat(cs.DM([[0, 1, 0], [1, 0, 0], [0, 0, -1]]), 
                            cs.vertcat(0.6+z_p*cs.sin(s*(4*np.pi)), 0.0+a_p*cs.sin(s*(2*np.pi)), 0.25+a_p*cs.sin(s*(2*np.pi))*cs.cos(s*(2*np.pi)))), 
                        cs.DM([0, 0, 0, 1]).T)
    q0 = [ 0.42280387,  1.56128753, -2.07387664,  1.1543891,   1.7809308,   2.03112421,
   4.02677039]
    # np.random.random(10)
    # q0 = np.random.random((7,1))


tunnel_floating_EE, _ = SE3Tunnel("contouring", SE3_path_fun, vel_limit, acc_limit, trans_tunnel_size, rot_tunnel_size)
tunnel_floating_EE.write_task_graph("disembodied_tunnel", print_level=2)

robot.set_joint_acceleration_limits(lb=-360*3.14159/180, ub=360*3.14159/180)
ndof = robot.nq

# # Using the template to create the P2P task
robot.set_joint_acceleration_limits(lb = -cs.MX(360*3.14159/18), ub = cs.MX(360*3.14159/18))
task_P2P, _ = P2P(robot, link_name, 0.001)

task_P2P.write_task_graph("before_removal", print_level=2)
TaskModel.entity_accessible_by_name(task_P2P, tunnel_floating_EE)
# Removing the goal pose of P2P because not relevant for tunnel-following
task_P2P.remove_expression(task_P2P("EE_goal"))
task_P2P.write_task_graph("after_removal", print_level=2)

# Substituting the SE3_traj in tunnel-following with the fk_pose of the robot
tunnel_task = TaskModel.compose("tunnel_following", tunnel_floating_EE, task_P2P)# .include_subtask(task_P2P)


tunnel_task.write_task_graph("Composed tunnel task", print_level=2)

# substitute the free SE(3) in SE3_tunnel with the robot end-effector pose
tunnel_task.substitute_expression(tunnel_floating_EE("floating_EE"), task_P2P("pose_7"))

# Including task_P2P within to create the tunnel-following tas
tunnel_task.write_task_graph("after_sub.svg")

tunnel_task.add_path_constraints((task_P2P('qd').T@task_P2P('qd')).objective())


# Uncomment the following line to generate the task graph
# tunnel_task.write_task_graph("tunnel_following.svg")
# task_P2P.write_task_graph("task_tunnel_p2p.svg")


# Substituting a variable
horizon_steps = 30
horizon_period = 5
tunnel_task.T0.value = horizon_period
OCP_gen = OCPGenerator(tunnel_task, False, {"horizon_steps":horizon_steps})
q_ocp = task_P2P('q')
q0_ocp = task_P2P('q0')

OCP_gen.set_initial(q_ocp, q0)
OCP_gen.set_value(q0_ocp, q0)

# OCP_gen.tc.set_ocp_solver(
#     "ipopt", 
#     {"ipopt":{"linear_solver":"ma27"}} 
# )
OCP_gen.solve()

# from rockit import external_method
# method = external_method('rockit_fatrop_plugin',N=30, intg='rk')
# OCP_gen.stages[0].method(method)

# OCP_gen.tc.solve_ocp()
# meth = OCP_gen.tc.stages[0]._method
# tc = OCP_gen.tc
# tc.stages[0]._method.solver(p_global = meth.global_params_value, x0 = meth.x0, u0 = meth.u0)
# tc.stages[0]._method.solver(p_global = meth.global_params_value, x0 = meth.x0, u0 = meth.u0)
# tc.stages[0]._method.solver(p_global = meth.global_params_value, x0 = meth.x0, u0 = meth.u0)
# # OCP_gen.tc.stages[0]._method.solve(OCP_gen.tc.stages[0])

# st = OCP_gen.stage_tasks[0]
# print(OCP_gen.tc.sol_sample(st.expressions['SE3_path_contouring'].x))
t_grid, qsol = OCP_gen.sol_sample(q_ocp)
# print(qsol)
t_grid, q_dot_sol = OCP_gen.sol_sample(task_P2P('qd'))


if SIMULATE:
    # Visualization
    from tasho import WorldSimulator
    import pybullet as p
    obj = WorldSimulator.WorldSimulator()

    # Add robot to the world environment
    position = [0.0, 0.0, 0.0]
    orientation = [0.0, 0.0, 0.0, 1.0]
    robotID = obj.add_robot(position, orientation, robot.name)
    joint_indices = [0, 1, 2, 3, 4, 5, 6]

    obj.resetJointState(robotID, joint_indices, q0)

    for i in range(horizon_steps + 1):
        sleep(horizon_period/horizon_steps)
        obj.resetJointState(
            robotID, joint_indices, qsol[i]
        )

    sleep(0.5)
    obj.end_simulation()