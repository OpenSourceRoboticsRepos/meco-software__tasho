"""
A simple point-to-point motion task
"""

from time import sleep
from rockit import external_method
from tasho.templates.P2P import P2P
import tasho.TaskModel as TM
from robotsmeco import Robot as rob
from tasho.OCPGenerator import OCPGenerator
import numpy as np
import casadi as cs

# Use the SIMULATE variable to enable simulation on PyBullet
SIMULATE = True
case = 2

np.random.seed(1)

if case == 1:
    robot = rob.Robot("kinova")
    link_name = 7
    goal_pose = np.array(
            [[0, 1, 0, 0.6], [1, 0, 0, 0.0], [0, 0, -1, 0.25], [0, 0, 0, 1]]
        )
    q0 = [0.13076655
 ,0.11693502
 ,0.25824743
 ,0.24766357
 ,0.65510748
 ,0.56128428
 ,0.0711551 ]   # q0 = np.random.random((7,1))

elif case == 2:
    robot = rob.Robot("iiwa7")
    link_name = 7
    goal_pose = np.array(
            [[0, 1, 0, 0.6], [0, 0, -1, 0.0], [-1, 0, 0, 0.4], [0, 0, 0, 1]]
        )
    q0 = [0.21207505,
 0.72124042,
 0.40348726,
 0.19127458,
 0.56500338,
 0.92067654,
 0.0725751 ,]
    q0 = np.random.random((7,1))
    
# robot.name = ""
max_joint_acc = 360*3.14159/180
robot.set_joint_acceleration_limits(lb=cs.MX([-max_joint_acc]*robot.nq), ub=cs.MX([max_joint_acc]*robot.nq))
ndof = robot.nq

# Using the template to create the P2P task
task_P2P, _ = P2P(robot, link_name, 1e-2)

TM.entity_accessible_by_name(task_P2P)

task_P2P.write_task_graph("P2P_task_graph", print_level=2)

# Adjusting the regularization for better convergence
#reg_jacc = task_P2P.constraint_expressions['reg_qdd_'+robot.name].change_weight(0.1)
# task_P2P.add_path_constraints(Regularization(task_P2P.variables['qd_'+robot.name], 1))

horizon_steps = 20
horizon_period = 3.0
OCP_gen = OCPGenerator(task_P2P, False, {"time_period": horizon_period, "horizon_steps":horizon_steps})
import time
time_data = []
failed_times = 0

OCP_gen.set_value(task_P2P("EE_goal"), goal_pose)
OCP_gen.tc.set_ocp_solver(
            "ipopt", 
            {"expand":True, "ipopt":{"linear_solver":"ma27", "print_level":2}}
        )
for i in range(10):
    try:
        OCP_gen.set_value(task_P2P("q0"), q0)
        OCP_gen.set_initial(task_P2P("q"), q0)
        # print(q0)

        #Use the HSL ma27 for faster solutions
        
        tic = time.time()
        OCP_gen.tc.solve_ocp()
        time_data.append(time.time() - tic)
    except:
        print("\n\n\n\nFailed. \n\n\n\n")
        failed_times += 1
    np.random.seed(i+2)
    q0 = np.random.random((7,1))
    
print(f"failed times = {failed_times}")
print(f"time average = {sum(time_data)/(1000-failed_times)} and list = {time_data}")
# OCP_gen.tc.solve_ocp()
OCP_gen.set_value(task_P2P("q0"), q0)
OCP_gen.set_initial(task_P2P("q"), q0)
print(q0)

#Use the HSL ma27 for faster solutions
OCP_gen.tc.set_ocp_solver(
    "ipopt", 
    {"ipopt":{"linear_solver":"ma27"}}
)
OCP_gen.tc.solve_ocp()

# method = external_method('rockit_fatrop_plugin',N=20, intg='rk')
# OCP_gen.stages[0].method(method)
# OCP_gen.tc.solve_ocp()
# meth = OCP_gen.tc.stages[0]._method
# tc = OCP_gen.tc
# tc.stages[0]._method.solver(p_global = meth.global_params_value, x0 = meth.x0, u0 = meth.u0)
# tc.stages[0]._method.solver(p_global = meth.global_params_value, x0 = meth.x0, u0 = meth.u0)
# tc.stages[0]._method.solver(p_global = meth.global_params_value, x0 = meth.x0, u0 = meth.u0)



# OCP_gen.tc.stages[0]._method.solve()

t_grid, qsol = OCP_gen.sol_sample(task_P2P("q"))
t_grid, q_dot_sol = OCP_gen.sol_sample(task_P2P("qd"))

# import a .mat file below
# import scipy.io as sio
# data = sio.loadmat('/home/ajay/qtraj7.mat')
# if SIMULATE:
#     # Visualization
#     from tasho import WorldSimulator
#     import pybullet as p

#     obj = WorldSimulator.WorldSimulator()

#     # Add robot to the world environment
#     position = [0.0, 0.0, 0.0]
#     orientation = [0.0, 0.0, 0.0, 1.0]
#     robotID = obj.add_robot(position, orientation, robot.name)
#     joint_indices = [0, 1, 2, 3, 4, 5, 6]

#     obj.resetJointState(robotID, joint_indices, data['q_traj'][:, 0])
#     # sleep(20)

#     for i in range(2000):
#         sleep(0.005)
#         obj.resetJointState(
#             robotID, joint_indices, data['q_traj'][:, i]
#     )

#     # sleep(0.001)
#     obj.end_simulation()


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
        sleep(horizon_period*0.5/horizon_steps)
        obj.resetJointState(
            robotID, joint_indices, qsol[i]
    )

    sleep(0.5)
    obj.end_simulation()

