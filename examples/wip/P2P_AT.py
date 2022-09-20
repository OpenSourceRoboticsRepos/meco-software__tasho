"""
A simple point-to-point motion task
"""

from time import sleep
from tasho.templates.P2P import P2P
from tasho.templates.Regularization import Regularization
from robotsmeco import Robot as rob
from tasho.OCPGenerator import OCPGenerator
import numpy as np
import casadi as cs

# Use the SIMULATE variable to enable simulation on PyBullet
SIMULATE = True

case = 1

if case == 1:
    robot = rob.Robot("kinova")
    link_name = 7
    goal_pose = np.array(
            [[0, 1, 0, 0.6], [1, 0, 0, 0.0], [0, 0, -1, 0.25], [0, 0, 0, 1]]
        )
    q0 = [1.0193752249977548, -0.05311582280659044, -2.815452580946695,
        1.3191046402052224, 2.8582660722530533, 1.3988994390898029,1.8226311094569714,
    ]
elif case == 2:
    robot = rob.Robot("franka_panda")
    link_name = 7
    goal_pose = np.array(
            [[-1, 0, 0, 0.6], [0, 1, 0, 0.35], [0, 0, -1, 0.25], [0, 0, 0, 1]]
        )
    q0 = [-2.41764669e-01,  2.46839298e-01,  2.56913581e-01, -1.96144913e+00,
  -8.14570796e-02,  2.19022196e+00, -2.29644958e+00]
    q0 = [0]*7
    
# robot.name = ""
max_joint_acc = 360*3.14159/180
robot.set_joint_acceleration_limits(lb=cs.MX([-max_joint_acc]*robot.nq), ub=cs.MX([max_joint_acc]*robot.nq))
ndof = robot.nq

# Using the template to create the P2P task
task_P2P, vars = P2P(robot, link_name, cs.DM(0.001))

task_P2P.write_task_graph("after_sub.svg")

# Adjusting the regularization for better convergence
#reg_jacc = task_P2P.constraint_expressions['reg_qdd_'+robot.name].change_weight(0.1)
#task_P2P.add_path_constraints(Regularization(task_P2P.variables['qd_'+robot.name], 1))

horizon_steps = 10
horizon_period = 3.0
OCP_gen = OCPGenerator(task_P2P, False, {"time_period": horizon_period, "horizon_steps":horizon_steps})
#q_ocp = OCP_gen.stage_tasks[0].variables['q_'+robot.name].x
#OCP_gen.tc.set_initial(q_ocp, q0)

OCP_gen.set_value(vars[0], goal_pose)
OCP_gen.set_value(vars[1], q0)

OCP_gen.tc.set_ocp_solver(
    "ipopt", 
    # {"ipopt":{"linear_solver":"ma27"}}
)

OCP_gen.tc.solve_ocp()

t_grid, qsol = OCP_gen.sol_sample(vars[2])
t_grid, q_dot_sol = OCP_gen.sol_sample(vars[3])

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