from time import sleep
from copy import deepcopy
import numpy as np

from robotsmeco import Robot as rob
import tasho.TaskModel as TashoTM
from tasho.OCPGenerator import OCPGenerator
from tasho.templates.Regularization import Regularization

from tasho.templates.P2P import P2P



print("Implements the multi-stage robot bin-picker")

SIMULATE_IN_PYBULLET = False
GENERATE_TASK_GRAPHS = False

####################################################
## Define the robot to use
####################################################
robot = rob.Robot("ur10", analytical_derivatives = False)

MAX_JOINT_ACCELERATION = 100 * 3.14159 / 180
MAX_JOINT_VELOCITY = 40 * 3.14159 / 180

## Optinally, set custom joint limits
robot.set_joint_acceleration_limits(lb = -MAX_JOINT_ACCELERATION, ub = MAX_JOINT_ACCELERATION)
robot.set_joint_velocity_limits(lb = -MAX_JOINT_VELOCITY, ub = MAX_JOINT_VELOCITY)

## Define initial joint configuration of the robot
q0_start = [ 0.753, -1.544,  1.627, -1.654, -1.570, 0.753]

####################################################
## Use the P2P task template to set up the task
####################################################
## Select link number 6 (end-effector) as link of interest in the P2P task.
LINK_NUMBER = 6
task_P2P, _ = P2P(robot, LINK_NUMBER, 0.001)
## Make the task variables accesible by name
TashoTM.entity_accessible_by_name(task_P2P)
## Add a regularization cost to the joint accelerations qdd
task_P2P.add_path_constraints(Regularization(task_P2P('qdd'), weight = 1.0))
## Add the final time of the task (Tf) to the objective of the OCP
task_P2P.add_terminal_constraints((task_P2P.Tf@10.0).objective())

if GENERATE_TASK_GRAPHS:
    task_P2P.write_task_graph("task_p2p_original")

## Create a second task, as a copy of the first one
## This task will be "concatenated/appended" to the first one,
## creating a second stage for the OCP.
task_P2P_second_stage = deepcopy(task_P2P)


## Remove the terminal constraint on qd = 0, which has a name "stationary_qd"
## You can check the names in the task's graph
task_P2P.remove_terminal_constraints(task_P2P("stationary_qd"))


##########################################################################
## Use Tasho's OCPGenerator to transcribe the task into an OCP formulation
##########################################################################
HORIZON_STEPS = 10
HORIZON_PERIOD = 3.0
OCP_gen = OCPGenerator(
                task = task_P2P,
                Free_Time = True,
                discretization_settings = {
                    "time_period": HORIZON_PERIOD, 
                    "horizon_steps":HORIZON_STEPS
                }
            )

if GENERATE_TASK_GRAPHS: 
    task_P2P.write_task_graph("task_p2p_after_removal")

####################################################
## Set-up the second stage of the OCP
####################################################
## Remove the expression (and constraints) related to the parameter q0,
## since they are not needed in the second stage.
task_P2P_second_stage.remove_expression(task_P2P("q0"))
## Remove the constraint imposing initial joint velocity equal to 0.
task_P2P_second_stage.remove_initial_constraints(task_P2P("stationary_qd"))

if GENERATE_TASK_GRAPHS: 
    task_P2P_second_stage.write_task_graph("task_p2p_2")

## Append the second task (task_P2P_second_stage) to the first one in the OCP generator
OCP_gen.append_task(
                task = task_P2P_second_stage,
                Free_Time = True,
                discretization_settings = {'horizon_steps':HORIZON_STEPS}
            )


####################################################
## Define values for initial guesses and parameters
####################################################
## Define initial guess for the joint positions variable in task_P2P
## Here, we use the initial joint configuration q0_start as initial guess.
OCP_gen.set_initial(task_P2P("q"), q0_start)

## Define desired pre-grasp and grasp poses for this multi-stage bin-picking task
goal_pregrasp = np.array(
        [[0.0, 0.0, 1.0, 0.5],
        [0.0, 1.0, 0.0, 0.3],
        [-1.0, 0.0, 0.0, 0.4],
        [0.0, 0.0, 0.0, 1.0]])

goal_grasp = deepcopy(goal_pregrasp)
goal_grasp[2,3] -= 0.2

## Set the values of the parameters
OCP_gen.set_value(task_P2P("q0"), q0_start)
OCP_gen.set_value(task_P2P("EE_goal"), goal_pregrasp, stage = 0)
OCP_gen.set_value(task_P2P("EE_goal"), goal_grasp, stage = 1)

################################################
## Solve the optimal control problem
################################################
OCP_gen.solve()

################################################
## Post-process the solution
################################################
t_grid, qsol = OCP_gen.sol_sample(task_P2P("q"), stage = 0)
_, q_dot_sol = OCP_gen.sol_sample(task_P2P("qd"), stage = 0)
t_grid2, qsol2 = OCP_gen.sol_sample(task_P2P("q"), stage = 1)

################################################
## Simulate the optimal trajectory
################################################
if SIMULATE_IN_PYBULLET:
    # Visualization
    from tasho import WorldSimulator

    obj = WorldSimulator.WorldSimulator()

    # Add robot to the world environment
    position = [0.0, 0.0, 0.0]
    orientation = [0.0, 0.0, 0.0, 1.0]
    robotID = obj.add_robot(position, orientation, robot.name)
    joint_indices = [1, 2, 3, 4, 5, 6]

    obj.resetJointState(robotID, joint_indices, q0_start)

    for i in range(HORIZON_STEPS):
        sleep(HORIZON_PERIOD*0.5/HORIZON_STEPS)
        obj.resetJointState(
            robotID, joint_indices, qsol[i]
        )

    for i in range(HORIZON_STEPS + 1):
        sleep(t_grid2[1] - t_grid2[0])
        obj.resetJointState(
            robotID, joint_indices, qsol2[i]
        )  
    sleep(0.5)
    obj.end_simulation()
