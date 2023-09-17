"""
A simple point-to-point motion task
"""

from time import sleep, time
import numpy as np

from robotsmeco import Robot as rob
import tasho.TaskModel as TashoTM
from tasho.OCPGenerator import OCPGenerator
from tasho.templates.P2P import P2P

np.random.seed(1)

# Use the SIMULATE_IN_PYBULLET variable to enable simulation on PyBullet
SIMULATE_IN_PYBULLET = False
GENERATE_TASK_GRAPHS = False
USE_INITIAL_RANDOM_JOINT_CONF = True

####################################################
## Define the robot to use
####################################################
SELECTED_ROBOT = "kinova" 
# SELECTED_ROBOT = "iiwa7"

robot = rob.Robot(SELECTED_ROBOT)

if SELECTED_ROBOT == "kinova":
    LINK_NUMBER = 7
    goal_pose = np.array([[0, 1, 0, 0.6], [1, 0, 0, 0.0], [0, 0, -1, 0.25], [0, 0, 0, 1]])
    q0 = robot.generate_random_configuration() if USE_INITIAL_RANDOM_JOINT_CONF else [0.130766, 0.11693, 0.25825, 0.24766, 0.65511, 0.56128, 0.07155]

elif SELECTED_ROBOT == "iiwa7":
    LINK_NUMBER = 7
    goal_pose = np.array([[0, 1, 0, 0.6], [0, 0, -1, 0.0], [-1, 0, 0, 0.4], [0, 0, 0, 1]])
    q0 = robot.generate_random_configuration() if USE_INITIAL_RANDOM_JOINT_CONF else [0.21207, 0.72124, 0.40349, 0.19127, 0.56500, 0.92068, 0.07257]

MAX_JOINT_ACCELERATION = 360*3.14159/180
robot.set_joint_acceleration_limits(lb = -MAX_JOINT_ACCELERATION, ub = MAX_JOINT_ACCELERATION)


####################################################
## Use the P2P task template to set up the task
####################################################
task_P2P, _ = P2P(robot, LINK_NUMBER, 1e-2)

TashoTM.entity_accessible_by_name(task_P2P)

if GENERATE_TASK_GRAPHS:
    task_P2P.write_task_graph("P2P_task_graph", print_level=2)

##########################################################################
## Use Tasho's OCPGenerator to transcribe the task into an OCP formulation
##########################################################################
HORIZON_STEPS = 20
HORIZON_PERIOD = 3.0
task_P2P.T0.value = HORIZON_PERIOD
OCP_gen = OCPGenerator(task_P2P, False, {"horizon_steps":HORIZON_STEPS})

OCP_gen.ocp.solver(
            "ipopt", 
            {
                "expand":True, 
                "ipopt":{
                    # "linear_solver" : "ma27", 
                    "print_level" : 2
                }
            }
        )

####################################################
## Define value of the EE_goal parameter
####################################################
OCP_gen.set_value(task_P2P("EE_goal"), goal_pose)

#############################################################################
## Simulate the OCP solution for multiple random initial joint configurations
#############################################################################
time_data = []
failed_times = 0
NUMBER_OF_SIMULATIONS = 10

for i in range(NUMBER_OF_SIMULATIONS):
    try:
        OCP_gen.set_value(task_P2P("q0"), q0)
        OCP_gen.set_initial(task_P2P("q"), q0)

        tic = time()
        OCP_gen.ocp.solve()
        time_data.append(time() - tic)

    except Exception:
        print("\n\n\n\nFailed. \n\n\n\n")
        failed_times += 1

    np.random.seed(i+2)
    q0 = robot.generate_random_configuration()

print(f"Failed times = {failed_times}")
print(f"Time average = {sum(time_data)/(1000-failed_times)} and list = {time_data}\n\n")


#############################################################################
## Use the last random initial joint configuration to simulate in PyBullet
#############################################################################
OCP_gen.set_value(task_P2P("q0"), q0)
OCP_gen.set_initial(task_P2P("q"), q0)

print(f"Initial joint configuration for final simulation: {q0}")

sol = OCP_gen.solve()

################################################
## Post-process the solution
################################################
t_grid, qsol = OCP_gen.sol_sample(task_P2P("q"))
t_grid, q_dot_sol = OCP_gen.sol_sample(task_P2P("qd"))


################################################
## Simulate the optimal trajectory
################################################
if SIMULATE_IN_PYBULLET:
    print("Simulating in PyBullet")
    # Visualization
    from tasho import WorldSimulator

    obj = WorldSimulator.WorldSimulator()

    # Add robot to the world environment
    position = [0.0, 0.0, 0.0]
    orientation = [0.0, 0.0, 0.0, 1.0]
    robotID = obj.add_robot(position, orientation, robot.name)
    joint_indices = [0, 1, 2, 3, 4, 5, 6]

    obj.resetJointState(robotID, joint_indices, q0)

    for i in range(HORIZON_STEPS + 1):
        sleep(HORIZON_PERIOD*0.5/HORIZON_STEPS)
        obj.resetJointState(
            robotID, joint_indices, qsol[i]
    )

    sleep(0.5)
    obj.end_simulation()
