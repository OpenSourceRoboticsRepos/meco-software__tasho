# Shows an example of how two tasks (tunnel following by a dis-embodied end effector and a point-to-point motion by kinova)
# can be composed after slight modifications to quickly program a tunnel following robot motion planner

from time import sleep
import casadi as cs
import numpy as np

from robotsmeco import Robot as rob
import tasho.TaskModel as TashoTM
from tasho.OCPGenerator import OCPGenerator
from tasho.templates.P2P import P2P
from tasho.templates.SE3_tunnel import SE3Tunnel



# Use the SIMULATE_IN_PYBULLET variable to enable simulation on PyBullet
SIMULATE_IN_PYBULLET = False
GENERATE_TASK_GRAPHS = False

vel_limit = cs.DM(0.5) #m/s
acc_limit = cs.DM(2.0) #m/s^2

trans_tunnel_size = cs.DM(0.02)
rot_tunnel_size = cs.DM(30/3.14159/180)

########################################################
## Define robot to use
########################################################
robot = rob.Robot("kinova")

LINK_NUMBER = 7
A_P = 0.2
Z_P = 0.1

R_path = cs.DM([[0, 1, 0],
                [1, 0, 0],
                [0, 0, -1]])

pos_path_fun = lambda s : cs.vertcat(
                            0.6+Z_P*cs.sin(s*(4*cs.pi)), 
                            0.0+A_P*cs.sin(s*(2*cs.pi)), 
                            0.25+A_P*cs.sin(s*(2*cs.pi))*cs.cos(s*(2*cs.pi))
                        )

SE3_path_fun = lambda s : cs.vertcat(
                             cs.horzcat(R_path, pos_path_fun(s)), 
                             cs.DM([0, 0, 0, 1]).T)

q0 = [ 0.4228, 1.5613, -2.0739, 1.1544, 1.7809, 2.0311, 4.02678]

robot.set_joint_acceleration_limits(lb = -360*3.14159/180, ub=360*3.14159/180)

########################################################
## Define task based on the SE3Tunnel template of Tasho
########################################################
tunnel_floating_EE, _ = SE3Tunnel("contouring", SE3_path_fun, vel_limit, acc_limit, trans_tunnel_size, rot_tunnel_size)

if GENERATE_TASK_GRAPHS:
    tunnel_floating_EE.write_task_graph("disembodied_tunnel", print_level=2)


########################################################
## Define task based on the P2P template of Tasho
########################################################
## Using the template to create the P2P task
task_P2P, _ = P2P(robot, LINK_NUMBER, rot_tol = 1e-3)

if GENERATE_TASK_GRAPHS:
    task_P2P.write_task_graph("before_removal", print_level=2)

## Make the task expressions accessible by name
TashoTM.entity_accessible_by_name(task_P2P, tunnel_floating_EE)

## Removing the goal pose of P2P because not relevant for tunnel-following
task_P2P.remove_expression(task_P2P("EE_goal"))

if GENERATE_TASK_GRAPHS:
    task_P2P.write_task_graph("after_removal", print_level=2)

#######################################################################
## Tunnel-following task by composing the two previously defined tasks
#######################################################################
## Substituting the SE3_traj in tunnel-following with the fk_pose of the robot
tunnel_task = TashoTM.compose("tunnel_following", tunnel_floating_EE, task_P2P)

if GENERATE_TASK_GRAPHS:
    tunnel_task.write_task_graph("Composed tunnel task", print_level=2)

## Within the tunnel_task, substitute the free SE(3) in SE3_tunnel with the robot end-effector pose
tunnel_task.substitute_expression(tunnel_floating_EE("floating_EE"), task_P2P("pose_7"))

# Including task_P2P within to create the tunnel-following tas
if GENERATE_TASK_GRAPHS:
    tunnel_task.write_task_graph("after_sub.svg")


# tunnel_task.add_path_constraints((task_P2P('q').T@task_P2P('q')).objective())
tunnel_task.add_path_constraints((task_P2P('qd').T@task_P2P('qd')).objective())


if GENERATE_TASK_GRAPHS:
    tunnel_task.write_task_graph("tunnel_following.svg")
    task_P2P.write_task_graph("task_tunnel_p2p.svg")


TashoTM.entity_accessible_by_name(tunnel_task)

########################################################
## Defining OCP object
########################################################
HORIZON_STEPS = 30
HORIZON_PERIOD = 5
tunnel_task.T0.value = HORIZON_PERIOD

OCP_gen = OCPGenerator(tunnel_task, False, {"horizon_steps":HORIZON_STEPS})

###########################################################
## Define initial guesses and parameter values
###########################################################
q_ocp = task_P2P('q')
q0_ocp = task_P2P('q0')

OCP_gen.set_initial(q_ocp, q0)
OCP_gen.set_value(q0_ocp, q0)

###########################################################
## Solve the OCP
###########################################################
OCP_gen.solve()

###########################################################
## Simulate the execution of the task
###########################################################
t_grid, qsol = OCP_gen.sol_sample(q_ocp)
t_grid, q_dot_sol = OCP_gen.sol_sample(task_P2P('qd'))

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
    joint_indices = [0, 1, 2, 3, 4, 5, 6]

    obj.resetJointState(robotID, joint_indices, q0)

    for i in range(HORIZON_STEPS + 1):
        sleep(HORIZON_PERIOD/HORIZON_STEPS)
        obj.resetJointState(
            robotID, joint_indices, qsol[i]
        )

    sleep(0.5)
    obj.end_simulation()