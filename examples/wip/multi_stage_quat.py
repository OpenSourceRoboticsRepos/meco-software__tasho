from robotsmeco import Robot as rob
# from tasho.Variable import Variable
import tasho.TaskModel as TM
from tasho.OCPGenerator import OCPGenerator
from tasho.templates.P2P import P2P
from tasho import custom_variables as cv
import casadi as cs
import numpy as np
from tasho.templates.Regularization import Regularization
from time import sleep
from copy import deepcopy
import tasho.utils.geometry as geom



def posquat_to_trans(posquat):

    import tasho.utils.geometry as geom

    return geom.pose_from_rot_trans(geom.quat_to_rot(posquat[3:7]).T, posquat[0:3])


print("Implements the multi-stage robot bin-picker for the left arm of the ABB Yumi robot")


########################################################
## Define robot to use
########################################################
robot = rob.Robot("yumi_left")

robot.set_name("yumi")
# print(robot.joint_name)
# exit()
## Update joint acceleration (and velocity) limits
max_joint_acc = 500 * cs.pi / 180
robot.set_joint_acceleration_limits(lb=-max_joint_acc, ub=max_joint_acc)
max_joint_vel = 20 * cs.pi/ 180
robot.set_joint_velocity_limits(lb=-max_joint_vel, ub=max_joint_vel)

## Define initial configuration of the robot
left_arm_q_init = [-1.35, -8.72e-01, 2.18, 6.78e-01, 2.08, -9.76e-01, -1.71, 1.65e-03, 1.65e-03]
right_arm_q_init = [0, -2.26, -2.35, 0.52, 0.025, 0.749, 0, 0, 0]
q_init = left_arm_q_init[:7]
q_init = [-1.02, -1.5, 1.25, 0.74, 2.24, 1.34, -1.72]

## Define robot's link of interest
link_number = 7 # T_gripper_l_base



########################################################
## Define task based on the P2P template of Tasho
########################################################
## Instantiate the task using the P2P template
task_P2P, _ = P2P(robot, link_number, 0.01)
# 
TM.entity_accessible_by_name(task_P2P)
## Add regularization of joint accelerations
task_P2P.add_path_constraints(Regularization(task_P2P('q'), 1e-1))
# task_P2P.add_path_constraints(Regularization(task_P2P('qdd'), 100.0))
task_P2P.add_path_constraints(Regularization(task_P2P('qd'), 1.0))
task_P2P.add_path_constraints(Regularization(task_P2P('qdd'), 1e-3))
## Generate the task graph before appending other tasks
task_P2P.add_terminal_constraints((task_P2P.Tf@100.0).objective()(name = "minimize_time"))
# task_P2P.add_terminal_constraints((task_P2P.Tf@task_P2P.Tf@1000.0).objective()(name = "minimize_time"))

task_P2P.write_task_graph("task_p2p_before", print_level=0)

from_pickit = task_P2P.parameter("posquat_from_pickit", shape = (7,1))
EE_pickit = task_P2P.expression("pose_from_pickit", posquat_to_trans, from_pickit)
def flip_axis(EE):
    rot_mat = EE[0:3, 0:3]@cs.vertcat(cs.hcat([1, 0, 0]), cs.hcat([0, -1, 0]), cs.hcat([0, 0, -1]))
    # rot_mat = cs.vertcat(cs.hcat([1, 0, 0]), cs.hcat([0, -1, 0]), cs.hcat([0, 0, -1]))@EE[0:3, 0:3]
    EE_flip_axis  = cs.vertcat(cs.horzcat(rot_mat, EE[0:3,3]), cs.hcat([0, 0, 0, 1]))
    EE_flip_axis[2,3] += 0.3
    return EE_flip_axis
EE_flipped_pickit = task_P2P.expression("EE_flipped", flip_axis, EE_pickit)
# EE_pickit = EE_pickit@cs.vertcat(cs.hcat([1, 0, 0, 0]), cs.hcat([0, -1, 0, 0]), cs.hcat([0, 0, -1, 0]), cs.hcat([0, 0, 0, 1]))
task_P2P.substitute_expression(task_P2P("EE_goal"), EE_flipped_pickit)
# task_P2P.write_task_graph("task_p2p_after")

## Make two copies of this P2P task before modifying anything else
TM.entity_accessible_by_name(task_P2P)
task_P2P_2 = deepcopy(task_P2P)
task_P2P_3 = deepcopy(task_P2P)

task_P2P.remove_expression(from_pickit)
task_P2P.add_terminal_constraints((task_P2P("pose_7")[2,3] >= 0.5), (task_P2P("pose_7")[1,3] >= 0.3), (task_P2P("pose_7")[0,3] >= 0.3))


########################################################
## Appending a second P2P task
########################################################
## Remove the terminal constraint that impose zero joint velocity at the end of the first P2P task
task_P2P.remove_terminal_constraints(task_P2P("stationary_qd"))
## Instantiate an OCPGenerator for the task
horizon_steps = [10, 5, 3]
horizon_period = [3.0, 3.0, 3.0]
OCP_gen = OCPGenerator(task_P2P, True, {"time_period": horizon_period[0], "horizon_steps":horizon_steps[0]})


quat_grasp = [0.1372, 0.3281, -0.6045, 0.7128]
posquat_grasp = cs.DM([0.311755533277, 0.45, 0.17, 1.0, 0.0, 0.0, 0.0])
# OCP_gen.set_initial(task_P2P("q"), q_init)
# OCP_gen.set_value(task_P2P("q0"), q_init)
# OCP_gen.set_value(task_P2P("posquat_from_pickit"), posquat_grasp, stage = 0)

# OCP_gen.solve()

# Remove expression from second P2P task (second stage)
task_P2P_2.remove_expression(task_P2P("q0"))
task_P2P_2.remove_initial_constraints(task_P2P("stationary_qd"))
task_P2P_2.remove_terminal_constraints(task_P2P("stationary_qd"))
# task_P2P_2.
TM.entity_accessible_by_name(task_P2P_2)
p_grasp = task_P2P_2.expression("pose_grasp", posquat_to_trans, task_P2P_2("posquat_from_pickit"))
pp_grasp_trans = p_grasp[0:3,3] + p_grasp[0:3,2]@0.15 
pp_grasp = task_P2P_2.expression("pp_grasp", lambda p_grasp, pp_grasp_trans: cs.vertcat(cs.horzcat(p_grasp[0:3,0:3], pp_grasp_trans), cs.hcat([0,0,0,1])), p_grasp, pp_grasp_trans )
# pp_grasp = cv.vertcat(cv.horzcat(p_grasp[0:3,0:3], pp_grasp_trans), p_grasp[3,:])
task_P2P_2.substitute_expression(EE_pickit, pp_grasp, delete_expr=True)
task_P2P_2.write_task_graph("task_p2p_2")
## Append second P2P task (stage) to the OCPGenerator object
OCP_gen.append_task(task_P2P_2, True, {"time_period": horizon_period[1], "horizon_steps":horizon_steps[1]})
TM.entity_accessible_by_name(task_P2P_2)
# OCP_gen.set_initial(task_P2P("q"), q_init)
# OCP_gen.set_initial(task_P2P("q"), q_init, stage=1)
# OCP_gen.set_value(task_P2P("q0"), q_init)
# OCP_gen.set_value(task_P2P("posquat_from_pickit"), posquat_grasp, stage = 0)
# OCP_gen.set_value(task_P2P_2("posquat_from_pickit"), posquat_grasp, stage = 1)
# OCP_gen.solve()
# 
########################################################
## Appending a third P2P task
########################################################
## Remove expression from second P2P task (second stage)
task_P2P_3.remove_expression(task_P2P("q0"))
task_P2P_3.remove_initial_constraints(task_P2P("stationary_qd"))
## Append third P2P task (stage) to the OCPGenerator object
OCP_gen.append_task(task_P2P_3, True, {"time_period": horizon_period[2], "horizon_steps":horizon_steps[2]})
OCP_gen.set_initial(task_P2P("q"), q_init)
OCP_gen.set_initial(task_P2P("q"), q_init, stage=1)
OCP_gen.set_initial(task_P2P("q"), q_init, stage=2)
OCP_gen.set_value(task_P2P("q0"), q_init)
# OCP_gen.set_value(task_P2P("posquat_from_pickit"), posquat_grasp, stage = 0)
OCP_gen.set_value(task_P2P_2("posquat_from_pickit"), posquat_grasp, stage = 1)
OCP_gen.set_value(task_P2P_2("posquat_from_pickit"), posquat_grasp, stage = 2)
OCP_gen.solve()
########################################################
## Define actual values for parameters
########################################################
## Define goal pose for the first stage (over bin)

# goal_grasp = robot.fk(q_init)[link_number].full()

###########################################################
## Converting OCP object into a function (expression graph)
###########################################################
OCP_gen.serializer()

###########################################################
## Solve the OCP and simulate its execution
###########################################################
simulate = True

ocp_fun = OCP_gen.ocpfun
print(ocp_fun)
ocp_fun.save('binpicking_yumi.casadi')


# quat_grasp = [0.05032, 0.2185, 0.497, -0.2186]
# posquat_grasp = cs.vertcat(goal_over_bin[0:3,3], quat_grasp)

print("Using the generated OCP function (expression graph)")

ocp_fun = OCP_gen.ocpfun

# # Serializing function into file
# ocp_fun.save('fun1.casadi')
# del ocp_fun
# del OCP_gen
# # Deserializing function from file
# ocp_fun = cs.Function.load('yumi_pick.casadi')

# Executing function

# q_opt, qd_opt, qdd_opt, time_grid = ocp_fun(q_init, [0]*robot.nq, [0]*robot.nq, goal_over_bin, goal_pregrasp, goal_grasp, q_init)
# q_opt, qd_opt, qdd_opt, time_grid = ocp_fun(q_init, [0]*robot.nq, [0]*robot.nq, q_init, posquat_grasp, posquat_grasp)

# print(time_grid.shape)
# print(q_opt[0,:].shape)

t_grid, qsol = OCP_gen.sol_sample(task_P2P("q"))
t_grid2, qsol2 = OCP_gen.sol_sample(task_P2P("q"), 1)
t_grid3, qsol3 = OCP_gen.sol_sample(task_P2P("q"), 2)

q_opt = cs.horzcat(qsol.T, qsol2.T, qsol3.T)
if simulate:
    # Visualization
    from tasho import WorldSimulator
    import pybullet as p

    obj = WorldSimulator.WorldSimulator()

    # Add robot to the world environment
    position = [0.0, 0.0, 0.0]
    orientation = [0.0, 0.0, 0.0, 1.0]
    robotID = obj.add_robot(position, orientation, robot.name)
    # joint_indices = [11, 12, 13, 14, 15, 16, 17, 18, 19, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    joint_indices = [11, 12, 13, 14, 15, 16, 17]

    # Initialize robot in initial joint configuration
    obj.resetJointState(robotID, joint_indices, q_init)

    # Simulate the optimal trajectory
    for i in range(q_opt.shape[1]):
        # sleep_time = float(time_grid[i] - time_grid[i-1]) if i > 0 else float(time_grid[1] - time_grid[0])
        sleep_time = horizon_period[0]*0.5/horizon_steps[0]
        sleep(sleep_time)
        obj.resetJointState(robotID, joint_indices, q_opt[:,i])
    
    # Finish the simulation
    sleep(1)
    obj.end_simulation()


# print(f"initial_pose : {fk_ee(q_opt[:,0])}")
# print(f"final_pose : {fk_ee(q_opt[:,-1])}")