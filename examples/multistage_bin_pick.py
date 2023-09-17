from tasho import robot as rob
# from tasho.Variable import Variable
import tasho.TaskModel as TM
from tasho.OCPGenerator import OCPGenerator
from tasho.templates.P2P import P2P
import casadi as cs
import numpy as np
from tasho.templates.Regularization import Regularization
from time import sleep
from copy import deepcopy

#EMERGENCY TODO: add the ur10 urdf and mesh files to the robot model
#TODO: fix the P2P template to not take current position and goal pose
# as params. This should already be part of the template.
#TODO: allow automatic parameter creation when a state variable is added
    # to a task.
# TODO: Set value and set initial should directly work with variables, without needing
# to reference internals of tc. 
# TODO: inspect value of any variable at any stage in the solution

if __name__ == "__main__":

    print("Implements the multi-stage robot bin-picker")

    max_joint_acc = 100 * 3.14159 / 180
    max_joint_vel = 40 * 3.14159 / 180

    robot = rob.Robot("ur10", analytical_derivatives=False)
    robot.set_joint_acceleration_limits(lb=-max_joint_acc, ub=max_joint_acc)
    robot.set_joint_velocity_limits(lb=-max_joint_vel, ub=max_joint_vel)

    horizon_size = 10
    t_mpc = 0.05

    # Using the template to create the P2P task
    link_number = 6
    task_P2P, _ = P2P(robot, link_number, 0.001)
    TM.entity_accessible_by_name(task_P2P)
    task_P2P.add_path_constraints(Regularization(task_P2P('qdd'), 1.0))
    task_P2P.add_terminal_constraints((task_P2P.Tf@10.0).objective())
    # reg_jacc = task_P2P.constraint_expressions['reg_qdd_'+robot.name].change_weight(0.1)
    # task_P2P.add_path_constraints(Regularization(task_P2P.variables['qd_'+robot.name], 1))
    task_P2P_2 = deepcopy(task_P2P)

    horizon_steps = 10
    horizon_period = 3.0

    # q_ocp = OCP_gen.stage_tasks[0].variables['q_'+robot.name].x
    # q0_par = OCP_gen.stage_tasks[0].variables['jointpos_init_'+robot.name].x
    # pregrasp_pose_param = OCP_gen.stage_tasks[0].variables['goal_pose_'+robot.name].x

    # appending a second P2P task
    task_P2P.write_task_graph("task_p2p")
    task_P2P.remove_terminal_constraints(task_P2P("stationary_qd"))
    OCP_gen = OCPGenerator(task_P2P, True, {"time_period": horizon_period, "horizon_steps":horizon_steps})
    task_P2P.write_task_graph("task_p2p")
    task_P2P_2.remove_expression(task_P2P("q0"))
    task_P2P_2.remove_initial_constraints(task_P2P("stationary_qd"))
    task_P2P_2.write_task_graph("task_p2p_2")
    OCP_gen.append_task(task_P2P_2, True, {'horizon_steps':horizon_steps})

    # OCP_gen.tc.minimize_time(10, stage = 0)
    # grasp_pose_param = OCP_gen.stage_tasks[1].variables['goal_pose_' + robot.name].x
    # OCP_gen.tc.minimize_time(10, stage = 1)
    q0_start = cs.DM([2.50629, -1.44967, 1.16099, -1.28212, -1.57079, 0.149749])
    q0_start = cs.DM([ 0.75344323, -1.54459264,  1.62690395, -1.65452156, -1.57079783,
         0.75341428])
    goal_pregrasp = np.array(
        [
            [0.0, 0.0, 1.0, 0.5],
            [0.0, 1.0, 0.0, 0.3],
            [-1.0, 0.0, 0.0, 0.4],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    goal_grasp = deepcopy(goal_pregrasp)
    goal_grasp[2,3] -= 0.2
    OCP_gen.set_initial(task_P2P("q"), q0_start)
    OCP_gen.set_value(task_P2P("q0"), q0_start)
    OCP_gen.set_value(task_P2P("EE_goal"), goal_pregrasp)
    OCP_gen.set_value(task_P2P("EE_goal"), goal_grasp, stage = 1)

    # OCP_gen.tc.set_ocp_solver(
    #     "ipopt", 
    #     {"ipopt":{"linear_solver":"ma27"}}
    # )

    OCP_gen.solve()

    t_grid, qsol = OCP_gen.sol_sample(task_P2P("q"))
    _, q_dot_sol = OCP_gen.sol_sample(task_P2P("qd"))

    t_grid2, qsol2 = OCP_gen.sol_sample(task_P2P("q"), 1)

    simulate = True
    if simulate:
        # Visualization
        from tasho import WorldSimulator
        import pybullet as p

        obj = WorldSimulator.WorldSimulator()

        # Add robot to the world environment
        position = [0.0, 0.0, 0.0]
        orientation = [0.0, 0.0, 0.0, 1.0]
        robotID = obj.add_robot(position, orientation, robot.name)
        joint_indices = [1, 2, 3, 4, 5, 6]

        obj.resetJointState(robotID, joint_indices, q0_start)

        for i in range(horizon_steps):
            sleep(horizon_period*0.5/horizon_steps)
            obj.resetJointState(
                robotID, joint_indices, qsol[i]
            )

        for i in range(horizon_steps + 1):
            sleep(t_grid2[1] - t_grid2[0])
            obj.resetJointState(
                robotID, joint_indices, qsol2[i]
            )
            

        sleep(0.5)
        obj.end_simulation()