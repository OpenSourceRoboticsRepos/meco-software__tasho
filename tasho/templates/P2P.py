import tasho.TaskModel as TM
import casadi as cs
import numpy as np
from tasho.templates.ConstraintSE3 import ConstraintSE3
from tasho.templates.Regularization import Regularization

def P2P(robot, link_name, rot_tol = cs.DM(1e-3)):

    """
    Abstract task that returns a jointspace point-to-point motion task object.

    :param robot: the robot on which the P2P motion task must be executed.
    :type robot: Tasho robot object.

    :param link_name: The link number on the robot for which the goal pose is specified. @TODO: change to link name
    :type link_name: int

    :param goal_pose: The desired pose of the specified link of the specified robot.
    :type goal_pose: SE(3) 4X4 matrix

    :param current_location: Current jointspace pose of the robot arm.
    :type current_location: n-dimensional vector.
    """

    p2p = TM.Task(robot.name+"_P2P")
    
    # creating the state and control variables
    q = p2p.state('q', shape = (robot.nq, 1))
    qd = p2p.state('qd', shape =(robot.nq, 1))
    qdd = p2p.control('qdd',shape = (robot.nq, 1))

    goal_pose = p2p.parameter('EE_goal', shape = (4,4))
    # import numpy as np
    # goal_pose  = p2p.magic_number('EE_goal', value = cs.DM(
    #         [[0, 1, 0, 0.6], [0, 0, -1, 0.0], [-1, 0, 0, 0.4], [0, 0, 0, 1]]
    #     ))
    current_location = p2p.parameter('q0', shape = (robot.nq, 1))

    # setting the derivatives of the position and velocity terms
    p2p.set_der(q, qd)
    p2p.set_der(qd, qdd)

    # Current pose of the specified link
    fk_link_pose = lambda q : robot.fk(q)[link_name]
    fk_pose = p2p.expression("pose_"+str(link_name), fk_link_pose, q)

    #    joint_pos_residual = (q - current_location).name("init_pos_res")
    qd_0_con = (qd == np.zeros((robot.nq, 1))).name("stationary_qd")
    # Add the initial joint position constraint

    p2p.add_initial_constraints( (q == current_location).name("init_pos_con"),
                               qd_0_con )


    # Adding the joint position, velocity and acceleration limits
    p2p.add_path_constraints((q <= robot.joint_ub)(lb = robot.joint_lb, name = "q_limits"),
                            (qd <= robot.joint_vel_ub)(lb = robot.joint_vel_lb, name = 'qd_limits'),
                            (qdd <= robot.joint_acc_ub)(lb = robot.joint_acc_lb, name = 'qdd_limits'), 
                            Regularization(qdd, 0.01),
                            Regularization(qd, 0.1))

    # Pose error between the specified link and the desired link
    p2p.add_terminal_constraints(*ConstraintSE3(fk_pose, goal_pose, rot_tol),
                               qd_0_con)

    return p2p, [goal_pose, current_location, q, qd, fk_pose, qdd]

