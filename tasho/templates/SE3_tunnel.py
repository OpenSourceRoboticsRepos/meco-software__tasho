""" 
Implements a tunnel-following task in SE(3). 

"""
from tasho.templates.BoxConstraint import BoxConstraint
from tasho.templates.ConstraintSE3 import ConstraintSE3
from tasho.ConstraintExpression import ConstraintExpression
import casadi as cs
from tasho.templates.Regularization import Regularization
from tasho.TaskModel import Task
from tasho.Expression import Expression
from tasho.utils.geometry import rotmat_to_axisangle2, rotmat_to_axistimesangle

def SE3Tunnel(name, SE3_path_fun, vel_limit, acc_limit, trans_tunnel_size, rot_tunnel_size,
     prog_start = cs.DM(0), prog_end = cs.DM(1)):

     
    SE3Tunnel = Task(name)

    s = SE3Tunnel.state("prog_var", shape = (1,1))
    sd = SE3Tunnel.state("prog_vel", shape =(1,1))
    sdd = SE3Tunnel.control("prog_acc", shape=(1,1))

    rot_tunnel_L1penalty = SE3Tunnel.magic_number("rot_tunnel_L1penalty", value=20)
    trans_tunnel_L1penalty = SE3Tunnel.magic_number("trans_tunnel_L1penalty", value= 20)
    rot_reference_weight = SE3Tunnel.magic_number("rot_weight", value = cs.DM(20))
    trans_reference_weight = SE3Tunnel.magic_number("trans_weight", value = cs.DM(5))

    SE3_traj = SE3Tunnel.control("floating_EE", shape = (4,4))

    SE3Tunnel.set_der(s, sd)
    SE3Tunnel.set_der(sd, sdd)

    SE3_path = SE3Tunnel.expression("SE3_path",  SE3_path_fun, s) 

    error_trans = (SE3_path[0:3,3] - SE3_traj[0:3,3]).name("trans_error")
    error_rot = SE3_path[0:3,0:3].T@SE3_traj[0:3, 0:3]
    ang_axis = SE3Tunnel.expression("ang_axis", rotmat_to_axisangle2, error_rot)

    error_trans_sumsqr = error_trans.T@error_trans
    angle_error = ang_axis[0].name("angle_error")

    unnormalized_axis = SE3Tunnel.expression("ax_times_ang", rotmat_to_axistimesangle, error_rot)
    axis_squared = unnormalized_axis.T@unnormalized_axis
    con_rot = (axis_squared <= rot_tunnel_size@rot_tunnel_size)
#     con_rot =  (angle_error <= rot_tunnel_size)#, "soft", ub = rot_tunnel_size, norm = 'L1', weight = rot_tunnel_L1penalty)
    con_trans = (error_trans_sumsqr <= trans_tunnel_size@trans_tunnel_size)

    # initial constraints: add starting s position, starting sd
    SE3Tunnel.add_initial_constraints(
                                (s == prog_start),
                                (sd == cs.DM(0)))


    # path constraints: add s limits, sd_limits, sdd_limits, trans_tunnel, rot_tunnel, trans_error_reg, rot_error_reg
    SE3Tunnel.add_path_constraints(
                                (s <= prog_end)(lb = prog_start),
                                (sd <= vel_limit)(lb = cs.DM(0)),
                                (sdd <= acc_limit)(lb = -acc_limit),
                                con_trans,
                                # con_rot,
                              #   (Regularization(angle_error, rot_reference_weight)),
                              #   (angle_error@rot_reference_weight).objective(),
                                (axis_squared@rot_reference_weight).objective(),
                                Regularization(error_trans, trans_reference_weight),
                                Regularization(sdd, cs.DM(1e-1)), 
                                Regularization(sd, cs.DM(1e-3)),
                                Regularization(s, cs.DM(1e-3)),
    )


    # terminal constraints: add final s, final sd
    SE3Tunnel.add_terminal_constraints(
                                (s == prog_end),
                                (sd == cs.DM(0))
                                )


    return SE3Tunnel, [SE3_traj]

