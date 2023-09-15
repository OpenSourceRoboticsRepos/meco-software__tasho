# from turtle import window_height
from tasho.utils.geometry import rotmat_to_axisangle2, rotmat_to_axistimesangle
import casadi as cs

def ConstraintSE3(expr, reference, rot_tol = cs.DM(1e-3)):


    task = expr._task
    error_rot = expr[0:3,0:3].T@reference[0:3,0:3]
    ang_axis = task.expression("ax_ang", rotmat_to_axisangle2, error_rot)
    unnormalized_axis = task.expression("ax_times_ang", rotmat_to_axistimesangle, error_rot)

    angle = ang_axis[0](name = "angle_error")

    con_trans = (reference[0:3,3] == expr[0:3,3])(name = expr._name + '_trans_con')
    # con_rot = (unnormalized_axis == cs.DM(3,1))(name = expr._name + '_rot_con')
    # con_rot = (unnormalized_axis <= rot_tol)(lb = -rot_tol, name = expr._name + '_rot_con')
    # con_rot = (unnormalized_axis.T@unnormalized_axis <= rot_tol@rot_tol)(name = expr._name + '_rot_con')
    con_rot = (angle <= rot_tol)(name = expr._name + '_rot_con')
    #con_rot = ConstraintExpression(expression.uid + "_vs_goal", "rot_con", error_axang, "hard", ub = rot_tol)

    return con_trans, con_rot, (angle@angle).objective()
