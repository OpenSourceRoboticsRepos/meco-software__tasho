from turtle import window_height
from tasho.utils.geometry import rotmat_to_axisangle2
import casadi as cs

def ConstraintSE3(expr, reference, rot_tol = cs.DM(1e-3)):


    task = expr._task
    error_rot = expr[0:3,0:3].T@reference[0:3,0:3]
    ang_axis = task.expression("ax_ang", rotmat_to_axisangle2, error_rot)

    angle = ang_axis[0]

    con_trans = (reference[0:3,3] == expr[0:3,3])(name = expr._name + '_trans_con')
    con_rot = (angle <= rot_tol)(name = expr._name + '_rot_con')
    #con_rot = ConstraintExpression(expression.uid + "_vs_goal", "rot_con", error_axang, "hard", ub = rot_tol)

    return con_trans, con_rot, (angle@angle).objective()
