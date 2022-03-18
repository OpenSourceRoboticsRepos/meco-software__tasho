# (wip) Returns a set of constraints that impose that a pincer End-effector surrounds a cylindrical object
# in preparation for grasping

from tasho.Expression import Expression
from tasho.ConstraintExpression import ConstraintExpression

def pre_pinch_grasp_cylinder(cylinder, EE_pose, cylinder_half_height, offset, grasp_height = 0):

    """
    The cylinder and EE_pose expressions (both expressed in the same frame) are obtained as 
    parameters and the function returns a constraint that imposes a pre-pinch grasp pose.

    Assumptions:
    - The cylinder axis is in the z-direction of the cylinder pose frame.
    - Z-axis of the EE_pose frame points in the same direction as the fingers.
    - Y-axis direction of the EE_pose frame is the same as the line connecting the gripper fingers.

    :param cylinder: Pose of the cylinder
    :type cylinder: SE(3) expression

    :param EE_pose: Pose of the end-effector.
    :type EE_pose: SE(3) expression.

    :param offset: The distance by the which the EE is far away from the cylinder.
    :type offset: Variable or Expression. (in m)
    """

    # z axis of EE should be perpendicular to z-axis of the cylinder
    z_perp = Expression("z_axis" + EE_pose.name + "_" + cylinder.name, "dot_prod", lambda a, b: a[0:3, 2].T@b[0:3, 2], cylinder, EE_pose)
    z_perp_con = ConstraintExpression(EE_pose.name + cylinder.name, "axes_perp", z_perp, "hard", reference = 0)

    # y axis of EE should be perpendicular to the z-axis of the cylinder
    y_z_perp = Expression("<" + EE_pose.name + "_z, " + cylinder.name + "_z>", "dot_prod", lambda a, b: a[0:3, 2].T@b[0:3, 2], cylinder, EE_pose)
    fingers_horizontal_con = ConstraintExpression(EE_pose.name + cylinder.name, "axes_perp", y_z_perp, "hard", reference = 0)

    # compute the expression for the vector between the center point of the gripper with offser and the 
    # point on the cylinder axis at the gripper height
    grasp_point = Expression(EE_pose.name + "_grasp _" + cylinder.name, "trans_distance",
        lambda ee, cyl, off, gh : ee[0:3,3] + ee[0:3,2]*off - (cyl[0:3,3] + cyl[0:3,2]*gh),
        EE_pose, cylinder, offset, grasp_height )
    pre_grasp_con = Expression(EE_pose.name + "_grasp _" + cylinder.name, "eq_con", "hard", reference = 0)
    
    raise Exception("Not implemented")

    return z_perp_con, fingers_horizontal_con, pre_grasp_con