# (wip) Returns a set of constraints that impose that a pincer End-effector surrounds a cylindrical object
# in preparation for grasping

from tasho.templates.Rectangle import Rectangle
from tasho.templates.Cylinder import Cylinder

def cylinder_rectangle_parallel(cylinder : Cylinder, rectangle : Rectangle, dist):

    """
    Imposes a constraint that the rectangle should be parallel to the cylinder. The rectangle's y axis is coincident with the cylinder's z-axis.

    :param cylinder: cylinder 
    :type cylinder: Cylinder.

    :param rectangle: The rectangle object.
    :type rectangle: Rectangle.

    :param dist: The distance between the cylinder surface and the rectangle.
    :type dist: floating-type scalar.
    """

    cyl_rect_parallel_con = (cylinder.frame[0:3,2].T@rectangle.frame[0:3,2] == 0.0)(name = "Rect_cyl_parallel")
    cyl_rect_flat = (cylinder.frame[0:3,2].T@rectangle.frame[0:3,0] == 0.0)(name = "Rect_cyl_flat")

    cyl_in_rect_frame = (rectangle.frame[0:3, 0:3].T@(cylinder.frame[0:3, 3] - rectangle.frame[0:3, 3]))(name = "cyl_pos_in_rect_frame")

    rect_in_cyl_frame_minus = (cylinder.frame[0:3, 0:3].T@(cylinder.frame[0:3, 3] - rectangle.frame[0:3, 3]))(name = "rect_pos_in_cyl_frame")

    rect_cyl_distance = (cyl_in_rect_frame[2] - cylinder.r == dist)(name = "rect_cyl_distance")

    rect_in_cyl_length_range = (cyl_in_rect_frame[0] <= rectangle.lx)(lb = -rectangle.lx, name = "rect_cyl_length_range")

    #Ensure rectangle center is within the cylinder height range
    rect_in_cyl_height_range = (rect_in_cyl_frame_minus[2] <= cylinder.lz - rectangle.ly)(lb = rectangle.ly - cylinder.lz, name = "rect_in_cyl_height_range") 

    return cyl_rect_parallel_con, cyl_rect_flat, rect_in_cyl_height_range, rect_cyl_distance,  rect_in_cyl_length_range



def antipodal_pregrasp_cylinder(two_finger_ee, cylinder, grasp_distance):

    """
    """

    return cylinder_rectangle_parallel(cylinder, two_finger_ee.left_finger_surface, grasp_distance) +  cylinder_rectangle_parallel(cylinder, two_finger_ee.right_finger_surface, grasp_distance)
    