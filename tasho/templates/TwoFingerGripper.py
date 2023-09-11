from tasho.templates.Rectangle import Rectangle
from copy import deepcopy
import numpy as np

def right_rectangle_from_left(left_rect_pose, width):

    task = left_rect_pose._task
    def eval(left_rect_pose, width):
        
        right_rect_pose = deepcopy(left_rect_pose)
        right_rect_pose[0:3,3] +=  left_rect_pose[0:3,2]@width
        right_rect_pose[0:3, 0:3] = right_rect_pose[0:3, 0:3]@np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])

        return right_rect_pose
    
    right_rect_pose = task.expression("right_rect_pose", eval, left_rect_pose, width)

    return right_rect_pose


class TwoFingerGripper:

    def __init__(self, left_rect_pose, ee_pose, lx, ly, range):

        self.left_rect_pose = left_rect_pose
        self.range = range

        gripper_width = left_rect_pose._task.control('gripper_width', shape = (1,1))

        self.left_finger_surface = Rectangle((ee_pose@left_rect_pose)(name = "left_rect_pose"), lx, ly)

        self.right_finger_surface = Rectangle( right_rectangle_from_left(self.left_finger_surface.frame, gripper_width),lx, ly)
        self.gripper_width = gripper_width
        
        self.left_rect_pose._task.add_path_constraints((gripper_width <= range)(lb = -range, name = "gripper limits"))




