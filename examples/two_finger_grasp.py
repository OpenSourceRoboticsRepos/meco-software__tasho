import casadi as cs
import numpy as np

from tasho.templates.Rectangle import Rectangle
from tasho.templates.Cylinder import Cylinder
from tasho.templates.pre_pinch_grasp_cylinder import antipodal_pregrasp_cylinder
from tasho.templates.TwoFingerGripper import TwoFingerGripper
from tasho.templates.Regularization import Regularization
from tasho.TaskModel import Task
from tasho import TaskModel
from tasho.utils.geometry import quat_to_rot, pose_from_rot_trans, get_random_pose, get_random_quat
from tasho.OCPGenerator import OCPGenerator

GENERATE_TASK_GRAPHS = False

grasp = Task("Two finger grasp")

EE_quat = grasp.control("ee_quat", shape = (4,1))
EE_pos = grasp.control('ee_trans', shape = (3,1))

EE_rot = grasp.expression("ee_rot", quat_to_rot, EE_quat)
EE_pose = grasp.expression("ee_pose", pose_from_rot_trans, EE_rot, EE_pos)

# cyl_pose = cs.DM.eye(4)
# cyl_pose[0:3, 3] = cs.DM(np.random.random((3,1)))
cylinder = Cylinder(grasp.magic_number("cyl_pose", value = get_random_pose()), 0.1, 0.02)
# gripper_rect = Rectangle(grasp.magic_number("gripper_rect_pose", value  = cs.DM.eye(4)), 0.075, 0.02)
gripper = TwoFingerGripper(grasp.magic_number("left_rect_wrt_gripper", value  = cs.DM.eye(4)), EE_pose, 0.075, 0.02, 0.1)

grasp.add_terminal_constraints(*antipodal_pregrasp_cylinder(gripper, cylinder, 0.01))

grasp.add_path_constraints(Regularization(EE_pose[0:3,3], 1e-1))

ocp = OCPGenerator(grasp, False, {"horizon_steps":1})

TaskModel.entity_accessible_by_name(grasp)

if GENERATE_TASK_GRAPHS:
    grasp.write_task_graph("antipodal_grasp")

ocp.ocp.solver(
            "ipopt", 
            {
                "expand":True, 
                "ipopt":{
                    # "linear_solver" : "ma27", 
                    "print_level" : 5
                }
            }
        )

ocp.set_initial(EE_quat, get_random_quat())
ocp.set_initial(EE_pos, np.random.random((3,1)))
ocp.set_initial(grasp("gripper_width"), 0.5)

ocp.solve()

print(ocp.sol_sample(grasp("cyl_pose"))[1][-1])
print(ocp.sol_sample(grasp("left_rect_pose"))[1][-1])
print(ocp.sol_sample(grasp("right_rect_pose"))[1][-1])
print(ocp.sol_sample(grasp("gripper_width"))[1][-1])
print(ocp.sol_sample(grasp("rect_pos_in_cyl_frame"))[1][-1])
# print(ocp.sol_sample(grasp("rect_pos_in_cyl_frame1"))[1][-1])

print(ocp.sol_sample(grasp("cyl_pose"))[1][-1].T@ocp.sol_sample(grasp("left_rect_pose"))[1][-1])