"""
A simple point-to-point motion task
"""

from time import sleep
from rockit import external_method
from tasho.templates.P2P import P2P
from robotsmeco import Robot as rob
from tasho.OCPGenerator import OCPGenerator
import numpy as np
import casadi as cs

# Use the SIMULATE variable to enable simulation on PyBullet
SIMULATE = True

np.random.seed(10)

robot = rob.Robot("ur10")
link_name = 6
goal_pose = np.array(
        [[0, 1, 0, 0.6], [1, 0, 0, 0.0], [0, 0, -1, 0.6], [0, 0, 0, 1]]
    )

while True:
    q0 = np.random.random((6,1))
    if q0[2] > 3.14/4:
        break

    
# robot.name = ""
max_joint_acc = 360*3.14159/180
robot.set_joint_acceleration_limits(lb=cs.MX([-max_joint_acc]*robot.nq), ub=cs.MX([max_joint_acc]*robot.nq))
ndof = robot.nq

# Using the template to create the P2P task
task_P2P, vars = P2P(robot, link_name, cs.DM(1e-2))

# task_P2P.write_task_graph("after_sub.svg")

# Adjusting the regularization for better convergence
#reg_jacc = task_P2P.constraint_expressions['reg_qdd_'+robot.name].change_weight(0.1)
# task_P2P.add_path_constraints(Regularization(task_P2P.variables['qd_'+robot.name], 1))

tau = task_P2P.expression('tau', robot.id, vars[2], vars[3], vars[5])

energy_consumed = (tau.T@tau)
energy_weight = task_P2P.magic_number('energy_weight', value = 1)
task_P2P.add_path_constraints(
                            # energy_consumed.objective()(name = 'energy_consumed'),
                              (tau*vars[3] <= cs.DM(0))(soft = True, weight = energy_weight, norm = 'L1', name = 'energy_consumed'),
                              (vars[2][2] <= cs.DM(3.14 - 3.14/6))(lb = cs.DM(3.14159/4), name = 'joint_3_min'),
                              (tau <= robot.joint_torque_ub)(lb=robot.joint_torque_lb, name='torque_limits'))

horizon_steps = 20
horizon_period = 3.0
OCP_gen = OCPGenerator(task_P2P, False, {"time_period": horizon_period, "horizon_steps":horizon_steps})
import time
time_data = []
failed_times = 0
OCP_gen.set_value(vars[0], goal_pose)
OCP_gen.tc.set_ocp_solver(
            "ipopt", 
            {"expand":True, "ipopt":{"linear_solver":"ma27", "print_level":2}}
        )
for i in range(5):
    try:
        OCP_gen.set_value(vars[1], q0)
        OCP_gen.set_initial(vars[2], q0)
        # print(q0)

        #Use the HSL ma27 for faster solutions
        
        tic = time.time()
        OCP_gen.tc.solve_ocp()
        time_data.append(time.time() - tic)
        break
    except:
        print("\n\n\n\nFailed. \n\n\n\n")
        failed_times += 1
        q0 = np.random.random((robot.nq,1))
    
print(f"failed times = {failed_times}")
print(f"time average = {sum(time_data)/(1000-failed_times)} and list = {time_data}")
# OCP_gen.tc.solve_ocp()
OCP_gen.set_value(vars[1], q0)
OCP_gen.set_initial(vars[2], q0)
print(q0)

#Use the HSL ma27 for faster solutions
# OCP_gen.tc.set_ocp_solver(
#     "ipopt", 
#     {"ipopt":{"linear_solver":"ma27"}}
# )
# OCP_gen.tc.solve_ocp()

# method = external_method('rockit_fatrop_plugin',N=20, intg='rk')
# OCP_gen.stages[0].method(method)
# OCP_gen.tc.solve_ocp()
# meth = OCP_gen.tc.stages[0]._method
# tc = OCP_gen.tc
# tc.stages[0]._method.solver(p_global = meth.global_params_value, x0 = meth.x0, u0 = meth.u0)
# tc.stages[0]._method.solver(p_global = meth.global_params_value, x0 = meth.x0, u0 = meth.u0)
# tc.stages[0]._method.solver(p_global = meth.global_params_value, x0 = meth.x0, u0 = meth.u0)



# OCP_gen.tc.stages[0]._method.solve()

t_grid, qsol = OCP_gen.sol_sample(vars[2])
_, energy_consumed_sol = OCP_gen.sol_sample(energy_consumed)
total_energy_consumed = sum(np.maximum(energy_consumed_sol, 0))/horizon_steps*t_grid[-1]
# t_grid, q_dot_sol = OCP_gen.sol_sample(vars[3])

if SIMULATE:
    # Visualization
    from tasho import WorldSimulator
    import pybullet as p

    obj = WorldSimulator.WorldSimulator()

    # Add robot to the world environment
    position = [0.0, 0.0, 0.0]
    orientation = [0.0, 0.0, 0.0, 1.0]
    robotID = obj.add_robot(position, orientation, robot.name)
    joint_indices = [1, 2, 3, 4, 5, 6]

    obj.resetJointState(robotID, joint_indices, q0)

    for i in range(horizon_steps + 1):
        sleep(horizon_period/horizon_steps)
        obj.resetJointState(
            robotID, joint_indices, qsol[i]
        )

    sleep(1)
    obj.end_simulation()