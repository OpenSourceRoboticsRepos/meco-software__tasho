## OCP for point-to-point motion of a kinova robot arm

import sys
from tasho import task_prototype_rockit as tp
from tasho import input_resolution
from tasho import robot as rob
import casadi as cs
from casadi import pi, cos, sin, vertcat, horzcat, DM, SX, MX, transpose, jacobian
from rockit import MultipleShooting, Ocp
from rockit.acados_interface import AcadosInterface
import numpy as np
import matplotlib.pyplot as plt

from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
import scipy.linalg

if __name__ == '__main__':

	print("Task specification and visualization of P2P OCP")

	horizon_size = 10
	t_mpc = 0.5
	max_joint_acc = [30*3.14159/180]*7
	min_joint_acc = [-30*3.14159/180]*7

	robot = rob.Robot('kinova')

	robot.set_joint_acceleration_limits(lb = min_joint_acc, ub = max_joint_acc)

	tc = tp.task_context(horizon_size*t_mpc)

	q, q_dot, q_ddot, q0, q_dot0 = input_resolution.acceleration_resolved(tc, robot, {})

	#computing the expression for the final frame
	fk_vals = robot.fk(q)[7]

	final_pos = {'hard':True, 'expression':fk_vals[0:3, 3], 'reference':[0.5, 0.0, 0.5]}
	final_vel = {'hard':True, 'expression':q_dot, 'reference':0}
	final_constraints = {'final_constraints':[final_pos, final_vel]}
	tc.add_task_constraint(final_constraints)

	#adding penality terms on joint velocity and position
	vel_regularization = {'hard': False, 'expression':q_dot, 'reference':0, 'gain':1}
	acc_regularization = {'hard': False, 'expression':q_ddot, 'reference':0, 'gain':1}

	task_objective = {'path_constraints':[vel_regularization, acc_regularization]}
	tc.add_task_constraint(task_objective)

	#--------------------------------------------------------------
	tc.set_ocp_solver('ipopt')
	tc.ocp.set_value(q0, [0]*7)
	tc.ocp.set_value(q_dot0, [0]*7)

	acados_interface = AcadosInterface(N=10,qp_solver='PARTIAL_CONDENSING_HPIPM',nlp_solver_max_iter=200,hessian_approx='EXACT',regularize_method = 'CONVEXIFY',integrator_type='ERK',nlp_solver_type='SQP',qp_solver_cond_N=10)

	# disc_settings = {'discretization method': 'multiple shooting', 'horizon size': horizon_size, 'order':1, 'integration':'rk'}
	disc_settings = {'discretization method': 'acados', 'acados interface': acados_interface}
	tc.set_discretization_settings(disc_settings)
	sol = tc.solve_ocp()

	ts, q_sol = sol.sample(q, grid="control")
	print(q_sol)
	print(robot.fk(q_sol[-1,:])[7])

	#--------------------------------------------------------------
	# # create ocp object to formulate the OCP
	# ocp = AcadosOcp()
	#
	# x = vertcat(q, q_dot)
	# xdot = vertcat(q_dot, q_ddot)
	# u = q_ddot
	# p = vertcat(q0, q_dot0)
	#
	# # print(int(np.prod(p.shape)))
	#
	# f_expl = vertcat(q_dot,u)
	#
	# model = AcadosModel()
	# model.f_impl_expr = xdot - f_expl
	# model.f_expl_expr = f_expl
	# model.x = x
	# model.xdot = xdot
	# model.u = u
	# # model.z = z
	# model.p = p
	# model.name = "acceleration_resolved"
	# ocp.model = model
	#
	# Tf = horizon_size*t_mpc
	# nx = model.x.size()[0]
	# nu = model.u.size()[0]
	# # ny = nx + nu
	# # ny_e = nx
	# N = horizon_size
	#
	# # set dimensions
	# ocp.dims.N = N
	#
	# # set cost
	# Q = 2*np.diag([1]*7) # Gain from soft constraints q_dot
	# R = 2*np.diag([1]*7) # Gain from soft constraints q_ddot
	#
	# # ocp.cost.W_e = Q
	# ocp.cost.W_e = scipy.linalg.block_diag(np.diag([0]*7), R)
	# ocp.cost.W = scipy.linalg.block_diag(Q, R)
	#
	# # set cost module
	# ocp.cost.cost_type = 'NONLINEAR_LS' # 'LINEAR_LS'
	# ocp.cost.cost_type_e = 'LINEAR_LS'
	#
	# ny = 14
	# ny_e = 14
	#
	# ocp.model.cost_y_expr = xdot
	# # ocp.model.cost_y_expr_e = q_dot
	#
	# # print(vertcat(model.u, model.x))
	# # cost_jac_expr = transpose(jacobian(ocp.model.cost_y_expr_e, vertcat(SX.sym('u', 0, 0), model.x)))
	# print(ny_e)
	# print(ocp.cost.W_e.shape)
	# # print(cost_jac_expr)
	#
	# # ocp.cost.Vx = np.zeros((ny, nx))
	# # ocp.cost.Vx[:nx,:nx] = np.eye(nx)
	#
	# # Vu = np.zeros((ny, nu))
	# # Vu[nu,0] = 1.0
	# # ocp.cost.Vu = Vu
	#
	# ocp.cost.Vx_e = scipy.linalg.block_diag(np.diag([0]*7), R)
	#
	# ocp.cost.yref  = np.zeros((ny, ))
	# ocp.cost.yref_e = np.zeros((ny_e, ))
	#
	# # set constraints
	# # ACADOS cries with infinity values
	# robot.joint_lb[0,2,4,6] = -1e3
	# robot.joint_ub[0,2,4,6] = 1e3
	#
	# ocp.constraints.lbu = np.array(robot.joint_acc_lb)
	# ocp.constraints.ubu = np.array(robot.joint_acc_ub)
	# ocp.constraints.idxbu = np.array(range(nu))
	# ocp.constraints.lbx = np.array(robot.joint_lb.elements() + robot.joint_vel_lb.elements())
	# ocp.constraints.ubx = np.array(robot.joint_ub.elements() + robot.joint_vel_ub.elements())
	# ocp.constraints.idxbx = np.array(range(nx))
	#
	# ocp.constraints.x0 = np.array([0]*nx)
	#
	# ocp.model.con_h_expr_e = vertcat(fk_vals[0:3,3],q_dot)
	# ocp.constraints.lh_e = np.array([0.5,0,0.5,0,0,0,0,0,0,0])
	# ocp.constraints.uh_e = np.array([0.5,0,0.5,0,0,0,0,0,0,0])
	# ocp.constraints.idxsh_e = np.array(range(10))
	#
	# SLACK_TUNINGHessian = 1
	# ocp.cost.Zl_e = SLACK_TUNINGHessian*np.ones((10,))
	# ocp.cost.Zu_e = SLACK_TUNINGHessian*np.ones((10,))
	# ocp.cost.zl_e = SLACK_TUNINGHessian*np.ones((10,))
	# ocp.cost.zu_e = SLACK_TUNINGHessian*np.ones((10,))
	#
	#
	# jac_ux_t = transpose(jacobian(ocp.model.con_h_expr_e, vertcat(MX.sym('u', 0, 0),model.x)))
	# print(jac_ux_t)
	# # set options
	# ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM' # FULL_CONDENSING_QPOASES
	# ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
	# ocp.solver_options.integrator_type = 'ERK'
	# ocp.solver_options.print_level = 0
	# ocp.solver_options.nlp_solver_type = 'SQP' # SQP_RTI, SQP
	#
	# # set prediction horizon
	# ocp.solver_options.tf = Tf
	#
	# # set parameters values
	# ocp.parameter_values = np.array([0]*14)
	#
	# ocp_solver = AcadosOcpSolver(ocp, json_file = 'acados_ocp.json')
	#
	# status = ocp_solver.solve()
	#
	# if status != 0:
	#     raise Exception('acados returned status {}. Exiting.'.format(status))
	#
	# ocp_solver.print_statistics()
