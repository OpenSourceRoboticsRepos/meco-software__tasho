"""
New hello world examples that uses TaskModel.
"""
import casadi as cs
from rockit import Ocp, MultipleShooting

import tasho
from tasho.TaskModel import Task
import tasho.TaskModel
from tasho.OCPGenerator import OCPGenerator


#creating a task
hello_task = Task("first")
 
# create a double integrator system
x1 = hello_task.state("x1", shape = (1,1))
u = hello_task.control("u", shape = (1,1))
hello_task.set_der(x1, u@hello_task.t)
x0 = hello_task.magic_number("x0", value = cs.DM([0]))
x0_con = (x1 == x0)(name = "x0_con")
hello_task.add_initial_constraints(x0_con)
hello_task.add_path_constraints( (x1@x1 + u@u).objective())
hello_task.add_terminal_constraints(x1 == cs.DM([1]))
hello_task.Tf.value = 10.0
OCP_gen = OCPGenerator(hello_task, False, {"horizon_steps":10})
OCP_gen.solve()

# Testing, move to tests folder
ocp = Ocp(t0 =0, T = 10)
x1 = ocp.state()
u = ocp.control()

ocp.set_der(x1, u*ocp.t)
ocp.subject_to(ocp.at_t0(x1) == 0)
ocp.subject_to(ocp.at_tf(x1) == 1)
ocp.add_objective(ocp.integral(x1**2 + u**2))

ocp.method(MultipleShooting(N = 10, M = 1, intg='rk'))
ocp.solver('ipopt')
sol = ocp.solve()