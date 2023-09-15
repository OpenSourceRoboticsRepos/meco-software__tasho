"""
New hello world examples that uses TaskModel.
"""

import tasho
from tasho.TaskModel import Task
import tasho.TaskModel
from tasho.OCPGenerator import OCPGenerator
import casadi as cs

#creating a task
hello_task = Task("first")
 
# create a double integrator system
x1 = hello_task.state("x1", shape = (1,1))
x2 = hello_task.state('x2', shape = (1,1))
u = hello_task.control("u", shape = (1,1))

e = - x2@x2 + cs.DM([1]) 

dyn_x = (e@x1 - x2 + u).name("x_dot")
hello_task.set_der(x1, dyn_x)
hello_task.set_der(x2, x1)

x0 = hello_task.magic_number("x0", value = cs.DM([0]))

x0_con = (x1 == x0)(name = "x0_con")

hello_task.add_initial_constraints(x0_con,
                                   x2 == cs.DM([1]))

hello_task.add_path_constraints( (x1@x1 + x2@x2 + u@u).objective(),
                                 (x1 >= cs.DM(-0.25)),
                                 (u <= cs.DM(1)),
                                 (u >= cs.DM(-1)))
 
hello_task.add_terminal_constraints(x1 == cs.DM([1]),
                                    (x1@x1).objective())

hello_task.serialize("hello_task.pickle")   

del hello_task
hello_task = tasho.TaskModel.load("hello_task.pickle")
hello_task.Tf.value = 10.0

OCP_gen = OCPGenerator(hello_task, False, {"horizon_steps":10})

OCP_gen.ocp.solve()

OCP_gen.serializer()

# from rockit import external_method
# method = external_method('rockit_fatrop_plugin',N=10, intg='rk')
# OCP_gen.stages[0].method(method)

# OCP_gen.tc.solve_ocp()
# OCP_gen.tc.stages[0]._method.solve(OCP_gen.tc.stages[0])

# # Uncomment the following line to generate the task graph - before the substitution
# hello_task.remove_expression(x0)
# hello_task.remove_expression(x1)

# hello_task.write_task_graph("before_sub.svg")
# hello_task._record_children()


# # change the variable x and verify that the expressions dependant also change
# y = Variable("y", "Hello_world", "state", (2,1))
# hello_task.substitute_expression(x, y)
# hello_task.set_der(y, dyn_x)

# x_con0 = hello_task.create_constraint_expression("x0_con", "vec_equality", y, 'hard', reference = [0, 0])
# hello_task.add_initial_constraints(x_con0)

# x0_expr = hello_task.create_expression("x_pos", "Hello_world", lambda y: y[0], y)
# x_conT = hello_task.create_constraint_expression("xT_con", "equality", y, 'hard', reference = 1)
# hello_task.add_terminal_constraints(x_conT)

# con_reg = hello_task.create_constraint_expression("con_reg", "equality", u, 'soft', reference = 0,  weight = 1e-3)
# hello_task.add_path_constraints(con_reg)

# # Uncomment the following line to generate the task graph - after the substitution
# # hello_task.write_task_graph("after_sub.svg")

# 
# OCP_gen.tc.solve_ocp()

# _, y_sol = OCP_gen.tc.sol_sample(OCP_gen.stage_tasks[0].variables[y.uid].x)
# # print(y_sol)