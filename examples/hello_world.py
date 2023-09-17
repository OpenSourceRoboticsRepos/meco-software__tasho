"""
New hello world examples that uses TaskModel.
"""
import casadi as cs
import tasho.TaskModel as TashoTM
from tasho.OCPGenerator import OCPGenerator

USE_TASK_SERIALIZATION = False

#creating a task
hello_task = TashoTM.Task("first")
 
# create a double integrator system
x1 = hello_task.state("x1")
x2 = hello_task.state('x2')
u = hello_task.control("u")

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


if USE_TASK_SERIALIZATION:
    hello_task.serialize("hello_task.pickle")   
    del hello_task
    hello_task = TashoTM.load("hello_task.pickle")

# hello_task.Tf.value = 10.0

OCP_gen = OCPGenerator(
            task = hello_task, 
            Free_Time = False, 
            discretization_settings = {"time_period": 10, "horizon_steps":10})

OCP_gen.solve()

# OCP_gen.serializer()
