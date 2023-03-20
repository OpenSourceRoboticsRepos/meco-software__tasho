# Generates an instantaneous controller for the given task
# following eTaSL's model of constructing the QP associated with the
# specified task-function

from queue import Empty
from tasho.TaskModel import Task as TM
import copy
import logging
import casadi as cs
from tasho.custom_variables import Ndarray

from tasho.custom_variables import Ndarray

class ICGenerator:

    def __init__(self, task:TM, solver_settings = None):

        opti = cs.Opti()

        self.opti = opti
        self.states = []
        self.ders = []
        self.task = task
        self.objective = 0

        # Add time as a parameter with a .der() of 1
        task.t.value = opti.parameter()        
        task.t.der = 1

        self._add_state_der(task.t.value, task.t.der)

        self._evaluated_expressions = set()

        # Create parameters and derivatives for all the states
        for e_uid in task._expressions:
            
            expr = task._expressions[e_uid]
            if e_uid in task._controls:
                raise Exception("control variables not supported IC controller")
            elif e_uid in task._parameters:
                expr.value = opti.parameter(expr.shape)
            elif e_uid in task._states:
                expr.value = opti.parameter(expr.shape)
                expr.der = opti.variable(expr.shape)
                self._add_state_der(expr.value, expr.der)
            else:
                continue
            
            self._evaluated_expressions.add(expr._uid)

        # Evaluate all the expressions
        for var in task._expressions.values():
            if var.uid not in self._evaluated_expressions:
                self._evaluate_expression(var)

        self._add_constraints_and_objectives()

        # Set constant Hessian and Jacobian in Ipopt
        opti.solver("ipopt", {"expand":True, 
           'ipopt':{
                "hessian_constant": "yes",
                "jac_c_constant": "yes",
                "jac_d_constant": "yes",
           } })

    def set_value(self, expr, value):

        self.opti.set_value(
            self.task._expressions[expr.uid].value, value)

    def set_initial(self, expr, value):

        self.opti.set_initial(
            self.task._expressions[expr.uid].value, value)

    def sol_sample(self, expr):

        return self.sol.value(
            self.task._expressions[expr.uid].value)

    def solve(self):
        self.sol = self.opti.solve()

    def _evaluate_expression(self, expr):
        
        exprs_evaluated = self._evaluated_expressions
        task = self.task
        parent_list = []
        for parent in task._parent[expr.uid]:
            if parent not in exprs_evaluated and parent is not None:
                self._evaluate_expression(task._expressions[parent])
            if parent:
                parent_list.append(task._expressions[parent].value)
            else:
                parent_list.append(None)

        # substitute the with the appropriate der function if eval is der
        if type(expr.eval) == Ndarray.der:
            expr.eval = self.der

        expr.eval(*parent_list)
        
        exprs_evaluated.add(expr.uid)

    def eval_der(self, expr):

        return cs.jacobian(expr, cs.vvcat(self.states))@cs.vvat(self.ders)
    
    def _add_constraints_and_objectives(self):

        task = self.task
        opti = self.opti

        assert Empty(task._constraints['initial']), "Initial constraints not supported \
            for instantaneous controller"
        assert Empty(task._constraints['terminal']), "Terminal constraints not supported \
            for instantaneous constroller"
        for con_uid in task._constraints['path']:
            cons = task._expressions[con_uid]
            for con in cons.value['cons']:
                opti.subject_to(con)
            if 'obj' in cons.value:
                self.objective += cons.value['obj']
                
    def _add_state_der(self, state, der):
        self.states.append(state)
        self.ders.append(der)