import casadi as cs
from tasho.custom_variables import Ndarray
from tasho import TaskModel
import copy

class ConstraintSampler:

    def __init__(self, task, constraints):
        """
        :param task: The task object that provides the context for constraints.
        :type task: TaskModel
        :param constraints: A list of constraints to be applied to the task.
        :type constraints: List[ConstraintExpression]
        """

        opti = cs.Opti()
        self._task = copy.deepcopy(task)
        self._constraints = constraints

        task.t.value = opti.variable() # time variable
        self.opti = opti

        self._generate_task_nlp()

    def _generate_task_nlp(self):
        """
        Generates the task NLP for the task.
        """

        opti = self.opti

        task = self._task
        constraints = self._constraints

        evaluated_expressions = set()
        evaluated_expressions.add(task.t._uid)

        for cons in constraints:
            self._evaluate_expressions(cons, evaluated_expressions)

            for con in cons.value['cons']:
                opti.subject_to(con)
            if 'obj' in cons.value:
                opti.add_objective(cons.value['obj'])

    def _evaluate_expressions(self, expr : Ndarray, exprs_evaluated):

        # verify that all parent expressions are evaluated, otherwise evaluate them
        parent_list = []
        task = self._task
        for parent in task._parents[expr.uid]:
            if parent not in exprs_evaluated and parent is not None:
                #if parent not evaluated, evaluate it
                self._evaluate_expressions(task._expressions[parent], exprs_evaluated)
            if parent:
                parent_list.append(task._expressions[parent].value)
            else:
                parent_list.append(None)
        
        expr.eval(*parent_list)
        opti = self.opti
        if expr.uid in task._controls:
            expr.value = opti.variable(*expr.shape)
        elif expr.uid in task._states:
            expr.value = opti.variable(*expr.shape)
        elif expr.uid in task._parameters:
            expr.value = opti.parameter(*expr.shape)

        exprs_evaluated.add(expr.uid)

    def set_value(self, expr, value):

        self.opti.set_value(self._task._expressions[expr.uid].value, value)

    def set_initial(self, expr, value):

        self.opti.set_initial(self._task._expressions[expr.uid].value, value)

    def solve(self):

        self.sol= self.opti.solve()
        return self.sol
    
    def sol_value(self, expr):

        return self.sol.value(self._task._expressions[expr.uid].value)

    