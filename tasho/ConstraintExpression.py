from tasho.Variable import Variable


class ConstraintExpression(Variable):
    """
    A class defining the constraint expressions for Ndarray objects.
    """

    def __init__(self, name, *args, **kwargs):

        """
        A constructor for a constraint. Either reference, ub, lb or both lb and ub must be passed as an argument. If both reference and
        either/both ub and lb are passed, then reference is necessarily treated as a soft constraint while the ub and lb are
        treated as hard constraint. If soft constraint is imposed, the weight for penalizing constraint violation
        and optionally the type of the constraint violation penalty (by default quadratic penalty) must also
        be passed. If both ub and lb are passed, a box constraint is imposed. The constraint
        may be chosen to be hard or soft.

        :param name: Name of the constraint
        :type name: String

        :param expression: The expression on which the constraint is imposed. Preferably send an expression object.
        :type expression: Expression object or Casadi.MX type.

        :param constraint_hardness: 'hard' for hard constraint. 'soft' for soft constraint.
        :type constraint_hardness: String

        :param mid: An identifier from the code creating the constraint.
        :type mid: String

        :param reference: (optional, keyword argument) The reference that the expression must follow
        :type reference: CasADi DM, Python list or Numpy vector

        :param ub: (optional, keyword argument) The upper bound imposed on the expression.
        :type reference: CasADi DM, Python list or Numpy vector

        :param lb: (optional, keyword argument) The lower bound imposed on the expression.
        :type reference: CasADi DM, Python list or Numpy vector

        :param penalty: (optional, keyword argument, by default 'quad') Can be 'quad', 'L1' or 'L2'.
        :type penalty: String

        :param weight: (optional, keyword argument) Must be passed for soft constraints. It is the weight on the constraint violation penalty.
        :type weight: Double
        """

        super().__init__(name)

        self._norm = 'L2'
        self._hard = True
        self._pure_objective = False
        self.value = {}

    def __call__(self, *args, **kwargs):

        task = self._task
        vars = ['weight', 'gain', 'lb', 'ub', 'eq'] 

        for v in vars:
            if v in kwargs:
                kwargs[v] = self.convert_to_magic_number(kwargs[v])

        if 'weight' in kwargs:
            self._task._parents[self.uid][4] = kwargs['weight'].uid
        if 'gain' in kwargs:
            self._task._parents[self.uid][5] = kwargs['gain'].uid
        if 'expr' in kwargs:
            self._task._parents[self.uid][0] = kwargs['expr'].uid
        if 'lb' in kwargs:
            self._task._parents[self.uid][1] = kwargs['lb'].uid
        if 'ub' in kwargs:
            self._task._parents[self.uid][2] = kwargs['ub'].uid
        if 'eq' in kwargs:
            self._task._parents[self.uid][4] = kwargs['eq'].uid
        if 'norm' in kwargs:
            assert kwargs['norm'] == 'L1' or kwargs['norm'] == 'L2'
            self._norm = kwargs['norm']
        if 'name' in kwargs:
            self._name = kwargs['name']
        
        if 'soft' in kwargs:
            self._hard = False
            assert 'hard' not in kwargs, "constraint can't be both hard and soft"
            assert 'weight' in kwargs, "specify the weight of the soft con"

            # create a slack variable in the task
            if self._norm == 'L-inf':
                slack_var = self._task.control('slacks', shape = (1,1))
            elif self._norm == 'L1' or self._norm == 'L2':
                slack_var = self._task._expressions[
                    self._task._parents[self.uid][0]].create_slack() 
            else:
                raise Exception("Should not reach here")   
            self._task._parents[self._uid][6] = slack_var._uid

        return self

    def eval(self, *args):

        arg_types = ['expr', 'lb', 'ub', 'eq', 'weight', 'gain', 'slack']

        for i in range(len(arg_types)):
            if args[i] is not None:
                self.value[arg_types[i]] = args[i]

        if self._pure_objective:
            self.value['obj'] = self.value['expr']
            self.value['cons'] = set()

        elif self._hard:
            if 'eq' in self.value:
                self.value['cons'] = {self.value['expr'] == self.value['eq']}
            elif 'lb' in self.value and 'ub' in self.value:
                self.value['cons'] = {self.value['lb'] <= (
                    self.value['expr'] <= self.value['ub'])}
            elif 'lb' in self.value:
                self.value['cons'] = {self.value['lb'] <=  self.value['expr']}
            elif 'ub' in self.value:
                self.value['cons'] = {self.value['expr'] <= self.value['ub']}
            else:
                raise Exception("Should not reach here")

        else:
            
            if self._norm == 'L-inf':
                self.value['slack'] = self.value['slack'][0]

            if 'eq' in self.value:
                self.value['cons'] = {self.value['eq'] - self.value['slack'] 
                    <= (self.value['expr'] <= self.value['eq'] + self.value['slack'])}
            elif 'lb' in self.value and 'ub' in self.value:
                self.value['cons'] = {self.value['lb'] - self.value['slack'] 
                    <= (self.value['expr']  <= self.value['ub'] + self.value['slack']),
                    self.value['slack'] >= 0}
            elif 'lb' in self.value:
                self.value['cons'] = {self.value['slack'] >= 0,
                    self.value['lb'] <= self.value['expr'] + self.value['slack']}
            elif 'ub' in self.value:
                self.value['cons'] = {self.value['slack'] >= 0,
                    self.value['expr'] <= self.value['ub'] + self.value['slack']}
            else:
                raise Exception("should not reach here")

            # adding the objectives
            if self._norm == 'L2':
                self.value['obj'] = (self.value['slack'].T@self.value['slack'])*self.value['weight']
            elif self._norm == 'L1' or self._norm == 'L-inf':
                self.value['obj'] = self.value['weight']*(
                    type(self.value['slack']).ones(self.value['slack'].shape).T@self.value['slack'])
            else:
                raise Exception("should not reach here")