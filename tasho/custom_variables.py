# declare custom variable types
import tasho.Variable as Variable
from tasho.ConstraintExpression import ConstraintExpression as CE

class Ndarray(Variable.Variable):

    def __init__(self, name):

        super().__init__(name)

    @classmethod
    def symbolic(cls, name, *args, **kwargs):
        
        symvar = cls(name)
        symvar.eval = lambda : 0
        if 'shape' in kwargs:
            symvar.shape = kwargs['shape']
        else:
            symvar.shape = (1,1)

        return symvar

    @classmethod
    def magic_number(cls, name, value, *args, **kwargs):

        mag_num = cls(name, *args, **kwargs)
        mag_num.value = value
        mag_num.eval = lambda : mag_num.value

        return mag_num

    # @classmethod
    # def cast(cls, name, e, *args, **kwargs):
        
    #     raise Exception("Not implemented")


    def __matmul__(self, e2):

        e2 = self.convert_to_magic_number(e2)
        assert isinstance(self, Ndarray) and isinstance(e2, Ndarray)

        e3 = Ndarray.anon_var()
        e3.record_operation(self, e2)
        e3.eval = e3._matmul

        return e3

    def __pos__(self):

        return self

    def _add(self, e1, e2):

        # implementing the addition of ND arrays

        self.value = e1 + e2 # using the __add__ function of cs.DM/MX/XS/numpy

    def _sub(self, e1, e2):

        # implementing the subtraction of ND arrays

        self.value = e1 - e2

    def _mul(self, e1, e2):

        # implementing the element-wise multiplication of ND arrays

        self.value = e1 * e2

    def _neg(self, e1):

        self.value = -e1

    def _matmul(self, e1, e2):

        self.value = e1@e2

    def _div(self, e1, e2):

        assert e2.shape == (1,1), "Only division by scalars allowed"

        self.value = e1/e2

    def _reciprocal(self, e1):

        return 1/e1

    def reciprocal(self):

        e2 = type(self).anon_var()
        e2.record_operation(self)
        e2.eval = e2._reciprocal

        return e2
    
    def create_slack(self):

        """
        Create a slack variable for the constraint, with the right 
        dimensions, to be used for soft constraints
        """

        slack = self._task.control("slack", shape = None)
        slack.record_operation(self)
        slack.eval = slack._eval_slack
        
        return slack
        
    def _eval_slack(self, expr):

        self.shape = expr.shape

    def objective(self):
        
        """
        Create a soft constraint that is a pure objective.
        """

        e3 = create_and_record_constraint(self)
        e3._pure_objective = True
        e3._task._parents[e3.uid] = [self.uid, None, None, None, None, None, None]

        return e3

    def __le__(self, e2):

        e2 = self.convert_to_magic_number(e2)

        e3 = create_and_record_constraint(self, e2)
        e3._task._parents[e3.uid] = [self.uid, None, e2.uid, None, None, None, None]

        return e3

    def __ge__(self, e2):

        e2 = self.convert_to_magic_number(e2)

        e3 = create_and_record_constraint(self, e2)
        e3._task._parents[e3.uid] = [self.uid, e2.uid, None, None, None, None, None]

        return e3

    def __eq__(self, e2):

        e2 = self.convert_to_magic_number(e2)

        e3 = create_and_record_constraint(self, e2)
        e3._task._parents[e3.uid] = [self.uid, None, None, e2.uid, None, None, None]

        return e3
    
    def _slicing_nd_array(self, slicing):

            def _slicing_local(inp):
                self.value = inp[slicing] 

            return _slicing_local


    def __getitem__(self, slicing):

        e = type(self).anon_var()
        def _slicing_fun(inp):
            return inp[slicing]
        e._custom_expr(_slicing_fun, self)

        return e

    def _transpose(self, inp):
            self.value = inp.T 

    def der(self):
        
        e = type(self).anon_var()
        e.record_operation(self)
        def raise_error():
            raise Exception("Implement in the skill environment")

        e.value = raise_error
        return e          

    @property
    def T(self):

        e = type(self).anon_var()
        e.record_operation(self)
        e.eval = e._transpose
        return e

    @property
    def shape(self):
        return self._shape

    @shape.setter
    def shape(self, s):
        self._shape = s

def create_and_record_constraint(*args):

    e3 = CE.anon_var()
    assert all(args[0]._task._uid == e._task._uid for e in args), "operands not from same task"
    e3._task = args[0]._task
    e3._task._expressions[e3.uid] = e3
    e3._task._children[e3.uid] = set()

    return e3

def vertcat(*args):
    # TODO: not the right place send this evaluation to OCPGenerator.

    assert all([isinstance(arg, Ndarray) for arg in args])
    e = type(args[0]).anon_var()
    import casadi as cs
    def vertcat_fun(*inps):
        return cs.vertcat(*inps)
    e._task = args[0]._task
    e._custom_expr(vertcat_fun, *args)

    return e

def horzcat(*args):
    # TODO: not the right place send this evaluation to OCPGenerator.

    assert all([isinstance(arg, Ndarray) for arg in args])
    e = type(args[0]).anon_var()
    import casadi as cs
    def horzcat_fun(*inps):
        return cs.horzcat(*inps)
    e._task = args[0]._task
    e._custom_expr(horzcat_fun, *args)

    return e
    

