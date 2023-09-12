from abc import abstractclassmethod, abstractmethod
import casadi as cs
import numpy as np
import uuid
import tasho.TaskModel as TM
from functools import reduce

def raise_undefined_expression():
    raise Exception("Undefined expression.")

class Variable:

    """
    A class for Variable data-type.
    """

    def __init__(self, name, *args, **kwargs):
        """
        Constructs the variable object.

        :param name: name of the symbolic variable. Concatenating the mid and name should lead to a unique id for the variable.
        :type name: String

        :param type: type of the symbolic variable. Must be 'state', 'control', 'parameter' or 'variable'.
        :type type: String

        :param shape: (number of rows, number of columns) of the created variable.
        :param type: Integer tuple of size 2.

        :param mid: Meta-id that specifies type of the variable.
        :type mid: String

        :param value: (optional) in case the type is a magic number, value is the matrix with the desired magic numbers.
        :type value: Casadi DM or numpy matrix
        """
        
        assert isinstance(name, str), "Pass a string for the variable name." 
        self._name = name
        self._uid = uuid.uuid4()
        self._parents = []
        self._task = None
        # self.eval = raise_undefined_expression
        # self.value = raise_undefined_expression

    @abstractclassmethod
    def symbolic(cls, name, *args, **kwargs):

        pass

    @abstractclassmethod
    def magic_number(cls, name, value, *args, **kwargs):

        pass

    @classmethod
    def anon_var(cls):

        return cls("anon")
    
    def __call__(self, *args, **kwargs):

        if "name" in kwargs:
            self._name = kwargs["name"]

        return self

    def record_operation(self, *args):
        
        """
        Record the operation in the task's expression graph
        """
        tasks = [e._task._uid for e in args]
        assert all(tasks[0] == t for t in tasks), "not all operands are from the same \
            task context"
        self._task = args[0]._task
        # self._task = reduce(TM.least_common_ancestor, tasks)

        task = self._task
        task._expressions[self.uid] = self
        
        task._parents[self.uid] = [e.uid for e in args] #common_parents
        task._children[self.uid] = set() 

        # self.record_as_child_of_parents(*args)

    def convert_to_magic_number(self, e2):

        """
        Syntactic sugar for converting np.array or casadi.DM/casadi.MX types to 
        (anonymous) Magic numbers.
        """

        
        if type(e2) == cs.DM or type(e2) == cs.MX or type(e2) == np.ndarray or type(e2) == float:
                e2 = self._task.magic_number("anon", value = e2)

        return e2
    
                
    def _eval_custom_expr(self, *args):

        self.value = self._custom_fun(*args)
        
    def _custom_expr(self, fun, *args):

        for arg in args:
            self.convert_to_magic_number(arg)
        if len(args) > 0:
            self.record_operation(*args)
        self._custom_fun = fun
        self.eval = self._eval_custom_expr

    def __add__(self, e2):
        
        # check types during creation of objects.
        e2 = self.convert_to_magic_number(e2)

        assert type(self) == type(e2), f"trying to add type {type(self)} and type {type(e2)}"

        e3 = type(self).anon_var() # adding same types leads to same type.
        e3.record_operation(self, e2)    
        e3.eval = e3._add

        return e3

    def __sub__(self, e2):

        e2 = self.convert_to_magic_number(e2)

        # check types during creation of objects.
        assert type(self) == type(e2), f"trying to subtract type {type(self)} and type {type(e2)}"

        e3 = type(self).anon_var() # subtracting same types leads to same type.
        e3.record_operation(self, e2)    
        e3.eval = e3._sub

        return e3

    def __mul__(self, e2):

        e2 = self.convert_to_magic_number(e2)

        # check types during creation of objects.
        assert type(self) == type(e2), f"trying to subtract type {type(self)} and type {type(e2)}"

        e3 = type(self).anon_var() # subtracting same types leads to same type.
        e3.record_operation(self, e2)    
        e3.eval = e3._mul

        return e3

    def __truediv__(self, e2):

        e2 = self.convert_to_magic_number(e2)

        e3 = type(self).anon_var()
        e3.record_operation(self, e2)
        e3.eval = e3._div

        return e3
        
    def __le__(self, e2):

        e2 = self.convert_to_magic_number(e2)

        assert type(self) == type(e2), "<= on lhs and rhs of different types"
        raise Exception("Unimplemented")

    def __ge__(self, e2):

        e2 = self.convert_to_magic_number(e2)

        assert type(self) == type(e2), ">= on lhs and rhs of different types"
        raise Exception("Unimplemented")

    def __eq__(self, e2):

        e2 = self.convert_to_magic_number(e2)
        assert type(self) == type(e2), "== on lhs and rhs of different types"
        raise Exception("Unimplemented")

    def __neg__(self):

        e = type(self).anon_var()
        e.record_operation(self)
        e.eval = e._neg

        return e

    def __pos__(self):

        raise Exception("Implement in child class")


    def _add(self, e1, e2):

        raise Exception("Implement in child class")

    def _sub(self, e1, e2):

        raise Exception("Implement in child class")

    def _pos(self, e1):

        raise Exception("Implement in child class")

    def _neg(self, e1):

        raise Exception("Implement in child class")
        

    @property
    def get_name(self):
        return self._name

    def name(self, name):
        self._name = name
        return self

    @property 
    def uid(self):
        return self._uid

    # @property
    # def shape(self):
    #     return self._x.shape

    @property
    def parents(self):
        return self._parents





    