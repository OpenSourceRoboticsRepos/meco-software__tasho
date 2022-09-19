from cmath import exp
from tasho.ConstraintExpression import ConstraintExpression

def Regularization(expression, weight, reference = 0, norm = "L2"):

    con = ((expression.T@expression)@weight).objective()(name = "wsumsqr_"+expression._name)
    return con