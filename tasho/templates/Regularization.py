
def Regularization(expression, weight, reference = 0, norm = "L2"):

    #account for reference
    con = ((expression.T@expression)@weight).objective()(name = "wsumsqr_"+expression._name)
    return con