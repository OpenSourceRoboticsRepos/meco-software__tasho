from tasho.Variable import Variable
import functools
from tasho.ConstraintExpression import ConstraintExpression
import logging
import pydot
import tasho.custom_variables as custom_variables
import uuid

class Task:
    """
    Task, the base class to build abstract tasks from. 
    """

    def __init__(self, name):
        
        self._name = name
        self._uid = uuid.uuid4()
        self._expressions = {}
        self._parents = {}
        self._children = {}
        self._expression_names = {} # required only when interested in accessing expressions by name.

        self._states = {} #for state variables, stores an expression for either continuous-time or a discrete-time dynamics
        self._controls = {}
        self._magic_numbers = {}
        self._parameters = {}
        self._variables = {}

        self.super_task = None
        self.sub_tasks = {}

        # Assign time properly, either a parameter or a variable. If Variable, automatically choose free-time.
        # If parameter or magic number, choose fixed-time during Rockit transcription.
        self.T0 = self.magic_number("t_start", value = 0.0)
        self.Tf = self.magic_number("t_end", value = 5.0)
        self.t = self.magic_number('stage_time', value = 5.0) # placeholder variable that should be parsed as time for specifying time-varying OCPs.
        self.t._task = self

        self._constraints = {'initial':set(), 'path':set(), 'terminal':set()}
        self._monitors = {}
        self._logger = logging.getLogger(f"Task_[{str(self._uid)}] {self._name}")

    # TODO: Find a better name for this functionality
    def __call__(self, entity_name):

        assert isinstance(entity_name, str), "the entity name must be of string type"

        if entity_name in self._expression_names:
            return self._expression_names[entity_name]
        else:
            raise Exception(f"Entity named {entity_name} not found in task {self._name}. Try (re)-running entity_accessible_by_name() for this task.")


    def _add_new_variable_to_task(self, var):

        var._task = self
        self._expressions[var.uid] = var
        self._parents[var.uid] = []
        self._children[var.uid] = set()
    
    def state(self, name, mid = "Ndarray", *args, **kwargs):

        # create a symbolic Tasho variable
        Var = getattr(custom_variables, mid)
        var = Var.symbolic(name, *args, **kwargs)

        self._add_new_variable_to_task(var)
        self._states[var.uid] = {}

        return var
    
    def control(self, name, mid = "Ndarray", *args, **kwargs):

        Var = getattr(custom_variables, mid)
        var = Var.symbolic(name, *args, **kwargs)

        self._add_new_variable_to_task(var)
        self._controls[var.uid] = {}

        return var

    def parameter(self, name, mid = 'Ndarray', *args, **kwargs):

        Var = getattr(custom_variables, mid)
        var = Var.symbolic(name, *args, **kwargs)

        self._add_new_variable_to_task(var)
        self._parameters[var.uid] = {}

        return var

    def variable(self, name, mid = "Ndarray", *args, **kwargs):

        Var = getattr(custom_variables, mid)
        var = Var.symbolic(name, *args, **kwargs)

        self._add_new_variable_to_task(var)
        self._variables[var.uid] = {}

        return var

    def magic_number(self, name, mid = "Ndarray", *args, **kwargs):

        Var = getattr(custom_variables, mid)
        var = Var.magic_number(name, kwargs['value'])
        
        self._add_new_variable_to_task(var)
        self._magic_numbers[var.uid] = {}

        return var
    
    def expression(self, name, fun, *args, **kwargs):

        if 'mid' not in kwargs:
            kwargs['mid'] = 'Ndarray'
        Var = getattr(custom_variables, kwargs['mid'])
        var = Var(name)

        var._custom_expr(fun, *args)

        return var

    def add_variable(self, var : Variable):

        """
        Adds a Variable object created outside the self task to the self task.

        :param var: The Variable object that must be added to the task.
        :type var: Variable objecti
        """

        assert isinstance(var, Variable), "The provided argument is not a Variable object"
        if var.uid not in self._variables:
            self._variables[var.uid] = var
            self._add_to_graph(var)
            return
        self._logger.info("Not adding variable " + var.uid + " because a variable with identical uid already exists.")

    def add_variables(self, *args):

        """
        Executes add_variable function for all the arguments passed as parameters
        """

        list(map(self.add_variable, args))
        
    def substitute_expression(self, expr, new_expr, delete_expr = True):

        """ 
        Substitutes any expression/variable in the task with another expression/variable. 

        :param old_var: The expression being replaced.
        :type old_var: tasho.Expression or tasho.Variable

        :param new_var: The replacing expression
        :type new_var: tasho.Expression or tasho.Variable
        """
        self._record_children()

        for c in self._children[expr._uid]:

            self._parents[c] = [new_expr._uid if item == expr._uid else item
                for item in self._parents[c]]    

        # substitute in state derivatives
        for s in self._states.values():
            if 'der' in s:
                if expr._uid == s['der']:
                    s['der'] = new_expr._uid
            elif 'next' in s:
                if expr._uid ==  s['next']:
                    s['next'] = new_expr._uid

        if delete_expr:
            self.remove_expression(expr)

    def remove_expression(self, expr):

        """ 
        Deletes a variable or expression from the task. All the successor nodes of the expression are also deleted.
        Also delete the entries where this variable/expression is a derivative of some other state variable.

        :param expr: The expression that must be removed.
        :type expr: Expression/Variable object or a string with the expression's uid
        """

        self._record_children()
        # remove all its children
        for c in self._children[expr._uid]:
            if c in self._expressions:

                self.remove_expression(self._expressions[c])

        self._expressions.pop(expr._uid)
        other_locations = [self._states, self._controls, self._magic_numbers,
          self._parameters, self._variables, self._monitors, self._constraints["initial"],
          self._constraints['path'], self._constraints['terminal'] ] 
        self._remove_from_dicts(expr._uid, *other_locations) 

        # remove from state derivatives
        for s in self._states.values():
            if 'der' in s:
                if expr._uid == s['der']:
                    s.pop('der')
            elif 'next' in s:
                if expr._uid == s['next']:
                    s.pop('next')
                    
    
    def _remove_from_dicts(self, elem_key, *args):

        for arg in args:
            if elem_key in arg:
                if type(arg) == dict:
                    arg.pop(elem_key)
                elif type(arg) == set:
                    arg.remove(elem_key)

    def remove_expressions(self, *args):

        """
        Removes all the expressions that are passed as arguments to the function.
        """

        for arg in args:
            self.remove_expression(arg)

    def set_der(self, var, dyn):

        """
        Sets the derivative of a given state variable to a given expression.

        :param var: The state variable whose derivative is being set.
        :type var: tasho.Variable of type "state"

        :param dyn: The expression for the derivative of var.
        :type var: tasho.Variable or tasho.Expression
        """

        assert var.uid in self._states, "Attempting to set derivative to a non-state variable"
        assert dyn.uid in self._expressions, "The derivative expression does not exist in the task."

        assert 'next' not in self._states[var.uid], "discrete-time dynamics already assigned to the state"
        self._states[var.uid]['der'] = dyn.uid


    def set_next(self, var, dyn):

        assert var.uid in self._states, "Attempting to set derivative to a non-state variable"
        assert dyn.uid in self._expressions, "The derivative expression does not exist in the task."

        assert 'der' not in self._states[var.uid], "continuous-time dynamics already assigned to the state"
        self._states[var.uid]['next'] = dyn.uid
    
    def create_constraint_expression(self, name, mid, expression, constraint_hardness, **kwargs):

        """
        Create a constraint expression using the Variables and Expressions already present in the task.
        """

        con_expr = ConstraintExpression(name, mid, expression, constraint_hardness, **kwargs)
        assert con_expr.uid not in self._constraint_expressions, con_expr.uid + " already used for a constraint expression."
        self._constraint_expressions[con_expr.uid] = con_expr
        self._add_to_graph(con_expr)
        return con_expr

    def add_constraint_expression(self, con_expr : ConstraintExpression):

    #     """
    #     Adds the given constraint expression into a task.

    #     :param con_expr: The constraint Expression object that needs to be added to the task.
    #     :type con_expr: ConstraintExpression
    #     """

        raise Exception("Not implemented")

    def add_path_constraints(self, *args):

        """
        Impose all the constraints passed as parameters over the entire OCP horizon.
        """

        self._add_x_constraint("path", *args)

    def add_terminal_constraints(self, *args):

        """
        Impose the constraints passed as parameters only as the terminal constraints of the OCP.
        """

        self._add_x_constraint("terminal", *args)

    def add_initial_constraints(self, *args):

        """
        Impose the constraints passed as parameters as the initial constraints of the OCP.
        """

        self._add_x_constraint("initial", *args)

    def _add_x_constraint(self, x, *args):

        """
        Impose the constrainsts passed as the arguments as either path, terminal or initial constraints depending on x.
        """

        for arg in args:
            
            assert isinstance(arg, ConstraintExpression), "All arguments are expected to be constraint expressions."            
            self._constraints[x].add(arg.uid)

    def remove_initial_constraints(self, *args):

        """
        Remove the initial constraints passed as arguments.
        """

        self._remove_x_constraint("initial", *args)

    def remove_path_constraints(self, *args):

        """
        Remove the path constraints passed as arguments.
        """

        self._remove_x_constraint("path", *args)

    def remove_terminal_constraints(self, *args):

        """
        Remove terminal constraints passed as arguments.
        """

        self._remove_x_constraint("terminal", *args)

    def _remove_x_constraint(self, x, *args):

        for arg in args:
            assert isinstance(arg, ConstraintExpression)
            assert arg.uid in self._constraints[x], "Attempting to remove a constraint not present."

            self._constraints[x].remove(arg.uid)       

    def include_subtask(self, task2):

        """
        Mutator function that composes the constraints of task2 with the constraints of the object.
        Composition for the variables are based on IDs. If any variables or expressions have the same ID, they are assumed
        to refer to the same entity. 

        For tasks, at the moment all the tasks are directly added. There is no checking for duplicates. Only the IDs
        of each task should be unique.
        """
        list_of_attrs =  ["_expressions", "_parents", "_children", "_states",
          "_controls", "_magic_numbers",
          "_parameters", "_variables", "_monitors", "_monitors"]

        list_of_con_types = ["initial", "path", "terminal"]

        #TODO: check for string duplicates, make sure no duplicates exist.

        # update task context of task2 expressions
        # functools.reduce(_update_task_context(self), task2._expressions.values())
        for key, val in task2._expressions.items():
            val._task = self

        for attr in list_of_attrs:
            getattr(self, attr).update(getattr(task2, attr))

        for con_type in list_of_con_types:
            self._constraints[con_type].update(task2._constraints[con_type])


    def _generate_task_graph(self, print_level = 3):
        """
        Write the task graph in to an SVG file saved at the file location.

        :param name: The argument should pass the SVG file name and the location in the following format "file_location/filename.svg" 
        :type name: string
        """

        graph = pydot.Cluster(self._name)
        pydot_nodes = {}

        # Generate the task graphs for the subtasks and add

        # for subtask in self.sub_tasks.values():
        #     subgraph, subnodes = subtask._generate_task_graph()
        #     graph.add_subgraph(subgraph)
        #     pydot_nodes.update(subnodes)

        for euid, expr in self._expressions.items():

            node = pydot.Node(f"{expr.get_name}\n{str(euid)[0:8]}")
            graph.add_node(node)
            pydot_nodes[euid] = node

            if isinstance(expr, ConstraintExpression):
                node.set_shape("hexagon")
                node.set_color("magenta")
                
                type_cons = ["initial", "path", "terminal"]
                for con in type_cons:
                    if euid in self._constraints[con]:
                        node2 = pydot.Node(f"{con}\n{str(euid)[0:8]}")
                        graph.add_node(node2)
                        graph.add_edge(pydot.Edge(node, node2))
                        node2.set_shape("box")
                        node2.set_color("purple")


            elif euid in self._states:
                node.set_shape("doubleoctagon")
                node.set_color("green")

            elif euid in self._controls:
                node.set_shape("doubleoctagon")
                node.set_color("cyan")

            elif euid in self._parameters:
                node.set_shape("doubleoctagon")
                node.set_color("blue")   
                
            elif euid in self._variables:
                node.set_shape("doubleoctagon")
                node.set_color("yellow")           
                
            elif euid in self._magic_numbers:
                node.set_shape("doubleoctagon")
                node.set_color("red")   
            
            elif expr._name != 'anon':
                node.set_color("green")


        # add the edges
        for euid in self._expressions:
            for parent in self._parents[euid]:
                if parent is not None:
                    graph.add_edge(pydot.Edge(pydot_nodes[parent], pydot_nodes[euid]))
                
        # Add the dynamics edges
        for suid, state in self._states.items():
            if 'der' in state:

                graph.add_edge(pydot.Edge(pydot_nodes[state['der']], 
                    pydot_nodes[suid], edge_color = 'violet', style = 'dashed'))
            elif 'next' in state:
                graph.add_edge(pydot.Edge(pydot_nodes[state['next']], 
                    pydot_nodes[suid], edge_color = 'violet', style = 'dashed'))
        
            # else:
            #     raise Exception("Should not reach here")
        list_of_attrs =  ["_states",
          "_controls", "_magic_numbers",
          "_parameters", "_variables", "_monitors"]


        # Don't print anonymous expressions, very inefficiently implemented
        if print_level == 3:
            return graph, pydot_nodes
        
        for euid in self._expressions:
            if self._expressions[euid]._name == 'anon':
                if isinstance(self._expressions[euid], ConstraintExpression):
                    continue
                if print_level == 2:
                    stop_removing_anon = False
                    for attr in list_of_attrs:
                        if euid in getattr(self, attr):
                            stop_removing_anon= True
                            break
                    if stop_removing_anon:
                        continue
                node = pydot_nodes[euid]
                parents = []
                children = []
                edges = graph.get_edge_list()
                for edge in edges:
                    if edge.obj_dict['points'][1] == node.get_name():
                        if graph.get_node(edge.obj_dict['points'][0]):
                            parents.append(graph.get_node(edge.obj_dict['points'][0])[0])
                        graph.del_edge(edge.obj_dict['points'])
                    elif edge.obj_dict['points'][0] == node.get_name():
                        children.append(graph.get_node(edge.obj_dict['points'][1])[0])
                        graph.del_edge(edge.obj_dict['points'])
                for par in parents:
                    for child in children:
                        graph.add_edge(pydot.Edge(par, child))
                graph.del_node(node.get_name())


        return graph, pydot_nodes

    def write_task_graph(self, name = 'task_graph', print_level = 2):

        graph = pydot.Dot()
        cluster_graph, _ = self._generate_task_graph(print_level=print_level)
        graph.add_subgraph(cluster_graph)
        graph.write_svg(name+".svg")
    
    def _record_children(self):

        """
        Record the children of all expressions.
        """

        for e in self._expressions:
            self._children[e] = set()

        for e in self._expressions:
            for p in self._parents[e]:
                if p is not None:
                    self._children[p].add(e) 

    def serialize(self, file):

        """
        Serialize the Task object.

        :param file: The filename and location for task context serialization.
        :type file: String
        """

        import dill as pickle
        with open(file, 'wb') as fp:
            pickle.dump(self, fp)

    @property
    def uid(self):
        return self._uid

    @property
    def variables(self):
        return self._variables
        
    @property
    def expressions(self):
        return self._expressions

    @property
    def constraints(self):
        return self._constraints
    
    @property
    def constraint_expressions(self):
        return self._constraint_expressions

def entity_accessible_by_name(*args):

    for arg in args:
        assert isinstance(arg, Task), "One of the provided arguments is not a task object"
        arg._expression_names = {}
        for _, entity in arg._expressions.items():
            if entity._name not in arg._expression_names:
                arg._expression_names[entity._name] = entity
            else:
                counter = 1
                while True:
                    if entity._name + str(counter) in arg._expression_names:
                        counter += 1
                    else:
                        arg._expression_names[entity._name + str(counter)] = entity
                        break


def compose(name, *args):

    """ 
    Creates a new task by composing all the tasks that are passed as arguments to the function.
    and returns this new task.
    """

    task = Task(name)

    for arg in args:
        task.include_subtask(arg)

    return task 

def load(file):

    """
    Unpickles a serialized task context.
    """

    ui = input("Are you sure you trust source of the object \
            you want to unpickle? (y/n)\n")
    if ui == 'y':
        import dill as pickle
        with open(file, 'rb') as fp:
            loaded_task = pickle.load(fp)

        return loaded_task

def _update_task_context(task):
    def update_fun(a):
        a._task = task

    return update_fun
    

def least_common_ancestor(t1, t2):

    raise Exception("deprecated")

    if t1.uid == t2.uid:

        return t1

    else:

        #check if t2 is an ancestor of t1
        t1_ancestors = {t1.uid}
        super_task = t1.super_task
        while super_task:
            if super_task.uid == t2.uid:
                return t2
            t1_ancestors = t1_ancestors | super_task.uid
            super_task = super_task.super_task

        # check t2's ancestors
        super_task = t2.super_task
        while super_task:
            if super_task.uid in t1_ancestors:
                return super_task
            super_task = super_task.super_task

    raise Exception("Should not reach here")
