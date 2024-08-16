# from ast import Expr
# from asyncio import current_task
from tasho import TaskModel, task_prototype_rockit as tp
from rockit import Ocp, MultipleShooting, FreeTime
import copy
import logging

from tasho.custom_variables import Ndarray

class OCPGenerator:

    def __init__(self, task, Free_Time = False, discretization_settings = None):
        """ 
        A constructor for the OCP generator object.   
        """

        self._solver_settings = {}
        # if FreeTime:
        #     self.tc = tp.task_context(horizon_steps=discretization_settings["horizon_steps"])
        # else:
        #     self.tc = tp.task_context(time = discretization_settings["time_period"], horizon_steps=discretization_settings["horizon_steps"])
        
        ocp = Ocp()
        ocp.solver("ipopt", {'expand': True, "error_on_fail":True})
        self.ocp = ocp
        if Free_Time:
            self.stages = [ocp.stage(t0=task.T0.value, T=FreeTime(task.Tf.value))]
        else:
            self.stages = [ocp.stage(t0=task.T0.value, T=task.Tf.value)] # no freetime for now
        task.T0.value = self.stages[0].t0
        task.Tf.value = self.stages[0].tf
        self.stage_tasks = [copy.deepcopy(task)]
        self._generate_task_ocp(0)
        self.stages[0].method(MultipleShooting(N=discretization_settings["horizon_steps"], M=1, intg='rk'))

        self.ocpfun = None

    def append_task(self, task : TaskModel.Task, Free_Time, discretization_settings, exclude_continuity = [], include_continuity = [], generic_inter_stage_constraints = []):

        # if Free_Time:
        #     stage = self.tc.create_stage(horizon_steps=discretization_settings["horizon_steps"])
        # else:
        #     stage = self.ocp.stage(t0=task.T0.value, T=task.Tf.value)
        if Free_Time:
            stage = self.ocp.stage(t0=task.T0.value, T=FreeTime(task.Tf.value))
        else:
            stage = self.ocp.stage(t0=task.T0.value, T=task.Tf.value) # no freetime for now
        task.T0.value = stage.t0
        task.Tf.value = stage.tf

        self.stages.append(stage)
        self.stage_tasks.append(copy.deepcopy(task))
        self._generate_task_ocp(len(self.stages) - 1)
        stage.method(MultipleShooting(N=discretization_settings["horizon_steps"], M=1, intg='rk'))

        # adding continuity and inter-stage constraints
        prev_stage = self.stages[-2]
        prev_stage_task = self.stage_tasks[-2]
        curr_stage_task = self.stage_tasks[-1]

        
        for var in task._states:
            # Add continuity constraint to all states with same uid across consecutive tasks
            if var in prev_stage_task._states:
                self.ocp.subject_to(prev_stage.at_tf(prev_stage_task._expressions[var].value) == stage.at_t0(curr_stage_task._expressions[var].value))
            # if task.variables[var].type == 'state' and task.variables[var] not in exclude_continuity and prev_stage_task:
            #     self.tc.ocp.subject_to(prev_stage.at_tf(prev_stage_task.variables[var].x) == stage.at_t0(curr_stage_task.variables[var].x))

        # Add continuity constraints on variable pairs in include continuity, but they must have different uids
        for var_pair in include_continuity:
            if task.variables[var_pair[1].uid] == prev_stage_task.variables[var_pair[0].uid]:
                logging.warning(f"Continuity constraint added by default for {var_pair[1].uid} and {var_pair[0].uid}, so not adding again")
            else:
                # adding the continuity constraint on the new variables
                self.ocp.subject_to(prev_stage.at_tf(prev_stage_task.variables[var_pair[0]].x) == stage.at_t0(curr_stage_task[var_pair[1]].x))

        # Add generic inter-stage constraint
        # TODO: missing support for inter-stage constraint on expressions also, but do not see a big need.
        for con in generic_inter_stage_constraints:
            lambda_args = []
            for s in con[1]:
                lambda_args.append(prev_stage.at_tf(prev_stage_task.variables[s.uid].x))
            for s in con[2]:
                lambda_args.append(stage.at_t0(curr_stage_task.variables[s.uid].x))

            expr = con[0](*lambda_args)
            if con[3] is not None:
                self.ocp.subject_to(expr == con[3])
            elif con[4] is not None and con[5] is None:
                self.ocp.subject_to(expr >= con[4])
            elif con[4] is None and con[5] is not None:
                self.ocp.subject_to(expr <= con[5])
            elif con[4] is not None and con[5] is not None:
                self.ocp.subject_to(con[4] <= (expr <= con[5]))
            
        return stage

    def _generate_task_ocp(self, stage_number):

       
        # Create rockit expressions
        ocp = self.stages[stage_number]
        evaluated_expressions = set() #keep track of all expressions evaluated
        task = self.stage_tasks[stage_number]
        task.t.value = ocp.t
        evaluated_expressions.add(task.t._uid)
        for var in task._expressions:
            if var not in evaluated_expressions:
                self._evaluate_expressions(task._expressions[var], task, evaluated_expressions, stage_number)               
        
        # Add the constraints and objectives to the Rockit OCP stage
        for con_uid in task._constraints['initial']:
            cons = task._expressions[con_uid]
            for con in cons.value['cons']:
                ocp.subject_to(ocp.at_t0(con))
            if 'obj' in cons.value:
                ocp.add_objective(ocp.at_t0(cons.value['obj']))
        for cons in task._constraints['terminal']:
            for con in task._expressions[cons].value['cons']:
                ocp.subject_to(ocp.at_tf(con))
            if 'obj' in task._expressions[cons].value:
                ocp.add_objective(ocp.at_tf(task._expressions[cons].value['obj']))
        for cons in task._constraints['path']:
            for con in task._expressions[cons].value['cons']:
                ocp.subject_to(con)
            if 'obj' in task._expressions[cons].value:
                # ocp.add_objective(ocp.sum(task._expressions[cons].value['obj']))
                ocp.add_objective(ocp.integral(task._expressions[cons].value['obj']))

        # setting the dynamics of the OCP
        for suid, s_d in task._states.items():
            if 'der' in s_d:
                ocp.set_der(task._expressions[suid].value, 
                    task._expressions[s_d['der']].value)
            elif 'next' in s_d:
                    ocp.set_next(task._expressions[suid].value, 
                        task._expressions[s_d['next']].value)
            else:
                    raise Exception("Should not reach here")

    def set_value(self, expr, value, stage = 0):
        ocp = self.stages[stage]
        task = self.stage_tasks[stage]

        ocp.set_value(task._expressions[expr.uid].value, value)

    def set_initial(self, expr, value, stage = 0):

        ocp = self.stages[stage]
        task = self.stage_tasks[stage]
        ocp.set_initial(task._expressions[expr.uid].value, value)

    def sol_sample(self, expr, stage = 0, grid='control'):

        task = self.stage_tasks[stage]
        t_grid, expr_sol = self.sol(self.stages[stage]).sample(task._expressions[expr.uid].value, grid)
        return t_grid, expr_sol
        
    def solve(self):

        self.sol = self.ocp.solve()
        return self.sol


    def _evaluate_expressions(self, expr : Ndarray, task:TaskModel.Task, exprs_evaluated, stage_num):

        # verify that all parent expressions are evaluated, otherwise evaluate them
        parent_list = []
        for parent in task._parents[expr.uid]:
            if parent not in exprs_evaluated and parent is not None:
                #if parent not evaluated, evaluate it
                self._evaluate_expressions(task._expressions[parent], task, exprs_evaluated, stage_num)
            if parent:
                parent_list.append(task._expressions[parent].value)
            else:
                parent_list.append(None)
        
        expr.eval(*parent_list)
        ocp = self.stages[stage_num]
        if expr.uid in task._controls:
            expr.value = ocp.control(*expr.shape)
        elif expr.uid in task._states:
            expr.value = ocp.state(*expr.shape)
        elif expr.uid in task._parameters:
            expr.value = ocp.parameter(*expr.shape)

        exprs_evaluated.add(expr.uid)

    def serializer(self, grid='control'):
        import casadi as cs
        inputs = []
        input_names = []
        outputs = []
        output_names = []

        time_grid_states = []

        ## Save all states
        for s in self.stage_tasks[0]._states.keys():
            state_stages = []
            for i in range(len(self.stages)):
                task = self.stage_tasks[i]
                stage = self.stages[i]
                time_grid, states = stage.sample(task._expressions[s].value, grid)
                # states_split = cs.horzsplit(states)
                # # if i == 0:
                # #     state_stages += states_split
                # # else:
                # #     states = states[1:]   
                # state_stages += states_split if i == 0 else states_split[1:]      
                state_stages.append(states)
                if len(time_grid_states) < len(self.stages):
                    time_grid_states.append(time_grid)
            inputs.append(cs.hcat(state_stages))
            input_names.append(task._expressions[s]._name)
            outputs.append(cs.hcat(state_stages))
            output_names.append(task._expressions[s]._name)

        ## Save all controls
        for s in self.stage_tasks[0]._controls.keys():
            controls_stages = []
            for i in range(len(self.stages)):
                task = self.stage_tasks[i]
                stage = self.stages[i]
                controls_stages.append(stage.sample(task._expressions[s].value, grid="control-")[1])
            inputs.append(cs.hcat(controls_stages))
            input_names.append(task._expressions[s]._name)
            outputs.append(cs.hcat(controls_stages))
            output_names.append(task._expressions[s]._name)

        ## Save all variables
        for s in self.stage_tasks[0]._variables.keys():
            variables_stages = []
            for i in range(len(self.stages)):
                task = self.stage_tasks[i]
                stage = self.stages[i]
                variables_stages.append(stage.sample(task._variables[s].value, grid)[1])
            inputs.append(cs.hcat(variables_stages))
            input_names.append(task._variables[s]._name)
            outputs.append(cs.hcat(variables_stages))
            output_names.append(task._variables[s]._name)

        # print(self.stage_tasks[0]._parameters)
        # print(self.stage_tasks[1]._parameters)
        # print(self.stage_tasks[2]._parameters)

        ## Save all parameters
        all_params = set()
        for i in range(len(self.stages)):
            all_params.update(self.stage_tasks[i]._parameters.keys())

        for s in all_params:
            # parameters_stages = []
            for i in range(len(self.stages)):
                task = self.stage_tasks[i]
                stage = self.stages[i]
                if s not in task._expressions:
                    pass
                
                # Check that the parameter exists in this stage
                if s in task._expressions:
                    # print(task._expressions[s].value)
                    parameters_stages = [stage.value(task._expressions[s].value)]
                    inputs.append(cs.hcat(parameters_stages))
                    input_names.append(task._expressions[s]._name+"_"+str(i))

        output_names = [name+'_out' for name in output_names]

        # time_grid_output = [time_grid_states[0]]
        # for i in range(1,len(self.stages)):
        #     # print(f"tf of stage_{i} = {time_grid_output[i-1][-1]}")
        #     time_grid_output.append(time_grid_states[i][1:]+time_grid_output[i-1][-1])
        # outputs += time_grid_output
        # output_names += ['time_grid'+str(i) for i in range(len(self.stages))]

        time_grid_output = time_grid_states[0]
        for i in range(1,len(self.stages)):
            tf_previous_stage = time_grid_output[-1]
            # print(tf_previous_stage)
            # time_grid_minus_first_point = time_grid_states[i][1:]
            time_grid_minus_first_point = time_grid_states[i]
            time_grid = tf_previous_stage * cs.DM.ones(time_grid_minus_first_point.shape[0], 1) + time_grid_minus_first_point
            time_grid_output = cs.vertcat(time_grid_output, time_grid)

        outputs.append(cs.hcat([time_grid_output]))
        output_names.append('time_grid')

        ## Create OCP function
        self.ocpfun = self.ocp.to_function("sdf", inputs, outputs, input_names, output_names)
        

