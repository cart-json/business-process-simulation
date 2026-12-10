'''
Class to manage the resources shared by all the traces in the process.

<img src="../docs/images/process_class.png" alt="Alt Text" width="780">
'''
import simpy
from role_simulator import RoleSimulator
import math
from parameters import Parameters


class SimulationProcess(object):

    def __init__(self, env: simpy.Environment, params: Parameters):
        self._env = env
        self._params = params
        self._date_start = params.START_SIMULATION
        self._resources = self.define_single_role()
        self._resource_events = self._define_resource_events(env)
        self._resource_trace = simpy.Resource(env, math.inf)
        self._am_parallel = []
        # queue (enabled but not started instances) --> add_queue() trains on
        self._role_pending = {role: 0 for role in self._resources}

    def enqueue_pending(self, role):
        # an instance of `role`'s work just became enabled, not started yet
        self._role_pending[role] = self._role_pending.get(role, 0) + 1
        return self._role_pending[role]

    def dequeue_pending(self, role):
        # that instance has now started
        self._role_pending[role] = max(0, self._role_pending.get(role, 0) - 1)

    def get_pending(self, role):
        return self._role_pending.get(role, 0)

    def define_single_role(self):
        """
        Definition of a *RoleSimulator* object for each role in the process.
        """
        set_resource = list(self._params.ROLE_CAPACITY.keys())
        dict_role = dict()
        for res in set_resource:
            res_simpy = RoleSimulator(self._env, res, self._params.ROLE_CAPACITY[res][0],
                                      self._params.ROLE_CAPACITY[res][1])
            dict_role[res] = res_simpy
        return dict_role

    def get_occupations_single_role(self, resource):
        r"""
        Method to retrieve the specified role occupancy in percentage, as an intercase feature:
        $\frac{resources \: occupated \: in \:role}{total\:resources\:in\:role}$.
        """
        occup = self._resources[resource]._get_resource().count / self._resources[resource]._capacity
        return round(occup, 2)

    def get_occupations_all_role(self):
        """
        Method to retrieve the occupancy in percentage of all roles, as an intercase feature.
        """
        list_occupations = []
        for res in self._resources:
            if res != 'TRIGGER_TIMER':
                occup = round(self._resources[res]._get_resource().count / self._resources[res]._capacity, 2)
                list_occupations.append(occup)
        return list_occupations

    def _get_resource(self, resource_label):
        return self._resources[resource_label]

    def _get_resource_event(self, task):
        return self._resource_events[task]

    def _get_resource_trace(self):
        return self._resource_trace

    def _define_resource_events(self, env):
        resources = dict()
        for key in self._params.PROCESSING_TIME.keys():
            resources[key] = simpy.Resource(env, math.inf)
        return resources

    def _set_single_resource(self, resource_task):
        return self._resources[resource_task]._get_resources_name()

    def _release_single_resource(self, role, resource):
        self._resources[role]._release_resource_name(resource)