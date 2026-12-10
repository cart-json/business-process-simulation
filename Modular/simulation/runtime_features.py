import numpy as np
import pandas as pd
from collections import defaultdict

# using bisect to speed up the simulation
import bisect

# intercase features, similar to intercase_features.py from /training
class RuntimeFeatures(object):

    def __init__(self):
        self.case_starts = []
        self.case_ends = []
        # ends/starts per activity
        self.activity_starts = defaultdict(list)
        self.activity_ends = defaultdict(list)
        # ends/starts per resource
        self.resource_starts = defaultdict(list)
        self.resource_ends = defaultdict(list)

    def case_started(self, time):
        bisect.insort(self.case_starts, time)

    def case_ended(self, time):
        bisect.insort(self.case_ends, time)

    def activity_started(self, activity, resource, start, end):
        bisect.insort(self.activity_starts[activity], start)
        bisect.insort(self.activity_ends[activity], end)
        bisect.insort(self.resource_starts[resource], start)
        bisect.insort(self.resource_ends[resource], end)

    def busy(self, resource, time):
        starts = self.resource_starts[resource]
        ends = self.resource_ends[resource]

        n_started = bisect.bisect_right(starts, time)
        n_ended = bisect.bisect_right(ends, time)

        return (n_started * time - sum(starts[:n_started]) - (n_ended * time - sum(ends[:n_ended])))

    #wip per case
    def get_case_wip(self, time):
        return bisect.bisect_right(self.case_starts, time) - bisect.bisect_right(self.case_ends, time)

    #wip per activity
    def get_activity_wip(self, activity,  time):
        return bisect.bisect_right(self.activity_starts[activity], time) - bisect.bisect_left(self.activity_ends[activity], time)
    
    # how busy a resource was in the last 24 hours
    # calculating the difference between the cumulated sum of start and end time gives the active time
    def get_resource_utilization(self, resource, time):
        return (self.busy(resource, time) - self.busy(resource, time - (24*60*60))) / (24*60*60)


    # how many activities the resource started in the last 24 hours
    def get_resource_activity_count(self, resource, time):
        starts = self.resource_starts[resource]
        return (bisect.bisect_right(starts, time) - bisect.bisect_left(starts, time - (24*60*60)))
