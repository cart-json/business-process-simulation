'''
This file contains all the customizable functions, which the user can define,
and which are called by the simulator in the specific steps.

The following table describes the case and inter-case features that can be
used as input from a predictive model.

| Feature      | Description  |
|:------------:|:-------------------------- |
| case_id | Case id of the trace to which the event belongs. |
| activity | Represents the next activity to be performedg. |
| enabled_time | Timestamp of when the activity requests the role to be executed. |
| start_time |  Timestamp of when the activity starts to run.   |
| end_time |   Timestamp of when the activity ends to run.    |
| role |   Designated role to perform the next activity.   |
| resource |  Role resource available to perform the activity.   |
| wip_wait | Represents the number of traces running in the simulation before the waiting time.  |
| wip_start |  Represents the number of traces running in the simulation once an available resource is obtained to run the activity. |
| wip_end | Represents the number of traces running in the simulation at the end of the activity execution. |
| wip_activity |  Represents the number of events running in the simulation that perform the same activity, once an available resource is obtained.   |
| ro_total |    The percentage of occupancy in terms of resources in use for the roles defined in the simulation.   |
| ro_single |   The percentage of occupancy in terms of resources in use for the role defined for the next activity.     |
| queue |  Represents the length of the queue for the required resource.  |
| prefix |  List of activities already performed.  |
| attribute_case |  Attributes defined for the trace.      |
| attribute_event |  Attributes defined for the next event to be executed.   |

'''
from datetime import datetime

from utility import Buffer
from decision_predictor import predict_decision, sample_case_attributes
from waiting_time_predictor import predict_waiting_time
from arrivals_generator import predict_next_arrival
from processing_time_predictor import predict_processing_time


def case_function_attribute(case: int, time: datetime):
    # attributes attached to each trace
    return sample_case_attributes()


def event_function_attribute(case: int, time: datetime):
    # attributes attached to each event
    return {}


def custom_arrivals_time(case, previous):
    # seconds until the next arrival, given the previous trace's start
    return predict_next_arrival(previous)

def custom_processing_time(buffer: Buffer):
    # processing time in seconds
    return predict_processing_time(buffer)


def custom_waiting_time(buffer: Buffer):
    # waiting time in seconds
    return predict_waiting_time(buffer)


def custom_decision_mining(buffer: Buffer):
    # next activity at a decision point in the net
    return predict_decision(buffer)
