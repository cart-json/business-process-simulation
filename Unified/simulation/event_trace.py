from datetime import datetime, timedelta
import simpy
import copy
import csv
from utility import Buffer, ParallelObject

from datetime import timedelta
from predictors import PAD, BOS

max_events = 200


def work(env, simulator, request, duration, row, writer):
    yield env.timeout(duration)
    if request is not None:
        simulator.release(request)
    writer.writerow(row)



def simulation(env, case_id, start_time, predictors, resources, features, writer):
    attributes = predictors.sample_case_attributes()
    empty_row = [0.0] * len(predictors.CONT_COLS)

    activities = []
    roles = []
    resource_ids = []
    cont_rows = []
    inter_start_rows = []
    proc_rows = []

    case_start = None
    last_end = 0.0
    prev_start = env.now
    prev_activity = None
    prev_duration_days = 0.0
    prev_inter_start_days = 0.0

    for n in range(max_events):
        # 0. one forward pass with unified provides all four heads
        activity_logits, resource_logits, interstart_logits, processing_logits = predictors.predict([BOS] + activities, [PAD] + roles, [PAD] + resource_ids, [empty_row] + cont_rows)

        # 1. predict next activity
        activity = predictors.next_activity(activity_logits)
        # EOS
        if not activity:
            break
        activity_id = predictors.activity2idx[activity]

        #2. predict resource and role
        resource, role = predictors.next_resource(activity, resource_logits, resources)
        role_id = predictors.role2idx[role]
        resource_id = predictors.resource2idx[resource]

        # 3. predict gap since the previous start
        interstart_time = predictors.inter_start_seconds(interstart_logits, prev_activity, activity)
        utilization = features.get_resource_utilization(resource, prev_start)
        activity_count = features.get_resource_activity_count(resource, prev_start)

        # 4. wait until start and then for resource avaiability
        wait = prev_start + interstart_time - env.now
        yield env.timeout(wait)
        simulator = resources[resource]
        request = None

        if activity not in predictors.zero_duration_activities:
            request = simulator.request()
            yield request
            stop = simulator.to_time_schedule(start_time + timedelta(seconds=env.now))
            yield env.timeout(stop)

        start = env.now
        if case_start is None:
            case_start = start
            features.case_started(start)

        # 5. predict processing time
        duration = predictors.processing_seconds(processing_logits, activity)
        end = start + duration

        # input row for this activity for the next forward pass
        values = {
            'st_wip': features.get_case_wip(start),
            'st_task_wip': features.get_activity_wip(activity, start) + 1,
            'resource_utilization': utilization,
            'resource_activity_count': activity_count,
            'case_elapsed_days': (start - case_start) / 86400,
            'inter_start_days': (start - prev_start) / 86400,
            'proccess_days': duration / 86400
        }
        values.update(predictors.time_features(start_time + timedelta(seconds=start), ''))
        values.update(attributes)
        cont_row = predictors.row(predictors.CONT_COLS, values, activity)

        features.activity_started(activity, resource, start, end)

        # 6. hold resource until activity is done 
        event = [case_id, activity, role, resource, start_time + timedelta(seconds=start), start_time + timedelta(seconds=end)]
        env.process(work(env, simulator, request, duration, event, writer))

        activities.append(activity_id)
        roles.append(role_id)
        resource_ids.append(resource_id)
        cont_rows.append(cont_row)

        prev_start = start
        prev_activity = activity
        last_end = max(last_end, end)

    if case_start is not None:
        features.case_ended(last_end)