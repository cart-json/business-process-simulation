import os


os.environ['PM4PY_SHOW_PROGRESS_BAR'] = 'False'
import sys
import pm4py
import pandas as pd
import numpy as np
import random
import tensorflow as tf
from datetime import datetime
import json
import pickle

from pix_framework.discovery.resource_model import discover_resource_model
from pix_framework.discovery.resource_calendar_and_performance.calendar_discovery_parameters import (
    CalendarDiscoveryParameters, CalendarType
)
from pix_framework.io.event_log import DEFAULT_XES_IDS
import time
from net_discovery import discover_net
from pm4py.algo.conformance.alignments.petri_net import algorithm as alignment
from pm4py.objects.conversion.log import converter
from intercase_features import compute_request_times

sys.path.append('training')

from RIMS_FUNCTIONS import extract_enriched_alignment_last, extract_enriched_alignment_with_times

sys.path.insert(0, '../event_logs')
from log_data import load_log, load_test_log

# Rozinat et al. have no calendars --> always avaible
resource_calendar = {'days': [0,1,2,3,4,5,6], 'hour_min': 0, 'hour_max': 24}


def normal_dist_per_act(df_logs, column):
    distributions = {}

    for activity, values in df_logs.groupby('concept:name')[column]:
        distributions[activity] = {'name': 'normal', 'parameters': {'loc': float(values.mean()), 'scale': float(values.std(ddof= 0))}}

    return distributions

#discoveres the net, branching frequencies, time distributions, roles and calendars
def run_training(log, only_workflow_acts, dropped_case_attr):
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    log_key = log.lower() + ('_w' if only_workflow_acts else '')
    models_directory = 'models/' + log.lower() + ('_w' if only_workflow_acts else '')
    os.makedirs(models_directory, exist_ok=True)

    df_logs = load_log(log, only_workflow_acts, dropped_case_attr)

    #print(len(df_logs))
    #print(df_logs[['case:concept:name', 'concept:name', 'org:resource', 'start_timestamp', 'time:timestamp', '@@duration']].head())
    print(datetime.now().strftime('%H:%M:%S'), 'training log loaded')

    net, im, fm = discover_net(df_logs, log_key)
    pm4py.write_pnml(net, im, fm, models_directory + '/process_net.pnml')
    print(datetime.now().strftime('%H:%M:%S'), 'net discovered')



    parameter = CalendarDiscoveryParameters(
        discovery_type=CalendarType.DIFFERENTIATED_BY_POOL,
        granularity=60,
        confidence=0.1,
        support=0.1,
        participation=0.4
    )

    resourceModel = discover_resource_model( event_log=df_logs, log_ids=DEFAULT_XES_IDS, params=parameter)

    resource_to_role = {}
    for i, profile in enumerate(resourceModel.resource_profiles):
        for resource in profile.resources:
            resource_to_role[resource.name] = i

    df_logs['role'] = df_logs['org:resource'].map(resource_to_role).apply(lambda r: f'Role {r}')
    df_logs['end_timestamp'] = df_logs['time:timestamp']



    event_log = converter.apply(df_logs, variant=converter.Variants.TO_EVENT_LOG)
    # makes alignmet return unique names for transitions
    parameters = {
        alignment.Variants.VERSION_STATE_EQUATION_A_STAR.value.Parameters.PARAM_ALIGNMENT_RESULT_IS_SYNC_PROD_AWARE: True
    }

    t0 = time.time()
    alignment_results = alignment.apply(event_log, net, im, fm, parameters=parameters)
    #print(f"alignment complete in {time.time()-t0:.0f}s", flush=True)
    print(datetime.now().strftime('%H:%M:%S'), 'alignment done')

    alignment_by_case = {}
    for index, case in enumerate(event_log):
        alignment_by_case[case.attributes['concept:name']] = alignment_results[index]


    aligned_log_queue = []
    for index, case in enumerate(event_log):
        aligned_result = alignment_results[index]
        aligned_log_queue.append(extract_enriched_alignment_with_times(case, aligned_result))

    request_df = compute_request_times(net, im, event_log, aligned_log_queue, df_logs)
    request_df['request_time'] = pd.to_datetime(request_df['request_time'], utc=True)

    keys = ['case:concept:name', 'start_timestamp', 'time:timestamp']

    df_logs['start_timestamp'] = pd.to_datetime(df_logs['start_timestamp'], utc=True)
    df_logs['time:timestamp'] = pd.to_datetime(df_logs['time:timestamp'], utc=True)
    df_logs = df_logs.merge(request_df, on=keys, how='left')

    df_logs['request_time'] = df_logs[['request_time','start_timestamp']].min(axis=1)
    df_logs['waiting_seconds'] = (df_logs['start_timestamp'] - df_logs['request_time']).dt.total_seconds()
    df_logs['process_seconds'] = (df_logs['time:timestamp'] - df_logs['start_timestamp']).dt.total_seconds()

    # Decision point frequencies
    decision_points = {
        p.name: sorted([arc.target.name for arc in p.out_arcs])
        for p in net.places if len(p.out_arcs) > 1
    }

    fired = []
    for result in alignment_results:
        fired += [step[0][1] for step in result['alignment'] if step[0][1] != '>>']

    branch_frequencies = {}
    for decision_point, transitions in decision_points.items():
        chosen = [trans for trans in fired if trans in transitions]
        branch_frequencies[decision_point] = pd.Series(chosen).value_counts(normalize= True).to_dict() if chosen else {}

    # arrival rates: finding exponential gaps   
    log_with_all_arrivals = load_log(log, only_workflow_acts, dropped_case_attr, False)
    case_starts = log_with_all_arrivals.groupby('case:concept:name')['start_timestamp'].min().sort_values()
    mean_gap = case_starts.diff().dt.total_seconds().mean()
    print(datetime.now().strftime('%H:%M:%S'), 'arrival model done')

    ########### export models
    trans_ba_name = {t.name: t for t in net.transitions}
    probability= {} 
    for transitions in decision_points.values():
        for name in transitions:
            label = trans_ba_name[name].label
            probability[label if label is not None else name] = 'CUSTOM'

    resource = {}
    for i, profile in enumerate(resourceModel.resource_profiles):
        resource['Role ' + str(i)] = {'resources': [r.name for r in profile.resources], 'calendar': resource_calendar}

    role_shares = df_logs.groupby('concept:name')['role'].value_counts(normalize=True)
    resource_table = []
    for task, shares in role_shares.groupby(level= 0):
        roles = [{'role': role, 'prob': float(p)} for role, p in shares.droplevel(0).items()]
        resource_table.append({'task': task, 'roles': roles})

    df_test = load_test_log(log, only_workflow_acts, dropped_case_attr)

    params = {
        'start_timestamp': df_test['start_timestamp'].min().strftime('%Y-%m-%d %H:%M:%S'),
        'duration_simulation': 450,
        'decision_mode': 'PROB',
        'processing_time': normal_dist_per_act(df_logs, 'process_seconds'),
        'waiting_time': normal_dist_per_act(df_logs, 'waiting_seconds'),
        'probability': probability,
        'resource': resource,
        'resource_table': resource_table,
        'interTriggerTimer': {'type': 'distribution', 'name': 'exponential', 'parameters': {'scale': float(mean_gap)}},
        # number of traces for simulation
        'n_traces': int(df_test['case:concept:name'].nunique())
    }

    with open(models_directory+ '/params.json','w') as f:
        json.dump(params, f, indent= 2)

    with open(models_directory+ '/decision_mining_meta.pkl','wb') as f:
        pickle.dump({'decision_points': decision_points, 'branch_frequencies': branch_frequencies}, f)
    print(datetime.now().strftime('%H:%M:%S'), 'Models saved')