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
from hyperopt import Trials, hp, fmin, STATUS_OK, STATUS_FAIL
from hyperopt import tpe

from itertools import product
from lstm_models import build_model, default_callbacks
from lstm_features import build_lstm_dataset


from pix_framework.discovery.resource_model import discover_resource_model
from pix_framework.discovery.resource_calendar_and_performance.calendar_discovery_parameters import (
    CalendarDiscoveryParameters, CalendarType
)
from pix_framework.io.event_log import DEFAULT_XES_IDS
import time


from pm4py.algo.conformance.alignments.petri_net import algorithm as alignment
from pm4py.objects.conversion.log import converter


from intercase_features import add_case_wip, add_activity_wip, add_queue, add_role_occupancy
from decision_tree_training import train_decision_trees
from arrival_model import train_arrival_model
from intercase_features import compute_request_times

sys.path.append('training')

from RIMS_FUNCTIONS import extract_enriched_alignment_last, extract_enriched_alignment_with_times

sys.path.insert(0, '../event_logs')
from log_data import load_log, load_test_log


# discovers decision trees, trains waiting and processing time lstms, discoveres resources,  
def run_training(log, only_workflow_acts, dropped_case_attr):
    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    models_directory = 'models/' + log.lower() + ('_w' if only_workflow_acts else '')
    os.makedirs(models_directory, exist_ok=True)

    df_logs = load_log(log, only_workflow_acts, dropped_case_attr)

    #Hybrid doesnt discover the model itself, but takes the model found by Stochastic
    net, im, fm = pm4py.read_pnml('../Stochastic/' + models_directory + '/process_net.pnml')
    pm4py.write_pnml(net, im, fm, models_directory + '/process_net.pnml')


    #print(len(df_logs))
    #print(df_logs[['case:concept:name', 'concept:name', 'org:resource', 'start_timestamp', 'time:timestamp', '@@duration']].head())
    print(datetime.now().strftime('%H:%M:%S'), 'training log loaded')

    parameter = CalendarDiscoveryParameters(
        discovery_type=CalendarType.DIFFERENTIATED_BY_POOL,
        granularity=60,
        confidence=0.1,
        support=0.1,
        participation=0.4
    )

    resourceModel = discover_resource_model(
        event_log=df_logs,
        log_ids=DEFAULT_XES_IDS,
        params=parameter
    )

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
    alignment_results = alignment.apply(
        event_log, net, im, fm,
        parameters=parameters
    )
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

    # intercase features: wip, per-activity wip, queue per role, role occupancy
    df_logs = df_logs.sort_values('start_timestamp').reset_index(drop=True)

    df_logs = add_case_wip(df_logs, 'start_timestamp', 'st_wip')
    df_logs = add_case_wip(df_logs, 'request_time', 'wip_at_request')
    df_logs = add_activity_wip(df_logs)
    df_logs = add_queue(df_logs)
    df_logs = add_role_occupancy(df_logs, resourceModel, 'start_timestamp', 'rp_oc')
    df_logs = add_role_occupancy(df_logs, resourceModel,  'request_time', 'rp_oc_at_request')

    df_logs[['st_wip', 'st_task_wip', 'queue']].describe()

        #get case attributes dynamically:
    case_attr_cols = [column for column in df_logs.columns if column.startswith('case:') and column != 'case:concept:name']
    attributes = [column[len('case:'):] for column in case_attr_cols]


    attribute_encoders = {}
    numeric_attributes = []
    for column, attribute_name in zip(case_attr_cols, attributes):
        if pd.api.types.is_numeric_dtype(df_logs[column]):
            numeric_attributes.append(attribute_name)
        else:
            categories = sorted(value for value in df_logs[column].unique())
            attribute_encoders[attribute_name] = {categorie: index for index, categorie in enumerate(categories)}

    for column in case_attr_cols:
        df_logs[column[len('case:'):]] = df_logs[column]

        event_log = converter.apply(df_logs, variant=converter.Variants.TO_EVENT_LOG)

    aligned_log = []
    for trace in event_log:
        aligned_log.append(extract_enriched_alignment_last(trace, [alignment_by_case[trace.attributes['concept:name']]], attributes))

    trans_names = sorted([t.name for t in net.transitions]) + ['PAD']# map trans names to trans objects
    activity2n = {a: n for n, a in enumerate(trans_names)}

    decision_points = {
        p.name: sorted([arc.target.name for arc in p.out_arcs])
        for p in net.places if len(p.out_arcs) > 1
    }

    #Training Decision Trees
    number_of_roles = len(resourceModel.resource_profiles)
    data_to_save = train_decision_trees(decision_points, aligned_log, attributes, attribute_encoders, activity2n, models_directory)


    print(datetime.now().strftime('%H:%M:%S'), 'decision trees trained')

    #Arrival Model
    log_with_all_arrivals = load_log(log, only_workflow_acts, dropped_case_attr, False)
    arrival_model = train_arrival_model(log_with_all_arrivals)
    print(datetime.now().strftime('%H:%M:%S'), 'arrival model done')

    N_WINDOW = 15

    activites = sorted(df_logs['concept:name'].unique())
    act_index_map = {act: index for index, act in enumerate(activites)}
    act_index_map['PAD'] = len(act_index_map)
    PAD_INDEX = act_index_map['PAD']
    VOCAB_SIZE = max(act_index_map.values()) + 1

    df_logs['waiting_seconds'] = (df_logs['start_timestamp'] - df_logs['request_time']).dt.total_seconds()
    df_logs['proccess_seconds'] = (df_logs['time:timestamp'] - df_logs['start_timestamp']).dt.total_seconds()
    df_logs['waiting_seconds_next'] = df_logs.groupby('case:concept:name')['waiting_seconds'].shift(1).fillna(0.0)
    df_logs['proccess_seconds_next'] = df_logs.groupby('case:concept:name')['proccess_seconds'].shift(1).fillna(0.0)

    zero_duration_activities = set(
        df_logs.groupby('concept:name')['proccess_seconds'].max()[lambda s: s == 0].index
    )


    lstm_data = build_lstm_dataset(df_logs, act_index_map, PAD_INDEX, attribute_encoders, numeric_attributes, n_window=N_WINDOW)
    X_act, X_feat, X_feat_proc = lstm_data['X_act'], lstm_data['X_feat'], lstm_data['X_feat_proc']
    y_wait, y_proc = lstm_data['y_wait'], lstm_data['y_proc']
    y_wait_scaled, y_proc_scaled = lstm_data['y_wait_scaled'], lstm_data['y_proc_scaled']
    wait_scaler, proc_scaler = lstm_data['wait_scaler'], lstm_data['proc_scaler']
    train_mask = lstm_data['train_mask']
    N_FEATURES, N_FEATURES_PROC = lstm_data['n_features_wait'], lstm_data['n_features_proc']


    # excluding zero duration acts
    zero_duration_index = [act_index_map[a] for a in zero_duration_activities]
    ptm_row_mask = ~np.isin(X_act[:,-1], zero_duration_index)

    callbacks = default_callbacks()

    # LSTM training and search partly from https://github.com/AdaptiveBProcess/DeepSimulator/blob/main/core_modules/times_allocator/times_model_optimizer.py
    #Searchspace for Hyperparameters
    WINDOWS = [5, 10, 15]
    L_Sizes = [50, 100]
    ACTIVATIONS = ['selu', 'tanh']
    max_eval = 12

    SEARCH_EPOCHS, SEARCH_PATIENCE = 20, 3
    FINAL_EPOCHS, FINAL_PATIENCE = 200, 15
    
    # builds and trains one LSTM
    def fit(n_window, l_size, activation, X_feat_all, y_scaled, train, val, epochs, callbacks, batch_size = 32):

        X_a = X_act[:, -n_window:]
        X_f = X_feat_all[:, -n_window:]

        model = build_model(n_window, X_f.shape[2], VOCAB_SIZE, l_size, activation)
        history = model.fit({'ac_input': X_a[train], 'features': X_f[train]}, y_scaled[train], validation_data= ({'ac_input': X_a[val], 'features': X_f[val]}, y_scaled[val]), 
                            batch_size= batch_size, epochs = epochs, callbacks = callbacks, verbose =0)
        val_loss = min(history.history['val_loss'])
        return model, min(history.history['val_loss'])


    # first cheap hyperparameter tuning, then training the full model
    def search(X_feat_all, y_scaled, rows):
        train = train_mask & rows
        val = ~train_mask & rows

        space = {'n_size': hp.choice('n_size', WINDOWS),
                 'l_size': hp.choice('l_size', L_Sizes),
                 'lstm_act': hp.choice('lstm_act', ACTIVATIONS)}

        def exec_pipeline(trial_stg):
            model, val_loss = fit(trial_stg['n_size'], trial_stg['l_size'], trial_stg['lstm_act'], X_feat_all, y_scaled, train, val, SEARCH_EPOCHS, default_callbacks(SEARCH_PATIENCE, 
                                lr_patience = 3), batch_size = 256)
            #print(trial_stg)
            rsp = {'loss': val_loss, 'status': STATUS_OK}
            #print("-- End of trial --")
            return rsp
        
        bayes_trials = Trials()
        best_output = None
        best_parms = dict()
        best_loss = 1

        #short search  of all params
        best = fmin(fn=exec_pipeline,
                    space=space,
                    algo=tpe.suggest,
                    max_evals=max_eval,
                    trials=bayes_trials,
                    show_progressbar=False)

        best_parms = {'n_window': WINDOWS[best['n_size']], 'l_size' : L_Sizes[best['l_size']], 'activation': ACTIVATIONS[best['lstm_act']]} 
    
        model, val_loss = fit(best_parms['n_window'], best_parms['l_size'], best_parms['activation'], X_feat_all, y_scaled, train, val, FINAL_EPOCHS, default_callbacks(FINAL_PATIENCE))
        best_parms['model'] = model
        best_parms['val_loss'] = val_loss


        return best_parms


    
    wm_best = search(X_feat, y_wait_scaled, np.ones(len(X_act), dtype=bool))
    ptm_best = search(X_feat_proc, y_proc_scaled, ptm_row_mask)
    wm_model = wm_best['model']
    ptm_model = ptm_best['model']


    def save(object, file):
        with open(models_directory + '/' + file, 'wb') as f:
            pickle.dump(object, f)


    print(datetime.now().strftime('%H:%M:%S'), 'LSTMs built')

    ########### export models
    #LSTMs
    wm_model.save(models_directory + '/wm_model.h5')
    ptm_model.save(models_directory + '/ptm_model.h5')

    #scalers
    save(lstm_data['scalers'], 'rims_scalers.pkl')

    metadata = {
        'act_index_map': act_index_map,
        'PAD_INDEX': PAD_INDEX,
        'VOCAB_SIZE': VOCAB_SIZE,
        'N_WINDOW': N_WINDOW,
        'N_WINDOW_WAIT': wm_best['n_window'],
        'N_WINDOW_PROC': ptm_best['n_window'],
        'HYPERPARAMETERS': {'wm': {'n_window':  wm_best['n_window'], 'l_size':  wm_best['l_size'], 'activation':  wm_best['activation'], 'val_loss':  wm_best['val_loss']},
                            'ptm': {'n_window':  ptm_best['n_window'], 'l_size':  ptm_best['l_size'], 'activation':  ptm_best['activation'], 'val_loss':  ptm_best['val_loss']}},
        'N_FEATURES_WAIT': N_FEATURES,
        'N_FEATURES_PROC': N_FEATURES_PROC,
        'ZERO_DURATION': sorted(zero_duration_activities)

    }
    save(metadata, 'lstm_metadata.pkl')

    #trees, arrivals, case attributes
    save({'decision_points': decision_points,
        'activity2n': activity2n,
        'resource_to_role': resource_to_role,
        'attributes': attributes,
        'attribute_encoders': attribute_encoders,
        'fallback_probabilities': {d: data_to_save[d]['probability'] for d in decision_points}}, 
        'decision_mining_meta.pkl')
    save(arrival_model, 'arrival_model.pkl')

    save(df_logs.drop_duplicates('case:concept:name')[attributes].to_dict('records'), 'case_attribute_samples.pkl')


    day_index = {'MONDAY': 0, 'TUESDAY': 1, 'WEDNESDAY': 2, 'THURSDAY': 3, 'FRIDAY': 4, 'SATURDAY': 5, 'SUNDAY': 6}

    test_df = load_test_log(log, only_workflow_acts, dropped_case_attr)
    def calendar_to_json(calendar):
        periods = calendar.to_dict()['time_periods']
        return {'days': sorted({day_index[p['from']] for p in periods}),
                'hour_min': min(int(p['beginTime'].split(':')[0])for p in periods),
                'hour_max': max(int(p['endTime'].split(':')[0]) for p in periods)}

    real_activites = sorted({t.label for t in net.transitions if t.label is not None})

    processing_time = {act: {'name': 'custom'} for act in real_activites}

    waiting_time = {act: {'name': 'custom'} for act in real_activites}

    trans_ba_name = {t.name: t for t in net.transitions}
    probability= {} 
    for transitions in decision_points.values():
        for name in transitions:
            label = trans_ba_name[name].label
            probability[label if label is not None else name] = 'CUSTOM'

    calendars = {cal.calendar_id: cal for cal in resourceModel.resource_calendars}
    resource = {}
    for i, profile in enumerate(resourceModel.resource_profiles):
        calendar = calendars.get(profile.id + '_calendar', calendars.get('Undifferentiated_calendar'))
        resource['Role ' + str(i)] = {'resources': [r.name for r in profile.resources], 'calendar': calendar_to_json(calendar)}

    role_shares = df_logs.groupby('concept:name')['role'].value_counts(normalize=True)
    resource_table = []
    for task, shares in role_shares.groupby(level= 0):
        roles = [{'role': role, 'prob': float(p)} for role, p in shares.droplevel(0).items()]
        resource_table.append({'task': task, 'roles': roles})

    params = {
        'start_timestamp': test_df['start_timestamp'].min().strftime('%Y-%m-%d %H:%M:%S'),
        'duration_simulation': 450,
        'inter_mean_states': {'wip': float(df_logs['st_wip'].mean()),
                            'tasks': df_logs.groupby('concept:name')['st_task_wip'].mean().astype(float).to_dict(),
                            'queue': float(df_logs['queue'].mean())},
        'decision_mode': 'PROB',
        'processing_time': processing_time,
        'waiting_time': waiting_time,
        'probability': probability,
        'resource': resource,
        'resource_table': resource_table,
        'interTriggerTimer': {'type': 'custom'},
        # number of traces for simulation
        'n_traces': int(test_df['case:concept:name'].nunique())
    }

    with open(models_directory+ '/params.json','w') as f:
        json.dump(params, f, indent= 2)

    tf.keras.backend.clear_session()


    print(datetime.now().strftime('%H:%M:%S'), 'Models saved')