#transformter training functions partly adapted from https://github.com/pytorch/examples/blob/main/word_language_model/main.py
 
import os


os.environ['PM4PY_SHOW_PROGRESS_BAR'] = 'False'
import sys
import pm4py
import pandas as pd
import numpy as np
import random
from datetime import datetime
import json
import pickle


from itertools import product
import optuna

from pix_framework.discovery.resource_model import discover_resource_model
from pix_framework.discovery.resource_calendar_and_performance.calendar_discovery_parameters import (
    CalendarDiscoveryParameters, CalendarType
)
from pix_framework.io.event_log import DEFAULT_XES_IDS
import time


from pm4py.algo.conformance.alignments.petri_net import algorithm as alignment
from pm4py.objects.conversion.log import converter


from intercase_features import add_case_wip, add_activity_wip
from arrival_model import train_arrival_model

sys.path.insert(0, '../event_logs')
from log_data import load_log, load_test_log

from transformer import build_model, TransformerModel, read_gamma_mixture, processing_time_loss, inter_start_loss, instant_threshold_days, inter_start_floors, processing_floors
from intercase_features import add_case_wip, add_activity_wip, add_resource_utilization, add_resource_activity_count
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


PAD = 0
BOS = 1
EOS = 2

IGNORE = -100
Epochs = 64
Patience = 5
BATCH_SIZE = 64

N_trias = 20
SEARCH_SPACE = {
    'ninp': [128, 192, 256],
    'nlayers': [1, 2, 3, 4],
    'dropout': [0.0, 0.1, 0.2, 0.3],
    'lr': (1e-4, 3e-3),          # log-uniform
    'n_components': [3, 5, 8],   # timing models only
}

defaults = {'ninp': 128, 'nlayers': 3, 'dropout': 0.1, 'lr': 1e-3, 'n_components': 5}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# time features: case time, time of day (cycle encoding), day of week, 
def add_time_features(df, at, suffix):
    df['case_elapsed_days' + suffix] = (df[at] - df['case_start']).dt.total_seconds() / 86400
    day_fraction = (df[at] - df[at].dt.normalize()).dt.total_seconds() / 86400
    df['tod_sin' + suffix] = np.sin(2 * np.pi * day_fraction)
    df['tod_cos' + suffix] = np.cos(2 * np.pi * day_fraction)

    for day in range(7):
        df['dow' + suffix + '_' + str(day)] = (df[at].dt.dayofweek == day).astype('float32')

    return df

def add_features(df):
    df = df.sort_values(['case:concept:name', 'start_timestamp']).reset_index(drop=True)
    df['case_start'] = df.groupby('case:concept:name')['start_timestamp'].transform('min')
    df['prev_start'] = df.groupby('case:concept:name')['start_timestamp'].shift(1).fillna(df['case_start'])
    df['inter_start_seconds'] = (df['start_timestamp'] - df['prev_start']).dt.total_seconds()
    df['inter_start_days'] = df['inter_start_seconds'] / 86400
    df['proccess_days'] = (df['time:timestamp'] - df['start_timestamp']).dt.total_seconds() / 86400
    
    df['prev_activity'] = df.groupby('case:concept:name')['concept:name'].shift(1)
    df['prev_duration_days'] = df.groupby('case:concept:name')['proccess_days'].shift(1).fillna(0.0)
    df['prev_inter_start_days'] = df.groupby('case:concept:name')['inter_start_days'].shift(1).fillna(0.0)

    df = add_case_wip(df, 'start_timestamp', 'st_wip')
    df = add_activity_wip(df, 'start_timestamp', 'st_task_wip')
    df = add_time_features(df, 'start_timestamp', '')

    df = add_case_wip(df, 'prev_start', 'st_wip_prevstart')
    df = add_activity_wip(df, 'prev_start', 'st_task_wip_prevstart')
    df = add_time_features(df, 'prev_start', '_prevstart')
    df = add_resource_utilization(df, 'prev_start', 'resource_utilization')
    df = add_resource_activity_count(df, 'prev_start', 'resource_activity_count')

    return df

def add_case_attributes(df):
    columns = [c for c in df.columns if c.startswith('case:') and c != 'case:concept:name']
    numeric = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    nominal = [c for c in columns if c not in numeric]

    attributes = df[columns].rename(columns=lambda c: c[len('case:'):])
    numeric = [c[len('case:'):] for c in numeric]
    nominal = [c[len('case:'):] for c in nominal]
    attributes[numeric] = attributes[numeric].fillna(0.0).astype('float32')
    attributes[nominal] = attributes[nominal].fillna('missing')
    attributes = pd.get_dummies(attributes, columns=nominal, dtype='float32')

    df = pd.concat([df, attributes], axis=1)
    return df, list(attributes.columns), numeric

# padding values for each feature, to simplify padding
PAD_VALUES = {
    'act_shifted': PAD, 'role_shifted': PAD, 'res_shifted': PAD, 'cont_shifted': 0.0, 'act_next': IGNORE, 'act_current': PAD, 'role_current': PAD, 'res_current': PAD, 
    'cont_inter_start': 0.0, 'cont_proc': 0.0, 'gap_target': 0.0, 'proc_target': 0.0, 'proc_mask': 0.0, 'resource_target': IGNORE
}

def collate(batch):
    return {field: pad_sequence([case[field] for case in batch], batch_first=True, padding_value=pad_value)
            for field, pad_value in PAD_VALUES.items()}


# loss functions:
def control_flow_loss(model, batch):
    logits = model(batch['act_shifted'], batch['role_shifted'], batch['res_shifted'], batch['cont_shifted'])
    return nn.functional.cross_entropy(logits.flatten(0, 1), batch['act_next'].flatten(), ignore_index=IGNORE)

# loss for the resource model
def resource_loss(model, batch):
    logits = model(batch['act_shifted'][:, :-1], batch['role_shifted'][:, :-1], batch['res_shifted'][:, :-1], batch['cont_shifted'][:, :-1], 
                   batch['act_current'])
    return nn.functional.cross_entropy(logits.flatten(0, 1), batch['resource_target'].flatten(), ignore_index=IGNORE)

# loss for the interstart model
def inter_start_model_loss(model, batch):
    out = model(batch['act_current'], batch['role_current'], batch['res_current'], batch['cont_inter_start'])
    n_components = (out.size(-1) - 1) // 3
    means, variances, logits = read_gamma_mixture(out, n_components, inter_start_floors)
    # the last output is the gate: "is this gap instant"
    gate_logit = out[..., -1]
    mask = (batch['act_current'] != PAD).float()
    return inter_start_loss(means, variances, logits, gate_logit, batch['gap_target'], mask)

#loss for the processing time model
def processing_model_loss(model, batch):
    out = model(batch['act_current'], batch['role_current'], batch['res_current'], batch['cont_proc'])
    n_components = (out.size(-1) ) // 3
    means, variances, logits = read_gamma_mixture(out, n_components, processing_floors)
    # leaving zero-duration activities instead being trained to 0
    mask = (batch['act_current'] != PAD).float() * batch['proc_mask']
    return processing_time_loss(means, variances, logits, batch['proc_target'], mask)

def validation_loss(model, loss_function, val_loader):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in val_loader:
            batch_on_gpu = {}
            for key, tensor in batch.items():
                batch_on_gpu[key] = tensor.to(DEVICE)
            loss = loss_function(model, batch_on_gpu)
            total += loss.item()  
    return total / len(val_loader)


def train(name, model, loss_fn, train_loader, val_loader, lr, trial):
    # Turn on training mode which enables dropout.
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    best_loss = float('inf')
    best_state = None
    stale = 0

    for EPOCH in range(Epochs):
        model.train()
        for batch in train_loader:
            loss = loss_fn(model, {k: v.to(DEVICE) for k, v in batch.items()})
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        loss = validation_loss(model, loss_fn, val_loader)
        scheduler.step(loss)
        if loss < best_loss:
            best_loss = loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1


        # stops training after a few epochs if loss is bad compared to other trials
        if trial:
            trial.report(loss, EPOCH)
            if trial.should_prune():
                raise optuna.TrialPruned()


        if stale >= Patience:
            break
    
    print(datetime.now().strftime('%H:%M:%S'), 'trained: ', name)
    model.load_state_dict(best_state)
    return model, best_loss

# optuna search through hyperparameters
def search(name, n_cont, sizes, loss_fn, train_loader, val_loader):
    best = {'loss': float('inf'), 'model': None, 'params': None}
    # one trial: build and trains model with given params
    def objective(trial):
        params = {
            'ninp': trial.suggest_categorical('ninp', SEARCH_SPACE['ninp']),
            'nlayers': trial.suggest_categorical('nlayers', SEARCH_SPACE['nlayers']),
            'dropout': trial.suggest_categorical('dropout', SEARCH_SPACE['dropout']),
            'lr': trial.suggest_float('lr', SEARCH_SPACE['lr'][0], SEARCH_SPACE['lr'][1], log = True),
        }

        if name in ('inter start', 'processing'):
            params['n_components'] = trial.suggest_categorical('n_components', SEARCH_SPACE['n_components'])

        torch.manual_seed(42)
        model, loss = train(name + ' trial ' + str(trial.number), build_model(name, params, sizes, n_cont), loss_fn,train_loader, val_loader, params['lr'], trial)
        if loss < best['loss']:
            best['loss'] = loss
            best['model'] = model
            best['params'] = params

        return loss

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42), pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3))

    default = dict(defaults)
    if name not in ('inter start', 'processing'):
        del default['n_components']
    study.enqueue_trial(default)
    study.optimize(objective, n_trials=N_trias)

    # trying over different seeds, to avoid having a 'bad' seed

    for seed in range(43, 47):
        torch.manual_seed(seed)
        model, loss = train(name + ' seed ' + str(seed), build_model(name, best['params'], sizes, n_cont), loss_fn,train_loader, val_loader, best['params']['lr'], None)
        if loss < best['loss']:
            best['loss'] = loss
            best['model'] = model

    return best['model'], best['params']

# train/val split, scaling and data loading
def prepare_data(log, only_workflow_acts, dropped_case_attr):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    df_logs = load_log(log, only_workflow_acts, dropped_case_attr)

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
            resource_to_role[resource.name] = 'Role ' + str(i)

    df_logs['role'] = df_logs['org:resource'].map(resource_to_role)
    df_logs['end_timestamp'] = df_logs['time:timestamp']


    day_index = {'MONDAY': 0, 'TUESDAY': 1, 'WEDNESDAY': 2, 'THURSDAY': 3, 'FRIDAY': 4, 'SATURDAY': 5, 'SUNDAY': 6}

    def calendar_to_json(calendar):
        periods = calendar.to_dict()['time_periods']
        return {'days': sorted({day_index[p['from']] for p in periods}),
                'hour_min': min(int(p['beginTime'].split(':')[0])for p in periods),
                'hour_max': max(int(p['endTime'].split(':')[0]) for p in periods)}

    calendars = {cal.calendar_id: cal for cal in resourceModel.resource_calendars}
    role_calendars = {}
    for i, profile in enumerate(resourceModel.resource_profiles):
        calendar = calendars.get(profile.id + '_calendar', calendars.get('Undifferentiated_calendar'))
        role_calendars['Role ' + str(i)] = calendar_to_json(calendar)

    #removing timezone for pix
    df_logs['start_timestamp'] = df_logs['start_timestamp'].dt.tz_localize(None)
    df_logs['time:timestamp'] = df_logs['time:timestamp'].dt.tz_localize(None)

    #features
    df_logs = add_features(df_logs)
    df_logs, attribute_columns, numeric_attributes = add_case_attributes(df_logs)

    dow = ['dow_' + str(day) for day in range(7)]
    dow_prevstart = ['dow_prevstart_' + str(day) for day in range(7)]

    # for controll flow and resources
    CONT_COLS = (['st_wip', 'st_task_wip', 'resource_utilization', 'resource_activity_count', 'case_elapsed_days', 'inter_start_days', 
                    'proccess_days', 'tod_sin', 'tod_cos'] + attribute_columns + dow)
    # for inter-start time
    INTER_START_COLS = (['st_wip_prevstart', 'st_task_wip_prevstart', 'resource_utilization', 'resource_activity_count',
                            'prev_duration_days', 'case_elapsed_days_prevstart', 'tod_sin_prevstart', 'tod_cos_prevstart',
                            'prev_inter_start_days']
                        + attribute_columns + dow_prevstart)

    #for processing time
    PROC_COLS = [c for c in CONT_COLS if c != 'proccess_days']


    activity2idx = {a: i + 3 for i, a in enumerate(sorted(df_logs['concept:name'].unique()))}
    role2idx = {r: i + 1 for i, r in enumerate(sorted(df_logs['role'].unique()))}
    resource2idx = {r: i + 1 for i, r in enumerate(sorted(df_logs['org:resource'].unique()))}
    VOCAB_SIZE = len(activity2idx) + 3
    ROLE_VOCAB_SIZE = len(role2idx) + 1
    RESOURCE_VOCAB_SIZE = len(resource2idx) + 1


    # train/val split
    case_ids = df_logs['case:concept:name'].unique()
    np.random.default_rng(42).shuffle(case_ids)
    n_train = int(len(case_ids) * 0.8)
    train_cases, val_cases = case_ids[:n_train], case_ids[n_train:]

    longest_duration = df_logs.groupby('concept:name')['proccess_days'].max()
    zero_duration_activities = set(longest_duration[longest_duration == 0].index)

    one_hots = dow + dow_prevstart
    for column in attribute_columns:
        if column not in numeric_attributes:
            one_hots.append(column)

    is_train = df_logs['case:concept:name'].isin(set(train_cases))
    cont_scale = {}

    for column in dict.fromkeys(CONT_COLS + INTER_START_COLS):
        if column not in one_hots:
            values = df_logs.loc[is_train, column].astype('float64')
            cont_scale[column] = (float(values.mean()), float(values.std()) or 1.0)

    def scaled(case_df, columns):
        values = case_df[columns].to_numpy(dtype='float64')
        mean = np.array([cont_scale.get(c, (0.0, 1.0))[0] for c in columns])
        std = np.array([cont_scale.get(c, (0.0, 1.0))[1] for c in columns])
        return torch.tensor((values - mean) / std, dtype=torch.float32)

    sequences = {}
    for case_id, case_df in df_logs.groupby('case:concept:name', sort=False):
        activities = [activity2idx[a] for a in case_df['concept:name']]
        roles = [role2idx[r] for r in case_df['role']]
        resources = [resource2idx[r] for r in case_df['org:resource']]
        cont = scaled(case_df, CONT_COLS)

        sequences[case_id] = {
            'act_shifted': torch.tensor([BOS] + activities),
            'role_shifted': torch.tensor([PAD] + roles),
            'res_shifted': torch.tensor([PAD] + resources),
            'cont_shifted': torch.cat([torch.zeros(1, len(CONT_COLS)), cont]),
            'act_next': torch.tensor(activities + [EOS]),

            'act_current': torch.tensor(activities),
            'role_current': torch.tensor(roles),
            'res_current': torch.tensor(resources),
            'cont_inter_start': scaled(case_df, INTER_START_COLS),
            'cont_proc': scaled(case_df, PROC_COLS),

            'gap_target': torch.tensor(case_df['inter_start_days'].to_numpy(dtype='float32')),
            'proc_target': torch.tensor(case_df['proccess_days'].to_numpy(dtype='float32')),
            'proc_mask': torch.tensor(~case_df['concept:name'].isin(zero_duration_activities).to_numpy(), dtype=torch.float32),
            'resource_target': torch.tensor(resources),
        }

    
    train_loader = DataLoader([sequences[c] for c in train_cases], batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader([sequences[c] for c in val_cases], batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    activity_to_role_probs = {activity: group['role'].value_counts(normalize=True).to_dict() for activity, group in df_logs.groupby('concept:name')}
    role_resources = {role: sorted(group['org:resource'].unique()) for role, group in df_logs.groupby('role')}

    case_attribute_samples = df_logs.groupby('case:concept:name')[attribute_columns].first().to_numpy(dtype='float32')


    instant = df_logs[(df_logs['inter_start_days'] <= instant_threshold_days) & df_logs['prev_activity'].notna()]
    instant_gaps = {pair: group['inter_start_seconds'].to_numpy(dtype='float32') for pair, group in instant.groupby(['prev_activity', 'concept:name'])}

    st_wip_bounds = (float(df_logs['st_wip_prevstart'].quantile(0.10)), float(df_logs['st_wip_prevstart'].max()))
    st_task_wip_bounds = {activity: (float(group.min()), float(group.max())) for activity, group in df_logs.groupby('concept:name')['st_task_wip_prevstart']}

    metadata = {
        'activity2idx': activity2idx, 'role2idx': role2idx, 'resource2idx': resource2idx, 'VOCAB_SIZE': VOCAB_SIZE, 'ROLE_VOCAB_SIZE': ROLE_VOCAB_SIZE, 
        'RESOURCE_VOCAB_SIZE': RESOURCE_VOCAB_SIZE, 'CONT_COLS': CONT_COLS, 'INTER_START_COLS': INTER_START_COLS, 'PROC_COLS': PROC_COLS, 'attribute_columns': attribute_columns, 
        'case_attribute_samples': case_attribute_samples, 'cont_scale': cont_scale, 'resource_to_role': resource_to_role, 'role_resources': role_resources,
        'activity_to_role_probs': activity_to_role_probs, 'role_calendars': role_calendars, 'zero_duration_activities': zero_duration_activities,
        'instant_gaps': instant_gaps, 'instant_gap_pool': instant['inter_start_seconds'].to_numpy(dtype='float32'), 'st_wip_bounds': st_wip_bounds, 'st_task_wip_bounds': st_task_wip_bounds,
    }

    return train_loader, val_loader, metadata
    
# trains and saves all transformers and the arrival model
def run_training(log, only_workflow_acts, dropped_case_attr):
    models_directory = 'models/' + log.lower() + ('_w' if only_workflow_acts else '')
    os.makedirs(models_directory, exist_ok=True)

    train_loader, val_loader, metadata = prepare_data(log, only_workflow_acts, dropped_case_attr)
    

    #train the models:
    sizes = (metadata['VOCAB_SIZE'], metadata['ROLE_VOCAB_SIZE'], metadata['RESOURCE_VOCAB_SIZE'])
    

    control_flow_model, control_flow_params = search('control flow', len(metadata['CONT_COLS']), sizes, control_flow_loss, train_loader, val_loader)
    resource_model, resource_params = search('resource', len(metadata['CONT_COLS']), sizes, resource_loss, train_loader, val_loader)
    inter_start_model, inter_start_params = search('inter start', len(metadata['INTER_START_COLS']), sizes, inter_start_model_loss, train_loader, val_loader)
    processing_model, processing_params = search('processing', len(metadata['PROC_COLS']), sizes, processing_model_loss, train_loader, val_loader)

    arrival_model = train_arrival_model(load_log(log, only_workflow_acts, dropped_case_attr, False))
    print(datetime.now().strftime('%H:%M:%S'), 'training done')
    
    metadata['HYPERPARAMETERS'] = {'control_flow': control_flow_params, 'resource': resource_params,'inter_start': inter_start_params, 'processing': processing_params}

    with open(models_directory + '/metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    torch.save(control_flow_model.state_dict(), models_directory + '/control_flow_model.pt')
    torch.save(resource_model.state_dict(), models_directory + '/resource_model.pt')
    torch.save(inter_start_model.state_dict(), models_directory + '/inter_start_model.pt')
    torch.save(processing_model.state_dict(), models_directory + '/processing_model.pt')

    with open(models_directory + '/arrival_model.pkl', 'wb') as f:
        pickle.dump(arrival_model, f)

    test_df = load_test_log(log, only_workflow_acts, dropped_case_attr)
    with open(models_directory + '/params.json', 'w') as f:
        json.dump({'start_timestamp': test_df['start_timestamp'].min().strftime('%Y-%m-%d %H:%M:%S'),
                   'n_traces': int(test_df['case:concept:name'].nunique())}, f, indent=2)
    print(datetime.now().strftime('%H:%M:%S'), 'Models saved')