
import os
import sys
import pm4py
import pandas as pd
import numpy as np
import random
from datetime import datetime
import json
import pickle
import math
import time

from itertools import product
import optuna

from pix_framework.discovery.resource_model import discover_resource_model
from pix_framework.discovery.resource_calendar_and_performance.calendar_discovery_parameters import (
    CalendarDiscoveryParameters, CalendarType
)
from pix_framework.io.event_log import DEFAULT_XES_IDS

import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'training'))
from transformer import build_model, read_gamma_mixture, inter_start_floors, processing_floors, gamma_eps
from run_training_decision import build_feature_row, dynamic_attributes
from EnhancedPN import EnhancedPN


PAD = 0
BOS = 1
EOS = 2
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

#config for decision aware decoding
epsilon = 1e-3
beta_max = 2.0
alpha = 0.1

# loads all models
class Predictors(object):
    def __init__(self, models_dir, metadata, variant):
        self.activity2idx = metadata['activity2idx']
        self.role2idx = metadata['role2idx']
        self.resource2idx = metadata['resource2idx']
        self.idx2activity = {i: a for a, i in self.activity2idx.items()}
        self.CONT_COLS = metadata['CONT_COLS']
        self.INTER_START_COLS = metadata['INTER_START_COLS']
        self.PROC_COLS = metadata['PROC_COLS']
        self.cont_scale = metadata['cont_scale']
        self.st_wip_bounds = metadata['st_wip_bounds']
        self.st_task_wip_bounds = metadata['st_task_wip_bounds']
        self.attribute_columns = metadata['attribute_columns']
        self.case_attribute_samples = metadata['case_attribute_samples']
        self.resource_to_role = metadata['resource_to_role']
        self.role_resources = metadata['role_resources']
        self.activity_to_role_probs = metadata['activity_to_role_probs']
        self.zero_duration_activities = metadata['zero_duration_activities']
        self.instant_gaps = metadata['instant_gaps']
        self.instant_gap_pool = metadata['instant_gap_pool']
        sizes = (metadata['VOCAB_SIZE'], metadata['ROLE_VOCAB_SIZE'], metadata['RESOURCE_VOCAB_SIZE'])
        hyperparameters = metadata['HYPERPARAMETERS']

        self.control_flow_model = self.load_model(models_dir, 'control flow', hyperparameters['control_flow'], sizes, len(self.CONT_COLS), 'control_flow_model.pt')
        self.resource_model = self.load_model(models_dir, 'resource', hyperparameters['resource'], sizes, len(self.CONT_COLS), 'resource_model.pt')
        self.inter_start_model = self.load_model(models_dir, 'inter start', hyperparameters['inter_start'], sizes, len(self.INTER_START_COLS), 'inter_start_model.pt')
        self.processing_model = self.load_model(models_dir, 'processing', hyperparameters['processing'], sizes, len(self.PROC_COLS), 'processing_model.pt')

        self.variant = variant

        # loading extra data, depending on the varant
        if variant == 'ngram':
            with open(models_dir + '/n_grams.pkl', 'rb') as file:
                self.ngrams = pickle.load(file)
        elif variant == 'decisions':
            with open(models_dir + '/decisions.pkl', 'rb') as file:
                self.decisions = pickle.load(file)
        elif variant == 'net':
            with open(models_dir + '/net.pkl', 'rb') as file:
                params = pickle.load(file)
            self.net = EnhancedPN(models_dir, metadata)
            self.control_flow_model = self.load_model(models_dir, 'control flow', params, sizes, len(self.CONT_COLS) + sizes[0], 'control_flow_model_net.pt')
        elif variant == 'dropout':
            self.control_flow_model.train()
            #self.resource_model.train()
            #self.inter_start_model.train()
            #self.processing_model.train()
        elif variant == 'rules':
            with open(models_dir + '/rules.pkl', 'rb') as file:
                params = pickle.load(file)
            self.control_flow_model = self.load_model(models_dir, 'control flow', params, sizes, len(self.CONT_COLS), 'control_flow_model_rules.pt')
        elif variant == 'conformance':
            with open(models_dir + '/conformance.pkl', 'rb') as file:
                params = pickle.load(file)
            self.control_flow_model = self.load_model(models_dir, 'control flow', params, sizes, len(self.CONT_COLS), 'control_flow_model_conformance.pt')

        
    def load_model(self, models_dir, name, params, sizes, n_cont, file):
            model = build_model(name, params, sizes, n_cont)
            model.load_state_dict(torch.load(models_dir + '/' + file, map_location=DEVICE))
            model.to(DEVICE)

            model.eval()
            return model

    def tensor(self, values, dtype = torch.long):
        return torch.tensor([values], dtype=dtype, device=DEVICE)

    # sample attributes from a random case
    def sample_case_attributes(self):
        sampled_index = np.random.randint(len(self.case_attribute_samples))
        row = self.case_attribute_samples[sampled_index]
        return dict(zip(self.attribute_columns, row))


    # create tod and dow time featrues like in training
    def time_features(self, timestamp, suffix):
        midnight = timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
        day_fraction = (timestamp - midnight).total_seconds() / 86400
        features = {'tod_sin' + suffix: np.sin(2 * np.pi * day_fraction),
                    'tod_cos' + suffix: np.cos(2 * np.pi * day_fraction)}
        for day in range(7):
            features['dow' + suffix + '_' + str(day)] = float(timestamp.weekday() == day)
        return features


    # creates input row for a model
    def row(self, columns, values, activity):
        row = []
        for column in columns:
            value = values[column]
            if column in ('st_wip', 'st_wip_prevstart'):
                # clipping WIP to range seen in training
                value = min(max(value, self.st_wip_bounds[0]), self.st_wip_bounds[1])
            elif column in ('st_task_wip', 'st_task_wip_prevstart'):
                low, high = self.st_task_wip_bounds[activity]
                value = min(max(value, low), high)
            mean, std = self.cont_scale.get(column, (0.0, 1.0))
            row.append((value - mean) / std)
        return row
    # draws index from logits
    def sample_index(self, logits):
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return np.random.choice(len(probs), p=probs)
    
    # samples from gamma distribution
    def sample_gamma(self, means, variances, logits):
        k = self.sample_index(logits)
        mean = float(means[k])
        variance = float(variances[k])
        shape = mean ** 2 / variance
        scale = variance / mean
        return np.random.gamma(shape, scale)

    # next activity samling
    def next_activity(self, activities, roles, resources, conts, attributes, past_events):
    
        conts = self.tensor(conts, torch.float32)
        # 'net' variant: mask is also an input
        if self.variant == 'net':
            net_masks = self.net.create_masks(activities).to(DEVICE)
            conts = torch.cat([conts, net_masks.unsqueeze(0)], dim=-1)

        with torch.no_grad():
            logits = self.control_flow_model(self.tensor(activities), self.tensor(roles), self.tensor(resources), conts)[0, -1]
        
        # PAD and BOS cant be the next activity
        logits[PAD] = float('-inf')
        logits[BOS] = float('-inf')

        if self.variant == 'ngram':
            last = tuple(activities[-(self.ngrams['n'] - 1):])
            allowed = list(self.ngrams['ngrams'][last])
            mask = torch.full_like(logits, float('-inf'))

            mask[allowed] = 0
            logits = logits + mask
        elif self.variant == 'decisions':
            logits = self.decision_guidance(logits, activities, attributes, past_events)
        elif self.variant == 'net':
            # give masked activites a near zero probability
            logits = logits + torch.log(net_masks[-1].clamp(min=1e-10))

        token = self.sample_index(logits)
        if token == EOS:
            return None
        return self.idx2activity[token]

    # 'Decision' variant: adjust logots based on classifier
    def decision_guidance(self, logits, activities, attributes, past_events):
        if activities[-1] == BOS:
            last = 'BOS'
        else:
            last = self.idx2activity[activities[-1]]
        places = self.decisions['activity_dps'].get(last, [])
        if len(places) == 0:
            return logits
        
        estimator = self.decisions['estimators'].get(places[0]) 
        if estimator is None:
            return logits

        row = build_feature_row({'past_events': past_events, **attributes}, dynamic_attributes= dynamic_attributes, static_attributes= self.decisions['static_attributes'])
        labels, probs = estimator.predict_proba(row)

        z_vec = torch.zeros_like(logits)
        for label, prob in zip(labels, probs.flatten()):
            if label == 'EOS':
                token = EOS
            else:
                token = self.activity2idx.get(label)

            if token is not None:
                z_vec[token] = float(prob)
        beta_r = beta_max * math.exp(-alpha * (len(activities) - 1))
        mask = torch.pow(float(epsilon) + (1.0 - float(epsilon)) * z_vec, beta_r)
        return logits + torch.log(mask)


    # first the role then the resource is sampled
    def next_resource(self, activity, activities, roles, resources, conts, current_activities, simulators):
        role_probs = self.activity_to_role_probs[activity]
        role_names = list(role_probs.keys())
        probs = np.array(list(role_probs.values()), dtype='float64')
        role = role_names[np.random.choice(len(role_names), p=probs)]

        candidates = self.role_resources[role]
        free = [name for name in candidates if simulators[name]._get_resource().count == 0]
        if free:
            candidates = free

        with torch.no_grad():
            logits = self.resource_model(self.tensor(activities), self.tensor(roles), self.tensor(resources), self.tensor(conts, torch.float32), 
                                         self.tensor(current_activities))[0, -1]
        candidate_ids = [self.resource2idx[name] for name in candidates]
        return candidates[self.sample_index(logits[candidate_ids])], role
    # time until next activity starts
    def inter_start_seconds(self, activities, roles, resources, conts, prev_activity, activity):
        with torch.no_grad():
            out = self.inter_start_model(self.tensor(activities), self.tensor(roles), self.tensor(resources), self.tensor(conts, torch.float32))[0, -1]
        n_components = (out.size(-1) - 1) // 3
        means, variances, logits = read_gamma_mixture(out, n_components, inter_start_floors)
        p_instant = float(torch.sigmoid(out[-1]))

        if np.random.random() < p_instant:
            # a real instant gap of this transition, or of all transitions if it never had one
            gaps = self.instant_gaps.get((prev_activity, activity), self.instant_gap_pool)
            if len(gaps) == 0:
                return 0
            return float(np.random.choice(gaps))
        return self.sample_gamma(means, variances, logits) * 86400

    
    # processing time
    def processing_seconds(self, activities, roles, resources, conts, activity):
        if activity in self.zero_duration_activities:
            return 0
        with torch.no_grad():
            out = self.processing_model(self.tensor(activities), self.tensor(roles), self.tensor(resources), self.tensor(conts, torch.float32))[0, -1]
        n_components = (out.size(-1)) // 3
        means, variances, logits = read_gamma_mixture(out, n_components, processing_floors)
        #removing gamma_eps added during training
        return max(0, self.sample_gamma(means, variances, logits) - gamma_eps) * 86400
    
