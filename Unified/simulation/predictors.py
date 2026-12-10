
import os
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

import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'training'))
from transformer import build_model, split_heads, read_gamma_mixture, inter_start_floors, processing_floors, gamma_eps

PAD = 0
BOS = 1
EOS = 2
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class Predictors(object):
    def __init__(self, models_dir, metadata):
        self.activity2idx = metadata['activity2idx']
        self.role2idx = metadata['role2idx']
        self.resource2idx = metadata['resource2idx']
        self.idx2activity = {i: a for a, i in self.activity2idx.items()}
        self.CONT_COLS = metadata['CONT_COLS']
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
        self. sizes = (metadata['VOCAB_SIZE'], metadata['ROLE_VOCAB_SIZE'], metadata['RESOURCE_VOCAB_SIZE'])

        self.model = build_model('unified', metadata['HYPERPARAMETERS'], self.sizes, len(self.CONT_COLS))
        self.model.load_state_dict(torch.load(models_dir + '/unified_model.pt', map_location=DEVICE))
        self.model.to(DEVICE)
        self.model.eval()

        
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

    
    # one forward pass returns all four heads at once
    def predict(self, activities, roles, resources, conts):
        with torch.no_grad():
            logits = self.model(self.tensor(activities), self.tensor(roles), self.tensor(resources),
                                             self.tensor(conts, torch.float32))[0, -1]
        return split_heads(logits, self.sizes)


    # next activity samling
    def next_activity(self, logits):
        # PAD and BOS cant be the next activity
        logits[PAD] = float('-inf')
        logits[BOS] = float('-inf')
        token = self.sample_index(logits)
        if token == EOS:
            return None
        return self.idx2activity[token]


    # first the role then the resource is sampled
    def next_resource(self, activity, logits, simulators):
        role_probs = self.activity_to_role_probs[activity]
        role_names = list(role_probs.keys())
        probs = np.array(list(role_probs.values()), dtype='float64')
        role = role_names[np.random.choice(len(role_names), p=probs)]

        candidates = self.role_resources[role]
        free = [name for name in candidates if simulators[name]._get_resource().count == 0]
        if free:
            candidates = free
        candidate_ids = [self.resource2idx[name] for name in candidates]
        return candidates[self.sample_index(logits[candidate_ids])], role

    def inter_start_seconds(self, out, prev_activity, activity):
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

    

    def processing_seconds(self, out, activity):
        if activity in self.zero_duration_activities:
            return 0
        n_components = (out.size(-1)) // 3
        means, variances, logits = read_gamma_mixture(out, n_components, processing_floors)

        return max(0, self.sample_gamma(means, variances, logits) - gamma_eps) * 86400
    
