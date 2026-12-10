import os 
import pickle 
import numpy as np
import pandas as pd
import utility
import json

import random
import pm4py
import sys
import utility

meta = None
visible_names = None
trees = {}

case_attr_samples = None


def load_resources():
    global meta, visible_names
    if meta is None:
        with open(utility.MODELS_DIR + '/decision_mining_meta.pkl', 'rb') as file:

            meta = pickle.load(file)
        net, fm, im = pm4py.read_pnml(utility.MODELS_DIR + '/process_net.pnml')
        visible_names = {trans.name for trans in net.transitions if trans.label is not None}
    
    #if len(trees) == 0:
        #path = utility.MODELS_DIR + '/' + decsion_point + '.pkl'

    return meta

def load_tree(decsion_point):
    if decsion_point not in trees:
        path = utility.MODELS_DIR + '/' + decsion_point + '.pkl'
        trees[decsion_point] = None
        if not os.path.exists(path):
            return None
        with open(path, 'rb') as file:
            trees[decsion_point] = pickle.load(file)

        tree = trees[decsion_point]

    return trees[decsion_point]


def sample_case_attributes():

    global case_attr_samples
    if case_attr_samples is None:
        with open(utility.MODELS_DIR + '/case_attribute_samples.pkl', 'rb') as file:
            case_attr_samples = pickle.load(file)

    case_attr = random.choice(case_attr_samples)
    return dict(case_attr)


def predict_by_frequency(decision_point, sorted_transitions):
    props = meta['fallback_probabilities'][decision_point]
    weight = [props.get(trans, 0.0) for trans in sorted_transitions]
    index = random.choices(sorted_transitions, weights= weight)[0]
    return sorted_transitions.index(index)



def predict_decision(buffer):
    load_resources()
    decision_point = buffer.get_feature("decision_point")
    sorted_tansitions = sorted(meta['decision_points'][decision_point])
    
    
    classifier = load_tree(decision_point)
    # fallback to observed freqs if no tree available
    if classifier is None:
        return predict_by_frequency(decision_point, sorted_tansitions)

    # determine the max prefix lenth used during training (different between each tree)
    input_cols = list(classifier.feature_names_in_)
    prefix_length = input_cols.index('last_resource')
    activity2n = meta['activity2n']
    pad_index = activity2n['PAD']

    prefix = buffer.get_feature('prefix')
    #check if buffer still empty
    if prefix is utility.Prefix:
        prefix = []

    #get last transitions, based on prefix lenth, add padding if necessary
    encoded = [activity2n[name] for name in prefix][-prefix_length:]
    encoded += [pad_index] * (prefix_length - len(encoded))

    row = {}
    for i in range(prefix_length):
        index = i+1
        row['e_' + str(index)] = encoded[i]

    # real exludes silent transitions
    real = [name for name in prefix if name in visible_names]

    #counts how often the last activity appears in the prefix. Catch in case the prfix is empty
    row['loop_count'] = real.count(real[-1]) if real else 0

    # one-hot encoding of previous event
    for col in input_cols:
        if col.startswith('prev_'):
            row[col] = 0
    if real:
        row['prev_' + real[-1]] = 1

    if not real:
        # --> empty prefix
        row['last_resource'] = 0
        row['last_time'] = 0
        row['last_wip'] = 0
        row['last_task_wip'] = 0
        row['last_queue'] = 0
        row['last_rp_oc'] = 0
    else:
        row['last_resource'] = str(meta['resource_to_role'][buffer.get_feature('resource')])
        row['last_time'] = int(buffer.get_feature('end_time').timestamp())
        row['last_wip'] = buffer.get_feature('wip_start_raw')
        row['last_task_wip'] = buffer.get_feature('wip_activity_raw')
        row['last_queue'] = buffer.get_feature('queue_raw')
        row['last_rp_oc'] = buffer.get_feature('ro_single')

    case_attrs = buffer.get_feature('attribute_case')
    for attr in meta['attributes']:
        encoder = meta['attribute_encoders'].get(attr)
        row[attr] = encoder.get(case_attrs.get(attr), -1) if encoder else case_attrs.get(attr)

    prop = classifier.predict_proba(pd.DataFrame([row])[input_cols])[0]
    index = random.choices(list(classifier.classes_), weights=prop)[0]
    transition = sorted_tansitions.index(index)
    #print('index', index)
    #print('transition', transition)

    return transition
