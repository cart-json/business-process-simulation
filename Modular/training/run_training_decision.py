# partly copied and adapted from https://github.com/henryk-mustroph/decision_aware_suffix_prediction_framework/
"""
CatBoost base model + sklearn surrogate-tree estimator for one decision place.

Two models are fitted on the same labels:
- base model (CatBoost) for highest-accuracy next-event prediction (used to reweight the LSTM softmax at inference and to compute leaf probabilities)
- surrogate decision tree on one-hot-encoded categoricals (so rule strings name the actual category levels and are readable as-is)

Encoding:
- categorical features: native CatBoost handling for the base model; one-hot dummies for the surrogate so leaf paths produce readable rules.
- continuous features: passed through unchanged. DecisionDiscovery is expected to apply the same StandardScalers the LSTM uses *before* fitting, so the surrogate's numeric thresholds live in the LSTM's runtime space.
"""
from __future__ import annotations

import os
import pickle
import math
import re
import pm4py
from datetime import datetime
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from run_training import run_training, load_log, add_case_attributes

from pm4py.algo.conformance.alignments.petri_net import algorithm as alignments
from pm4py.utils import get_properties
from function_estimator_catboost_advanced import FunctionEstimator, ModelConfig

dynamic_attributes = ['org:resource', 'case_elapsed_time']

# trains one classifier per decision point on Stochastics net
def replay_alignment_decisions(case_alignment: List[Any],
                               *,
                               im: Any,
                               transition_by_name: Dict[str, Any],
                               decision_places: set) -> List[Dict[str, Any]]:
    
    # marking: place -> list of tokens; each token is the set of still-pending
    # decision ids whose target is "the next visible activity that consumes a
    # descendant of this token".
    marking: Dict[Any, List[set]] = defaultdict(list)
    for place, count in im.items():
        for _ in range(int(count)):
            marking[place].append(set())

    pending: Dict[int, List[Any]] = {}   # id -> [place_obj, sync_index, target, resolved_by]
    next_id = 0
    sync_count = 0

    for (log_name, model_name), (log_label, model_label) in case_alignment:
        # Log-only move: no transition fires, nothing flows in the net.
        if model_name == ">>":
            continue
        trans = transition_by_name.get(model_name)
        if trans is None:
            continue

        # Consume one token from each input place; the firing inherits the
        # union of their pending decision ids.
        consumed: set = set()
        consumed_from: set = set()
        for arc in trans.in_arcs:
            src = arc.source
            if marking[src]:
                consumed |= marking[src].pop()
                consumed_from.add(src)

        # A firing that consumes a token from a decision place *is* a decision.
        for arc in trans.in_arcs:
            if arc.source in decision_places and arc.source in consumed_from:
                pending[next_id] = [arc.source, sync_count, None, None]
                consumed.add(next_id)
                next_id += 1

        is_sync = log_name != ">>"
        if is_sync:
            # Visible event: it resolves every pending decision carried by the
            # token it consumes (incl. a synchronous decision firing itself).
            label = log_label or model_label or "EOS"
            for did in list(consumed):
                if did in pending and pending[did][2] is None:
                    pending[did][2] = label
                    pending[did][3] = sync_count   # index of this visible event
            consumed = set()          # resolved; produced tokens start fresh
            sync_count += 1

        # Propagate the (still unresolved) pending ids onto produced tokens.
        for arc in trans.out_arcs:
            marking[arc.target].append(set(consumed))

    records: List[Dict[str, Any]] = []
    for did in sorted(pending):
        place_obj, sync_index, target, resolved_by = pending[did]
        records.append({"place": place_obj,
                        "sync_index": int(sync_index),
                        "target": target if target is not None else "EOS",
                        "resolved_by": None if resolved_by is None else int(resolved_by),
                        "order": int(did)})
    return records


def build_feature_row(attrs: Dict[str, Any],
                      *,
                      dynamic_attributes: List[str],
                      static_attributes: List[str]) -> Dict[str, Any]:
    """
    Build a single feature row from a sample's collected attributes.
    """
    attrs = dict(attrs) if attrs else {}
    past_events = attrs.pop("past_events", [])

    static_set = set(static_attributes)
    dynamic_set = set(dynamic_attributes)

    features: Dict[str, Any] = {}

    # Static attributes pass through as single columns.
    for key, value in attrs.items():
        if isinstance(value, (int, np.integer)):
            value = str(int(value))
        features[key] = value

    if not past_events:
        return features

    if dynamic_set:
        allowed_dyn = dynamic_set
    else:
        observed: set = set()
        for ev in past_events:
            observed.update(ev.keys())
        allowed_dyn = observed - static_set

    previous_event = past_events[-1]
    older_events = past_events[:-1]

    for key in sorted(allowed_dyn):
        last_val = previous_event.get(key, np.nan)
        if isinstance(last_val, (int, np.integer)):
            last_val = str(int(last_val))
        features[key] = last_val

        # One summary across even older events.
        # When older_events is empty (decision at prefix length 1), fall back to the bare value so the column is always present and train /inference rows have the same schema.
        seq = [ev.get(key, np.nan) for ev in older_events]
        valid = [v for v in seq
                 if v is not None and not (isinstance(v, (float, np.floating)) and np.isnan(v))]

        is_numeric_last = (isinstance(last_val, (float, np.floating))
                           and not (isinstance(last_val, float) and np.isnan(last_val)))
        is_numeric_history = any(isinstance(v, (float, np.floating)) for v in valid)
        is_numeric = is_numeric_history or (not valid and is_numeric_last)

        if is_numeric:
            if valid:
                arr = np.array([float(v) for v in valid if isinstance(v, (float, np.floating))],
                               dtype=float)
                features[f"{key}_past_avg"] = float(np.mean(arr))
            elif is_numeric_last:
                features[f"{key}_past_avg"] = float(last_val)
        else:
            if valid:
                counts = Counter(str(v) for v in valid)
                features[f"{key}_past_mode"] = counts.most_common(1)[0][0]
            elif last_val is not None and not (isinstance(last_val, float) and np.isnan(last_val)):
                features[f"{key}_past_mode"] = str(last_val)

    return features

def decision_points_after_start(initial_marking, decision_places):
    places = list(initial_marking)
    seen = set()
    found = []
    while places:
        place = places.pop()
        if place in seen:
            continue
        seen.add(place)
        if place in decision_places:
            found.append(place.name)
            continue
        for arc in place.out_arcs:
            if arc.target.label is None:
                places += [p.target for p in arc.target.out_arcs ]
    return found

def run_training_decision(log, only_workflow_acts, dropped_case_attr, N):
    log_key = log.lower() + ('_w' if only_workflow_acts else '')
    models_directory = 'models/' + log_key

    if not os.path.exists(models_directory + '/params.json'):
        run_training(log, only_workflow_acts, dropped_case_attr)
    else:
        print('Trained Modular exists already. Only decision classifiers are trained.')

    with open(models_directory + '/metadata.pkl', 'rb') as f:
        attribute_columns = pickle.load(f)['attribute_columns']

    net, initial_marking, final_marking = pm4py.read_pnml('../Stochastic/models/' + log_key + '/process_net.pnml')

    decision_places = {place for place in net.places if len(place.out_arcs) > 1}
    transition_by_name = {str(t.name): t for t in net.transitions}

    df_logs = load_log(log, only_workflow_acts, dropped_case_attr)
    df_logs = df_logs.sort_values(['case:concept:name', 'start_timestamp'])
    df_logs, columns, numeric = add_case_attributes(df_logs)

    case_start = df_logs.groupby('case:concept:name')['time:timestamp'].transform('min')
    df_logs['case_elapsed_time'] = (df_logs['time:timestamp'] - case_start).dt.total_seconds()


    parameters = get_properties(df_logs)
    parameters['ret_tuple_as_trans_desc'] = True
    case_alignments = [a['alignment'] for a in alignments.apply(df_logs, net, initial_marking, final_marking, parameters=parameters)]
    print(datetime.now().strftime('%H:%M:%S'), 'alignments done')

    samples = defaultdict(list)
    cases = df_logs.groupby('case:concept:name', sort = False)
    for (case_id, case), case_alignment in zip(cases, case_alignments):
        static_attributes = case[attribute_columns].iloc[0].to_dict()
        sync_events = []
        cursor = 0
        for (log_name, model_name), (log_label, model_label) in case_alignment:
            if model_name == ">>" or log_name == ">>":
                continue
            if  model_name not in transition_by_name:
                continue
            candidate_labels = [lbl for lbl in [log_label, model_label] if lbl]
            matched = {}
            for pos in range(cursor, len(case)):
                if case['concept:name'].iloc[pos] in candidate_labels:
                    matched = case[dynamic_attributes].iloc[pos].to_dict()
                    cursor = pos + 1
                    break
            sync_events.append(matched)
        records = replay_alignment_decisions(case_alignment,
                                                im= initial_marking,
                                                transition_by_name= transition_by_name,
                                                decision_places=decision_places)

        for record in records: 
            data_state = {'past_events': sync_events[:record['sync_index']], **static_attributes}
            row = build_feature_row(data_state, dynamic_attributes= dynamic_attributes, static_attributes= attribute_columns)
            samples[record['place'].name].append((row, str(record['target'])))

    estimators = {}

    for place, samples in samples.items():
        labels = [str(chosen) for _, chosen in samples]
        X_raw = pd.DataFrame([row for row, chosen in samples ])
        est = FunctionEstimator.fit_from_xy(X_raw, labels,
                                            model_cfg=ModelConfig())
        est._train_X_enc = None
        est._train_y_int = None
        est._train_base_proba = None
        estimators[place] = est

    activity_dps = {t.label: [a.target.name for a in t.out_arcs if a.target in decision_places] for t in net.transitions if t.label is not None}

    activity_dps['BOS'] = decision_points_after_start(initial_marking, decision_places)

    
    with open(models_directory + '/decisions.pkl', 'wb') as file:
        pickle.dump({'estimators': estimators, 'activity_dps': activity_dps, 'static_attributes': attribute_columns}, file)
    print(datetime.now().strftime('%H:%M:%S'), 'decision models saved')