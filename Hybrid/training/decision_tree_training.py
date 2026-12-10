import glob
import os
import pickle

import numpy as np
import pandas as pd
from hyperopt import hp, fmin, Trials, tpe
from hyperopt.pyll import scope
from sklearn import metrics, tree
from sklearn.metrics import f1_score, confusion_matrix, log_loss
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from RIMS_FUNCTIONS import trace_filter_decision_point, create_prefix, find_max_length, latest_payload_encoding


INTERCASE_PREFIXES = ('last_wip', 'last_task_wip', 'last_queue', 'last_rp_oc')

# 
def train_decision_trees(decision_points, aligned_log, attributes, attribute_encoders, activity2n, models_directory):
    min_skill = 0.02
    min_class_count = 20
    #for reruns: clear previously trained trees
    os.makedirs(models_directory, exist_ok=True)
    for decision in decision_points:
        path = models_directory + '/' + decision + '.pkl'
        if os.path.exists(path):
            os.remove(path)

    training_diagnostics = {}
    n2activity = {n: a for a, n in activity2n.items()}


    for decision in decision_points:
        #print("decision point: ", decision)
        list_transitions = decision_points[decision]
        # get relevant traces
        trace_filter = trace_filter_decision_point(aligned_log, list_transitions)
        prefix_traces = create_prefix(trace_filter, list_transitions)

        padding = find_max_length(prefix_traces)
        df = latest_payload_encoding(prefix_traces, attributes, activity2n, padding, attribute_encoders)

        # to do: check if its doable during rp_oc creation
        occupancy_per_row = []
        for rp_oc, last_res in zip(df['last_rp_oc'], df['last_resource']):
            if isinstance(rp_oc, list):
                occupancy_per_row.append(rp_oc[int(last_res)])
            else:
                occupancy_per_row.append(0.0)
        df['last_rp_oc'] = occupancy_per_row

        #df = df.drop(columns=['last_rp_oc'])
        #for role in range(number_of_roles):
        #    column = []
        #    for row in occupancy_per_row:
        #        column.append(row[role])
        #    df[f'last_rp_oc_{role}'] = column



        training_diagnostics[decision] = {}
        #training_diagnostics[decision]['transitions'] = list_transitions
        #training_diagnostics[decision]['padding'] = padding
        y = df.label  # Target variable
        X = df.drop(['label'], axis=1) 
        #dropping last_time as feature. ruins the simulation
        X = X.drop(columns=['last_time'])

        #if not use_intercase_features:
        #    drop = [c for c in X.columns if c.startswith(INTERCASE_PREFIXES)]
        #    X = X.drop(columns=drop)
        #    if decision == list(decision_points)[0]:
        #        print(f"  intercase features disabled - dropped {len(drop)}: {drop[:6]}...")

        # fallback: observed frequency
        training_diagnostics[decision]['probability'] = {}
        total = sum([len(prefix_traces[key]) for key in prefix_traces])
        for key in prefix_traces:
            training_diagnostics[decision]['probability'][key] = len(prefix_traces[key]) / total

        #rareclass --> use fallback
        rarest_class_count = y.value_counts().min()
        if y.nunique() < 2  or rarest_class_count < min_class_count:
            continue

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=1, stratify=y_train)


        n_train = len(X_train)
        # 1% leaf floor
        leaf_floor = max(20, round(0.01 * n_train))

        #from RIMS, slightly adapted
        space = {'max_depth': scope.int(hp.quniform('max_depth', 1, 21, 1)),
                 'min_samples_split': scope.int(hp.uniform('min_samples_split', 2 * leaf_floor, 4 * leaf_floor)),
                 'min_samples_leaf': scope.int(hp.uniform('min_samples_leaf', leaf_floor, 3 * leaf_floor)),
                 'criterion': hp.choice('criterion', ['gini', 'entropy', 'log_loss'])}

        criterion_dict = {0: 'gini', 1: 'entropy', 2: 'log_loss'}

        def objective(params):
            clf = DecisionTreeClassifier(random_state=42, **params)
            clf.fit(X_train, y_train)
            return log_loss(y_val, clf.predict_proba(X_val), labels=list(clf.classes_))

        trials = Trials()

        #seed 13 for comparability of different runs
        best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=100, trials=trials,
                    show_progressbar=False, rstate=np.random.default_rng(42))

        #print("best:", best)
        clf = DecisionTreeClassifier(random_state=42,
                                    criterion=criterion_dict[best['criterion']],
                                    max_depth=int(best['max_depth']),
                                    min_samples_leaf=int(best['min_samples_leaf']),
                                    min_samples_split=int(best['min_samples_split']))
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        proba_test = clf.predict_proba(X_test)
        classes = list(clf.classes_)
        
        
        prior = np.array([(y_train == c).mean() for c in classes])
        logloss_tree = log_loss(y_test, proba_test, labels=classes)
        logloss_prior = log_loss(y_test, np.tile(prior, (len(y_test), 1)), labels=classes)
        skill = 1 - logloss_tree / logloss_prior
        
        #training_diagnostics[decision]['logloss_tree'] = logloss_tree
        #training_diagnostics[decision]['logloss_prior'] = logloss_prior
        #training_diagnostics[decision]['skill'] = skill

        if skill > min_skill:
            #print("skill abovethrshold: ",skill,"log-loss: ", logloss_tree, "fallback: ",logloss_prior)
            pickle.dump(clf, open(models_directory + '/' + decision + '.pkl', 'wb'))
        #else:
            #print("skill below threshold: ", skill, "min_skill: ", min_skill, "log-loss: ", logloss_tree, "fallback", logloss_prior)


    return training_diagnostics