#training functions partly adapted from https://github.com/pytorch/examples/blob/main/word_language_model/main.py
 
import os

import pandas as pd
import numpy as np
import random
from datetime import datetime
import json
import pickle



from run_training import run_training, load_log, BOS, EOS
        

# collects activities after each observed ngram
def run_training_ngram(log, only_workflow_acts, dropped_case_attr, N):
    models_directory = 'models/' + log.lower() + ('_w' if only_workflow_acts else '')

    if not os.path.exists(models_directory + '/params.json'):
        run_training(log, only_workflow_acts, dropped_case_attr)
    else:
        print('Trained Modular exists already. Only Ngrams are trained.')


    with open(models_directory + '/metadata.pkl', 'rb') as f:
        activity2idx = pickle.load(f)['activity2idx']

    df_logs = load_log(log, only_workflow_acts, dropped_case_attr)
    df_logs = df_logs.sort_values(['case:concept:name', 'start_timestamp'])

    n_grams = {}
    for case_id, case_df in df_logs.groupby('case:concept:name', sort = False):
        trace = [BOS] + [activity2idx[act] for act in case_df['concept:name']] + [EOS]
        for i in range(1, len(trace)):
            last_n_events = tuple(trace[max(0, i - (N - 1)): i])
            n_grams.setdefault(last_n_events, set()).add(trace[i])

    with open(models_directory + '/n_grams.pkl', 'wb') as file:
        pickle.dump({'n': N, 'ngrams': n_grams}, file)
    print(datetime.now().strftime('%H:%M:%S'), 'N Grams saved')


