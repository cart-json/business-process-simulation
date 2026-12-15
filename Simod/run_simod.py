# runs SIMOD https://github.com/AutomatedProcessImprovement/Simod/tree/master
 
import os
import sys
import glob
import subprocess
import pandas as pd
import numpy as np
import random
import yaml
from datetime import datetime
import json
import pickle

simod_env = os.path.abspath('simod_env')


sys.path.insert(0, '../event_logs')
from log_data import load_log, load_test_log
        
def write_log(simod_df, path):
    simod_log = pd.DataFrame({
        'case_id': simod_df['case:concept:name'],
        'activity': simod_df['concept:name'],
        'resource': simod_df['org:resource'],
        'start_time': simod_df['start_timestamp'],
        'end_time': simod_df['time:timestamp'],

    })
    # fixing act names:
    simod_log['activity'] = simod_log['activity'].str.strip()

    simod_log.to_csv(path)

def start_simod(config_name, folder, process_model_path = None):
    with open('config/' + config_name + '.yml') as file:
        config = yaml.safe_load(file)

    config['common']['train_log_path'] = folder + '/train.csv'
    config['common']['test_log_path'] = folder + '/test.csv'

    if process_model_path:
        config['common']['process_model_path'] = process_model_path


    config_path = folder + '/' + config_name + '.yml'

    with open(config_path, 'w') as file:
        yaml.dump(config, file)

    # Java env for the split miner used by SIMOD
    env = dict(os.environ, MPLBACKEND='Agg')
    env['JAVA_HOME'] = simod_env + '/jre'
    env['PATH'] = simod_env + '/jre/bin:' + os.environ['PATH']

    # simod needs own python env, because it uses other versions of packages
    command = 'ulimit -f 400000; ' + simod_env + '/venv/bin/simod --configuration ' + config_path + ' --output ' + folder + '/' + config_name
    with open(folder + '/' + config_name + '.log', 'w') as file:
        subprocess.run(command, shell = True, executable='/bin/bash', env = env, stdout=file, stderr=file, check = True)



def run_simod(log_key, log_name, only_workflow_acts, dropped_case_attr):
    models_directory = os.path.abspath('models/' + log_key)
    os.makedirs(models_directory, exist_ok=True)

    output_directory = 'output/' + log_key
    os.makedirs(output_directory, exist_ok=True)

    df_logs = load_log(log_name, only_workflow_acts, dropped_case_attr)
    df_logs_test = load_test_log(log_name, only_workflow_acts, dropped_case_attr)

    write_log(df_logs, models_directory  + '/train.csv')
    write_log(df_logs_test, models_directory  + '/test.csv')

    # loading configs for BPI12 and BPI17, copied from github.com/AutomatedProcessImprovement/Simod/blob/master/resources/config/benchmark
    if log_name == 'BPI12':
        config = 'BPIC_2012_diff'
        config_extr = 'BPIC_2012_diff_extr'
    else:
        config = 'BPIC_2017_diff'
        config_extr = 'BPIC_2017_diff_extr'
    # first run test different settings for SIMOD. Keeps net and the best settings.
    start_simod(config, models_directory)
    print(datetime.now().strftime('%H:%M:%S'), ' net and resources discovered')

    process_model_path = models_directory + '/' + config + '/best_result/train.bpmn'

    # second run discovers the rest (arrivals, waiting time,...) and then simulates 10 logs 
    start_simod(config_extr, models_directory, process_model_path)
    print(datetime.now().strftime('%H:%M:%S'), ' log simulated')

    original_names = {activity.strip(): activity for activity in df_logs['concept:name'].unique()}

    for path in sorted(glob.glob(models_directory + '/' + config_extr + '/best_result/evaluation/simulated_log_*.csv')):
        sim_log = pd.read_csv(path)
        sim_log['activity'] = sim_log['activity'].map(original_names)
        for column in ['start_time', 'end_time']:
            sim_log[column] = pd.to_datetime(sim_log[column], format='mixed', utc=True).dt.tz_localize(None)
        sim_log.to_csv('output/' + log_key + '/' + os.path.basename(path), index = False)

    print(datetime.now().strftime('%H:%M:%S'), 'simulated logs saved')