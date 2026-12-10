# Entry point: run_simulation() as a library call, main() from the command line.

import csv
import os
import getopt
import random
import sys
import warnings
import glob
import json
import pickle
from datetime import timedelta, datetime

import numpy as np
import simpy
import pm4py

import arrivals_generator
import utility
from utility import *
from role_simulator import RoleSimulator
from predictors import Predictors
from runtime_features import RuntimeFeatures
from event_trace import simulation
#from result_analysis import Result

def define_resource(env, metadata):
    resources = dict()
    for role, names in metadata['role_resources'].items():
        calendar = metadata['role_calendars'][role]
        for name in names:
            resources[name] = RoleSimulator(env, name, [name], calendar)
    return resources
    
def setup(env: simpy.Environment, predictors, resources, features, start_time, n_traces, f):
    writer = csv.writer(f)
    writer.writerow(['case_id', 'activity', 'role', 'resource', 'start_time', 'end_time'])
    previous = None
    for i in range(0, n_traces):
        itime = arrivals_generator.predict_next_arrival(previous)
        yield env.timeout(itime)
        previous = start_time + timedelta(seconds= env.now)
        
        env.process(simulation(env, i, start_time, predictors, resources, features, writer))

def run_simulation(PATH_PARAMETERS, N_SIMULATION, N_TRACES, OUTPUT_NAME, variant= None):
    utility.MODELS_DIR = os.path.dirname(PATH_PARAMETERS)
    # seeding to make runs replicable
    seed_base = 42

    with open(PATH_PARAMETERS) as file:
        start_time = datetime.strptime(json.load(file)['start_timestamp'], '%Y-%m-%d %H:%M:%S')

    with open(utility.MODELS_DIR + '/metadata.pkl', 'rb') as file:
        meta = pickle.load(file)
    predictors = Predictors(utility.MODELS_DIR, meta, variant)

    utility.define_folder_output(os.path.dirname(OUTPUT_NAME))
    for old in glob.glob(os.path.dirname(OUTPUT_NAME) + '/*.csv'):
        os.remove(old)
    # one file per run, numbered only when there is more than one
    paths = [OUTPUT_NAME + ('' if N_SIMULATION == 1 else '_{}'.format(i)) + '.csv' for i in range(N_SIMULATION)]
    for i in range(0, N_SIMULATION):
        print(datetime.now().strftime('%H:%M:%S'), 'Simulation ' + str(i) + ' running')
        random.seed(seed_base + i)
        np.random.seed(seed_base + i)
        arrivals_generator.reset(N_TRACES)
        with open(paths[i], 'w') as f:
            env = simpy.Environment()
            resources = define_resource(env, meta)

            features = RuntimeFeatures()
            env.process(setup(env, predictors, resources, features, start_time, N_TRACES, f))
            env.run()

    #result = Result(paths, Parameters(PATH_PARAMETERS, N_TRACES))
    #result._analyse()


def main(argv):
    opts, args = getopt.getopt(argv, "h:p:s:t:i:o:")
    for opt, arg in opts:
        if opt == '-h':
            print('main.py -p <petrinet in pnml format> -s <parameters read from file .json> -t <total number of traces> -i <total number of simulation> -o <output name, without .csv>')
            sys.exit()
        #elif opt == "-p":
        #    PATH_PETRINET = arg
        elif opt == "-s":
            PATH_PARAMETERS = arg
        elif opt == "-t":
            N_TRACES = int(arg)
        elif opt == "-i":
            N_SIMULATION = int(arg)
        elif opt == "-o":
            OUTPUT_NAME = arg
    run_simulation(PATH_PARAMETERS, N_SIMULATION, N_TRACES, OUTPUT_NAME)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main(sys.argv[1:])