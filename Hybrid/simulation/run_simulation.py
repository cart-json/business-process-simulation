# Entry point: run_simulation() as a library call, main() from the command line.

import csv
import os
import getopt
import random
import sys
import warnings
import glob
from datetime import timedelta, datetime

import numpy as np
import simpy
import pm4py

import arrivals_generator
import utility
from utility import *
from process import SimulationProcess
from event_trace import Token
from parameters import Parameters
from inter_trigger_timer import InterTriggerTimer
#from result_analysis import Result

import processing_time_predictor
import waiting_time_predictor

def setup(env: simpy.Environment, PATH_PETRINET, params, i, f):
    simulation_process = SimulationProcess(env, params)
    writer = csv.writer(f)
    writer.writerow(Buffer(writer).get_buffer_keys())
    net, im, fm = pm4py.read_pnml(PATH_PETRINET)
    interval = InterTriggerTimer(params, simulation_process, params.START_SIMULATION)
    for i in range(0, params.TRACES):
        prefix = Prefix()
        itime = interval.get_next_arrival(env, i)
        yield env.timeout(itime)
        parallel_object = utility.ParallelObject()
        time_trace = params.START_SIMULATION + timedelta(seconds=env.now)
        env.process(Token(i, net, im, params, simulation_process, prefix, 'sequential', writer, parallel_object, time_trace, None).simulation(env))

def clear_case_state():
    waiting_time_predictor.history.clear()
    waiting_time_predictor.last_wait.clear()
    waiting_time_predictor.last_proc.clear()
    waiting_time_predictor.last_wait_for_proc.clear()
    processing_time_predictor.history.clear()

def run_simulation(PATH_PETRINET, PATH_PARAMETERS, N_SIMULATION, N_TRACES, OUTPUT_NAME):
    utility.MODELS_DIR = os.path.dirname(PATH_PARAMETERS)
    # seeding to make runs replicable
    seed_base = 42

    utility.define_folder_output(os.path.dirname(OUTPUT_NAME))
    for old in glob.glob(os.path.dirname(OUTPUT_NAME) + '/*.csv'):
        os.remove(old)
    # one file per run, numbered only when there is more than one
    paths = [OUTPUT_NAME + ('' if N_SIMULATION == 1 else '_{}'.format(i)) + '.csv' for i in range(N_SIMULATION)]
    for i in range(0, N_SIMULATION):
        print(datetime.now().strftime('%H:%M:%S'), 'Simulation ' + str(i) + ' running')
        clear_case_state()
        random.seed(seed_base + i)
        np.random.seed(seed_base + i)
        arrivals_generator.reset(N_TRACES)
        with open(paths[i], 'w') as f:
            params = Parameters(PATH_PARAMETERS, N_TRACES)
            env = simpy.Environment()
            env.process(setup(env, PATH_PETRINET, params, i, f))
            env.run(until=params.SIM_TIME)
        clear_case_state()
    #result = Result(paths, Parameters(PATH_PARAMETERS, N_TRACES))
    #result._analyse()


def main(argv):
    opts, args = getopt.getopt(argv, "h:p:s:t:i:o:")
    for opt, arg in opts:
        if opt == '-h':
            print('main.py -p <petrinet in pnml format> -s <parameters read from file .json> -t <total number of traces> -i <total number of simulation> -o <output name, without .csv>')
            sys.exit()
        elif opt == "-p":
            PATH_PETRINET = arg
        elif opt == "-s":
            PATH_PARAMETERS = arg
        elif opt == "-t":
            N_TRACES = int(arg)
        elif opt == "-i":
            N_SIMULATION = int(arg)
        elif opt == "-o":
            OUTPUT_NAME = arg
    run_simulation(PATH_PETRINET, PATH_PARAMETERS, N_SIMULATION, N_TRACES, OUTPUT_NAME)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main(sys.argv[1:])