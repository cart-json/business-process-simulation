
import pm4py
from net_fixes import fix_AND_joins

#
discovered_best_thresholds = {
    'bpi12_w': ('split', {'epsilon': 0.0, 'eta': 0.1}),
    'bpi17_w': ('inductive', {'noise_threshold': 0.05}),
    'bpi12': ('split', {'epsilon': 0.0, 'eta': 0.0}),
    'bpi17': ('split', {'epsilon': 0.0, 'eta': 0.1}),
    # just for testing the 100% fitness net:
    # 'bpi17': ('inductive', {'noise_threshold': 0.0}),

}

def discover_net(df_logs, log_key):

    miner, parameters = discovered_best_thresholds[log_key]

    if miner == 'inductive':
        net, im, fm = pm4py.discover_petri_net_inductive(df_logs, timestamp_key= 'start_timestamp', **parameters)
    else:
        bpmn = pm4py.discover_bpmn_split_miner(df_logs, timestamp_key= 'start_timestamp', **parameters)
        net, im, fm = pm4py.convert_to_petri_net(bpmn)

    fixed_net = fix_AND_joins(net)

    return fixed_net, im, fm





# old: net discover by evaluation the net on precision and fitness
def discover_best_net(df_logs, thresholds=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)):
    all_real_activities = set(df_logs['concept:name'].unique())
    activity_case_counts = df_logs.groupby('concept:name')['case:concept:name'].nunique().to_dict()
    
    candidates = []

    best_f1 = 0

    # Min required fitting traces (90%) and precision (50%)
    # if not net fits these thresholds, plain F1 score is taken
    traces_fit_treshold = 90
    precision_threshold = 0.5

    for threshold in thresholds:
        print('discovering threshold: ', threshold)
        net, im, fm = pm4py.discover_petri_net_inductive(df_logs, noise_threshold =threshold, timestamp_key ='start_timestamp')
        fitness_result = pm4py.fitness_token_based_replay(df_logs, net, im, fm, timestamp_key='start_timestamp')
        fitness = fitness_result['average_trace_fitness']
        fitness_percent = fitness_result['percentage_of_fitting_traces']
        precision = pm4py.precision_token_based_replay(df_logs, net, im, fm, timestamp_key ='start_timestamp')
        f1 = 2 * (fitness * precision) / (fitness + precision + 1e-9)

        print('threshold: ', threshold, 'fitness: ', fitness, 'fitness_percent: ', fitness_percent, 'precision: ', precision,)
        #if f1 > best_f1: # and fitness_percent > fitness_treshold:
        #    best_f1 = f1
        #    best_net, best_im, best_fm = net, im, fm

        candidates.append({'net': net, 'im': im, 'fm': fm, 'f1':f1, 'fitness_percent': fitness_percent, 'precision':precision})

    fitting_candidates = [c for c in candidates if c['fitness_percent'] >= traces_fit_treshold and c['precision'] >= precision_threshold]

    if fitting_candidates:
        best = max(fitting_candidates, key=lambda c: c['f1'])
    else:
        # no candidate is fits the thresholds
        best = max(candidates, key=lambda c: c['f1'])

    return best['net'], best['im'], best['fm']

