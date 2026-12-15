import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from log_distance_measures.config import EventLogIDs, AbsoluteTimestampType
from log_distance_measures.control_flow_log_distance import control_flow_log_distance
from log_distance_measures.n_gram_distribution import n_gram_distribution_distance
from log_distance_measures.circadian_event_distribution import circadian_event_distribution_distance
from log_distance_measures.relative_event_distribution import relative_event_distribution_distance
from log_distance_measures.cycle_time_distribution import cycle_time_distribution_distance
from log_distance_measures.absolute_event_distribution import absolute_event_distribution_distance
from log_distance_measures.case_arrival_distribution import case_arrival_distribution_distance


IDS = EventLogIDs(case='case_id', activity='activity', start_time= 'start_time', end_time= 'end_time')

# turns the real log into the usual format
def from_real(df):
    relevant_columns = pd.DataFrame({'case_id': df['case:concept:name'], 'activity': df['concept:name'],
                                     'start_time': df['start_timestamp'].dt.tz_localize(None),
                                     'end_time': df['time:timestamp'].dt.tz_localize(None)})

    return relevant_columns

#reads simulated log in the usual format
def load_sim(path):
    df = pd.read_csv(path, usecols=['case_id', 'activity', 'start_time', 'end_time'])
    df['start_time'] = pd.to_datetime(df['start_time'], format='mixed')
    df['end_time'] = pd.to_datetime(df['end_time'], format='mixed')
    return df

# changes cases into tuples of activites
def traces(df):
    activites_trace = df.sort_values(['case_id', 'start_time']).groupby('case_id')['activity']
    return activites_trace.apply(tuple)

# draw unique case ids
def sample_cases(df, n, seed):
    unique_cases = df['case_id'].drop_duplicates()
    cases = unique_cases.sample(min(n, df['case_id'].nunique()), random_state=seed)
    sampled_cases = df[df['case_id'].isin(cases)]

    return sampled_cases

#mean differences in in trace length
def l_traces(real_df, sim_df, n = 1000, seed = 0):
    rng = np.random.default_rng(seed)
    real_len = traces(real_df).apply(len).to_numpy()
    sim_len = traces(sim_df).apply(len).to_numpy()

    # creates matrix were the distance beween each trace pair (real, simuluated) is created
    cost = np.abs(real_len[:, None] - sim_len[None, :])

    # searches for the smalles sum of entries, such that one entry per row and column is chosen
    rows, cols = linear_sum_assignment(cost)

    return cost[rows, cols].mean()

# percent of simulated cases with an observed variant, percent of reproduced variants, total number of variants 
def variant_coverage(real_traces, sim_traces):
    real_variants = set(real_traces)
    sim_variants = set(sim_traces)

    obs_cases = np.mean([t in real_variants for t in sim_traces]) *100
    variants_reprod = (len(real_variants & sim_variants) / len(real_variants)) * 100
    #distinct_var = len(sim_variants)

    return obs_cases, variants_reprod, len(sim_variants)

# percent of test varaints that are not in the training variants, but simulated by the log
def new_variants_reproduced(real_traces, sim_traces, train_traces):
    new_variants = set(real_traces) - set(train_traces)
    new_variants_reprod = len(new_variants & set(sim_traces)) / len(new_variants) * 100

    return new_variants_reprod

# computes all relevant metrics for a log compared to the test log
def all_metrics(real_df, sim_df, train_df):
    real_traces = traces(real_df)
    sim_traces = traces(sim_df)
    train_traces = traces(train_df)

    clfd = control_flow_log_distance(real_df, IDS,sim_df, IDS)
    ngd = n_gram_distribution_distance(real_df, IDS,sim_df, IDS, n= 3)
    len_traces = l_traces(real_df, sim_df)
    ced = circadian_event_distribution_distance(real_df, IDS,sim_df, IDS, discretize_type=AbsoluteTimestampType.BOTH)
    red = relative_event_distribution_distance(real_df, IDS,sim_df, IDS, discretize_type= AbsoluteTimestampType.BOTH)
    ctd = cycle_time_distribution_distance(real_df, IDS,sim_df, IDS, bin_size=pd.Timedelta(hours= 1))
    obs_cases, variants_reprod, unique_variants = variant_coverage(real_traces, sim_traces)
    new_variants_reprod = new_variants_reproduced(real_traces, sim_traces, train_traces)
    aed = absolute_event_distribution_distance(real_df, IDS,sim_df, IDS, discretize_type=AbsoluteTimestampType.BOTH)
    car = case_arrival_distribution_distance(real_df, IDS,sim_df, IDS)


    return {
        'CFLD': clfd,
        'NGD': ngd,
        'L_Traces': len_traces,
        'CED': ced,
        'RED': red,
        'CTD': ctd,
        'observed cases' : obs_cases,
        'variants reproduced' : variants_reprod,
        'distinct variants' : unique_variants,
        'new variants reproduced' : new_variants_reprod,
        'AED': aed,
        'CAR': car

    }