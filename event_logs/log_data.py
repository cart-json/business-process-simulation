import os


import pm4py
import pandas as pd

from lifecycle_interval import to_interval_extended

train_test_split = 0.8

#splits cases by starttime; 80/20 training/test split
def data_split(df):
    case_starts = df.groupby('case:concept:name')['start_timestamp'].min().sort_values()
    #case_ends = df.groupby('case:concept:name')['time:timestamp'].max().sort_values()
    
    n_train = int(len(case_starts) *train_test_split)

    train_cases = case_starts.index[:n_train]
    test_cases = case_starts.index[n_train:]

    #is_train = df['case:concept:name'].isin(train_cases)

    train_df = df[df['case:concept:name'].isin(set(train_cases))]
    test_df = df[df['case:concept:name'].isin(set(test_cases))]

    return train_df, test_df


# loads the training log, only_workflow_acts acts as worklow activity filter
# finished_only means that only cases that finish before the split get into the training data
# finished_only = False only for the arrival rase (otherwise the rate sees a drop in the end)
def load_log(log, only_workflow_acts, dropped_case_attr, finished_only= True, path_start = '../event_logs/'):
    log = log.lower()
    xes_path = path_start+ log + '.xes'

    pickle_path_train = path_start + log + '_train.pkl'
    pickle_path_test = path_start + log + '_test.pkl'

    if not os.path.exists(pickle_path_train):
        df = to_interval_extended(pm4py.read_xes(xes_path))
        train_df, test_df = data_split(df)

        train_df.to_pickle(pickle_path_train)
        test_df.to_pickle(pickle_path_test)

    train_df = pd.read_pickle(pickle_path_train)

    if finished_only:
        split_time = pd.read_pickle(pickle_path_test)['start_timestamp'].min()
        case_ends = train_df.groupby('case:concept:name')['time:timestamp'].max().sort_values()
        

        # remove events that start before and end after the split, common practice
        finished = [case for case in case_ends.index if case_ends[case] <= split_time]
        train_df = train_df[train_df['case:concept:name'].isin(set(finished))]

    #filter out non workflow activities
    if only_workflow_acts:
        train_df = train_df[train_df['concept:name'].str.startswith('W_')].copy()

    missing_res = train_df['org:resource'].isna()
    train_df.loc[missing_res, 'org:resource'] = 'Missing_' + train_df.loc[missing_res, 'concept:name']

    train_df = train_df.drop(columns=['case:' + a for a in dropped_case_attr])
    # transform numeric case attribute to numbers
    for col in [c for c in train_df.columns if c.startswith('case:') and c != 'case:concept:name']:
        numbers = pd.to_numeric(train_df[col], errors='coerce')
        if numbers.notna().all():
            train_df[col] = numbers
    return train_df

# loads test log
def load_test_log(log, only_workflow_acts, dropped_case_attr, path_start = '../event_logs/'):
    log = log.lower()

    pickle_path_train = path_start + log + '_train.pkl'
    pickle_path_test = path_start + log + '_test.pkl'

    test_df = pd.read_pickle(pickle_path_test)

    #filter out non workflow activities
    if only_workflow_acts:
        test_df = test_df[test_df['concept:name'].str.startswith('W_')].copy()

    missing_res = test_df['org:resource'].isna()
    test_df.loc[missing_res, 'org:resource'] = 'Missing_' + test_df.loc[missing_res, 'concept:name']

    test_df = test_df.drop(columns=['case:' + a for a in dropped_case_attr])
    # transform numeric case attribute to numbers
    for col in [c for c in test_df.columns if c.startswith('case:') and c != 'case:concept:name']:
        numbers = pd.to_numeric(test_df[col], errors='coerce')
        if numbers.notna().all():
            test_df[col] = numbers
    return test_df