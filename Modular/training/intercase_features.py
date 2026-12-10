import numpy as np
import pandas as pd
from pm4py.objects.petri_net import semantics


#wip per case
def add_case_wip(df, at, out):
    starts = pd.DatetimeIndex(df.groupby('case:concept:name')['start_timestamp'].min()).sort_values()
    ends = pd.DatetimeIndex(df.groupby('case:concept:name')['time:timestamp'].max()).sort_values()
    start_time = pd.DatetimeIndex(df[at])
    df[out] = starts.searchsorted(start_time, 'right') - ends.searchsorted(start_time, 'right')
    return df

#wip per activity
def add_activity_wip(df, at, out):
    df[out] = 0
    for activity, rows in df.groupby('concept:name'):
        starts = pd.DatetimeIndex(rows['start_timestamp']).sort_values()
        ends = pd.DatetimeIndex(rows['time:timestamp']).sort_values()
        start_time = pd.DatetimeIndex(rows[at])
        df.loc[rows.index, out] = starts.searchsorted(start_time, 'right') - ends.searchsorted(start_time, 'left')
    return df

# how busy a resource was in the last 24 hours
# calculating the difference between the cumulated sum of start and end time gives the active time
def add_resource_utilization(df, at, out):
    df[out] = 0.0
    for resource, rows, in df.groupby('org:resource'):
        start = np.sort(rows['start_timestamp'].astype('int64') / 1e9)
        ends = np.sort(rows['time:timestamp'].astype('int64') / 1e9)
        starts_cumulated = np.concatenate([[0], np.cumsum(start)])
        end_cumulated = np.concatenate([[0], np.cumsum(ends)])

        def busy_at(time):
            n_started = np.searchsorted(start, time, 'right')
            n_ended = np.searchsorted(ends, time, 'right')
            started = (n_started * time - starts_cumulated[n_started])
            ended = (n_ended * time - end_cumulated[n_ended])
            return started - ended

        asked_at = rows[at].astype('int64').to_numpy() / 1e9
        df.loc[rows.index, out] = (busy_at(asked_at) - busy_at(asked_at - (24*60*60))) / (24*60*60)

    return df
# how many activities the resource started in the last 24 hours
def add_resource_activity_count(df, at, out):
    df[out] = 0

    for resource, rows in df.groupby('org:resource'):
        start = pd.DatetimeIndex(rows['start_timestamp']).sort_values()
        asked_at = pd.DatetimeIndex(rows[at])
        df.loc[rows.index, out] = (start.searchsorted(asked_at, 'right') - start.searchsorted(asked_at  - pd.Timedelta(hours=24), 'left'))

    return df
