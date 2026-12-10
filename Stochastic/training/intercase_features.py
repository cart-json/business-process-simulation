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
def add_activity_wip(df):
    df['st_task_wip'] = 0
    for activity, rows in df.groupby('concept:name'):
        starts = pd.DatetimeIndex(rows['start_timestamp']).sort_values()
        ends = pd.DatetimeIndex(rows['time:timestamp']).sort_values()
        start_time = pd.DatetimeIndex(rows['start_timestamp'])
        df.loc[rows.index, 'st_task_wip'] = starts.searchsorted(start_time, 'right') - ends.searchsorted(start_time, 'left')
    return df

#queue per role
# how many activites have requested a resource 
def add_queue(df):
    df['queue'] = 0
    for role, rows in df.groupby('role'):
        requested = pd.DatetimeIndex(rows['request_time']).sort_values()
        starts = pd.DatetimeIndex(rows['start_timestamp']).sort_values()
        start_time = pd.DatetimeIndex(rows['request_time'])
        df.loc[rows.index, 'queue'] = requested.searchsorted(start_time, 'right') - starts.searchsorted(start_time, 'right')
    return df

def add_role_occupancy(df, resourceModel, at, out):
    role_of_res = {}
    members_per_role = []
    for role, profile in enumerate(resourceModel.resource_profiles):
        for person in profile.resources:
            role_of_res[person.name] = role
        members_per_role.append(len(profile.resources))

    start_time = pd.DatetimeIndex(df[at])
    busy_members = np.zeros((len(df), len(resourceModel.resource_profiles)))

    for res, rows in df.groupby('org:resource'):
        if res not in role_of_res:
            continue 
        starts = pd.DatetimeIndex(rows['start_timestamp']).sort_values()
        ends = pd.DatetimeIndex(rows['time:timestamp']).sort_values()
        started = starts.searchsorted(start_time, 'right')
        finished = ends.searchsorted(start_time, 'right')
        is_busy = (started - finished) > 0
        busy_members[:, role_of_res[res]] += is_busy

    df[out] = (busy_members / np.array(members_per_role)).tolist()
    return df

def compute_request_times(net, im, event_log, aligned_log_queue, df_logs):
    # compute when event got enabled
    transition_by_name = {trans.name: trans for trans in net.transitions}
    case_starts = df_logs.groupby('case:concept:name')['start_timestamp'].min()
    rows = []

    for index, case in enumerate(event_log):
        aligned_events = aligned_log_queue[index]
        case_id = case.attributes['concept:name']
        case_start = case_starts[case_id]
        marking = im
        token_ready_at = {}   

        for transition_name, resource, start_ts, end_ts in aligned_events:
            transition = transition_by_name[transition_name]

            token_times = [token_ready_at.get(arc.source) for arc in transition.in_arcs]
            token_times = [t for t in token_times if t is not None]
            request_time = max(token_times) if token_times else case_start

            if start_ts is not None:
                rows.append({'case:concept:name': case_id, 'start_timestamp': start_ts,
                             'time:timestamp': end_ts, 'request_time': request_time})

            marking = semantics.execute(transition, net, marking)
            produced_at = end_ts if end_ts is not None else request_time
            for arc in transition.out_arcs:
                token_ready_at[arc.target] = produced_at

    request_df = pd.DataFrame(rows)
    for col in ('start_timestamp', 'time:timestamp'):
        request_df[col] = pd.to_datetime(request_df[col], utc=True)
    #events with no definde request time, get the time where the previous event started
    # or where the case started if there is no previous event
    events = df_logs[['case:concept:name', 'start_timestamp', 'time:timestamp' ]].sort_values(['case:concept:name', 'start_timestamp'])
    events['prev_end'] = (events.groupby('case:concept:name')['time:timestamp'].shift(1).fillna(events['case:concept:name'].map(case_starts)))
    request_df = events.merge(request_df, on= ['case:concept:name', 'start_timestamp', 'time:timestamp' ], how='left')
    request_df['request_time'] = request_df['request_time'].fillna(request_df['prev_end'])
    return request_df.drop(columns= 'prev_end')

