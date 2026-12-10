'''
PM4Py – A Process Mining Library for Python
Copyright (C) 2026 Process Intelligence Solutions GmbH

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see this software project's root or
visit <https://www.gnu.org/licenses/>.

Website: https://processintelligence.solutions
Contact: info@processintelligence.solutions
'''

#adapted from pm4py 'to_interval'
# 'ate_abort', 'withdraw', 'suspend' are also treated as end events
# 'complete' without 'start' is dropped
# 2nd start is ignored
import pandas as pd
def to_interval_extended(df):
    new_log = []

    for _case_id, trace in df.sort_values('time:timestamp').groupby('case:concept:name', sort=False):
        new_trace = []
        activities_start = {}
        start_seen = set()

        def append_new_event(start_event, event):#, active_seconds, active_since):
            start_timestamp = start_event['time:timestamp']
            timestamp = event['time:timestamp']
            new_event = {}
            for attr in event.index:
                if not attr == 'time:timestamp' and not attr == 'lifecycle:transition':
                    new_event[attr] = event[attr]
            for attr in start_event.index:
                if not attr == 'time:timestamp' and not attr == 'lifecycle:transition':
                    new_event['@@startevent_' + attr] = start_event[attr]
            
            new_event['start_timestamp'] = start_timestamp
            new_event['time:timestamp'] = timestamp
            new_event['@@duration'] = (timestamp - start_timestamp).total_seconds()
            new_event['@@active_duration'] = new_event['@@duration']
            new_trace.append(new_event)
            
        for _, event in trace.iterrows():
            activity = event['concept:name']
            transition = str(event['lifecycle:transition']).lower()
            timestamp = event['time:timestamp']

            if transition == 'start':
                if activity not in activities_start:
                    activities_start[activity] = list()
                start_seen.add(activity)

                if activities_start[activity]:
                    continue

                activities_start[activity].append(event)

            elif transition in ('complete', 'ate_abort', 'withdraw', 'suspend'):
                if activity in activities_start and len(activities_start[activity]) > 0:
                    start_event = activities_start[activity].pop(0)
                    append_new_event(start_event, event)
                elif activity in start_seen or transition != 'complete':
                    pass
                else:
                    append_new_event(event, event)#, 0.0, timestamp)

        new_log.extend(new_trace)
    result = pd.DataFrame(new_log)
    
    return pd.DataFrame(new_log).sort_values('start_timestamp').reset_index(drop=True)


