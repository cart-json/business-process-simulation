import pandas as pd

#to do: GENERALIZE so it works for other logs
GOAL2NUMBER = {'Other, see explanation': 0,
         'Home improvement': 1,
         'Car': 2,
         'Existing loan takeover': 3,
         'Not speficied': 4,
         'Unknown': 5,
         'Caravan / Camper': 6,
         'Extra spending limit': 7,
         'Motorcycle': 8,
         'Boat': 9,
         'Remaining debt home': 10,
         'Business goal': 11,
         'Tax payments': 12,
         'Debt restructuring': 13}

APPLICATION_TYPE2NUMBER = {'New credit': 0, 'Limit raise': 1}


def extract_event_from_trace(trace, activity):
    i = len(trace)-1
    while i >= 0:
        if trace[i]['concept:name'] == activity:
            return trace[i]
        else:
            i -= 1
    return None


# adaption of the extract_enriched_alignment function for replay and finding the queue
def extract_enriched_alignment_with_times(original_trace, alignment_result):
    new_trace = []
    event_index = 0
    for e in alignment_result['alignment']:
        if e[1][0] == '>>' and  e[0][1] != '>>':
            #model move
            event = (e[0][1], 'invisible', None, None)
            new_trace.append(event)
        elif e[0][1] == '>>':
            #pure log move
            event_index += 1
        else:
            #sync move
            event_original = original_trace[event_index]
            event_index += 1
            resource = event_original['org:resource'] if 'org:resource' in event_original else 'Role 0'
            event = (e[0][1], resource, event_original['start_timestamp'], event_original['time:timestamp'])
            new_trace.append(event)
    return new_trace


def create_prefix(traces, transitions):
    prefix_traces = {key: [] for key in transitions}
    for trace in traces:
        prefix = []
        for e in trace:
            if e[0] in transitions:
                prefix_traces[e[0]].append(prefix.copy())
            prefix.append(e)
    return prefix_traces


def find_max_length(prefix_traces):
    maximum = []
    for key in prefix_traces:
        list_len = [len(i) for i in prefix_traces[key]]
        maximum.append(max(list_len) if len(list_len) > 0 else 0)
    return max(maximum)


def trace_filter_decision_point(aligned_log, list_transitions):
    # keep traces that contain one of the transitions
    targets = set(list_transitions)
    trace_filter = []
    for trace in aligned_log:
        if any(event[0] in targets for event in trace):
            trace_filter.append(trace.copy())
    return trace_filter


### from RIMS decision_mining_last_payload
def latest_payload_encoding(prefix_traces, attrib, activity2n, max_lenght, attribute_encoders, type=None):
    # prefix_traces, last_resource, last_time, amount
    # 'role', 'start_timestamp', 'end_timestamp', 'st_wip', 'st_task_wip', 'queue', 'rp_oc'
    columns = ['e_' + str(i) for i in range(1, max_lenght + 1)]
    other_feature = ['last_resource', 'last_time', 'last_wip', 'last_task_wip', 'last_queue', 'last_rp_oc', 'loop_count']
    names = [name for name in activity2n if name != 'PAD']
    prev_feature = ['prev_' + name for name in names]
    columns += other_feature + prev_feature + [a for a in attrib] + ['label']
    traces = []
    for key in prefix_traces:
        for trace in prefix_traces[key]:
            #print(trace)
            encoding_trace = [activity2n[e[0]] for e in trace]
            if len(trace) < max_lenght:
                encoding_trace = encoding_trace + ([activity2n['PAD']] * (max_lenght - len(trace)))
            length = len(trace) - 1
            flag = True
            while length >= 0 and flag:
                if trace[length][1] != 'invisible':
                    time = int(trace[length][3].timestamp())
                    last_real_name = trace[length][0]
                    loop_count = sum(1 for e in trace if e[1] != 'invisible' and e[0] == last_real_name)
                    if type == 'test':
                        #[self.last_role, time, resource_trace.count + dict_mean['wip'], resource_task.count+ dict_mean[trans.label], queue + dict_mean[resource.get_name()+'_queue']
                        res = trace[length][1]
                        encoding_trace += [res, time] + [trace[length][4] + dict_mean['wip'], trace[length][5],  trace[length][6] + dict_mean['queue']] + [loop_count]
                    else:
                        encoding_trace += [trace[length][1], time] + trace[length][4:-len(attrib)] + [loop_count] #logs without attribute # + trace[length][4:-1] log with attrib
                    flag = False
                length -= 1
            if len(encoding_trace) == max_lenght:
                encoding_trace += [0]*(len(other_feature))

            real = [e[0] for e in trace if e[1] != 'invisible']
            encoding_trace += [int(len(real) > 0 and name == real[-1]) for name in names]
            case_attributes = trace[0][len(trace[0]) - len(attrib):]

            # add case attributes dynamically:
            for index, attribute in enumerate(attrib):
                if attribute in attribute_encoders:
                    encoding_trace += [attribute_encoders[attribute][case_attributes[index]]]
                else:
                    encoding_trace += [case_attributes[index]]

            #for i, a in enumerate(attrib):
            #    if a == 'ApplicationType':
            #        encoding_trace += [APPLICATION_TYPE2NUMBER[case_attributes[i]]]
            #    elif a == 'LoanGoal':
            #        encoding_trace += [GOAL2NUMBER[case_attributes[i]]]
            #    else:
            #        encoding_trace += [case_attributes[i]]
            #        #encoding_trace += [trace[0][i + 7]] #per SynLoan

            encoding_trace = encoding_trace + [key]
            traces.append(encoding_trace)

    df = pd.DataFrame(traces, columns=columns)
    return df


def extract_enriched_alignment_last(original_trace, aligned_log, attrib):
    # adaption: original always only checked the last occurence of the activity, leading to false alignements
    # this method tracs the k occurences of the activity
    
    #lookup for occurences:
    occurence = {}
    for event in original_trace:
        name = event['concept:name']
        if name not in occurence:
            occurence[name] = []
        occurence[name].append(event)

    new_trace = []
    for trace in aligned_log:
        seen = {}
        for e in trace['alignment']:
            if e[0][0] != '>>':
                k = seen.get(e[1][0], 0)
                seen[e[1][0]] = k + 1
            if e[0][1] != '>>':
                if e[1][0] != '>>':
                    event_original = occurence[e[1][0]][k]
                    event = [e[0][1], event_original['role'].split()[-1], event_original['start_timestamp'],
                             event_original['end_timestamp'], event_original['st_wip'], event_original['st_task_wip'],
                             event_original['queue'], event_original['rp_oc']]
                else:
                    event = [e[0][1], 'invisible']
                for a in attrib:
                    event.append(original_trace[0][a])
                new_trace.append(event)
    return new_trace

def case_attr_vector(case_attr, spec):
    vector = []
    for name, categories in spec['nominal'].items():
        one_hot = [0.0] * len(categories)
        index = categories.get(case_attr.get(name))
        one_hot[index] = 1.0
        vector += one_hot

    for name, max_abs in spec['numeric'].items():
        vector.append(float(case_attr.get(name, 0.0)) / max_abs)

    return vector

def time_of_day(timestamp):
    daytime = timestamp.time()
    daytime = daytime.second + daytime.minute * 60 + daytime.hour * 3600
    return daytime / 86400