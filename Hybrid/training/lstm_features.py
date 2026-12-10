import numpy as np
from sklearn.preprocessing import MaxAbsScaler

from RIMS_FUNCTIONS import case_attr_vector, time_of_day #,GOAL2NUMBER, APPLICATION_TYPE2NUMBER

# creates one-hot attr vector for
# creates featrue-scalers for the feature extraction
#squeezes values between 0 and 1
def fit_rims_scalers(df_logs, train_mask, attribute_encoders, numeric_attributes):
    train = df_logs[train_mask]
    target = MaxAbsScaler().fit(np.column_stack([train['proccess_seconds'], train['waiting_seconds']]))
    inter = MaxAbsScaler().fit(np.column_stack([train['st_wip'],train['st_task_wip']]))
    end_inter = MaxAbsScaler().fit(np.column_stack([train['st_wip'], train['queue']]))
    case_attrs = {'nominal': attribute_encoders,
                  'numeric': {attr: float(train[attr].abs().max()) or 1.0 for attr in numeric_attributes}}
    return {'target': target, 'inter': inter, 'end_inter': end_inter, 'case_attrs': case_attrs}


def scaled_prev(scalers, proc_prev, wait_prev):
    return scalers['target'].transform([[proc_prev, wait_prev]])[0]


#waiting tim LSTM features
def extract_features_wait(row, scalers):
    dow = [0.0] * 7
    dow[row['request_time'].dayofweek] = 1.0
    proc_t, wait_t = scaled_prev(scalers, row['proccess_seconds_next'], row['waiting_seconds_next'])
    wip = scalers['end_inter'].transform([[row['wip_at_request'], row['queue']]])[0]
    daytime = time_of_day(row['request_time'])
    return (dow + [proc_t, wait_t] + list(wip)+ [daytime] + row['rp_oc_at_request'] + case_attr_vector(row, scalers['case_attrs']))

#prcessing tim LSTM features
def extract_features_process(row, scalers):
    dow = [0.0] * 7
    dow[row['start_timestamp'].dayofweek] = 1.0
    proc_t, wait_t = scaled_prev(scalers, row['proccess_seconds_next'], row['waiting_seconds_next'])
    wip = scalers['inter'].transform([[row['st_wip'], row['st_task_wip']]])[0]
    daytime = time_of_day(row['start_timestamp'])
    return (dow + [proc_t, wait_t] + list(wip) + [daytime] + row['rp_oc'] + case_attr_vector(row, scalers['case_attrs']))

# prepares windows for LSTM Training
def build_lstm_dataset(df_logs, act_index_map, pad_index, attribute_encoders, numeric_attributes, n_window=10):
    ## random train-val split
    case_ids = df_logs['case:concept:name'].unique()
    rng = np.random.default_rng(42)
    rng.shuffle(case_ids)
    train_cases = set(case_ids[:int(len(case_ids) * 0.8)])
    row_train_mask = df_logs['case:concept:name'].isin(train_cases).to_numpy()
    scalers = fit_rims_scalers(df_logs, row_train_mask, attribute_encoders, numeric_attributes)

    n_features_wait = len(extract_features_wait(df_logs.iloc[0], scalers))
    n_features_proc = len(extract_features_process(df_logs.iloc[0], scalers))

    X_act = []
    X_feat_wait = []
    X_feat_proc = []
    y_wait = []
    y_proc = []
    sample_case = []

    n_cases = df_logs['case:concept:name'].nunique()
    for case_id, case_df in df_logs.groupby('case:concept:name', sort=False):
        act_hist = []
        feat_hist_wait = []
        feat_hist_proc = []

        for index, row in case_df.iterrows():
            act_hist.append(row['concept:name'])
            feat_hist_wait.append(extract_features_wait(row, scalers))
            feat_hist_proc.append(extract_features_process(row, scalers))

            window_acts = act_hist[-n_window:]
            window_feats = feat_hist_wait[-n_window:]
            window_feats_proc = feat_hist_proc[-n_window:]
            pad_len = n_window - len(window_acts)

            X_act.append([pad_index] * pad_len + [act_index_map[act] for act in window_acts])
            X_feat_wait.append([[0.0] * n_features_wait] * pad_len + window_feats)
            X_feat_proc.append([[0.0] * n_features_proc] * pad_len + window_feats_proc)
            y_wait.append(row['waiting_seconds'])
            y_proc.append(row['proccess_seconds'])
            sample_case.append(case_id)

    X_act = np.array(X_act, dtype=np.int32)
    X_feat_wait = np.array(X_feat_wait, dtype=np.float32)
    X_feat_proc = np.array(X_feat_proc, dtype=np.float32)
    y_wait = np.array(y_wait)
    y_proc = np.array(y_proc)
    sample_case = np.array(sample_case)
    train_mask = np.isin(sample_case, list(train_cases))

    paired_scaled = scalers['target'].transform(np.column_stack([y_proc, y_wait]))
    y_proc_scaled, y_wait_scaled = paired_scaled[:, 0], paired_scaled[:, 1]
    proc_scaler = wait_scaler = scalers['target']

    return {
        'X_act': X_act, 'X_feat': X_feat_wait, 'X_feat_proc': X_feat_proc,
        'y_wait': y_wait, 'y_proc': y_proc,
        'y_wait_scaled': y_wait_scaled, 'y_proc_scaled': y_proc_scaled,
        'wait_scaler': wait_scaler, 'proc_scaler': proc_scaler,
        'scalers': scalers,
        'train_mask': train_mask,
        'n_features_wait': n_features_wait, 'n_features_proc': n_features_proc,
    }