import os 
import pickle 
import numpy as np
import tensorflow as tf
import utility
import waiting_time_predictor as wtp

from RIMS_FUNCTIONS import case_attr_vector as encode_case_attrs, time_of_day


#neural network model and metadata
model = None
meta = None
#list of last events and waiting and processing time of previous event
history = {}


#hold the prediction function for speeding up
predict_fn = None

def case_attr_vector(buffer):
    return encode_case_attrs(buffer.get_feature("attribute_case"), wtp.load_scalers()['case_attrs'])

def load():
    global model, meta, predict_fn
    if model is None:
        base = utility.MODELS_DIR +'/'
        with open(base + 'lstm_metadata.pkl', 'rb') as f:
            meta = pickle.load(f)
        model = tf.keras.models.load_model(base +'ptm_model.h5', compile=False)

        n_window = meta['N_WINDOW_PROC'];
        n_features = meta['N_FEATURES_PROC']

        #tf.function speeds up the sampling during runtime
        @tf.function(input_signature =[
            tf.TensorSpec(shape=[1, n_window], dtype=tf.int32),
            tf.TensorSpec(shape=[1,n_window, n_features], dtype=tf.float32)
        ])
        def fast_predict(ac_input, features):
            return model({'ac_input': ac_input, 'features':features}, training = False)

        predict_fn = fast_predict
    return model, meta

def predict_processing_time(buffer):
    model, meta = load();
    n_window = meta['N_WINDOW_PROC']
    n_features = meta['N_FEATURES_PROC']
    pad_index = meta['PAD_INDEX']
    act_index_map = meta['act_index_map']

    case_id = buffer.get_feature("case_id")
    activity = buffer.get_feature("activity")
    start_time = buffer.get_feature("start_time")
    wip_start = buffer.get_feature("wip_start")
    wip_activity = buffer.get_feature("wip_activity")
    queue = buffer.get_feature("queue")
    ro_total = list(buffer.get_feature("ro_total"))

    dow = [0.0] *  7
    dow[start_time.weekday()] = 1.0

    scalers = wtp.load_scalers()
    proc_time, wait_time = scalers['target'].transform([[wtp.last_proc.get(case_id, 0.0), wtp.last_wait_for_proc.get(case_id, 0.0)]])[0]
    wip_pair = scalers['inter'].transform([[wip_start, wip_activity]])[0]
    daytime = time_of_day(start_time)
    
    features = (dow + [proc_time, wait_time] + list(wip_pair) + [daytime] + ro_total + case_attr_vector(buffer))

    # build feat and act window based on case history
    if case_id not in history:
        history[case_id] = []
    hist = history[case_id]
    act_index = act_index_map[activity]
    window_acts = [h[0] for h in hist[-(n_window - 1):]] + [act_index]
    window_feats = [h[1] for h in hist[-(n_window - 1):]] + [features]
    pad_len = n_window - len(window_acts)

    X_act = np.array([[pad_index] * pad_len + window_acts], dtype=np.int32)
    X_feat = np.array([[[0] * n_features] * pad_len + window_feats], dtype=np.float32)

    if activity in meta['ZERO_DURATION']:
        proc_seconds = 0
    else:
        pred_scaled = predict_fn(X_act, X_feat).numpy()
        # scaler is made for a pair of proc and wait time. a 0-dummy is added for proc times.
        #pair = np.concatenate((np.zeros((1,1)), pred_scaled.reshape(1,1)), axis=1)
        pair = np.concatenate((pred_scaled.reshape(1,1), np.zeros((1,1))), axis=1)
        # clipping at 0, time cant be negative
        proc_seconds = max(0, float(wtp.load_scalers()['target'].inverse_transform(pair)[0][0])) 

    hist.append((act_index, features))

    wtp.last_proc[case_id] = proc_seconds

    return proc_seconds   


