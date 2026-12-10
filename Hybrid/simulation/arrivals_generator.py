#Case arrivals follwing the RIMS simulator with a few adaptations:
# reounding sampled values instead of using the ceiling
# seeding for comparability
# small calibration: phrophet can predict negative values, then 0 has to be used instead
    # this increases the number of arrivals compared to the actual rate. 
    # the difference between those rates is determined added as a corrective rate to the prediction
import pickle
import os
from prophet import Prophet
from prophet.serialize import model_to_json, model_from_json
from datetime import datetime, timedelta
from numpy.random import triangular as triang
import numpy as np
import pandas as pd
import utility
import json


#model_path = utility.MODELS_DIR + '/arrival_model.pkl'
#metadata_file = utility.MODELS_DIR + '/params.json'

model = None
calibration = None
start_time = None
arrivals = [] 



def load_model ():
    global model
    if not model:
        with open(utility.MODELS_DIR + '/arrival_model.pkl', 'rb') as fin:
            model = pickle.load(fin)  # Load model
    return model


def rand_value(x):
    raw_val = triang(x.yhat_lower, x.yhat, x.yhat_upper, size=1)
    raw_val = raw_val[0] if raw_val[0] > 0 else 0
    return raw_val

# determines calitbrate rate: (expected total)/(samplers total)
def get_calibration():
    global calibration

    if calibration is None:
        # how many cases prophet forcasts
        prophet = load_model()
        forecast = prophet.predict(prophet.history[['ds']])
        expected_total = forecast.yhat.sum()

        sampled_totals = []
        for n in range(8):
            drawn = forecast.apply(rand_value, axis = 1)
            sampled_totals.append(np.round(drawn).sum())
        samplers_total = np.mean(sampled_totals)
        calibration = expected_total/samplers_total
    #print(calibration)
    return calibration


def generate_arrivals(num_instances, start_time):
    m = load_model()  # Load model
    window_start = pd.Timestamp(start_time).ceil('h')
    
    gen = list()
    n_gen_inst = 0

    while n_gen_inst < num_instances:
        future = pd.date_range(start=window_start, end=(window_start + timedelta(days=30)), freq='h').to_frame(name='ds', index=False)
        future['floor'] = 0
        forecast = m.predict(future)


        forecast['gen'] = forecast.apply(rand_value, axis=1) * get_calibration()
        forecast['gen_round'] = np.round(forecast['gen'])
        n_gen_inst += np.sum(forecast['gen_round'])
        gen.append(forecast[forecast.gen_round > 0][['ds', 'gen_round']])
        window_start = forecast.ds.max()  + timedelta(hours=1)

    gen = pd.concat(gen, axis=0, ignore_index=True)

    def pp(start, n):
        start_u = int(start.value // 10 ** 9)
        end_u = int((start + timedelta(hours=1)).value // 10 ** 9)
        return pd.to_datetime(np.random.randint(start_u, end_u, int(n)), unit='s').to_frame(name='timestamp')

    gen_cases = list()
    for row in gen.itertuples(index=False):
        gen_cases.append(pp(row.ds, row.gen_round))
    times = pd.concat(gen_cases, axis=0, ignore_index=True)
    times = times.sort_values('timestamp').iloc[:num_instances]
    #print(times)
    #times['caseid'] = times.index + 1
    #times['caseid'] = times['caseid'].astype(str)
    #times['caseid'] = 'Case' + times['caseid']
    #print(times)

    return list(times['timestamp'])



def reset(num_instances):
    global start_time, arrivals
    with open(utility.MODELS_DIR + '/params.json') as file:
        start_time = datetime.strptime(json.load(file)['start_timestamp'], "%Y-%m-%d %H:%M:%S")
    arrivals = generate_arrivals(num_instances, start_time)

# get the time difference between the previous (or start) and the new arrival
def predict_next_arrival(previous):
    if not previous:
        previous = start_time
    time_diff = (arrivals.pop(0) - previous).total_seconds()

    if time_diff < 0:
        return 0
    
    return time_diff