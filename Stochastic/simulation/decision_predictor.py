import os 
import pickle 
import numpy as np
import pandas as pd
import utility
import json

import random
import pm4py
import sys
import utility

meta = None


def predict_decision(buffer):
    global meta, visible_names
    if meta is None:
        with open(utility.MODELS_DIR + '/decision_mining_meta.pkl', 'rb') as file:
            meta = pickle.load(file)
    
    decision_point = buffer.get_feature("decision_point")
    sorted_tansitions = sorted(meta['decision_points'][decision_point])
    frequencies = meta['branch_frequencies'][decision_point]
    weights = [frequencies.get(t,0) for t in sorted_tansitions]

    if sum(weights) == 0:
        weights = [1.0] * len(sorted_tansitions)

    #if len(trees) == 0:
        #path = utility.MODELS_DIR + '/' + decsion_point + '.pkl'

    return sorted_tansitions.index(random.choices(sorted_tansitions, weights=weights)[0])