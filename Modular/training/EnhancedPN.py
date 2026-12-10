# adapted from https://github.com/Julian-Theis/PyDREAM/blob/experimental/exp_reachability-based-masking/pydream/EnhancedPN.py
# 
# 
from copy import copy
from functools import cache

import pm4py
import torch

from pm4py.algo.conformance.tokenreplay.variants.token_replay import *
from pm4py.objects.petri_net import semantics
from pm4py.objects.petri_net.utils import petri_utils

EOS = 2


class EnhancedPN:

    def __init__(self, models_directory, metadata):
        """
        Creates a new instance of an enhanced petri net
        :param net: petri net loaded from pm4py
        :param initial_marking: initial marking from pm4py
        :param decay_function_file: default=None, path to existing decay function file for the petri net
        """

        #the model found by Stochastic is used
        self.net, self.initial_marking, fm = pm4py.read_pnml('../Stochastic/' + models_directory + '/process_net.pnml')


        #adding EOS as last transition to the net
        end = petri_utils.add_transition(self.net, name='EOS', label='EOS')
        petri_utils.add_arc_from_to(list(fm)[0], end, self.net)
        
        self.activity2idx = {**metadata['activity2idx'], 'EOS': EOS}
        self.idx2activity = {i: a for a, i in self.activity2idx.items()}
        self.vocab_size = metadata['VOCAB_SIZE']

        self.MAX_REC_DEPTH = 50
        self.trans_map = {}
        for t in self.net.transitions:
            # skippinf silent transitions
            if t.label is not None:
                self.trans_map[t.label] = t

        self.places_shortest_path_by_hidden = petri_utils.get_places_shortest_path_by_hidden(self.net, self.MAX_REC_DEPTH)

    @cache
    def explore_reachability_graph(self, marking):
        reached =  []

        ### EXPLORE PATHS OF CURRENT STATE HERE
        for potential in self.trans_map.keys():
            new_marking = marking
            toi = self.trans_map[potential]
            """ If Transition of interest is not enabled yet, then go through hidden"""
            if not semantics.is_enabled(toi, self.net, new_marking):
                _, _, act_trans, _ = apply_hidden_trans(toi, self.net, copy(new_marking),
                                                        self.places_shortest_path_by_hidden, [], 0, set(),
                                                        [copy(new_marking)], False)
                for act_tran in act_trans:
                    new_marking = semantics.execute(act_tran, self.net, new_marking)
            """ Fire transition of interest """
            if semantics.is_enabled(toi, self.net, new_marking):
                reached.append(potential)

        return reached
                

    @cache
    def decay_replay(self, marking, activity):
        toi = self.trans_map[activity]
        """ If Transition of interest is not enabled yet, then go through hidden"""
        if not semantics.is_enabled(toi, self.net, marking):
            _, _, act_trans, _ = apply_hidden_trans(toi, self.net, copy(marking),
                                                    self.places_shortest_path_by_hidden, [], 0, set(),
                                                    [copy(marking)], False)
            for act_tran in act_trans:
                marking = semantics.execute(act_tran, self.net, marking)
                
        if not semantics.is_enabled(toi, self.net, marking):
            marking = copy(marking)
            for arc in toi.in_arcs:
                if arc.source not in marking:
                    marking[arc.source] += 1
        return semantics.execute(toi, self.net, marking)


    def create_masks(self, trace):
        masks = torch.zeros(len(trace), self.vocab_size)
        marking = self.initial_marking
        for i, event in enumerate(trace):
            
            if event in self.idx2activity:
                marking = self.decay_replay(marking, self.idx2activity[event])
            for activity in self.explore_reachability_graph(marking):
                masks[i, self.activity2idx[activity]] = 1
        return masks