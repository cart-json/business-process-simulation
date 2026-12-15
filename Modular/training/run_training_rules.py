# Logic loss from Mezini et al. (2026), https://doi.org/10.1016/j.is.2026.102762
import os
import sys
import pm4py
from datetime import datetime
import pickle

import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
import torch
from run_training import run_training, prepare_data, search, load_log, IGNORE, DEVICE, EOS
from declare_model import DeclareConstraint
from dfa import SymbolicDFA

# weight for normal loss, best value based on the paper
alpha = 0.25


# adapted from https://github.com/axelmezini/nesy-suffix-prediction-dfa/blob/main/src/loss/local_loss.py                   
class LocalLogicLoss(nn.Module):
    """
    Instead of rolling out full sequences, it only checks, at each ground-truth step, whether
    taking each possible next action would lead into a DFA-rejecting state,
    then combines a cross-entropy term (masking out steps whose true target
    itself leads to rejection) with a penalty on how much probability mass
    the model places on rejecting actions at each step. Alpha weights the
    tradeoff between the two terms.
    """
    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, predictions, targets, reject_mask):
        not_padded = targets != IGNORE
        predictions = predictions[not_padded]
        targets = targets[not_padded]
        reject_mask = reject_mask[not_padded]

        probs = F.softmax(predictions, dim=-1)
        
        target_will_reject = torch.gather(reject_mask, 1, targets.unsqueeze(-1)).squeeze(-1)  # (batch, seq_len)
        state_importance = (target_will_reject == 0).float()  # 1.0 when valid, 0.0 when rejecting

        ce_loss_per_step = F.cross_entropy(
            predictions, targets, reduction='none'
        )
        weighted_ce_loss = (ce_loss_per_step * state_importance).sum() / (state_importance.sum() + 1e-6)

        # Penalize probability mass the model assigns to any action that
        # would lead to a rejecting state, regardless of the ground truth
        invalid_mass = (probs * reject_mask.float()).sum(dim=-1)
        step_penalty = -torch.log(1.0 - invalid_mass + 1e-6).mean()

        return self.alpha * weighted_ce_loss + (1 - self.alpha) * step_penalty     


# maps rules types to pm4pymethods
templates = {
    'existence': 'Existence',
    'responded_existence': 'Responded Existence',
    'response': 'Response',
    'altresponse': 'Alternate Response',
    'chainresponse': 'Chain Response',
    'precedence': 'Precedence',
    'altprecedence': 'Alternate Precedence',
    'chainprecedence': 'Chain Precedence',
    'noncoexistence': 'Not Co-Existence',
    'coexistence': 'Co-Existence'

}
# get rules based on threshold
def discover_rules(df_logs, activity2idx, threshold):
    declare_model = pm4py.discover_declare(df_logs, allowed_templates= set(templates), min_support_ratio= 0.1, min_confidence_ratio=threshold)

    rules = []
    for template in templates:
        declare_rules =  declare_model.get(template, {})
        for activities in declare_rules:
            if template == 'existence':
                activities = (activities, activities)
            rules.append((template, activity2idx[activities[0]], activity2idx[activities[1]]))
    return rules
 
# one automaton per rule type, 'a' and 'b' stand for the 2 respective activities
# uses parts from https://github.com/axelmezini/nesy-suffix-prediction-dfa/blob/main/src/runner.py
def create_dfas(folder):
    dfas = {}
    for template, name in templates.items():
        formula = DeclareConstraint(name, 'a', 'b').to_ltl()
        symbolic_dfa = SymbolicDFA(['a_a', 'a_b', 'a_other'], Path(folder))
        symbolic_dfa.build_from_formula(formula)
        dfas[template] = symbolic_dfa.to_deep_dfa(DEVICE)
    return dfas

def create_dfas_mask(rules, dfas, act_next, vocab_size):
    reject_mask = torch.zeros(*act_next.shape, vocab_size, dtype=torch.bool, device = DEVICE)

    for template, a,b in rules:
        dfa = dfas[template]

        # defining label for the rule: EOS = 3, b = 1, a = 0, others = 2
        labels = torch.full((vocab_size,), 2, device= DEVICE)
        labels[EOS] = 3
        labels[b] = 1
        labels[a] = 0

        states = dfa.unroll(F.one_hot(labels[act_next], 4).float())
        start = torch.zeros_like(states[:, :1])
        start[..., 0] = 1.0
        states = torch.cat([start, states[:, : -1]], dim = 1)

        breas_rule = dfa.next_states_rejecting(states)[..., labels]

        reject_mask =  reject_mask | breas_rule

    return reject_mask.float().cpu()


# retrains controll flow transformer, with rules creating additional loss
def run_training_rules(log, only_workflow_acts, dropped_case_attr, threshold):
    models_directory = 'models/' + log.lower() + ('_w' if only_workflow_acts else '')
    os.makedirs(models_directory, exist_ok=True)


    if not os.path.exists(models_directory + '/params.json'):
        run_training(log, only_workflow_acts, dropped_case_attr)
    else:
        print('Trained Modular exists already. Only controll flow model with rule loss are trained.')


    train_loader, val_loader, metadata = prepare_data(log, only_workflow_acts, dropped_case_attr)
    sizes = (metadata['VOCAB_SIZE'], metadata['ROLE_VOCAB_SIZE'], metadata['RESOURCE_VOCAB_SIZE'])

    df_logs = load_log(log, only_workflow_acts, dropped_case_attr)
    df_logs = df_logs.sort_values(['case:concept:name', 'start_timestamp'])

    rules = discover_rules(df_logs, metadata['activity2idx'], threshold)
    print(datetime.now().strftime('%H:%M:%S'), len(rules), ' rules found')
    
    dfas = create_dfas(models_directory)

    for loader in (train_loader, val_loader):
        next_act = pad_sequence([case['act_next'] for case in loader.dataset], batch_first = True, padding_value = EOS).to(DEVICE)
        masks = create_dfas_mask(rules, dfas, next_act, sizes[0])
        for case, mask in zip(loader.dataset, masks):
            case['cont_shifted'] = torch.cat([case['cont_shifted'], mask[:len(case['act_next'])]], dim = -1)

    logic_loss = LocalLogicLoss(alpha)
    # cross entropy; 
    def rules_loss(model, batch):
        cont_shifted = batch['cont_shifted'][..., :-sizes[0]]
        mask = batch['cont_shifted'][..., -sizes[0]:]
        logits =  model(batch['act_shifted'], batch['role_shifted'], batch['res_shifted'], cont_shifted)

        if not model.training:
            return F.cross_entropy(logits.flatten(0, 1), batch['act_next'].flatten(), ignore_index = IGNORE)

        return logic_loss(logits, batch['act_next'], mask)
    
    model, params = search('control flow', len(metadata['CONT_COLS']), sizes, rules_loss, train_loader, val_loader)
    
    torch.save(model.state_dict(), models_directory + '/control_flow_model_rules.pt')

    with open(models_directory + '/rules.pkl', 'wb') as file:
        pickle.dump(params, file)
    print(datetime.now().strftime('%H:%M:%S'), 'rules model saved')


