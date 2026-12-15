#DIFF-ERO loss from De Smedt et al. (2026), https://arxiv.org/abs/2606.14283
import os
import sys
import pm4py
from datetime import datetime
import pickle

import torch.nn as nn
import torch
from run_training import run_training, prepare_data, search, IGNORE, DEVICE

# best weight for conformance loss
mix_lambda = 0.5
                  
# from https://github.com/JohannesDeSmedt/differentiable-er/blob/main/preprocessing.py
def sequences_to_sdfa_tensor(sequences, num_symbols, pad_token=0, eps=1e-9):
    transition_counts = torch.zeros((num_symbols, num_symbols), dtype=torch.float32)

    for seq in sequences:
        seq = list(seq)
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            if a != pad_token and b != pad_token:
                transition_counts[a - 1, b - 1] += 1.0  # Shift by 1 if pad_token=0

    # de rho-dans
    row_sums = transition_counts.sum(dim=1, keepdim=True) + eps
    sdfa_tensor = transition_counts / row_sums

    # nodig?
    sdfa_tensor[row_sums.squeeze(1) == eps] = 0.0

    return sdfa_tensor      

# from https://github.com/JohannesDeSmedt/differentiable-er/blob/main/model_help.py
def entropic_relevance_diff_loss(sdfa_pred, sdfa_target, eps=1e-9):
    B, S, _ = sdfa_pred.shape

    s = sdfa_pred.clamp(min=eps, max=1 - eps)
    L_A = s / (s.sum(dim=-1, keepdim=True) + eps)

    rho = sdfa_target
    fallback_bits = -torch.log2(rho.clamp(min=eps))

    s_no_pad = s[:, 1:, 1:]         # remove first row & column (padding)
    L_A_no_pad = L_A[:, 1:, 1:]  
    # fallback_bits_no_pad = fallback_bits[:, 1:, 1:]
    min_dim = min(s_no_pad.size(1), fallback_bits.size(1))
    s_no_pad = s_no_pad[:, :min_dim, :min_dim]
    L_A_no_pad = L_A_no_pad[:, :min_dim, :min_dim]
    # fallback_bits = fallback_bits[:, :min_dim, :min_dim]

    # cost_bits = s_no_pad * (-torch.log2(L_A_no_pad)) + (1 - s_no_pad) * fallback_bits
    try:
        cost_bits = s * (-torch.log2(L_A)) + (1 - s) * fallback_bits
    except:
        print('sdfa_pred shape:', sdfa_pred.shape)
        print('sdfa_target shape:', sdfa_target.shape)
        print('s shape:', s.shape)
        print('L_A shape:', L_A.shape)
        print('rho shape:', rho.shape)
        print('fallback_bits shape:', fallback_bits.shape)


    # cost_bits = s_no_pad * (-torch.log2(L_A_no_pad)) + (1 - s_no_pad) * fallback_bits_no_pad
    avg_cost_bits = torch.mean(cost_bits.view(B, -1), dim=1)  # per batch

    rho_flat = L_A.view(B, -1).clamp(min=eps)
    entropy = -torch.sum(rho_flat * torch.log2(rho_flat), dim=1)

    rel = entropy + avg_cost_bits
    return rel.mean()


# retrains controll flow transformer, with conformace loss
def run_training_conformance(log, only_workflow_acts, dropped_case_attr, N):
    models_directory = 'models/' + log.lower() + ('_w' if only_workflow_acts else '')
    os.makedirs(models_directory, exist_ok=True)


    if not os.path.exists(models_directory + '/params.json'):
        run_training(log, only_workflow_acts, dropped_case_attr)
    else:
        print('Trained Modular exists already. Only controll flow model with conformance loss are trained.')


    train_loader, val_loader, metadata = prepare_data(log, only_workflow_acts, dropped_case_attr)
    sizes = (metadata['VOCAB_SIZE'], metadata['ROLE_VOCAB_SIZE'], metadata['RESOURCE_VOCAB_SIZE'])

    suffixes = []
    for case in train_loader.dataset:
        trace = case['act_next'].tolist()
        for index in range(len(trace)):
            suffixes.append(trace[index:])

    sdfa_target = sequences_to_sdfa_tensor(suffixes, sizes[0]).to(DEVICE)

    def conformance_loss(model, batch):
        sdfa_pred, logits = model(batch['act_shifted'], batch['role_shifted'], batch['res_shifted'], batch['cont_shifted'])
        loss_nap = nn.functional.cross_entropy(logits.flatten(0, 1), batch['act_next'].flatten())

        if not model.training:
            return loss_nap

        entropic_loss = entropic_relevance_diff_loss(sdfa_pred, sdfa_target)

        return (1 - mix_lambda) * loss_nap + mix_lambda * entropic_loss
    
    model, params = search('conformance', len(metadata['CONT_COLS']), sizes, conformance_loss, train_loader, val_loader)
    
    weights = { }
    for name, value in model.state_dict().items():
        if not name.startswith('sdfa_proj'):
            weights[name] = value
    torch.save(weights, models_directory + '/control_flow_model_conformance.pt')

    with open(models_directory + '/conformance.pkl', 'wb') as file:
        pickle.dump(params, file)
    print(datetime.now().strftime('%H:%M:%S'), 'conformance model saved')


