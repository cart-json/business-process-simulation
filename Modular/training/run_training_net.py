#reachability mask from Theis & Darabi (2021), https://arxiv.org/abs/2108.00404
import os


os.environ['PM4PY_SHOW_PROGRESS_BAR'] = 'False'
import sys
import pm4py
from datetime import datetime
import pickle

import torch.nn as nn
import torch
from run_training import run_training, prepare_data, search, IGNORE
from EnhancedPN import EnhancedPN

                        
# retrains controll flow transformer, with net mask as additional input
def run_training_net(log, only_workflow_acts, dropped_case_attr, N):
    models_directory = 'models/' + log.lower() + ('_w' if only_workflow_acts else '')
    os.makedirs(models_directory, exist_ok=True)


    if not os.path.exists(models_directory + '/params.json'):
        run_training(log, only_workflow_acts, dropped_case_attr)
    else:
        print('Trained Modular exists already. Only controll flow model with net are trained.')


    train_loader, val_loader, metadata = prepare_data(log, only_workflow_acts, dropped_case_attr)
    sizes = (metadata['VOCAB_SIZE'], metadata['ROLE_VOCAB_SIZE'], metadata['RESOURCE_VOCAB_SIZE'])


    # mask added into cases input
    net = EnhancedPN(models_directory, metadata)
    for loader in (train_loader, val_loader):
        for case in loader.dataset:
            masks = net.create_masks(case['act_shifted'].tolist())
            case['cont_shifted'] = torch.cat([case['cont_shifted'], masks], dim=-1) 

            # 
            for i in range(len(masks)):
                if masks[i, case['act_next'][i]] == 0:
                    case['act_next'][i] = IGNORE

    def controll_flow_loss(model, batch):
        logits = model(batch['act_shifted'], batch['role_shifted'], batch['res_shifted'], batch['cont_shifted'])
        mask = batch['cont_shifted'][..., -sizes[0]:]
        # blocked activities get near zero probability
        logits = logits + torch.log(mask.clamp(min=1e-10))

        loss = nn.functional.cross_entropy(logits.flatten(0, 1), batch['act_next'].flatten(), ignore_index=IGNORE)
        return loss

    model, params = search('control flow', len(metadata['CONT_COLS']) + sizes[0], sizes, controll_flow_loss, train_loader, val_loader)

    torch.save(model.state_dict(), models_directory + '/control_flow_model_net.pt')
    with open(models_directory + '/net.pkl', 'wb') as file:
        pickle.dump(params, file)
    print(datetime.now().strftime('%H:%M:%S'), 'net model saved')


