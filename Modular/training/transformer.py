# adapted from https://github.com/pytorch/examples/blob/main/word_language_model/model.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torch.distributions import Categorical, Gamma, MixtureSameFamily

ROLE_DIM = 16
CONT_DIM = 16
RES_DIM = 32
CURRENT_ACT_DIM = 16

# for events that happen 'instantly' <2s after the previous event
instant_threshold_days = 2 / (60*60*24)

#shifting times before gamma loss
gamma_eps = 1e-3

# lower bound for gamma means and variance
inter_start_floors =(1e-8, 1e-10)
processing_floors = (1e-4, 1e-4)
class PositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# from https://github.com/JohannesDeSmedt/differentiable-er/blob/main/model_help.py
class SDFAProjector(nn.Module):
    def __init__(self, d_model, sdfa_shape):
        super().__init__()
        self.proj = nn.Linear(d_model, int(np.prod(sdfa_shape)))
        self.sdfa_shape = sdfa_shape

    def forward(self, encoded):
        pooled = encoded.mean(dim=1)
        out = self.proj(pooled)
        soft_tensor = torch.sigmoid(out).view(-1, *self.sdfa_shape)
        return soft_tensor

    
class TransformerModel(nn.Module):
    """Container module with an encoder, a recurrent or transformer module, and a decoder."""

    def __init__(self, ntoken, nrole, nresource, ncount, nout, ninp, nhead, nhid, nlayers, dropout=0.5, with_current_activity = False, with_sdfa = False):
        super(TransformerModel, self).__init__()

        layer = nn.TransformerEncoderLayer(d_model=ninp, nhead=nhead, dim_feedforward=nhid, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, nlayers)
        self.model_type = 'Transformer'
        self.src_mask = None
        self.pos_encoder = PositionalEncoding(ninp, dropout)

        act_dim = ninp - ROLE_DIM - RES_DIM - CONT_DIM - (CURRENT_ACT_DIM if with_current_activity else 0)
        self.input_emb = nn.Embedding(ntoken, act_dim, padding_idx= 0)
        self.role_emb = nn.Embedding(nrole, ROLE_DIM, padding_idx= 0)
        self.resource_emb = nn.Embedding(nresource, RES_DIM, padding_idx= 0)
        self.cont_proj = nn.Linear(ncount, CONT_DIM)
        self.current_act_emb = nn.Embedding(ntoken, CURRENT_ACT_DIM, padding_idx= 0) if with_current_activity else None
        self.ninp = ninp
        self.decoder = nn.Linear(ninp, nout)
        if with_sdfa:
            self.sdfa_proj = SDFAProjector(ninp, [ntoken, ntoken])
        else:
            self.sdfa_proj = None

        self.init_weights()

    def _generate_square_subsequent_mask(self, sz):
        return torch.log(torch.tril(torch.ones(sz,sz)))

    def init_weights(self):
        initrange = 0.1
        nn.init.uniform_(self.input_emb.weight, -initrange, initrange)
        nn.init.zeros_(self.decoder.bias)
        nn.init.uniform_(self.decoder.weight, -initrange, initrange)

    def forward(self, src, role, resource, cont, current_act = None, has_mask=True):
        if has_mask:
            device = src.device
            if self.src_mask is None or self.src_mask.size(0) != src.size(1):
                mask = self._generate_square_subsequent_mask(src.size(1)).to(device)
                self.src_mask = mask
        else:
            self.src_mask = None

        padding_mask = torch.zeros(src.shape, device=src.device).masked_fill(src == 0, float('-inf'))

        parts = [self.input_emb(src), self.role_emb(role), self.resource_emb(resource), self.cont_proj(cont)]
        if self.current_act_emb:
            parts.append(self.current_act_emb(current_act))
        
        src = torch.cat(parts, dim=-1) * math.sqrt(self.ninp)
        src = self.pos_encoder(src)

        output = self.encoder(src, mask=self.src_mask, src_key_padding_mask=padding_mask)
        if self.sdfa_proj:
            return self.sdfa_proj(output), self.decoder(output)
        output = self.decoder(output)

        return output

# gamma uses snippets from https://github.com/shchur/ifl-tpp/blob/master/code/dpp/models/log_norm_mix.py
def read_gamma_mixture(out, K, floors):
    raw_means, raw_variances, logits = out[..., :3 * K].chunk(3, dim=-1)
    means = nn.functional.softplus(raw_means) + floors[0]
    variance = nn.functional.softplus(raw_variances) + floors[1]
    return means, variance, logits


def gamma_mixture_probs(means, variance, logits, target):
    gammas = Gamma(means ** 2/ variance, means / variance)
    mixture = MixtureSameFamily(Categorical(logits = logits), gammas)
    return mixture.log_prob(target)

def processing_time_loss(means, variances, logits, target, mask):
    log_mix = gamma_mixture_probs(means, variances, logits, target + gamma_eps)
    return - (log_mix * mask).sum() / mask.sum()
# interstart contains a bernoulli gate, 
def inter_start_loss(means, variances, logits, gate_logit, target, mask):
    is_instant = (target <= instant_threshold_days).float()
    gate_bce = nn.functional.binary_cross_entropy_with_logits(gate_logit, is_instant, reduction= 'none')

    #clamps avoid division by zero
    gate_bce = (gate_bce * mask).sum() / mask.sum().clamp(min = 1)
    gamma_mask = mask * (1 - is_instant)
    log_mix = gamma_mixture_probs(means, variances, logits, target.clamp(min=1e-12))

    gamma_nll = -(log_mix * gamma_mask).sum() / gamma_mask.sum().clamp(min = 1)

    return gate_bce + gamma_nll


def build_model(name, params, sizes, n_count):
    vocab_size, role_vocab_size, resource_vocab_size = sizes
    if name == 'control flow':
        n_out = vocab_size
    elif name == 'resource':
        n_out = resource_vocab_size
    elif name == 'inter start':
        n_out = 3 * params['n_components'] + 1
    elif name == 'conformance':
        n_out = vocab_size
    else:
        n_out = 3 * params['n_components']

    with_current_activity = (name == 'resource')
    with_sdfa = (name == 'conformance')

    model = TransformerModel(*sizes, n_count, n_out, ninp=params['ninp'], nhead= 4, nhid= 2 * params['ninp'], nlayers = params['nlayers'], dropout= params['dropout'], 
                             with_current_activity=with_current_activity, with_sdfa=with_sdfa)
    return model
