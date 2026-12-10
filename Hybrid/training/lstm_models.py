# architecture from RIMS (models in RIMS/confidential_1000/rims_plus/*.h5)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, Concatenate, Dense, LSTM, BatchNormalization
from tensorflow.keras.optimizers import Nadam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def default_callbacks(patience=15, lr_patience=10):
    return [
        EarlyStopping(monitor = 'val_loss', patience = patience, restore_best_weights= True),
        ReduceLROnPlateau(monitor= 'val_loss', factor= 0.5, patience= lr_patience, verbose = 0, mode = 'auto', min_delta = 0.0001, cooldown = 0, min_lr = 0)

    ]

def build_model(n_window, n_features, vocab_size, l_size, activation):
    ac_input = Input(shape= (n_window,), name= 'ac_input')
    features = Input( shape = [n_window, n_features], name = 'features')

    ac_embedding = Embedding(input_dim = vocab_size, output_dim=5, name= 'ac_embedding')(ac_input)

    Concat = Concatenate(name = 'Concatenated', axis = 2)([ac_embedding, features])

    l1 = LSTM(l_size, activation='tanh', kernel_initializer= 'glorot_uniform', return_sequences= True, dropout= 0.2)(Concat)
    batch = BatchNormalization()(l1)
    l2 = LSTM(l_size, activation=activation, kernel_initializer= 'glorot_uniform', return_sequences= False, dropout= 0.2)(batch)

    time_output = Dense(1, activation='linear', kernel_initializer= 'glorot_uniform', name = 'time_output')(l2)

    model = Model(inputs= [ac_input, features], outputs = time_output)
    opt = Nadam(learning_rate = 0.002, beta_1 = 0.9, beta_2 = 0.999)
    model.compile(loss= {'time_output': 'mae'}, optimizer=opt)

    return model


