import tensorflow as tf
from tensorflow.keras.layers import Input, Embedding, Bidirectional, LSTM, Dense, Dot
from tensorflow.keras.models import Model

VOCAB_SIZE = 20000
MAX_LEN = 150
EMBED_DIM = 128

def build_encoder():
    inp = Input(shape=(MAX_LEN,))
    x = Embedding(VOCAB_SIZE, EMBED_DIM)(inp)
    x = Bidirectional(LSTM(64))(x)
    x = Dense(64, activation="relu")(x)
    return Model(inp, x)

def build_model():
    resume_encoder = build_encoder()
    job_encoder = build_encoder()

    resume_input = Input(shape=(MAX_LEN,))
    job_input = Input(shape=(MAX_LEN,))

    r_vec = resume_encoder(resume_input)
    j_vec = job_encoder(job_input)

    similarity = Dot(axes=1, normalize=True)([r_vec, j_vec])

    model = Model([resume_input, job_input], similarity)
    model.compile(
        optimizer="adam",
        loss="mse"
    )
    return model
