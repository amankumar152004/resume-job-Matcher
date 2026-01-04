from tensorflow.keras.preprocessing.text import Tokenizer
import numpy as np
from model import build_model, MAX_LEN

resumes = [
    "python machine learning nlp tensorflow keras pytorch",
    "java sql spring backend microservices",
    "react node javascript frontend html css",
    "data analyst sql excel python tableau powerbi",
    "devops engineer docker kubernetes aws ci/cd terraform",
    "android developer java kotlin mobile app development",
    "ios developer swift xcode mobile app development",
    "cloud engineer aws azure gcp terraform docker",
    "cybersecurity analyst network security firewall penetration testing",
    "full stack developer javascript react node express mongodb",
    "product manager agile scrum roadmap analytics",
    "graphic designer photoshop illustrator adobe xd creativity"
]

jobs = [
    "python deep learning nlp tensorflow keras",
    "java backend sql spring microservices",
    "frontend react javascript html css",
    "data analyst sql python tableau powerbi",
    "devops engineer docker kubernetes aws ci/cd",
    "android developer java kotlin mobile apps",
    "ios developer swift xcode app development",
    "cloud engineer aws azure gcp docker terraform",
    "cybersecurity analyst network security penetration testing",
    "full stack developer react node javascript mongodb",
    "product manager agile scrum roadmap analytics",
    "graphic designer photoshop illustrator creativity"
]


labels = [
    0.95,  # python ML resume → python deep learning job
    0.90,  # java backend resume → java backend job
    0.92,  # react frontend resume → frontend job
    0.88,  # data analyst resume → data analyst job
    0.90,  # devops engineer → devops job
    0.93,  # android developer → android job
    0.93,  # ios developer → ios job
    0.89,  # cloud engineer → cloud job
    0.85,  # cybersecurity resume → cybersecurity job
    0.91,  # full stack resume → full stack job
    0.80,  # product manager → product manager job
    0.87   # graphic designer → graphic designer job
]


tokenizer = Tokenizer(num_words=20000)
tokenizer.fit_on_texts(resumes + jobs)

def encode(texts):
    seq = tokenizer.texts_to_sequences(texts)
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    return pad_sequences(seq, maxlen=MAX_LEN)

X_r = encode(resumes)
X_j = encode(jobs)
y = np.array(labels)

model = build_model()
model.fit([X_r, X_j], y, epochs=50, batch_size=2)

model.save("resume_match_model.keras",include_optimizer=False)

import pickle
with open("tokenizer.pkl","wb") as f:
    pickle.dump(tokenizer,f)
