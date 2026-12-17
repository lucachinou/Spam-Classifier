import json
import sys

import pandas as pd
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
from pytorch_lightning import Trainer, callbacks


from ngrams.ngrams import generate_ngrams, sentence_to_ngram_bow
from arch import Model

torch.manual_seed(42)

df = pd.read_csv("data.csv")

train_df = df.sample(frac=0.8, random_state=42)
eval_df = df.drop(index=train_df.index)

vocab = list(set(" ".join(train_df['content']).split()))
word_to_idx = {w.lower(): i for i, w in enumerate(vocab)}

all_ngrams = set()
for s in train_df['content']:
    all_ngrams.update(generate_ngrams(s))

ngram_to_idx = {ng: i for i, ng in enumerate(all_ngrams)}
with open("ngrams/ngram_training.json", "w") as f:
    json.dump(ngram_to_idx, f)

model = Model(len(ngram_to_idx), 32, 2)
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

early_stop = callbacks.EarlyStopping(monitor='train_loss', patience=5)
checkpoint = callbacks.ModelCheckpoint("checkpoints", monitor='train_loss', save_top_k=1, mode='min')
trainer = Trainer(max_epochs=450, callbacks=[early_stop, checkpoint], precision="bf16")

X_eval = torch.stack([sentence_to_ngram_bow(sentence, ngram_to_idx) for sentence in eval_df['content']])
Y_eval = torch.tensor(eval_df['label'].tolist(), dtype=torch.long)

X = torch.stack([sentence_to_ngram_bow(s, ngram_to_idx) for s in train_df['content']])
y = torch.tensor(train_df['label'].tolist(), dtype=torch.long)

train_loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)
eval_loader = DataLoader(TensorDataset(X_eval, Y_eval), batch_size=32, shuffle=True)

trainer.fit(model, train_loader, eval_loader)

torch.save(model.state_dict(), "model.pt")