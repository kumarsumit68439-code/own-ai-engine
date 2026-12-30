import numpy as np
import json
from engine import OwnTokenizer, OwnBrainModel

with open("dataset.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = OwnTokenizer(text)
data = tokenizer.encode(text)

model = OwnBrainModel(tokenizer.vocab_size, hidden_size=128)
seq_length = 25

print("Training shuru ho rahi hai (Pure NumPy Brain)...")
for epoch in range(400):
    hprev = np.zeros((model.hidden_size, 1))
    total_loss = 0
    for p in range(0, len(data) - seq_length - 1, seq_length):
        inputs = data[p:p+seq_length]
        targets = data[p+1:p+seq_length+1]
        loss, hprev = model.train_step(inputs, targets, hprev, lr=0.03)
        total_loss += loss
    if epoch % 100 == 0:
        print(f"Epoch {epoch} | Loss: {total_loss:.4f}")

model.save("own_brain_v1.npz")
with open("vocab.json", "w", encoding="utf-8") as f:
    json.dump({"stoi": tokenizer.stoi, "itos": tokenizer.itos}, f)

print("✅ Training Complete! Brain saved as own_brain_v1.npz")
