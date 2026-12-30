import json
from engine import OwnTokenizer, OwnBrainModel

with open("dataset.txt", "r", encoding="utf-8") as f:
    lines = [l.strip() for l in f if l.strip()]

tokenizer = OwnTokenizer("\n".join(lines))
pairs = []
curr_q = None

for line in lines:
    if line.lower().startswith("user:"):
        curr_q = line[5:].strip()
    elif line.lower().startswith("ai:") and curr_q is not None:
        ans = line[3:].strip()
        pairs.append((tokenizer.encode(curr_q), tokenizer.encode(ans)))
        curr_q = None

model = OwnBrainModel(tokenizer.vocab_size, embed_dim=64)
model.train_pairs(pairs, epochs=300, lr=0.05)
model.save("own_brain_v1.json")

with open("vocab.json", "w", encoding="utf-8") as f:
    json.dump({"stoi": tokenizer.stoi, "itos": tokenizer.itos}, f)

print(f"✅ Smart Brain Trained on {len(pairs)} knowledge patterns!")
