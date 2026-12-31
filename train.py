import os
import json
import time
import numpy as np
from engine import OwnTokenizer, OwnBrainModel

def load_all_datasets():
    pairs = []
    seen_q = set()

    # 1. Load dataset.txt (user: ... / ai: ...)
    if os.path.exists("dataset.txt"):
        with open("dataset.txt", "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        curr_q = None
        for line in lines:
            if line.lower().startswith("user:"):
                curr_q = line[5:].strip()
            elif line.lower().startswith("ai:") and curr_q is not None:
                a_txt = line[3:].strip().replace("\\n", "\n")
                key = curr_q.lower()
                if key not in seen_q and a_txt:
                    pairs.append((curr_q, a_txt))
                    seen_q.add(key)
                curr_q = None

    # 2. Load jilowa_train.jsonl (JSONL format support)
    if os.path.exists("jilowa_train.jsonl"):
        with open("jilowa_train.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    q = (obj.get("instruction") or obj.get("prompt") or obj.get("question") or obj.get("input") or obj.get("user") or "").strip()
                    a = (obj.get("response") or obj.get("answer") or obj.get("output") or obj.get("ai") or "").strip()
                    if q and a and q.lower() not in seen_q:
                        pairs.append((q, a))
                        seen_q.add(q.lower())
                except json.JSONDecodeError:
                    continue

    return pairs

def train_fast_accurate(model: OwnBrainModel, pairs, tokenizer: OwnTokenizer, epochs: int = 180, base_lr: float = 0.06):
    model.knowledge_q = [q for q, _ in pairs]
    model.knowledge_a = [a for _, a in pairs]
    model.W_trans = np.zeros((model.vocab_size, model.vocab_size), dtype=np.float32)

    # Pre-encode all pairs once (10x faster than encoding inside epoch loop)
    encoded_pairs = []
    for q_txt, a_txt in pairs:
        q_ids = [i for i in tokenizer.encode(q_txt) if i > 1]
        a_ids = [i for i in tokenizer.encode(a_txt) if i > 1]
        if q_ids and a_ids:
            encoded_pairs.append((q_ids, a_ids))
            for k in range(len(a_ids) - 1):
                model.W_trans[a_ids[k], a_ids[k + 1]] += 1.0

    # Cosine Decay + Normalized Contrastive Embedding Training
    rng = np.random.default_rng(42)
    for ep in range(epochs):
        lr = base_lr * 0.5 * (1.0 + np.cos(np.pi * ep / epochs))
        if lr < 1e-4:
            break

        indices = rng.permutation(len(encoded_pairs))
        for idx_p in indices:
            q_ids, a_ids = encoded_pairs[idx_p]
            q_mean = np.mean(model.W_emb[q_ids], axis=0)
            a_mean = np.mean(model.W_emb[a_ids], axis=0)

            # Pull question & answer embeddings closer
            diff = a_mean - q_mean
            model.W_emb[q_ids] += lr * diff
            model.W_emb[a_ids] -= (lr * 0.35) * diff

        # L2 Normalize embeddings every 10 epochs to prevent drift & boost cosine accuracy
        if (ep + 1) % 10 == 0:
            norms = np.linalg.norm(model.W_emb, axis=1, keepdims=True) + 1e-8
            model.W_emb = model.W_emb / norms

    model._rebuild_matrix(tokenizer)

def evaluate_accuracy(model: OwnBrainModel, pairs, tokenizer: OwnTokenizer):
    if not pairs:
        return 0.0
    sample = pairs[:min(100, len(pairs))]
    correct = 0
    for q, expected_a in sample:
        qv = model._embed_text(q, tokenizer)
        sc = np.dot(model.q_matrix, qv)
        best_idx = int(np.argmax(sc))
        if model.knowledge_a[best_idx] == expected_a:
            correct += 1
    return (correct / len(sample)) * 100.0

if __name__ == "__main__":
    t0 = time.time()
    pairs = load_all_datasets()
    if not pairs:
        print("❌ No training pairs found in dataset.txt or jilowa_train.jsonl!")
        exit(1)

    all_text = "\n".join([f"{q}\n{a}" for q, a in pairs])
    tokenizer = OwnTokenizer(all_text)

    model = OwnBrainModel(tokenizer.vocab_size, embed_dim=192)
    train_fast_accurate(model, pairs, tokenizer, epochs=180, base_lr=0.06)

    acc = evaluate_accuracy(model, pairs, tokenizer)
    model.save("own_brain_v1.json")

    with open("vocab.json", "w", encoding="utf-8") as f:
        json.dump({"stoi": tokenizer.stoi, "itos": tokenizer.itos}, f)

    elapsed = round(time.time() - t0, 2)
    print(f"✅ Brain v4 Trained in {elapsed}s | Patterns: {len(pairs)} | Vocab: {tokenizer.vocab_size} | Recall Accuracy: {acc:.1f}%")
