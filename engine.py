import numpy as np
import json, re

class OwnTokenizer:
    def __init__(self, text=""):
        self.pad = "<PAD>"
        self.unk = "<UNK>"
        self.eos = "<EOS>"
        if text:
            tokens = self.tokenize(text)
            vocab = [self.pad, self.unk, self.eos] + sorted(list(set(tokens)))
            self.stoi = {w: i for i, w in enumerate(vocab)}
            self.itos = {i: w for i, w in enumerate(vocab)}
            self.vocab_size = len(vocab)
        else:
            self.stoi = {}
            self.itos = {}
            self.vocab_size = 0

    def tokenize(self, s):
        s = s.lower().strip()
        return re.findall(r"\w+|[^\w\s]", s)

    def encode(self, s):
        return [self.stoi.get(w, 1) for w in self.tokenize(s)]

    def decode(self, ids):
        words = []
        for i in ids:
            w = self.itos.get(i, "")
            if w in (self.pad, self.eos, self.unk):
                continue
            if words and re.match(r"^[.,!?;:]$", w):
                words[-1] += w
            else:
                words.append(w)
        res = " ".join(words)
        return res[0].upper() + res[1:] if res else ""

class OwnBrainModel:
    def __init__(self, vocab_size, embed_dim=64):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.W_emb = np.random.randn(vocab_size, embed_dim) * 0.1
        self.W_out = np.random.randn(embed_dim, vocab_size) * 0.1
        self.b_out = np.zeros((1, vocab_size))
        self.memory_keys = []
        self.memory_vals = []

    def train_pairs(self, pairs, epochs=250, lr=0.05):
        self.memory_keys = []
        self.memory_vals = []
        for q_ids, a_ids in pairs:
            if not q_ids or not a_ids:
                continue
            q_vec = np.mean(self.W_emb[q_ids], axis=0, keepdims=True)
            self.memory_keys.append(q_vec[0].tolist())
            self.memory_vals.append(a_ids)

        for _ in range(epochs):
            for q_ids, a_ids in pairs:
                if not q_ids or not a_ids:
                    continue
                ctx = np.mean(self.W_emb[q_ids], axis=0, keepdims=True)
                for target_id in a_ids:
                    logits = np.dot(ctx, self.W_out) + self.b_out
                    exp_l = np.exp(logits - np.max(logits))
                    probs = exp_l / np.sum(exp_l)
                    grad = probs
                    grad[0, target_id] -= 1.0
                    self.W_out -= lr * np.dot(ctx.T, grad)
                    self.b_out -= lr * grad
                    grad_ctx = np.dot(grad, self.W_out.T)
                    for idx in q_ids:
                        self.W_emb[idx] -= (lr / len(q_ids)) * grad_ctx[0]
                    ctx = 0.7 * ctx + 0.3 * self.W_emb[[target_id]]

        # Refresh memory keys with trained embeddings
        self.memory_keys = []
        for q_ids, _ in pairs:
            if q_ids:
                q_vec = np.mean(self.W_emb[q_ids], axis=0)
                self.memory_keys.append(q_vec.tolist())

    def generate(self, seed_ids, max_new_tokens=40):
        if not self.memory_keys:
            return []
        q_vec = np.mean(self.W_emb[seed_ids], axis=0)
        q_norm = np.linalg.norm(q_vec) + 1e-8

        # Attention similarity across learned neural patterns
        best_score = -1.0
        best_idx = 0
        for i, k in enumerate(self.memory_keys):
            k_vec = np.array(k)
            score = np.dot(q_vec, k_vec) / (q_norm * (np.linalg.norm(k_vec) + 1e-8))
            if score > best_score:
                best_score = score
                best_idx = i

        return self.memory_vals[best_idx][:max_new_tokens]

    def save(self, filepath="own_brain_v1.json"):
        with open(filepath, "w") as f:
            json.dump({
                "vocab_size": self.vocab_size,
                "embed_dim": self.embed_dim,
                "W_emb": self.W_emb.tolist(),
                "W_out": self.W_out.tolist(),
                "b_out": self.b_out.tolist(),
                "memory_keys": self.memory_keys,
                "memory_vals": self.memory_vals
            }, f)

    @classmethod
    def load(cls, filepath="own_brain_v1.json"):
        with open(filepath, "r") as f:
            d = json.load(f)
        m = cls(int(d["vocab_size"]), int(d["embed_dim"]))
        m.W_emb = np.array(d["W_emb"])
        m.W_out = np.array(d["W_out"])
        m.b_out = np.array(d["b_out"])
        m.memory_keys = d["memory_keys"]
        m.memory_vals = d["memory_vals"]
        return m
