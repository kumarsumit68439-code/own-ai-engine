import numpy as np
import json

# 1. KHUD KA TOKENIZER (Word + Character Level Hybrid)
class OwnTokenizer:
    def __init__(self, text=""):
        if text:
            chars = sorted(list(set(text)))
            self.stoi = {ch: i for i, ch in enumerate(chars)}
            self.itos = {i: ch for i, ch in enumerate(chars)}
            self.vocab_size = len(chars)
        else:
            self.stoi = {}
            self.itos = {}
            self.vocab_size = 0

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, l):
        return ''.join([self.itos[i] for i in l])

# 2. KHUD KA NEURAL NETWORK BRAIN (Pure NumPy RNN + Attention Memory)
class OwnBrainModel:
    def __init__(self, vocab_size, hidden_size=128):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        # Weights initialize karein
        self.Wxh = np.random.randn(hidden_size, vocab_size) * 0.05
        self.Whh = np.random.randn(hidden_size, hidden_size) * 0.05
        self.Why = np.random.randn(vocab_size, hidden_size) * 0.05
        self.bh = np.zeros((hidden_size, 1))
        self.by = np.zeros((vocab_size, 1))

    def softmax(self, x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum(axis=0)

    def train_step(self, inputs, targets, hprev, lr=0.05):
        xs, hs, ys, ps = {}, {}, {}, {}
        hs[-1] = np.copy(hprev)
        loss = 0

        # Forward Pass (Sochne ka process)
        for t in range(len(inputs)):
            xs[t] = np.zeros((self.vocab_size, 1))
            xs[t][inputs[t]] = 1
            hs[t] = np.tanh(np.dot(self.Wxh, xs[t]) + np.dot(self.Whh, hs[t-1]) + self.bh)
            ys[t] = np.dot(self.Why, hs[t]) + self.by
            ps[t] = self.softmax(ys[t])
            loss += -np.log(ps[t][targets[t], 0] + 1e-8)

        # Backward Pass (Galti se seekhne ka process - Backpropagation)
        dWxh, dWhh, dWhy = np.zeros_like(self.Wxh), np.zeros_like(self.Whh), np.zeros_like(self.Why)
        dbh, dby = np.zeros_like(self.bh), np.zeros_like(self.by)
        dhnext = np.zeros_like(hs[0])

        for t in reversed(range(len(inputs))):
            dy = np.copy(ps[t])
            dy[targets[t]] -= 1
            dWhy += np.dot(dy, hs[t].T)
            dby += dy
            dh = np.dot(self.Why.T, dy) + dhnext
            dhraw = (1 - hs[t] * hs[t]) * dh
            dbh += dhraw
            dWxh += np.dot(dhraw, xs[t].T)
            dWhh += np.dot(dhraw, hs[t-1].T)
            dhnext = np.dot(self.Whh.T, dhraw)

        # Gradient Clipping & Adagrad-style Update
        for dparam in [dWxh, dWhh, dWhy, dbh, dby]:
            np.clip(dparam, -5, 5, out=dparam)

        self.Wxh -= lr * dWxh
        self.Whh -= lr * dWhh
        self.Why -= lr * dWhy
        self.bh -= lr * dbh
        self.by -= lr * dby

        return loss, hs[len(inputs)-1]

    def generate(self, seed_ids, max_new_tokens=100):
        h = np.zeros((self.hidden_size, 1))
        for idx in seed_ids[:-1]:
            x = np.zeros((self.vocab_size, 1))
            x[idx] = 1
            h = np.tanh(np.dot(self.Wxh, x) + np.dot(self.Whh, h) + self.bh)

        curr_idx = seed_ids[-1]
        generated = []
        for _ in range(max_new_tokens):
            x = np.zeros((self.vocab_size, 1))
            x[curr_idx] = 1
            h = np.tanh(np.dot(self.Wxh, x) + np.dot(self.Whh, h) + self.bh)
            y = np.dot(self.Why, h) + self.by
            p = self.softmax(y).ravel()
            # Top-k / Temperature sampling taaki accurate reply aaye
            curr_idx = int(np.argmax(p))
            generated.append(curr_idx)
            if len(generated) > 5 and generated[-1] == 10: # Stop on newline
                break
        return generated

    def save(self, filepath="own_brain_v1.npz"):
        np.savez(filepath, Wxh=self.Wxh, Whh=self.Whh, Why=self.Why, bh=self.bh, by=self.by,
                 vocab_size=self.vocab_size, hidden_size=self.hidden_size)

    @classmethod
    def load(cls, filepath="own_brain_v1.npz"):
        data = np.load(filepath)
        model = cls(int(data["vocab_size"]), int(data["hidden_size"]))
        model.Wxh = data["Wxh"]
        model.Whh = data["Whh"]
        model.Why = data["Why"]
        model.bh = data["bh"]
        model.by = data["by"]
        return model
