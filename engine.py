import re, ast, operator, json
from datetime import datetime
import numpy as np

class OwnTokenizer:
    def __init__(self, text=""):
        self.pad = "<PAD>"
        self.unk = "<UNK>"
        if text:
            tokens = self.tokenize(text)
            vocab = [self.pad, self.unk] + sorted(list(set(tokens)))
            self.stoi = {w: i for i, w in enumerate(vocab)}
            self.itos = {i: w for i, w in enumerate(vocab)}
            self.vocab_size = len(vocab)
        else:
            self.stoi = {}
            self.itos = {}
            self.vocab_size = 0

    def tokenize(self, s: str):
        return re.findall(r"[a-z0-9_]+|[^\w\s]", s.lower().strip())

    def encode(self, s: str):
        return [self.stoi.get(w, 1) for w in self.tokenize(s)]

    def decode(self, ids):
        return " ".join([self.itos.get(i, "") for i in ids if i > 1])

OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg
}

def safe_math_eval(expr: str):
    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](_eval(node.left), _eval(node.right))
        elif isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported")
    return _eval(ast.parse(expr, mode="eval").body)

CODE_BLUEPRINTS = {
    "python_api": (
        "### Python FastAPI Backend Example\n\n"
        "```python\n"
        "from fastapi import FastAPI\n\n"
        "app = FastAPI()\n\n"
        "@app.get('/health')\n"
        "def health():\n"
        "    return {'status': 'running', 'engine': 'Jilowa-AI-v3'}\n"
        "```\n"
        "**Run:** `uvicorn main:app --reload`"
    ),
    "html_site": (
        "### Responsive Dark UI Starter (HTML + CSS)\n\n"
        "```html\n"
        "<!DOCTYPE html>\n<html>\n<head>\n"
        "  <title>Jilowa App</title>\n"
        "  <style>body{background:#0c0c0c;color:#f5f5f5;font-family:sans-serif;padding:24px}</style>\n"
        "</head>\n<body>\n"
        "  <h1>Welcome to Jilowa AI</h1>\n"
        "</body>\n</html>\n"
        "```"
    ),
    "js_fetch": (
        "### JavaScript Async API Call\n\n"
        "```javascript\n"
        "async function askAI(apiKey, prompt) {\n"
        "  const res = await fetch('/api/generate', {\n"
        "    method: 'POST',\n"
        "    headers: { 'Content-Type': 'application/json' },\n"
        "    body: JSON.stringify({ apiKey, prompt })\n"
        "  });\n"
        "  return await res.json();\n"
        "}\n"
        "```"
    ),
    "mongodb_py": (
        "### Python MongoDB CRUD Snippet\n\n"
        "```python\n"
        "from pymongo import MongoClient\n\n"
        "db = MongoClient('YOUR_MONGO_URI')['jilowa_db']\n"
        "db['users'].insert_one({'name': 'Sumit', 'role': 'admin'})\n"
        "print(db['users'].find_one({'name': 'Sumit'}, {'_id': 0}))\n"
        "```"
    )
}

class OwnBrainModel:
    def __init__(self, vocab_size: int, embed_dim: int = 128):
        self.vocab_size = max(vocab_size, 10)
        self.embed_dim = embed_dim
        np.random.seed(42)
        self.W_emb = np.random.randn(self.vocab_size, embed_dim) * 0.15
        self.knowledge_q = []
        self.knowledge_a = []
        self.q_matrix = None

    def _embed_text(self, text: str, tokenizer: OwnTokenizer):
        tokens = tokenizer.tokenize(text)
        if not tokens:
            return np.zeros(self.embed_dim)
        vecs = []
        for t in tokens:
            tid = tokenizer.stoi.get(t, -1)
            weight = 1.0 + (0.3 * min(len(t), 8))
            if 0 <= tid < len(self.W_emb):
                vecs.append(self.W_emb[tid] * weight)
            else:
                rng = np.random.RandomState(abs(hash(t)) % (10 ** 6))
                vecs.append(rng.randn(self.embed_dim) * 0.12 * weight)
        v = np.mean(vecs, axis=0)
        return v / (np.linalg.norm(v) + 1e-8)

    def train_pairs(self, pairs_text, tokenizer: OwnTokenizer, epochs: int = 220, lr: float = 0.04):
        self.knowledge_q = [q for q, _ in pairs_text]
        self.knowledge_a = [a for _, a in pairs_text]
        for _ in range(epochs):
            for q_txt, a_txt in pairs_text:
                q_ids = [i for i in tokenizer.encode(q_txt) if i > 1]
                a_ids = [i for i in tokenizer.encode(a_txt) if i > 1]
                if not q_ids or not a_ids:
                    continue
                diff = np.mean(self.W_emb[a_ids], axis=0) - np.mean(self.W_emb[q_ids], axis=0)
                for idx in q_ids:
                    self.W_emb[idx] += lr * diff
                for idx in a_ids:
                    self.W_emb[idx] -= (lr * 0.5) * diff
        self._rebuild_matrix(tokenizer)

    def _rebuild_matrix(self, tokenizer: OwnTokenizer):
        if not self.knowledge_q:
            self.q_matrix = None
            return
        self.q_matrix = np.vstack([self._embed_text(q, tokenizer) for q in self.knowledge_q])

    def add_live_knowledge(self, question: str, answer: str, tokenizer: OwnTokenizer):
        self.knowledge_q.append(question.strip())
        self.knowledge_a.append(answer.strip())
        self._rebuild_matrix(tokenizer)

    def _synthesize_code(self, low: str):
        if not any(k in low for k in ["code", "program", "script", "banao", "likho", "snippet", "api", "html", "python", "javascript", "mongodb"]):
            return None
        if "python" in low and ("api" in low or "fastapi" in low or "server" in low):
            return CODE_BLUEPRINTS["python_api"]
        if "html" in low or "css" in low or "website" in low:
            return CODE_BLUEPRINTS["html_site"]
        if "javascript" in low or "js" in low or "fetch" in low:
            return CODE_BLUEPRINTS["js_fetch"]
        if "mongo" in low or "database" in low:
            return CODE_BLUEPRINTS["mongodb_py"]
        return None

    def reason_and_reply(self, prompt: str, tokenizer: OwnTokenizer, history=None) -> str:
        raw = prompt.strip()
        low = raw.lower()

        # 1. Percentage Reasoning (e.g., "20% of 4500")
        pct_match = re.search(r'(\d+(?:\.\d+)?)\s*%\s*(?:of|ka)\s*(\d+(?:\.\d+)?)', low)
        if pct_match:
            p, val = float(pct_match.group(1)), float(pct_match.group(2))
            res = (p / 100.0) * val
            res = int(res) if res.is_integer() else round(res, 4)
            return f"**Step-by-Step Calculation:**\n- Formula: `({p} / 100) × {val}`\n- **Result:** `{res}`"

        # 2. Arithmetic & Expression Solver
        for m in re.findall(r'[0-9\+\-\*\/\(\)\.\s\^%]+', low):
            clean_m = m.strip().replace("^", "**")
            if any(op in clean_m for op in ["+", "-", "*", "/", "%"]) and any(ch.isdigit() for ch in clean_m):
                try:
                    ans = safe_math_eval(clean_m)
                    ans = int(ans) if isinstance(ans, float) and ans.is_integer() else round(ans, 6)
                    return f"**Math Evaluation:**\n- Expression: `{clean_m}`\n- **Answer:** `{ans}`"
                except Exception:
                    pass

        # 3. Code Generation Engine
        code_ans = self._synthesize_code(low)
        if code_ans:
            return code_ans

        # 4. Multi-Turn Context Fusion
        query_text = raw
        if history and len(raw.split()) <= 5:
            last_q = history[-1].get("prompt", "")
            if last_q:
                query_text = f"{last_q} {raw}"

        # 5. Semantic Vector Attention + Keyword Boost
        if self.q_matrix is not None and len(self.knowledge_q) > 0:
            q_vec = self._embed_text(query_text, tokenizer)
            scores = np.dot(self.q_matrix, q_vec)
            q_words = set(tokenizer.tokenize(query_text))
            for i, kq in enumerate(self.knowledge_q):
                k_words = set(tokenizer.tokenize(kq))
                if q_words and k_words:
                    scores[i] += 0.50 * (len(q_words & k_words) / max(len(q_words | k_words), 1))

            best_idx = int(np.argmax(scores))
            if float(scores[best_idx]) >= 0.34:
                return self.knowledge_a[best_idx]

        # 6. Structured Reasoning Fallback
        return (
            f"### Analysis for: `{raw}`\n"
            "Main **Jilowa Own Brain v3** hoon (100% custom neural engine, zero external APIs).\n\n"
            "- **Math & Logic:** Mujhse koi bhi calculation ya percentage puchein (e.g. `18% of 2500`).\n"
            "- **Code Generation:** Python, HTML/CSS, JavaScript, ya MongoDB code maangein.\n"
            "- **Self-Learning:** `Teach AI` API se mujhe naye sawal-jawab sikha kar aur smart banayein."
        )

    def save(self, filepath="own_brain_v1.json"):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({
                "vocab_size": self.vocab_size,
                "embed_dim": self.embed_dim,
                "W_emb": self.W_emb.tolist(),
                "knowledge_q": self.knowledge_q,
                "knowledge_a": self.knowledge_a
            }, f)

    @classmethod
    def load(cls, filepath="own_brain_v1.json"):
        with open(filepath, "r", encoding="utf-8") as f:
            d = json.load(f)
        m = cls(int(d["vocab_size"]), int(d["embed_dim"]))
        m.W_emb = np.array(d["W_emb"])
        m.knowledge_q = d.get("knowledge_q", [])
        m.knowledge_a = d.get("knowledge_a", [])
        return m
