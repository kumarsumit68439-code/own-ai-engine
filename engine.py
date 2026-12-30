import os, re, ast, json, time, zipfile, operator, tempfile, subprocess
from zoneinfo import ZoneInfo
from datetime import datetime
import numpy as np
from ultra_lib import ULTRA_ARTIFACTS

SANDBOX_DIR = os.path.join(tempfile.gettempdir(), "jilowa_sandbox")
os.makedirs(SANDBOX_DIR, exist_ok=True)
ULTRA_CACHE = {}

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
            self.stoi, self.itos, self.vocab_size = {}, {}, 0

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
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS: return OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS: return OPS[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported")
    return _eval(ast.parse(expr, mode="eval").body)

CODE_BANK = {
    "3d_game": ULTRA_ARTIFACTS["3d_game"],
    "html_game": (
        "### Playable 2D Arcade Catcher Game (Complete Single-File HTML)\n"
        "```html\n"
        "<!DOCTYPE html><html><head><title>Jilowa Arcade</title>"
        "<style>body{margin:0;background:#0b0b0c;color:#f4f3ef;display:flex;flex-direction:column;align-items:center;justify-content:center;height:100vh;font-family:system-ui}canvas{border:1px solid #2e2c2a;background:#141413;border-radius:10px}</style></head>"
        "<body><h3 id='hud'>Score: 0 | Move: Left / Right Arrow</h3><canvas id='c' width='360' height='460'></canvas><script>"
        "const c=document.getElementById('c'),ctx=c.getContext('2d');let px=150,bx=180,by=0,sc=0,spd=3.5;"
        "onkeydown=e=>{if(e.key==='ArrowLeft'&&px>0)px-=24;if(e.key==='ArrowRight'&&px<300)px+=24;};"
        "function loop(){ctx.clearRect(0,0,360,460);ctx.fillStyle='#d97757';ctx.fillRect(px,430,60,14);"
        "ctx.fillStyle='#38bdf8';ctx.beginPath();ctx.arc(bx,by,10,0,Math.PI*2);ctx.fill();by+=spd;"
        "if(by>425&&bx>px&&bx<px+60){sc+=10;spd+=0.2;by=0;bx=Math.random()*340;document.getElementById('hud').innerText='Score: '+sc;}"
        "else if(by>460){sc=0;spd=3.5;by=0;document.getElementById('hud').innerText='Missed! Score: 0';}"
        "requestAnimationFrame(loop);}loop();</script></body></html>\n"
        "```"
    ),
    "website": ULTRA_ARTIFACTS["fullstack_web"],
    "react": ULTRA_ARTIFACTS["react"],
    "python": ULTRA_ARTIFACTS["python"],
    "cpp": "### C++17 Fast Vector Compute\n```cpp\n#include <iostream>\n#include <vector>\nusing namespace std;\nint main(){\n    vector<int> v={10,20,30,40};\n    int sum=0; for(int x:v) sum+=x;\n    cout << \"Result: \" << sum << endl;\n    return 0;\n}\n```",
    "java": "### Java Clean Service\n```java\npublic class JilowaService {\n    public static void main(String[] args) {\n        System.out.println(\"Jilowa Neural Engine Active\");\n    }\n}\n```",
    "rust": "### Rust Fast Compute\n```rust\nfn main() {\n    let total: i32 = (1..=10).map(|x| x * x).sum();\n    println!(\"Square Sum: {}\", total);\n}\n```",
    "sql": "### SQL Indexed Table\n```sql\nCREATE TABLE records (\n    id SERIAL PRIMARY KEY,\n    title VARCHAR(120) NOT NULL,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP\n);\n```"
}

class OwnBrainModel:
    def __init__(self, vocab_size: int, embed_dim: int = 128):
        self.vocab_size = max(vocab_size, 10)
        self.embed_dim = embed_dim
        np.random.seed(42)
        self.W_emb = np.random.randn(self.vocab_size, embed_dim) * 0.15
        self.W_trans = np.zeros((self.vocab_size, self.vocab_size))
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
            w = 1.0 + (0.35 * min(len(t), 8))
            if 0 <= tid < len(self.W_emb):
                vecs.append(self.W_emb[tid] * w)
            else:
                vecs.append(np.random.RandomState(abs(hash(t)) % 1000000).randn(self.embed_dim) * 0.12 * w)
        v = np.mean(vecs, axis=0)
        return v / (np.linalg.norm(v) + 1e-8)

    def train_pairs(self, pairs_text, tokenizer: OwnTokenizer, epochs: int = 260, lr: float = 0.04):
        self.knowledge_q = [q for q, _ in pairs_text]
        self.knowledge_a = [a for _, a in pairs_text]
        self.W_trans = np.zeros((self.vocab_size, self.vocab_size))

        # Train Causal Token Transition Matrix + Semantic Embeddings
        for _, a_txt in pairs_text:
            ids = [i for i in tokenizer.encode(a_txt) if i > 1]
            for k in range(len(ids) - 1):
                self.W_trans[ids[k], ids[k + 1]] += 1.0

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
        self.q_matrix = np.vstack([self._embed_text(q, tokenizer) for q in self.knowledge_q]) if self.knowledge_q else None

    def add_live_knowledge(self, q: str, a: str, tokenizer: OwnTokenizer):
        self.knowledge_q.append(q.strip())
        self.knowledge_a.append(a.strip())
        self._rebuild_matrix(tokenizer)

    def _causal_generate(self, seed_text: str, tokenizer: OwnTokenizer, max_tokens: int = 26) -> str:
        ids = [i for i in tokenizer.encode(seed_text) if i > 1]
        if not ids or self.W_trans.shape[0] != self.vocab_size:
            return ""
        cur = ids[-1]
        out_words = []
        visited = set()
        for _ in range(max_tokens):
            row = self.W_trans[cur]
            if np.sum(row) == 0:
                break
            probs = row / np.sum(row)
            nxt = int(np.argmax(probs))
            if nxt in visited or nxt <= 1:
                break
            visited.add(nxt)
            out_words.append(tokenizer.itos.get(nxt, ""))
            cur = nxt
        return " ".join(out_words).strip()

    def tool_run_cli(self, cmd: str) -> str:
        if any(b in cmd.lower() for b in ["env", "mongo", "hf_", "rm -rf", "curl", "wget", "cat /", "proc/", "import os", "subprocess", "open("]):
            return "Security Block: Restricted command in sandbox."
        try:
            if cmd.startswith(("python ", "python3 ")):
                clist = ["python3", "-c", cmd.split(" ", 1)[1].strip("'\"")]
            elif any(k in cmd for k in ["print(", "def ", "for ", "import math", "import json"]):
                clist = ["python3", "-c", cmd]
            else:
                if cmd.split()[0] not in ("ls", "pwd", "echo", "date", "uname", "wc", "head", "tail", "cat"):
                    return "Allowed CLI: `ls, pwd, echo, date, cat` or Python code (`print(2+2)`)."
                clist = cmd.split()
            p = subprocess.run(clist, cwd=SANDBOX_DIR, env={"PATH": "/usr/local/bin:/usr/bin:/bin"}, capture_output=True, text=True, timeout=2.5)
            return f"### CLI Output (Exit `{p.returncode}`)\n```text\n{(p.stdout or p.stderr or '(empty)').strip()[:900]}\n```"
        except Exception as e:
            return f"Execution Error: {e}"

    def tool_files(self, raw: str) -> str:
        low = raw.lower()
        if low.startswith(("list files", "files")):
            return f"### Sandbox Files\n`{', '.join(os.listdir(SANDBOX_DIR)) or 'Empty'}`"
        wm = re.match(r'write\s+(?:file\s+)?([a-zA-Z0-9_\-\.]+)\s*:\s*(.+)', raw, re.I | re.S)
        if wm:
            fn, ct = os.path.basename(wm.group(1)), wm.group(2)
            open(os.path.join(SANDBOX_DIR, fn), "w", encoding="utf-8").write(ct)
            return f"File **`{fn}`** saved (`{len(ct)}` bytes)."
        exm = re.match(r'extract\s+(?:file\s+)?([a-zA-Z0-9_\-\.]+\.zip)', raw, re.I)
        if exm:
            zp = os.path.join(SANDBOX_DIR, os.path.basename(exm.group(1)))
            if not os.path.exists(zp): return "Zip not found."
            with zipfile.ZipFile(zp, 'r') as zf:
                ns = [n for n in zf.namelist() if not n.startswith("/") and ".." not in n][:25]
                zf.extractall(SANDBOX_DIR, members=ns)
            return f"Extracted: `{', '.join(ns)}`"
        scm = re.match(r'(?:scan|check)\s+(?:file\s+)?([a-zA-Z0-9_\-\.]+)', raw, re.I)
        if scm:
            fn = os.path.basename(scm.group(1))
            fp = os.path.join(SANDBOX_DIR, fn)
            if not os.path.exists(fp): return f"File `{fn}` not found."
            d = open(fp, encoding="utf-8", errors="ignore").read()
            st = "Valid Python" if fn.endswith(".py") else f"{len(d)} bytes"
            if fn.endswith(".py"):
                try: ast.parse(d)
                except SyntaxError as se: st = f"SyntaxError line {se.lineno}"
            return f"### File Scan: `{fn}`\n- **Status:** `{st}`\n- **Security:** `{'Risky call' if any(x in d for x in ['eval(','exec(','os.system']) else 'Clean'}`"
        rdm = re.match(r'(?:open|read)\s+(?:file\s+)?([a-zA-Z0-9_\-\.]+)', raw, re.I)
        if rdm:
            fn = os.path.basename(rdm.group(1))
            fp = os.path.join(SANDBOX_DIR, fn)
            if not os.path.exists(fp): return f"File `{fn}` not found."
            return f"### File: `{fn}`\n```\n{open(fp, encoding='utf-8', errors='ignore').read()[:1000]}\n```"
        return ""

    def reason_and_reply(self, prompt: str, tokenizer: OwnTokenizer, history=None, model_name: str = "ultragods-0.1s") -> str:
        raw, low = prompt.strip(), prompt.strip().lower()
        clean_alpha = re.sub(r"[^a-z0-9\s]", "", low).strip()

        # 1. Natural Conversational Reactions (Fix for "Nhi", "Why", "Are kya kar rahe ho")
        if clean_alpha in {"nhi", "nahi", "no", "nope"}:
            return "Theek hai! Bataiye phir aap kya banana ya poochhna chahte hain? Main aapke hisaab se chalunga."
        if clean_alpha in {"why", "kyun", "kyo", "what"}:
            last_q = history[-1].get("prompt", "") if history else ""
            if last_q:
                return f"Aapne pichhle message mein **`{last_q}`** likha tha—isliye maine uske context mein jawab diya. Bataiye ab kis exact topic ya code par kaam karein?"
            return "Bataiye kis cheez ke baare mein detail chahiye? Main step-by-step explain karunga."
        if any(p in clean_alpha for p in ["kya kar rahe", "kya kr rahe", "what are you doing", "kya ho raha"]):
            return f"Main abhi **{model_name}** neural core par aapke prompts process karne ke liye ready hoon! Koi game, website, ya sawal try karein."

        # 2. Live IST Clock
        if any(w in low for w in ["time kya", "what time", "kitne baje", "aaj date", "today date", "kaun sa din"]):
            now_ist = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %I:%M:%S %p IST")
            return f"**Current Time:** `{now_ist}`"

        # 3. File & CLI Sandbox Tools
        if low.startswith(("write ", "read ", "open file ", "check ", "scan file ", "extract ", "list files")):
            f = self.tool_files(raw)
            if f: return f
        if low.startswith(("run ", "cli ", "exec ")):
            return self.tool_run_cli(re.sub(r'^(?:run|cli|exec)\s+', '', raw, flags=re.I).strip())

        # 4. Math & Percentage Solver
        pct_m = re.search(r'(\d+(?:\.\d+)?)\s*%\s*(?:of|ka)\s*(\d+(?:\.\d+)?)', low)
        if pct_m:
            p, v = float(pct_m.group(1)), float(pct_m.group(2))
            res = (p / 100.0) * v
            return f"**Calculation:** `({p}/100) × {v}` = **`{int(res) if res.is_integer() else round(res, 4)}`**"

        for m in re.findall(r'[0-9\+\-\*\/\(\)\.\s\^%]+', low):
            cm = m.strip().replace("^", "**")
            if any(op in cm for op in ["+", "-", "*", "/", "%"]) and any(c.isdigit() for c in cm):
                try:
                    ans = safe_math_eval(cm)
                    return f"**Math Result:** `{cm}` = **`{int(ans) if isinstance(ans, float) and ans.is_integer() else round(ans, 6)}`**"
                except Exception:
                    pass

        # 5. Smart Code & Game Synthesis (Handles "create html game code", "3d game", "website", etc.)
        if "3d" in low and any(w in low for w in ["game", "gem", "webgl", "three", "banao", "code", "create"]):
            return CODE_BANK["3d_game"]
        if "game" in low and any(w in low for w in ["html", "code", "banao", "create", "make", "js", "javascript"]):
            return CODE_BANK["html_game"]
        if "react" in low or "jsx" in low or "next" in low:
            return CODE_BANK["react"]
        if any(w in low for w in ["website", "landing page", "web page"]) and any(w in low for w in ["banao", "code", "create", "make", "html"]):
            return CODE_BANK["website"]
        if any(w in low for w in ["code", "program", "script", "banao", "likho", "create", "make", "snippet", "api", "auth"]):
            for k in ["python", "cpp", "c++", "java", "rust", "sql"]:
                if k in low and not (k == "java" and "javascript" in low):
                    return CODE_BANK["cpp" if k == "c++" else k]

        # 6. Exact/Semantic Vector Matching (No blind greeting pollution!)
        if self.q_matrix is not None and self.knowledge_q:
            qv = self._embed_text(raw, tokenizer)
            sc = np.dot(self.q_matrix, qv)
            qw = set(tokenizer.tokenize(raw))
            for i, kq in enumerate(self.knowledge_q):
                kw = set(tokenizer.tokenize(kq))
                if qw and kw:
                    sc[i] += 0.60 * (len(qw & kw) / max(len(qw | kw), 1))

            best_idx = int(np.argmax(sc))
            if float(sc[best_idx]) >= 0.42:
                return self.knowledge_a[best_idx]

        # 7. Causal Neural Token Generation + Direct Answer
        gen_seq = self._causal_generate(raw, tokenizer)
        if gen_seq and len(gen_seq.split()) >= 5:
            return f"{gen_seq.capitalize()}."

        return f"Samajh gaya! Aap **`{raw}`** ke baare mein pooch rahe hain. Agar aapko iska working code chahiye toh likhein `python code for {raw}` ya `html game banao`, aur agar step-by-step guide chahiye toh `explain {raw}` likhein."

    def save(self, filepath="own_brain_v1.json"):
        json.dump({
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "W_emb": self.W_emb.tolist(),
            "W_trans": self.W_trans.tolist(),
            "knowledge_q": self.knowledge_q,
            "knowledge_a": self.knowledge_a
        }, open(filepath, "w", encoding="utf-8"))

    @classmethod
    def load(cls, filepath="own_brain_v1.json"):
        d = json.load(open(filepath, "r", encoding="utf-8"))
        m = cls(int(d["vocab_size"]), int(d["embed_dim"]))
        m.W_emb = np.array(d["W_emb"])
        if "W_trans" in d:
            m.W_trans = np.array(d["W_trans"])
        m.knowledge_q = d.get("knowledge_q", [])
        m.knowledge_a = d.get("knowledge_a", [])
        return m
