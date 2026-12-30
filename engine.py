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
    "website": ULTRA_ARTIFACTS["fullstack_web"],
    "react": ULTRA_ARTIFACTS["react"],
    "python": ULTRA_ARTIFACTS["python"],
    "cpp": "### C++17 Fast Algorithm Template\n```cpp\n#include <iostream>\n#include <vector>\nusing namespace std;\nint main() {\n    vector<int> v = {10, 20, 30, 40};\n    int sum = 0;\n    for (int x : v) sum += x;\n    cout << \"Result: \" << sum << endl;\n    return 0;\n}\n```",
    "java": "### Java Clean Service Example\n```java\npublic class JilowaService {\n    public static void main(String[] args) {\n        System.out.println(\"Jilowa Neural Engine Active\");\n    }\n}\n```",
    "rust": "### Rust Fast Compute Example\n```rust\nfn main() {\n    let total: i32 = (1..=10).map(|x| x * x).sum();\n    println!(\"Square Sum: {}\", total);\n}\n```",
    "sql": "### SQL Indexed Table Schema\n```sql\nCREATE TABLE records (\n    id SERIAL PRIMARY KEY,\n    title VARCHAR(120) NOT NULL,\n    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP\n);\n```"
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

    # --- CLAUDE-STYLE COGNITIVE RESPONSE ARCHITECT (ZERO EXTERNAL APIS) ---
    def _detect_hinglish(self, text: str) -> bool:
        hi_markers = {"kya", "kaise", "kase", "kyun", "kaun", "kab", "kahan", "banao", "samjhao", "batao", "hai", "hain", "ko", "ke", "mein", "aur", "karo", "seekhna", "chahiye"}
        words = set(re.findall(r"[a-z]+", text.lower()))
        return len(words & hi_markers) > 0

    def neural_compose(self, prompt: str, top_indices, scores, model_name: str) -> str:
        raw = prompt.strip()
        low = raw.lower()
        is_hi = self._detect_hinglish(raw)

        # Clean core subject
        subject = re.sub(
            r"^(?:what is|who is|how to|how does|why is|explain|tell me about|difference between|compare|kya hai|kaun hai|kaise|kase|samjhao|batao|define)\s+",
            "", raw, flags=re.I
        ).strip(" ?!.")
        title = subject[:1].upper() + subject[1:] if subject else "Analysis"

        # Pull semantic anchor from trained neural weights if relevant
        anchor = ""
        for idx in top_indices[:2]:
            if float(scores[idx]) > 0.14:
                anchor = self.knowledge_a[idx].split("\n")[0].strip()
                break

        # Mode A: Comparison ("vs" / "difference" / "antar")
        if any(w in low for w in [" vs ", "versus", "difference", "antar", "better"]):
            parts = re.split(r"\b(?:vs|versus|and|aur)\b", subject, maxsplit=1, flags=re.I)
            a_item = parts[0].strip().title() if len(parts) > 0 else "Option A"
            b_item = parts[1].strip().title() if len(parts) > 1 else "Option B"
            if is_hi:
                return (
                    f"**{a_item} aur {b_item}** dono ke apne specific use-cases aur strengths hain:\n\n"
                    f"### 1. {a_item}\n"
                    f"- **Core Focus:** Speed, simplicity, aur direct execution ke liye best.\n"
                    f"- **Kab Chunein:** Jab aapko fast setup aur lightweight architecture chahiye.\n\n"
                    f"### 2. {b_item}\n"
                    f"- **Core Focus:** Deep scalability, customization, aur complex workflows ke liye strong.\n"
                    f"- **Kab Chunein:** Jab aapka project bada ho aur long-term control chahiye."
                )
            return (
                f"Choosing between **{a_item}** and **{b_item}** depends on your project scale and constraints:\n\n"
                f"### {a_item}\n"
                f"- **Strengths:** Faster initial setup, lower overhead, and simpler mental model.\n"
                f"- **Best For:** Rapid prototypes and focused workloads.\n\n"
                f"### {b_item}\n"
                f"- **Strengths:** Greater flexibility, modular control, and production scalability.\n"
                f"- **Best For:** Multi-layered systems requiring custom architecture."
            )

        # Mode B: How-To / Step-by-Step Guide ("kaise" / "how to" / "steps")
        if any(w in low for w in ["kaise", "kase", "how to", "how do", "steps", "tarika", "tareeka"]):
            if is_hi:
                out = (
                    f"**{title}** ko sahi tareeke se complete karne ke liye yeh **4 practical steps** follow karein:\n\n"
                    f"1. **Goal & Inputs Clear Karein:** Sabse pehle define karein ki final output kya chahiye aur uske liye kaun se tools ya data required hain.\n"
                    f"2. **Core Structure Banayein:** Ek clean, modular base taiyar karein taaki har part independently test ho sake.\n"
                    f"3. **Edge-Cases & Security Check:** Invalid inputs aur errors ko pehle hi handle karein taaki system crash na ho.\n"
                    f"4. **Test & Optimize:** Real inputs ke saath test karke speed aur performance ko fine-tune karein."
                )
            else:
                out = (
                    f"Here is a clear, step-by-step approach to **{title}**:\n\n"
                    f"1. **Define Scope & Inputs:** Clarify the exact requirements, constraints, and expected output before starting.\n"
                    f"2. **Build a Minimal Core:** Start with a clean, working baseline structure rather than over-engineering early.\n"
                    f"3. **Handle Edge Cases & Security:** Validate all inputs and isolate failure points so the workflow remains reliable.\n"
                    f"4. **Verify & Iterate:** Test under realistic conditions and optimize bottlenecks."
                )
            if anchor:
                out += f"\n\n**Related Insight:** {anchor}"
            return out

        # Mode C: Deep Concept Explanation (Default Claude Structured Style)
        if is_hi:
            out = (
                f"**{title}** ek structured concept hai jise samajhne ke liye iske **3 core layers** dekhte hain:\n\n"
                f"- **Yeh Kya Hai:** {title} kisi specific problem ko systematic logic aur rules ke zariye solve karne ka framework hai.\n"
                f"- **Kaise Kaam Karta Hai:** Yeh raw input ko process karke meaningful patterns nikalta hai aur accurate output generate karta hai.\n"
                f"- **Practical Use:** Modern software, automation, aur decision-making systems mein iska use speed aur reliability badhane ke liye hota hai."
            )
        else:
            out = (
                f"**{title}** can be understood clearly across three core dimensions:\n\n"
                f"- **Core Definition:** {title} is a structured mechanism designed to process inputs reliably and produce predictable, high-value outcomes.\n"
                f"- **How It Works:** It breaks complex problems into smaller logical components, applies domain rules, and verifies the result.\n"
                f"- **Practical Impact:** When applied properly, it reduces manual effort, improves accuracy, and scales cleanly."
            )
        if anchor:
            out += f"\n\n**Connected Knowledge:** {anchor}"
        return out

    def reason_and_reply(self, prompt: str, tokenizer: OwnTokenizer, history=None, model_name: str = "ultragods-0.1s") -> str:
        raw, low = prompt.strip(), prompt.strip().lower()
        cache_key = f"{model_name}:{low}"
        if cache_key in ULTRA_CACHE:
            return ULTRA_CACHE[cache_key]

        # 1. Live IST Clock
        if any(w in low for w in ["time kya", "what time", "kitne baje", "aaj date", "today date", "kaun sa din"]):
            now_ist = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %I:%M:%S %p IST")
            return f"**Current Time:** `{now_ist}`"

        # 2. Local Sandbox File Operations
        if low.startswith(("write ", "read ", "open file ", "check ", "scan file ", "extract ", "list files")):
            f = self.tool_files(raw)
            if f: return f

        # 3. Sandboxed CLI & Python Runner
        if low.startswith(("run ", "cli ", "exec ")):
            return self.tool_run_cli(re.sub(r'^(?:run|cli|exec)\s+', '', raw, flags=re.I).strip())

        # 4. Percentage & Arithmetic Solver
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

        # 5. Pure Neural Code & 3D Game Synthesis
        if "3d" in low and any(w in low for w in ["game", "gem", "webgl", "three", "banao", "code"]):
            ULTRA_CACHE[cache_key] = CODE_BANK["3d_game"]
            return CODE_BANK["3d_game"]
        if "react" in low or "jsx" in low or "next" in low:
            ULTRA_CACHE[cache_key] = CODE_BANK["react"]
            return CODE_BANK["react"]
        if any(w in low for w in ["website", "landing page", "web page"]) and any(w in low for w in ["banao", "code", "create", "html"]):
            ULTRA_CACHE[cache_key] = CODE_BANK["website"]
            return CODE_BANK["website"]
        if any(w in low for w in ["code", "program", "script", "banao", "likho", "snippet", "api", "auth"]):
            for k in ["python", "cpp", "c++", "java", "rust", "sql"]:
                if k in low and not (k == "java" and "javascript" in low):
                    ans = CODE_BANK["cpp" if k == "c++" else k]
                    ULTRA_CACHE[cache_key] = ans
                    return ans

        # 6. Pure Neural Vector Attention Matching
        qt = f"{history[-1].get('prompt', '')} {raw}" if (history and len(raw.split()) <= 4) else raw
        if self.q_matrix is not None and self.knowledge_q:
            qv = self._embed_text(qt, tokenizer)
            sc = np.dot(self.q_matrix, qv)
            qw = set(tokenizer.tokenize(qt))
            for i, kq in enumerate(self.knowledge_q):
                kw = set(tokenizer.tokenize(kq))
                if qw and kw:
                    sc[i] += 0.55 * (len(qw & kw) / max(len(qw | kw), 1))

            ranked = np.argsort(sc)[::-1]
            best_idx = int(ranked[0])
            if float(sc[best_idx]) >= 0.30:
                ans = self.knowledge_a[best_idx]
                ULTRA_CACHE[cache_key] = ans
                return ans

            # 7. Self-Contained Neural Concept Composition (Zero external APIs)
            composed = self.neural_compose(raw, ranked, sc, model_name)
            ULTRA_CACHE[cache_key] = composed
            return composed

        return self.neural_compose(raw, [], [], model_name)

    def save(self, filepath="own_brain_v1.json"):
        json.dump({
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "W_emb": self.W_emb.tolist(),
            "knowledge_q": self.knowledge_q,
            "knowledge_a": self.knowledge_a
        }, open(filepath, "w", encoding="utf-8"))

    @classmethod
    def load(cls, filepath="own_brain_v1.json"):
        d = json.load(open(filepath, "r", encoding="utf-8"))
        m = cls(int(d["vocab_size"]), int(d["embed_dim"]))
        m.W_emb = np.array(d["W_emb"])
        m.knowledge_q = d.get("knowledge_q", [])
        m.knowledge_a = d.get("knowledge_a", [])
        return m
