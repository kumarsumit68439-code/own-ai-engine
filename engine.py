import os, re, ast, html, json, time, operator, subprocess
from urllib.parse import quote_plus, unquote
from datetime import datetime
import requests
import numpy as np

SANDBOX_DIR = "/tmp/jilowa_sandbox"
os.makedirs(SANDBOX_DIR, exist_ok=True)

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

    def train_pairs(self, pairs_text, tokenizer: OwnTokenizer, epochs: int = 240, lr: float = 0.04):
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

    # --- TOOL 1: REAL-TIME WEB SEARCH (<3.5s) ---
    def tool_web_search(self, query: str) -> str:
        try:
            url = "https://duckduckgo.com"
            headers = {"User-Agent": "Mozilla/5.0 (Linux; Android 14) JilowaAI/4.0"}
            r = requests.post(url, data={"q": query}, headers=headers, timeout=3.5)
            titles = re.findall(r'<a rel="nofollow" href="([^"]+)" class=\'result-link\'>(.*?)</a>', r.text, re.S)
            snippets = re.findall(r'<td class=\'result-snippet\'>(.*?)</td>', r.text, re.S)

            if not titles:
                return f"Web search complete for `{query}`, lekin koi direct snippet nahi mila. Try simpler keywords."

            out = [f"### Live Web Search Results: `{query}`\n"]
            for idx in range(min(4, len(titles))):
                raw_link, raw_title = titles[idx]
                clean_title = re.sub(r'<.*?>', '', html.unescape(raw_title)).strip()
                clean_snip = re.sub(r'<.*?>', '', html.unescape(snippets[idx])).strip() if idx < len(snippets) else ""
                if "uddg=" in raw_link:
                    raw_link = unquote(raw_link.split("uddg=")[1].split("&")[0])
                out.append(f"**{idx+1}. {clean_title}**\n{clean_snip}\nSource: {raw_link}\n")
            return "\n".join(out)
        except Exception as e:
            return f"Web search timeout/error: {str(e)}"

    # --- TOOL 2: WEBSITE OPEN, READ & SCANNER (<3.5s) ---
    def tool_scan_website(self, target_url: str) -> str:
        if not target_url.startswith(("http://", "https://")):
            target_url = "https://" + target_url
        try:
            t0 = time.time()
            headers = {"User-Agent": "Mozilla/5.0 JilowaWebScanner/4.0"}
            r = requests.get(target_url, headers=headers, timeout=3.5)
            ms = int((time.time() - t0) * 1000)
            body = r.text

            title_m = re.search(r'<title[^>]*>(.*?)</title>', body, re.I | re.S)
            title = html.unescape(title_m.group(1)).strip() if title_m else "No Title"

            desc_m = re.search(r'<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']', body, re.I | re.S)
            desc = html.unescape(desc_m.group(1)).strip() if desc_m else "No Meta Description"

            headings = [re.sub(r'<.*?>', '', html.unescape(h)).strip() for h in re.findall(r'<h[12][^>]*>(.*?)</h[12]>', body, re.I | re.S)][:5]
            links_count = len(re.findall(r'<a\s+[^>]*href=', body, re.I))
            scripts_count = len(re.findall(r'<script', body, re.I))

            # Clean readable text preview
            text_only = re.sub(r'<(script|style)[^>]*>.*?</\1>', '', body, flags=re.I | re.S)
            text_only = re.sub(r'<[^>]+>', ' ', text_only)
            text_only = re.sub(r'\s+', ' ', html.unescape(text_only)).strip()[:320]

            sec_headers = [h for h in ["strict-transport-security", "content-security-policy", "x-frame-options"] if h in {k.lower() for k in r.headers}]

            return (
                f"### Website Scan Report: `{target_url}`\n"
                f"- **HTTP Status:** `{r.status_code}` (Loaded in `{ms}ms`)\n"
                f"- **Page Title:** {title}\n"
                f"- **Meta Description:** {desc}\n"
                f"- **Links / Scripts:** `{links_count}` links | `{scripts_count}` scripts\n"
                f"- **Security Headers Found:** `{', '.join(sec_headers) if sec_headers else 'None'}`\n"
                f"- **Top Headings:** {', '.join(headings) if headings else 'None'}\n\n"
                f"**Readable Content Preview:**\n> {text_only}..."
            )
        except Exception as e:
            return f"Website scan failed for `{target_url}`: {str(e)}"

    # --- TOOL 3: SANDBOXED CLI & CODE EXECUTION (<3s) ---
    def tool_run_cli_or_code(self, raw_cmd: str) -> str:
        # Block dangerous commands to protect server secrets
        forbidden = ["env", "printenv", "mongo", "hf_", "rm -rf", "curl", "wget", "cat /", "proc/", "import os", "import subprocess", "open("]
        low_c = raw_cmd.lower()
        if any(bad in low_c for bad in forbidden):
            return "Security Block: System environment, network, and root filesystem commands are restricted in the public sandbox."

        try:
            # If user wrote Python code or python command
            if raw_cmd.startswith(("python ", "python3 ")):
                cmd_list = ["python3", "-c", raw_cmd.split(" ", 1)[1].strip("'\"")]
            elif any(kw in raw_cmd for kw in ["print(", "def ", "for ", "import math", "import json"]):
                cmd_list = ["python3", "-c", raw_cmd]
            else:
                # Safe shell utilities inside sandbox directory
                allowed_bins = ("ls", "pwd", "echo", "date", "uname", "wc", "head", "tail", "cat")
                first_word = raw_cmd.split()[0]
                if first_word not in allowed_bins:
                    return f"Sandbox CLI supports `{', '.join(allowed_bins)}` or Python code execution (`print(2+2)`)."
                cmd_list = raw_cmd.split()

            proc = subprocess.run(
                cmd_list,
                cwd=SANDBOX_DIR,
                env={"PATH": "/usr/local/bin:/usr/bin:/bin"},
                capture_output=True,
                text=True,
                timeout=3
            )
            out = (proc.stdout or proc.stderr or "(No output)").strip()[:1000]
            return f"### Sandbox Execution Output (Exit `{proc.returncode}`)\n```text\n{out}\n```"
        except subprocess.TimeoutExpired:
            return "Execution stopped: 3-second sandbox timeout exceeded."
        except Exception as e:
            return f"Execution Error: {str(e)}"

    # --- TOOL 4: SANDBOX FILE READ / WRITE / CHECK ---
    def tool_file_ops(self, raw: str) -> str:
        low = raw.lower()
        if low.startswith("list files") or low == "files":
            files = os.listdir(SANDBOX_DIR)
            return f"### Sandbox Workspace Files\n`{', '.join(files) if files else 'No files yet'}`"

        write_m = re.match(r'write\s+([a-zA-Z0-9_\-\.]+)\s*:\s*(.+)', raw, re.I | re.S)
        if write_m:
            fname, content = write_m.group(1), write_m.group(2)
            fpath = os.path.join(SANDBOX_DIR, fname)
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(content)
            return f"File **`{fname}`** saved (`{len(content)}` bytes) in sandbox workspace."

        read_m = re.match(r'(?:read|check)\s+([a-zA-Z0-9_\-\.]+)', raw, re.I)
        if read_m:
            fname = read_m.group(1)
            fpath = os.path.join(SANDBOX_DIR, fname)
            if not os.path.exists(fpath):
                return f"File `{fname}` not found in sandbox."
            data = open(fpath, "r", encoding="utf-8").read()[:1000]
            return f"### File Content: `{fname}`\n```\n{data}\n```"
        return ""

    # --- MASTER AGENTIC ROUTER ---
    def reason_and_reply(self, prompt: str, tokenizer: OwnTokenizer, history=None) -> str:
        raw = prompt.strip()
        low = raw.lower()

        # 1. File Read / Write / Check
        if low.startswith(("write ", "read ", "check ", "list files")):
            f_res = self.tool_file_ops(raw)
            if f_res:
                return f_res

        # 2. Website Open & Scan (detects URL or scan/open command)
        url_match = re.search(r'(https?://[^\s]+|[a-zA-Z0-9\-]+\.(?:com|in|org|net|io|app|space|ai)[^\s]*)', raw)
        if url_match and any(w in low for w in ["scan", "open", "check", "read", "website", "url", "http"]):
            return self.tool_scan_website(url_match.group(1))

        # 3. Live Web Search
        if low.startswith(("search ", "web search ", "google ", "find ")):
            q = re.sub(r'^(?:web\s+search|search|google|find)\s+', '', raw, flags=re.I).strip()
            return self.tool_web_search(q)

        # 4. CLI Command & Code Execution
        if low.startswith(("run ", "cli ", "exec ")):
            cmd = re.sub(r'^(?:run|cli|exec)\s+', '', raw, flags=re.I).strip()
            return self.tool_run_cli_or_code(cmd)

        # 5. Math & Percentage Reasoning
        pct_match = re.search(r'(\d+(?:\.\d+)?)\s*%\s*(?:of|ka)\s*(\d+(?:\.\d+)?)', low)
        if pct_match:
            p, val = float(pct_match.group(1)), float(pct_match.group(2))
            res = (p / 100.0) * val
            res = int(res) if res.is_integer() else round(res, 4)
            return f"**Calculation:** `({p}/100) × {val}` = **`{res}`**"

        for m in re.findall(r'[0-9\+\-\*\/\(\)\.\s\^%]+', low):
            clean_m = m.strip().replace("^", "**")
            if any(op in clean_m for op in ["+", "-", "*", "/", "%"]) and any(ch.isdigit() for ch in clean_m):
                try:
                    ans = safe_math_eval(clean_m)
                    ans = int(ans) if isinstance(ans, float) and ans.is_integer() else round(ans, 6)
                    return f"**Math Result:** `{clean_m}` = **`{ans}`**"
                except Exception:
                    pass

        # 6. Instant Code Synthesis
        if any(k in low for k in ["code", "program", "script", "banao", "likho"]) and any(l in low for l in ["python", "html", "javascript", "js", "mongo"]):
            if "python" in low:
                return "### Python FastAPI Server\n```python\nfrom fastapi import FastAPI\napp = FastAPI()\n\n@app.get('/')\ndef root():\n    return {'status': 'ok', 'ai': 'Jilowa-v4'}\n```"
            if "html" in low:
                return "### Modern HTML Starter\n```html\n<!DOCTYPE html>\n<html><body style='background:#0b0b0c;color:#fff;font-family:sans-serif'><h1>Jilowa AI v4</h1></body></html>\n```"
            if "javascript" in low or "js" in low:
                return "### JavaScript Fetch Snippet\n```javascript\nconst res = await fetch('/api/chat', { method: 'POST', body: JSON.stringify({ prompt: 'hi' }) });\nconsole.log(await res.json());\n```"

        # 7. Fast Neural Vector + Keyword Matching
        query_text = raw
        if history and len(raw.split()) <= 4:
            last_q = history[-1].get("prompt", "")
            if last_q:
                query_text = f"{last_q} {raw}"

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

        # 8. Smart Web Search Auto-Fallback for Unknown Questions
        if len(raw.split()) >= 2:
            return self.tool_web_search(raw)

        return "Main **Jilowa AI v4** hoon! Mujhse `search <topic>`, `scan <url>`, `run <python/cli>`, ya `write file.txt: content` try karein."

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
