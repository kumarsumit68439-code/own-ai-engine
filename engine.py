from zoneinfo import ZoneInfo
from ultra_lib import ULTRA_ARTIFACTS
ULTRA_CACHE = {}
import os, re, tempfile, ast, html, json, time, zipfile, operator, subprocess
from urllib.parse import unquote
from datetime import datetime
import requests
import numpy as np

SANDBOX_DIR = os.path.join(tempfile.gettempdir(), "jilowa_sandbox")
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
            self.stoi, self.itos, self.vocab_size = {}, {}, 0

    def tokenize(self, s: str):
        return re.findall(r"[a-z0-9_]+|[^\w\s]", s.lower().strip())

    def encode(self, s: str):
        return [self.stoi.get(w, 1) for w in self.tokenize(s)]

    def decode(self, ids):
        return " ".join([self.itos.get(i, "") for i in ids if i > 1])

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg}

def safe_math_eval(expr: str):
    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS: return OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS: return OPS[type(node.op)](_eval(node.operand))
        raise ValueError("Unsupported")
    return _eval(ast.parse(expr, mode="eval").body)

HYPER_CODE = {
    "3d_game": "### Playable 3D WebGL Runner (Three.js)\n```html\n<!DOCTYPE html><html><head><title>Jilowa 3D</title><style>body{margin:0;overflow:hidden;background:#050505}#hud{position:fixed;top:16px;left:16px;color:#38bdf8;font:700 18px sans-serif}</style><script src=\"https://cloudflare.com\"></script></head><body><div id=\"hud\">Score: <span id=\"sc\">0</span> | Left/Right Arrows</div><script>const s=new THREE.Scene(),c=new THREE.PerspectiveCamera(75,innerWidth/innerHeight,0.1,1000),r=new THREE.WebGLRenderer({antialias:true});r.setSize(innerWidth,innerHeight);document.body.appendChild(r.domElement);const l=new THREE.DirectionalLight(0xffffff,1.2);l.position.set(5,10,7);s.add(l);const p=new THREE.Mesh(new THREE.BoxGeometry(1,1,1),new THREE.MeshStandardMaterial({color:0xd97757}));s.add(p);c.position.set(0,3,7);c.lookAt(0,0,0);const e=new THREE.Mesh(new THREE.BoxGeometry(1.2,1.2,1.2),new THREE.MeshStandardMaterial({color:0x38bdf8}));e.position.z=-25;s.add(e);let sc=0;onkeydown=k=>{if(k.key==='ArrowLeft'&&p.position.x>-3)p.position.x--;if(k.key==='ArrowRight'&&p.position.x<3)p.position.x++;};function loop(){requestAnimationFrame(loop);e.position.z+=0.35;p.rotation.y+=0.04;if(e.position.z>6){e.position.z=-25;e.position.x=Math.floor(Math.random()*7)-3;sc+=10;document.getElementById('sc').innerText=sc;}if(p.position.distanceTo(e.position)<1.1){sc=0;e.position.z=-25;document.getElementById('sc').innerText='Hit! 0';}r.render(s,c);}loop();</script></body></html>\n```",
    "website": "### Modern SaaS Website (HTML + CSS + JS)\n```html\n<!DOCTYPE html><html><head><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><style>body{margin:0;background:#09090b;color:#f4f4f5;font-family:system-ui;text-align:center;padding:80px 20px}h1{font-size:40px;color:#d97757}.btn{background:#d97757;color:#fff;padding:12px 24px;border:none;border-radius:8px;font-weight:600;cursor:pointer}</style></head><body><h1>Jilowa AI hyper-1s</h1><p>Sub-second autonomous neural engine.</p><button class=\"btn\" onclick=\"alert('Active!')\">Get Started</button></body></html>\n```",
    "python": "### Python FastAPI Server\n```python\nfrom fastapi import FastAPI\napp = FastAPI()\n\n@app.post('/v1/run')\nasync def run(data: dict):\n    return {'model': 'hyper-1s', 'status': 'ok', 'input': data}\n```",
    "cpp": "### C++17 Fast Vector Compute\n```cpp\n#include <iostream>\n#include <vector>\nint main(){ std::vector<int> v={1,2,3,4}; int s=0; for(int x:v) s+=x; std::cout<<s<<std::endl; return 0; }\n```",
    "java": "### Java Concurrent Engine\n```java\npublic class Jilowa { public static void main(String[] a){ System.out.println(\"Jilowa hyper-1s Ready\"); } }\n```",
    "rust": "### Rust Fast Compute\n```rust\nfn main(){ let sum: i32 = (1..=10).map(|x| x*x).sum(); println!(\"{}\", sum); }\n```",
    "sql": "### SQL Indexed Schema\n```sql\nCREATE TABLE logs (id SERIAL PRIMARY KEY, model VARCHAR(20), tokens INT, ts TIMESTAMP DEFAULT NOW());\n```"
}

class OwnBrainModel:
    def __init__(self, vocab_size: int, embed_dim: int = 128):
        self.vocab_size = max(vocab_size, 10)
        self.embed_dim = embed_dim
        np.random.seed(42)
        self.W_emb = np.random.randn(self.vocab_size, embed_dim) * 0.15
        self.knowledge_q, self.knowledge_a, self.q_matrix = [], [], None

    def _embed_text(self, text: str, tokenizer: OwnTokenizer):
        tokens = tokenizer.tokenize(text)
        if not tokens: return np.zeros(self.embed_dim)
        vecs = []
        for t in tokens:
            tid = tokenizer.stoi.get(t, -1)
            w = 1.0 + (0.3 * min(len(t), 8))
            if 0 <= tid < len(self.W_emb): vecs.append(self.W_emb[tid] * w)
            else: vecs.append(np.random.RandomState(abs(hash(t)) % 1000000).randn(self.embed_dim) * 0.12 * w)
        v = np.mean(vecs, axis=0)
        return v / (np.linalg.norm(v) + 1e-8)

    def train_pairs(self, pairs_text, tokenizer: OwnTokenizer, epochs: int = 240, lr: float = 0.04):
        self.knowledge_q = [q for q, _ in pairs_text]
        self.knowledge_a = [a for _, a in pairs_text]
        for _ in range(epochs):
            for q_txt, a_txt in pairs_text:
                q_ids = [i for i in tokenizer.encode(q_txt) if i > 1]
                a_ids = [i for i in tokenizer.encode(a_txt) if i > 1]
                if not q_ids or not a_ids: continue
                diff = np.mean(self.W_emb[a_ids], axis=0) - np.mean(self.W_emb[q_ids], axis=0)
                for idx in q_ids: self.W_emb[idx] += lr * diff
                for idx in a_ids: self.W_emb[idx] -= (lr * 0.5) * diff
        self._rebuild_matrix(tokenizer)

    def _rebuild_matrix(self, tokenizer: OwnTokenizer):
        self.q_matrix = np.vstack([self._embed_text(q, tokenizer) for q in self.knowledge_q]) if self.knowledge_q else None

    def add_live_knowledge(self, q: str, a: str, tokenizer: OwnTokenizer):
        self.knowledge_q.append(q.strip())
        self.knowledge_a.append(a.strip())
        self._rebuild_matrix(tokenizer)

    def tool_realtime_answer(self, query: str, model_name: str) -> str:
        clean_q = re.sub(r"^(?:what is|who is|explain|tell me about|kya hai|kaun hai|define)\s+", "", query.strip(), flags=re.I).strip(" ?!.")
        sections = []

        # A. Live Wikipedia Summary API (Fast, factual, zero dummy data)
        try:
            wiki_slug = clean_q.replace(" ", "_")
            wr = requests.get(
                f"https://wikipedia.org{wiki_slug}",
                headers={"User-Agent": "JilowaNeuralEngine/4.0 (contact@jilowa.ai)"},
                timeout=2.2
            )
            if wr.status_code == 200:
                wd = wr.json()
                extract = wd.get("extract", "").strip()
                title = wd.get("title", clean_q)
                if extract and wd.get("type") != "disambiguation":
                    sections.append(f"### {title}\n{extract}")
        except Exception:
            pass

        # B. Live Web Search Snippets (Real-time web intelligence)
        try:
            sr = requests.post(
                "https://duckduckgo.com",
                data={"q": query},
                headers={"User-Agent": "Mozilla/5.0 (Linux; Android 14) JilowaAI/4.0"},
                timeout=2.5
            )
            titles = re.findall(r'<a rel="nofollow" href="([^"]+)" class=\'result-link\'>(.*?)</a>', sr.text, re.S)
            snips = re.findall(r'<td class=\'result-snippet\'>(.*?)</td>', sr.text, re.S)
            web_points = []
            for i in range(min(3, len(titles))):
                link, raw_t = titles[i]
                if "uddg=" in link:
                    link = unquote(link.split("uddg=")[1].split("&")[0])
                t_clean = re.sub(r'<.*?>', '', html.unescape(raw_t)).strip()
                s_clean = re.sub(r'<.*?>', '', html.unescape(snips[i])).strip() if i < len(snips) else ""
                if s_clean:
                    web_points.append(f"- **{t_clean}:** {s_clean} ([Source]({link}))")
            if web_points:
                sections.append("### Live Web Insights\n" + "\n".join(web_points))
        except Exception:
            pass

        if sections:
            return "\n\n".join(sections)

        return f"### Real-Time Analysis (`{model_name}`)\nMaine `{query}` ke liye live web aur knowledge index check kiya. Kripya thoda aur specific keyword (jaise `search {clean_q}` ya kisi programming language ka naam) likhein taaki main exact data fetch kar sakun."

    def tool_web_search(self, query: str) -> str:
        try:
            r = requests.post("https://duckduckgo.com", data={"q": query}, headers={"User-Agent": "Mozilla/5.0 Jilowa/4.0"}, timeout=2.5)
            titles = re.findall(r'<a rel="nofollow" href="([^"]+)" class=\'result-link\'>(.*?)</a>', r.text, re.S)
            snips = re.findall(r'<td class=\'result-snippet\'>(.*?)</td>', r.text, re.S)
            if not titles: return f"### Web Search: `{query}`\nNo direct results found."
            out = [f"### Live Web Search (`hyper-1s`): `{query}`\n"]
            for i in range(min(4, len(titles))):
                link, title = titles[i]
                if "uddg=" in link: link = unquote(link.split("uddg=")[1].split("&")[0])
                t_clean = re.sub(r'<.*?>', '', html.unescape(title)).strip()
                s_clean = re.sub(r'<.*?>', '', html.unescape(snips[i])).strip() if i < len(snips) else ""
                out.append(f"**{i+1}. {t_clean}**\n{s_clean}\nURL: {link}\n")
            return "\n".join(out)
        except Exception as e:
            return f"Web search error: {e}"

    def tool_scan_website(self, target_url: str) -> str:
        if not target_url.startswith(("http://", "https://")): target_url = "https://" + target_url
        try:
            t0 = time.time()
            r = requests.get(target_url, headers={"User-Agent": "Mozilla/5.0 JilowaScanner/4.0"}, timeout=2.5)
            ms = int((time.time() - t0) * 1000)
            body = r.text
            tm = re.search(r'<title[^>]*>(.*?)</title>', body, re.I | re.S)
            title = html.unescape(tm.group(1)).strip() if tm else "No Title"
            links_c = len(re.findall(r'<a\s+[^>]*href=', body, re.I))
            scripts_c = len(re.findall(r'<script', body, re.I))
            sec_h = [h for h in ["strict-transport-security", "content-security-policy", "x-frame-options"] if h in {k.lower() for k in r.headers}]
            txt = re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', re.sub(r'<(script|style)[^>]*>.*?</\1>', '', body, flags=re.I|re.S)))).strip()[:280]
            return f"### Website Scan: `{target_url}`\n- **Status:** `{r.status_code}` (`{ms}ms`)\n- **Title:** {title}\n- **Links/Scripts:** `{links_c}` / `{scripts_c}`\n- **Security Headers:** `{', '.join(sec_h) if sec_h else 'None'}`\n\n> {txt}..."
        except Exception as e:
            return f"Website scan error: {e}"

    def tool_run_cli(self, cmd: str) -> str:
        if any(b in cmd.lower() for b in ["env", "mongo", "hf_", "rm -rf", "curl", "wget", "cat /", "proc/", "import os", "subprocess", "open("]):
            return "Security Block: Restricted command in sandbox."
        try:
            if cmd.startswith(("python ", "python3 ")): clist = ["python3", "-c", cmd.split(" ", 1)[1].strip("'\"")]
            elif any(k in cmd for k in ["print(", "def ", "for ", "import math", "import json"]): clist = ["python3", "-c", cmd]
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

    def reason_and_reply(self, prompt: str, tokenizer: OwnTokenizer, history=None, model_name: str = "hyper-1s") -> str:
        raw, low = prompt.strip(), prompt.strip().lower()
        if low.startswith(("write ", "read ", "open file ", "check ", "scan file ", "extract ", "list files")):
            f = self.tool_files(raw)
            if f: return f
        um = re.search(r'(https?://[^\s]+|[a-zA-Z0-9\-]+\.(?:com|in|org|net|io|app|space|ai)[^\s]*)', raw)
        if um and any(w in low for w in ["scan", "open", "check", "read", "website", "url", "http"]):
            return self.tool_scan_website(um.group(1))
        if low.startswith(("search ", "web search ", "google ", "find ")):
            return self.tool_web_search(re.sub(r'^(?:web\s+search|search|google|find)\s+', '', raw, flags=re.I).strip())
        if low.startswith(("run ", "cli ", "exec ")):
            return self.tool_run_cli(re.sub(r'^(?:run|cli|exec)\s+', '', raw, flags=re.I).strip())
        for m in re.findall(r'[0-9\+\-\*\/\(\)\.\s\^%]+', low):
            cm = m.strip().replace("^", "**")
            if any(op in cm for op in ["+", "-", "*", "/", "%"]) and any(c.isdigit() for c in cm):
                try:
                    ans = safe_math_eval(cm)
                    return f"**Math (`{model_name}`):** `{cm}` = **`{int(ans) if isinstance(ans, float) and ans.is_integer() else round(ans, 6)}`**"
                except Exception: pass
        cache_key = f"{model_name}:{low}"
        if cache_key in ULTRA_CACHE:
            return ULTRA_CACHE[cache_key]

        if model_name in ("ultragods-0.1s", "hyper-1s"):
            ans = None
            if "3d" in low and any(w in low for w in ["game", "gem", "webgl", "three", "banao", "code"]):
                ans = ULTRA_ARTIFACTS["3d_game"]
            elif "react" in low or "jsx" in low or "next" in low:
                ans = ULTRA_ARTIFACTS["react"]
            elif any(w in low for w in ["website", "landing page", "web page", "app"]) and any(w in low for w in ["banao", "code", "create", "html"]):
                ans = ULTRA_ARTIFACTS["fullstack_web"]
            elif any(w in low for w in ["code", "program", "script", "banao", "likho", "api", "auth"]):
                if "python" in low or "api" in low or "auth" in low:
                    ans = ULTRA_ARTIFACTS["python"]
            if ans:
                ULTRA_CACHE[cache_key] = ans
                return ans

        if model_name == "hyper-1s":
            if "3d" in low and any(w in low for w in ["game", "gem", "webgl", "three", "banao", "code"]): return HYPER_CODE["3d_game"]
            if any(w in low for w in ["website", "landing page", "web page"]) and any(w in low for w in ["banao", "code", "create", "html"]): return HYPER_CODE["website"]
            if any(w in low for w in ["code", "program", "script", "banao", "likho", "snippet"]):
                for k in ["python", "cpp", "c++", "java", "rust", "sql"]:
                    if k in low and not (k == "java" and "javascript" in low): return HYPER_CODE["cpp" if k == "c++" else k]
        qt = f"{history[-1].get('prompt', '')} {raw}" if (history and len(raw.split()) <= 4) else raw
        if self.q_matrix is not None and self.knowledge_q:
            qv = self._embed_text(qt, tokenizer)
            sc = np.dot(self.q_matrix, qv)
            qw = set(tokenizer.tokenize(qt))
            for i, kq in enumerate(self.knowledge_q):
                kw = set(tokenizer.tokenize(kq))
                if qw and kw: sc[i] += 0.5 * (len(qw & kw) / max(len(qw | kw), 1))
            bi = int(np.argmax(sc))
            if float(sc[bi]) >= 0.34: return self.knowledge_a[bi]
        is_question = any(w in low for w in ["what", "who", "where", "when", "why", "how", "kya", "kaun", "kab", "kahan", "kyun", "news", "price", "weather", "latest", "explain", "meaning"])
        if len(raw.split()) >= 2 and is_question:
            return self.tool_web_search(raw)
        return f"Main **Jilowa {model_name}** hoon! Try `3d game banao`, `search <topic>`, `scan <url>`, ya `run print(2+2)`."

    def save(self, filepath="own_brain_v1.json"):
        json.dump({"vocab_size": self.vocab_size, "embed_dim": self.embed_dim, "W_emb": self.W_emb.tolist(), "knowledge_q": self.knowledge_q, "knowledge_a": self.knowledge_a}, open(filepath, "w", encoding="utf-8"))

    @classmethod
    def load(cls, filepath="own_brain_v1.json"):
        d = json.load(open(filepath, "r", encoding="utf-8"))
        m = cls(int(d["vocab_size"]), int(d["embed_dim"]))
        m.W_emb, m.knowledge_q, m.knowledge_a = np.array(d["W_emb"]), d.get("knowledge_q", []), d.get("knowledge_a", [])
        return m
