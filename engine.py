import os, re, ast, json, time, zipfile, operator, tempfile, subprocess
from zoneinfo import ZoneInfo
from datetime import datetime

SANDBOX_DIR = os.path.join(tempfile.gettempdir(), "jilowa_sandbox")
os.makedirs(SANDBOX_DIR, exist_ok=True)

QA_QA_SYSTEM_PROMPT = (
    "You are Jilowa AI, a precise, helpful assistant created by Sumit Jilowa. "
    "RULES: 1) Answer ONLY what the user asked without going off-topic. "
    "2) Reply in the exact language of the user (Hindi, Hinglish, or English). "
    "3) DO NOT write any code or HTML unless the user explicitly asks for code. "
    "4) Be clear and structured like Claude. Never mention third-party AI companies."
)

CODE_QA_SYSTEM_PROMPT = (
    "You are Jilowa AI Code Architect, created by Sumit Jilowa. "
    "Provide clean, complete, runnable code matching the user request inside ```html or ```python blocks. "
    "Never mention third-party AI companies."
)

CODE_KEYWORDS = {
    "code", "program", "script", "html", "css", "javascript", "js", "python",
    "react", "java", "cpp", "rust", "sql", "api", "website", "webpage",
    "game", "3d", "app", "function", "bug", "error", "banao", "likho", "coding"
}

class OwnTokenizer:
    def __init__(self, text=""):
        self.pad, self.unk = "<PAD>", "<UNK>"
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

class OwnBrainModel:
    def __init__(self, vocab_size: int = 100, embed_dim: int = 128):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.knowledge_q = []
        self.knowledge_a = []
        self.brain_7b = None
        self.custom_tok = None
        self.custom_mod = None
        self._init_7b_brain()
        self._init_3b_brain()
        self._init_custom_brain()

    def _init_3b_brain(self):
        try:
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama
            p3 = hf_hub_download(
                repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
                filename="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
            )
            self.brain_3b = Llama(model_path=p3, n_ctx=2048, n_threads=2, verbose=False)
            print("✅ Self-Hosted 3B Fast Brain Loaded!")
        except Exception as e:
            self.brain_3b = None
            print("3B Brain standby:", e)

    def _run_3b(self, prompt: str) -> str:
        if not getattr(self, "brain_3b", None):
            return ""
        try:
            out = self.brain_3b.create_chat_completion(
                messages=[{"role": "system", "content": QA_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                max_tokens=700, temperature=0.25, top_p=0.9, repeat_penalty=1.18
            )
            return out["choices"][0]["message"]["content"].strip()
        except Exception:
            return ""

    def _init_7b_brain(self):
        # 100% Self-Hosted 7-Billion Parameter Brain (Zero External API Key)
        try:
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama
            model_path = hf_hub_download(
                repo_id="Qwen/Qwen2.5-7B-Instruct-GGUF",
                filename="qwen2.5-7b-instruct-q4_k_m.gguf"
            )
            self.brain_7b = Llama(
                model_path=model_path,
                n_ctx=2048,
                n_threads=2,
                verbose=False
            )
            print("✅ Self-Hosted 7B Brain Loaded Successfully!")
        except Exception as e:
            print("7B Brain init notice:", e)

    def _init_custom_brain(self):
        # Your Custom Trained Model (sumit-orp/jilowa-brain-v1)
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            mid = "sumit-orp/jilowa-brain-v1"
            self.custom_tok = AutoTokenizer.from_pretrained(mid)
            self.custom_mod = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32)
            print("✅ Custom Trained Brain (jilowa-brain-v1) Loaded!")
        except Exception as e:
            print("Custom Brain standby:", e)

    def _rebuild_matrix(self, tokenizer):
        pass

    def add_live_knowledge(self, q: str, a: str, tokenizer):
        self.knowledge_q.append(q.strip())
        self.knowledge_a.append(a.strip())

    def _run_7b(self, prompt: str, history=None) -> str:
        if not self.brain_7b:
            return ""
        try:
            msgs = [{"role": "system", "content": QA_SYSTEM_PROMPT}]
            if self.knowledge_q:
                learned = "\n".join([f"Q: {q} -> A: {a}" for q, a in zip(self.knowledge_q[-5:], self.knowledge_a[-5:])])
                msgs.append({"role": "system", "content": f"Learned Knowledge:\n{learned}"})
            if history:
                for h in history[-2:]:
                    if h.get("prompt"):
                        msgs.append({"role": "user", "content": h["prompt"]})
            msgs.append({"role": "user", "content": prompt})

            out = self.brain_7b.create_chat_completion(
                messages=msgs,
                max_tokens=900,
                temperature=0.25, top_p=0.9, repeat_penalty=1.18
            )
            return out["choices"][0]["message"]["content"].strip()
        except Exception:
            return ""

    def _run_custom(self, prompt: str) -> str:
        if not self.custom_mod or not self.custom_tok:
            return ""
        try:
            text = f"<|im_start|>system\n{QA_SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            inputs = self.custom_tok(text, return_tensors="pt")
            out = self.custom_mod.generate(**inputs, max_new_tokens=360, do_sample=True, temperature=0.25, top_p=0.9, repeat_penalty=1.18)
            return self.custom_tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        except Exception:
            return ""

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
            p = subprocess.run(clist, cwd=SANDBOX_DIR, env={"PATH": "/usr/local/bin:/usr/bin:/bin"}, capture_output=True, text=True, timeout=3)
            return f"### Sandbox Output (Exit `{p.returncode}`)\n```text\n{(p.stdout or p.stderr or '(empty)').strip()[:1000]}\n```"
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

        # 1. Sandboxed File & CLI Tools
        if low.startswith(("write ", "read ", "open file ", "check ", "scan file ", "list files")):
            f = self.tool_files(raw)
            if f: return f
        if low.startswith(("run ", "cli ", "exec ")):
            return self.tool_run_cli(re.sub(r'^(?:run|cli|exec)\s+', '', raw, flags=re.I).strip())

        # 2. Model Routing (100% Self-Hosted, Zero External API Keys)
        if model_name == "god-20b":
            ans = self._run_custom(raw) or self._run_7b(raw, history=history)
        elif model_name == "hyper-1s":
            ans = self._run_3b(raw) or self._run_7b(raw, history=history) or self._run_custom(raw)
        else:
            ans = self._run_7b(raw, history=history) or self._run_3b(raw) or self._run_custom(raw)

        if ans:
            ans = re.sub(r'\b(Qwen|Alibaba|Meta|Llama|OpenAI|Anthropic|ChatGPT)\b', 'Jilowa AI', ans, flags=re.I)
            return ans

        return f"**Jilowa {model_name}** 7B neural weights are loading into memory (~30s). Please send your prompt again!"

    @classmethod
    def load(cls, filepath="own_brain_v1.json"):
        return cls()
