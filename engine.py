import os, re, gc, ast, json, time, tempfile, subprocess
from zoneinfo import ZoneInfo
from datetime import datetime

SANDBOX_DIR = os.path.join(tempfile.gettempdir(), "jilowa_sandbox")
os.makedirs(SANDBOX_DIR, exist_ok=True)

QA_SYSTEM_PROMPT = (
    "You are Jilowa AI (active model: {model_name}), created by Sumit Jilowa. "
    "Current Live Date & Time (India IST): {live_dt}. "
    "STRICT RULES: "
    "1) Answer ONLY what the user asked—never invent unrelated topics or extra stories. "
    "2) Match the user's exact language: if user writes in Hinglish (Hindi in Roman script like 'kya haal hai'), reply in clean Hinglish; if Hindi Devanagari, reply in Hindi; if English, reply in English. "
    "3) Do NOT output programming code unless the user explicitly asks you to write/create/generate code. "
    "4) Never mention Qwen, Gemma, Google, Alibaba, DeepSeek, Meta, Llama, OpenAI, Anthropic, ChatGPT, or GPT."
)

CODE_SYSTEM_PROMPT = (
    "You are Jilowa AI Code Architect (active model: {model_name}), created by Sumit Jilowa. "
    "Current Live Date & Time (India IST): {live_dt}. "
    "Provide clean, complete, runnable code matching the user's exact request inside a single ```html or ```python block. "
    "Never mention external AI companies."
)

BRAIN_REGISTRY = {
    "ultragods-0.1s": ("Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q4_k_m.gguf"),
    "Sonnet-0.1":     ("bartowski/gemma-2-9b-it-GGUF", "gemma-2-9b-it-Q4_K_M.gguf"),
    "hyper-1s":       ("Qwen/Qwen2.5-Coder-7B-Instruct-GGUF", "qwen2.5-coder-7b-instruct-q4_k_m.gguf"),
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
        self.knowledge_q = list()
        self.knowledge_a = list()
        self.active_slot = None
        self.active_llm = None
        self.custom_tok = None
        self.custom_mod = None
        self._load_gguf_slot("ultragods-0.1s")
        self._init_custom_brain()

    def _get_ist_now(self) -> str:
        return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")

    def _load_gguf_slot(self, slot_name: str):
        if slot_name not in BRAIN_REGISTRY:
            slot_name = "ultragods-0.1s"
        if self.active_slot == slot_name and self.active_llm is not None:
            return self.active_llm
        try:
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama
            if self.active_llm is not None:
                del self.active_llm
                self.active_llm = None
                gc.collect()
            repo_id, filename = BRAIN_REGISTRY[slot_name]
            path = hf_hub_download(repo_id=repo_id, filename=filename)
            self.active_llm = Llama(model_path=path, n_ctx=2048, n_threads=2, verbose=False)
            self.active_slot = slot_name
            print(f"✅ Active Brain Loaded: {slot_name}")
            return self.active_llm
        except Exception as e:
            print(f"Brain swap notice ({slot_name}):", e)
            return self.active_llm

    def _init_custom_brain(self):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            mid = "sumit-orp/jilowa-brain-v1"
            self.custom_tok = AutoTokenizer.from_pretrained(mid)
            self.custom_mod = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32)
            print("✅ Custom Trained Brain (jilowa-brain-v1) Loaded for god-20b!")
        except Exception as e:
            print("Custom Brain standby:", e)

    def _rebuild_matrix(self, tokenizer):
        pass

    def add_live_knowledge(self, q: str, a: str, tokenizer):
        self.knowledge_q.append(q.strip())
        self.knowledge_a.append(a.strip())

    def _is_code_request(self, prompt: str) -> bool:
        low = prompt.lower().strip()
        # Capability questions like "kya tum python code generate kar sakte ho?" are Q&A, not code generation
        if low.startswith(("kya tum", "can you", "do you", "are you able", "kya aap")):
            if not any(v in low for v in ["likho", "banao", "give me", "write a", "create a", "make a", "generate a"]):
                return False
        code_verbs = ("write ", "create ", "generate ", "make ", "build ", "code ", "script ", "program ", "fix ")
        code_nouns = ("html", "css", "javascript", "python", "react", "java", "cpp", "c++", "rust", "sql", "website", "game", "3d", "banao", "likho")
        return any(v in low for v in code_verbs) and any(n in low for n in code_nouns) or low.endswith(("banao", "likho", "code"))

    def _clean_output(self, text: str, wants_code: bool) -> str:
        text = re.sub(r'<think>[\s\S]*?</think>', '', text).strip()
        text = re.sub(r'\b(Qwen|Alibaba|Gemma|Google|DeepSeek|Meta|Llama|OpenAI|Anthropic|ChatGPT|GPT)\b', 'Jilowa AI', text, flags=re.I)
        if not wants_code and "```" in text:
            text = re.sub(r'```[\s\S]*?```', '', text).strip()
        return text.strip()

    def _run_gguf(self, slot_name: str, prompt: str, wants_code: bool, model_name: str, history=None) -> str:
        llm = self._load_gguf_slot(slot_name)
        if not llm:
            return ""
        try:
            sys_p = (CODE_SYSTEM_PROMPT if wants_code else QA_SYSTEM_PROMPT).format(
                model_name=model_name, live_dt=self._get_ist_now()
            )
            msgs = [{"role": "system", "content": sys_p}]
            if self.knowledge_q:
                learned = "\n".join([f"Q: {q} -> A: {a}" for q, a in zip(self.knowledge_q[-4:], self.knowledge_a[-4:])])
                msgs.append({"role": "system", "content": f"Verified Facts:\n{learned}"})
            if history:
                for h in history[-2:]:
                    if h.get("prompt"):
                        msgs.append({"role": "user", "content": h["prompt"]})
            msgs.append({"role": "user", "content": prompt})

            out = llm.create_chat_completion(
                messages=msgs,
                max_tokens=900 if wants_code else 450,
                temperature=0.15,
                top_p=0.85,
                repeat_penalty=1.22,
                stop=["User:", "\nUser:", "<|im_end|>", "<end_of_turn>"]
            )
            choices = out.get("choices", list())
            return choices[0]["message"]["content"].strip() if choices else ""
        except Exception as e:
            print("GGUF inference error:", e)
            return ""

    def _run_custom_only(self, prompt: str, wants_code: bool, model_name: str) -> str:
        if not self.custom_mod or not self.custom_tok:
            self._init_custom_brain()
        if not self.custom_mod or not self.custom_tok:
            return "**god-20b** (Your Custom Trained Brain) is warming up. Please retry in 10 seconds!"
        try:
            sys_p = (CODE_SYSTEM_PROMPT if wants_code else QA_SYSTEM_PROMPT).format(
                model_name=model_name, live_dt=self._get_ist_now()
            )
            text = f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            inputs = self.custom_tok(text, return_tensors="pt")
            in_len = inputs["input_ids"].shape[1]
            out = self.custom_mod.generate(
                **inputs,
                max_new_tokens=450 if wants_code else 220,
                do_sample=True,
                temperature=0.15,
                top_p=0.85,
                repetition_penalty=1.22
            )
            gen_ids = out[0][in_len:]
            return self.custom_tok.decode(gen_ids, skip_special_tokens=True).strip()
        except Exception as e:
            return f"**god-20b** notice: {e}"

    def tool_run_cli(self, cmd: str) -> str:
        if any(b in cmd.lower() for b in ["env", "mongo", "hf_", "rm -rf", "curl", "wget", "cat /", "proc/", "import os", "subprocess", "open("]):
            return "Security Block: Restricted command in sandbox."
        try:
            parts = cmd.split()
            if cmd.startswith(("python ", "python3 ")):
                clist = ["python3", "-c", cmd.split(" ", 1)[1].strip("'\"")]
            elif any(k in cmd for k in ["print(", "def ", "for ", "import math", "import json"]):
                clist = ["python3", "-c", cmd]
            else:
                if not parts or parts[0] not in ("ls", "pwd", "echo", "date", "uname", "wc", "head", "tail", "cat"):
                    return "Allowed CLI: `ls, pwd, echo, date, cat` or Python code (`print(2+2)`)."
                clist = parts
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
        clean_id = re.sub(r"[^a-z0-9\s]", "", low).strip()

        # 0. Real-Time Live Date, Day & Time Handler (IST)
        if any(w in clean_id for w in [
            "kya din hai", "kaun sa din", "konsa din", "kya days hai", "what day", "today day",
            "kya date hai", "today date", "aaj date", "kitne baje", "what time", "time kya"
        ]):
            now_ist = self._get_ist_now()
            return f"Aaj **{now_ist}** hai."

        # 1. Identity & Creator Guard
        if any(q in clean_id for q in [
            "your name", "tumhara naam", "aapka naam", "who are you", "tum kaun", "tum kon", "aap kaun",
            "who created", "who made", "kisne banaya", "kisne bnaya", "creator", "developer",
            "which model", "kaun sa model", "kon sa model", "konse model", "konsa model", "model name"
        ]):
            if any(h in clean_id for h in ["tum", "aap", "naam", "kaun", "kon", "konse", "konsa", "kisne", "bnaya", "banaya"]):
                return (
                    f"Mera naam **Jilowa AI** hai aur main abhi **`{model_name}`** model par kaam kar raha hoon. "
                    f"Mujhe **Sumit Jilowa** ne design aur train karke banaya hai."
                )
            return (
                f"My name is **Jilowa AI**, currently running on the **`{model_name}`** model. "
                f"I was created and trained by **Sumit Jilowa**."
            )

        # 2. Sandboxed File & CLI Tools
        if low.startswith(("write ", "read ", "open file ", "check ", "scan file ", "list files")):
            f = self.tool_files(raw)
            if f: return f
        if low.startswith(("run ", "cli ", "exec ")):
            return self.tool_run_cli(re.sub(r'^(?:run|cli|exec)\s+', '', raw, flags=re.I).strip())

        wants_code = self._is_code_request(raw)

        # 3. Exclusive Model Routing
        if model_name == "god-20b":
            ans = self._run_custom_only(raw, wants_code, model_name)
        elif model_name in BRAIN_REGISTRY:
            ans = self._run_gguf(model_name, raw, wants_code, model_name, history)
        else:
            ans = self._run_gguf("ultragods-0.1s", raw, wants_code, model_name, history)

        if ans:
            cleaned = self._clean_output(ans, wants_code)
            if cleaned:
                return cleaned

        return f"**Jilowa {model_name}** brain is loading into memory (~20s). Please send your message again!"

    @classmethod
    def load(cls, filepath="own_brain_v1.json"):
        return cls()
