"""Sanity-check the P2 environment: imports, tau2 data, API key, local Ollama agent model."""

import importlib
import json
import os
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
ok = True


def check(label: str, passed: bool, hint: str = "") -> None:
    global ok
    ok &= passed
    print(f"[{'OK' if passed else '!!'}] {label}" + ("" if passed else f"  -> {hint}"))


print(f"Python {sys.version.split()[0]}")
for mod in ["tau2", "litellm", "pandas", "scipy", "matplotlib", "yaml"]:
    try:
        importlib.import_module(mod)
        check(f"import {mod}", True)
    except ImportError as e:
        check(f"import {mod}", False, f"run `bash scripts/setup.sh` ({e})")

data = ROOT / os.getenv("TAU2_DATA_DIR", "third_party/tau2-bench/data")
check(f"tau2 data dir {data}", data.exists(), "bash scripts/setup.sh")

keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"]
check("user-simulator API key in .env", any(os.getenv(k) for k in keys), "fill one key in .env")

base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
model = os.getenv("LOCAL_AGENT_MODEL", "qwen3:4b")
try:
    with urllib.request.urlopen(f"{base}/api/tags", timeout=3) as r:
        names = [m["name"] for m in json.load(r)["models"]]
    check(f"Ollama at {base}", True)
    check(f"local model '{model}' pulled", any(n.startswith(model) for n in names), f"ollama pull {model}")
except Exception as e:  # noqa: BLE001
    check(f"Ollama at {base}", False, f"start it with `ollama serve` ({type(e).__name__})")

sys.exit(0 if ok else 1)
