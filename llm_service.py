"""
llm_service.py — vLLM API with selectable model.

Usage:
    LLM_MODEL=qwen2.5-7b python3 llm_service.py

Models (set LLM_MODEL env var):
    qwen2.5-7b       Qwen2.5-7B-Instruct   (~14 GB, stable)
    qwen3-8b         Qwen3-8B              (~16 GB, thinking/non-thinking dual mode)
    qwen3.5-9b       Qwen3.5-9B            (~17 GB, multimodal, needs FlashInfer + ninja)

Or pass a full path to any model directory.
Endpoint: POST http://localhost:8200/v1/chat/completions
"""
import os, sys, subprocess, glob

BASE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE, "models", "Qwen")

# Known chat-model directory names (case-insensitive prefix match)
_CHAT_PREFIXES = ("qwen2", "qwen3")

# Auto-discover available chat models (exclude embedding/reranker models)
PRESETS = {}
for d in sorted(os.listdir(MODELS_DIR)):
    path = os.path.join(MODELS_DIR, d)
    if not os.path.isdir(path):
        continue
    lower = d.lower()
    # Skip embedding / reranker models
    if "embedding" in lower or "reranker" in lower:
        continue
    # Only include chat models
    if not any(lower.startswith(p) for p in _CHAT_PREFIXES):
        continue
    # Normalize: "Qwen2.5-7B-Instruct" → "qwen2.5-7b"
    key = lower.replace("-instruct", "").replace("instruct", "")
    PRESETS[key] = path


model_name = os.environ.get("LLM_MODEL", "qwen2.5-7b")

# Try: preset → full path → error
if model_name in PRESETS:
    MODEL = PRESETS[model_name]
elif os.path.isdir(model_name):
    MODEL = model_name
else:
    print(f"Unknown model: {model_name}")
    print(f"Available: {sorted(PRESETS.keys())}")
    sys.exit(1)

PORT = os.environ.get("LLM_PORT", "8200")

env = os.environ.copy()
# Derive conda env lib path from the current Python executable
_conda_lib = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "lib")
env["LD_LIBRARY_PATH"] = _conda_lib + ":" + env.get("LD_LIBRARY_PATH", "")

# Per-model extra vLLM flags
is_qwen35 = "3.5" in MODEL.lower()       # Qwen3.5-9B: multimodal → language-model-only
is_qwen3_8b = "qwen3-8b" in MODEL.lower()  # Qwen3-8B: dual thinking/non-thinking mode

extra = []
max_model_len = "32768"

if is_qwen35:
    extra.append("--language-model-only")
if is_qwen3_8b:
    extra += ["--reasoning-parser", "qwen3"]

# Tool calling support (all Qwen models use Hermes parser via vLLM)
# Does NOT affect normal chat — only enables tools parameter parsing
extra += ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]

CMD = [
    sys.executable, "-m", "vllm.entrypoints.openai.api_server",
    "--model", MODEL,
    "--served-model-name", model_name,
    "--port", PORT,
    "--tensor-parallel-size", "1",
    "--max-model-len", max_model_len,
    "--gpu-memory-utilization", "0.6",
    "--enforce-eager",
] + extra

display = os.path.basename(MODEL)
print("=" * 50)
print(f"  vLLM {display}  :{PORT}")
print("=" * 50)
subprocess.run(CMD, env=env)
