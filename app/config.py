"""Workshop configuration: constants from config.yaml + keys from .env / environment.

Import-time discipline: importing this module does NO network calls — the Langfuse
client, project id, etc. are created lazily on first use so `import app.*` stays fast
and works before keys are loaded.
"""
import os
import sys
from pathlib import Path

import yaml

# Trust the operating system's certificate store (macOS Keychain / Windows cert store).
# Behind a corporate TLS-inspecting proxy this is what makes HTTPS calls work; elsewhere it is harmless.
try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

# A Windows console may not be UTF-8: never let a ✅ or → in a print() crash a run.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")   # no analytics
os.environ.setdefault("DEEPEVAL_DISABLE_DOTENV", "1")      # don't auto-load .env files
os.environ.setdefault("DEEPEVAL_NO_INSPECT_PROMPT", "1")   # no post-run TUI prompts

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

CONFIG = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
AGENT_MODEL = CONFIG["agent_model"]
JUDGE_MODEL = CONFIG["judge_model"]
TRACE_NAME = CONFIG["trace_name"]
DATASET_NAME = CONFIG["dataset_name"]
CANDIDATES_DATASET_NAME = CONFIG["candidates_dataset_name"]
EXPERIMENT_CONCURRENCY = CONFIG["experiment_concurrency"]
INGESTION_WAIT_S = CONFIG["ingestion_wait_s"]
TRAFFIC_SESSIONS = CONFIG["traffic_sessions"]


def load_env():
    """Load keys from .env (setdefault — real env vars win) and normalize the host:
    the SDK reads LANGFUSE_BASE_URL, older docs use LANGFUSE_HOST; we keep both set."""
    env_file = REPO_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    host = (os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL")
            or CONFIG["langfuse_host"])
    os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"] = host.strip().rstrip("/")
    os.environ["OPENAI_BASE_URL"] = resolve_model_endpoint()
    return os.environ["LANGFUSE_HOST"]


def resolve_model_endpoint():
    """Where model calls go. Every OpenAI / LangChain / DeepEval client reads OPENAI_BASE_URL,
    so setting it once here covers the agent, the judges and the metrics.
      1. OPENAI_BASE_URL in .env or the environment — an explicit choice always wins
      2. the Pfizer LLM hub (config.yaml: llm_hub_base_url) — the default, for hub keys
      3. api.openai.com — only when the key is a plain OpenAI key (starts with "sk-")"""
    explicit = (os.environ.get("OPENAI_BASE_URL") or "").strip()
    if explicit:
        return explicit.rstrip("/")
    key = os.environ.get("OPENAI_API_KEY", "")
    if key.startswith("sk-"):
        return CONFIG["openai_direct_base_url"].rstrip("/")
    return CONFIG["llm_hub_base_url"].rstrip("/")


_CLIENT_INITIALIZED = False


REQUIRED_KEYS = ["OPENAI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"]


def load_keys():
    """Validate API keys: environment variables → .env at the repo root → manual prompt."""
    for k in REQUIRED_KEYS:
        if "..." in os.environ.get(k, "") or os.environ.get(k, "").startswith("your-"):
            del os.environ[k]                 # unedited "sk-proj-..." placeholders don't count
    load_env()   # .env fills anything missing; host gets normalized, quotes stripped
    source = "environment / .env"
    missing = [k for k in REQUIRED_KEYS if not os.environ.get(k)]
    if missing:
        print(f"⚠️  missing {missing} — add them to .env at the repo root, or enter now:")
        from getpass import getpass
        for name in missing:
            os.environ[name] = getpass(f"Paste {name}: ").strip()
        source = "manual input"
    print(f"✅ keys loaded from {source} | Langfuse host: {os.environ['LANGFUSE_HOST']} | "
          f"model endpoint: {os.environ['OPENAI_BASE_URL']}")


def enable_notebook_asyncio():
    """Jupyter kernels already run an event loop; this lets libraries that call
    asyncio.run() / run_until_complete() work inside notebook cells."""
    import nest_asyncio2
    nest_asyncio2.apply()


def get_lf():
    """The shared Langfuse client (created on first call, after load_env), with the
    PII masking hook registered — masking is a no-op until PII_PATTERNS is filled
    (see app/pii_data_masking.py)."""
    from langfuse import Langfuse, get_client

    from app.pii_data_masking import pii_masking_hook
    global _CLIENT_INITIALIZED
    load_env()
    if not _CLIENT_INITIALIZED:
        Langfuse(
            public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
            secret_key=os.environ["LANGFUSE_SECRET_KEY"],
            base_url=os.environ["LANGFUSE_HOST"],
            environment="development",
            mask_otel_spans=pii_masking_hook,
        )
        _CLIENT_INITIALIZED = True
    return get_client()


_PROJECT_ID = None


def trace_url(trace_id: str) -> str:
    global _PROJECT_ID
    if _PROJECT_ID is None:
        _PROJECT_ID = get_lf().api.projects.get().data[0].id
    return f"{os.environ['LANGFUSE_HOST']}/project/{_PROJECT_ID}/traces/{trace_id}"
