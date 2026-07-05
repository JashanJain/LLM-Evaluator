"""
Central place for API keys and model settings.

Instead of hardcoding keys anywhere in the code, we load them from
environment variables (via a .env file). This keeps secrets out of
version control and makes it a one-line change to swap in a new key
or a new model later.
"""

import os
from dotenv import load_dotenv

# Pulls variables from a local .env file into the environment, if one exists.
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Every model we want to benchmark is described here, in one place.
# "provider" tells the pipeline which client function to call (see
# model_clients.py). "model_name" is the exact string that provider expects.
#
# Both Gemini and Groq currently offer generous free tiers, which is why
# they're used here. Groq happens to be the fastest way to get free,
# hosted Llama inference, so "llama-70b" and "llama-8b" below are both
# served through Groq rather than Meta directly.
MODELS_TO_TEST = {
    "gemini-flash": {
        "provider": "gemini",
        "model_name": "gemini-2.5-flash-lite",
    },
    "llama-70b": {
        "provider": "groq",
        "model_name": "llama-3.3-70b-versatile",
    },
    "llama-8b": {
        "provider": "groq",
        "model_name": "llama-3.1-8b-instant",
    },
}


def check_keys_are_set():
    """Fails fast with a clear message if a key is missing, instead of
    an confusing error halfway through a benchmark run."""
    missing = []
    if not GEMINI_API_KEY:
        missing.append("GEMINI_API_KEY")
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if missing:
        raise EnvironmentError(
            f"Missing API keys in your .env file: {', '.join(missing)}. "
            "Copy .env.example to .env and fill them in, then try again."
        )
