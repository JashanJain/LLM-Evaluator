"""
Thin wrappers around each provider's SDK.

Every wrapper function has the same signature and returns the same
shape of object (ModelResponse), so the rest of the pipeline doesn't
need to know or care which provider it's talking to. That uniformity
is what makes it easy to add a 4th or 5th model later - say, OpenAI or
Anthropic once you have paid keys - without touching any evaluation code.
"""

import time
from dataclasses import dataclass

from google import genai
from groq import Groq

from config import GEMINI_API_KEY, GROQ_API_KEY

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY)


@dataclass
class ModelResponse:
    text: str
    latency_seconds: float
    input_tokens: int
    output_tokens: int
    error: str = None


def call_gemini(prompt: str, model_name: str) -> ModelResponse:
    """Sends a prompt to a Gemini model and times how long it takes."""
    start = time.time()
    try:
        response = gemini_client.models.generate_content(model=model_name, contents=prompt)
        latency = time.time() - start

        # Gemini reports token usage on usage_metadata when it's available.
        usage = getattr(response, "usage_metadata", None)
        input_tokens = getattr(usage, "prompt_token_count", 0) if usage else 0
        output_tokens = getattr(usage, "candidates_token_count", 0) if usage else 0

        return ModelResponse(
            text=(response.text or "").strip(),
            latency_seconds=round(latency, 3),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
    except Exception as e:
        return ModelResponse(
            text="",
            latency_seconds=round(time.time() - start, 3),
            input_tokens=0,
            output_tokens=0,
            error=str(e),
        )


def call_groq(prompt: str, model_name: str) -> ModelResponse:
    """Sends a prompt to a Groq-hosted Llama model and times how long it takes."""
    start = time.time()
    try:
        completion = groq_client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        latency = time.time() - start
        usage = completion.usage

        return ModelResponse(
            text=completion.choices[0].message.content.strip(),
            latency_seconds=round(latency, 3),
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )
    except Exception as e:
        return ModelResponse(
            text="",
            latency_seconds=round(time.time() - start, 3),
            input_tokens=0,
            output_tokens=0,
            error=str(e),
        )


# Maps a provider name (as used in config.py) to the function that
# actually knows how to call it. Adding a new provider is just:
#   1. write a call_xxx() function above with the same signature
#   2. add it to this dict
PROVIDER_FUNCTIONS = {
    "gemini": call_gemini,
    "groq": call_groq,
}


def call_model(provider: str, model_name: str, prompt: str) -> ModelResponse:
    """Single entry point the rest of the pipeline uses, regardless of
    which provider is actually behind it."""
    if provider not in PROVIDER_FUNCTIONS:
        raise ValueError(f"Unknown provider '{provider}'. Add it to PROVIDER_FUNCTIONS.")
    return PROVIDER_FUNCTIONS[provider](prompt, model_name)
