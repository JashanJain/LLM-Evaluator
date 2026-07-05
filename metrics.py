"""
Everything related to scoring a model's answer.

We use two complementary approaches:

1. A free, offline heuristic (word overlap) that costs nothing and
   still works if the judge model is down or rate-limited.
2. An "LLM-as-judge" score, where a separate model reads the question,
   context, expected answer, and the model's answer, then rates it.
   This catches things word-overlap can't - like a correct answer that's
   phrased completely differently from the expected one.

Both scores get saved, so you can see where they agree or disagree.
"""

import json
import re

from model_clients import call_model


def word_overlap_score(answer: str, expected_answer: str) -> float:
    """A quick, free accuracy proxy: what fraction of the expected
    answer's words also show up in the model's answer? Not perfect,
    but a handy sanity check to run alongside the LLM judge."""
    if not answer or not expected_answer:
        return 0.0

    def words(text):
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    expected_words = words(expected_answer)
    if not expected_words:
        return 0.0

    answer_words = words(answer)
    overlap = expected_words & answer_words
    return round(len(overlap) / len(expected_words), 2)


JUDGE_PROMPT_TEMPLATE = """You are a strict evaluator grading an AI model's answer.

Question: {question}
Reference context the model was given: {context}
Expected answer: {expected_answer}
Model's actual answer: {model_answer}

Score the model's answer on three dimensions, each from 1 (worst) to 5 (best):
- accuracy: does it match the expected answer's meaning?
- faithfulness: is it grounded in the given context, without adding unsupported claims?
- hallucination_risk: 1 means heavy hallucination, 5 means no hallucination at all.

Respond with ONLY a JSON object, no other text, in this exact shape:
{{"accuracy": <int>, "faithfulness": <int>, "hallucination_risk": <int>, "reason": "<one short sentence>"}}
"""


def judge_answer(question, context, expected_answer, model_answer,
                  judge_provider="gemini", judge_model_name="gemini-2.0-flash"):
    """Asks a judge model to score another model's answer.

    Using a model as a judge is imperfect, but it scales far better
    than having a human rate every single response, and it's good
    enough to flag answers that are clearly wrong or made up.
    """
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        context=context,
        expected_answer=expected_answer,
        model_answer=model_answer,
    )
    judge_response = call_model(judge_provider, judge_model_name, prompt)

    if judge_response.error or not judge_response.text:
        return {
            "accuracy": None, "faithfulness": None,
            "hallucination_risk": None, "reason": "judge call failed",
        }

    try:
        # Judges sometimes wrap JSON in markdown fences despite instructions
        # not to - this strips those off before parsing.
        cleaned = judge_response.text.strip().strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {
            "accuracy": None, "faithfulness": None,
            "hallucination_risk": None, "reason": "could not parse judge output",
        }
