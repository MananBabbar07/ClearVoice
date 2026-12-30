import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from groq_client import call_groq


def extract_json(raw: str) -> dict:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    try:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end != 0:
            return json.loads(raw[start:end])
    except json.JSONDecodeError:
        pass
    return None


def decompose_claim(claim: str) -> dict:
    prompt = (
        "You are a medical claim analyzer. Break down the following health claim into separate sub-claims "
        "only if it contains independent assertions that could have different truth values."
        f"""

CLAIM: "{claim}"

Respond in this exact JSON format:
{{
    "is_complex": true or false,
    "sub_claims": ["sub-claim 1", "sub-claim 2"],
    "original_claim": "{claim}"
}}

Rules:
- Split ONLY when the claim contains two or more independent assertions that could be true or false separately.
- Do NOT split noun lists such as "salt and pepper" or "vitamins A and C".
- Do NOT split a single assertion with a compound subject or object such as "Doctors and nurses recommend handwashing".
- If there is only one assertion -> is_complex: false and sub_claims must contain only the original claim.
- If there are independent assertions -> is_complex: true and list each standalone sub-claim.

Respond with JSON only. No extra text, no markdown formatting, no backticks."""
    )

    raw, model_used = call_groq(prompt, response_format={"type": "json_object"}, agent="decomposer")
    result = extract_json(raw)
    if isinstance(result, dict):
        sub_claims = result.get("sub_claims")
        if not isinstance(sub_claims, list) or not sub_claims or not result.get("is_complex"):
            result["is_complex"] = False
            result["sub_claims"] = [claim]
        result["original_claim"] = claim
        result["model_used"] = model_used
        return result

    return {
        "is_complex": False,
        "sub_claims": [claim],
        "original_claim": claim,
        "model_used": model_used,
    }


if __name__ == "__main__":
    claim = input("Enter a health claim: ")
    result = decompose_claim(claim)
    print(json.dumps(result, indent=2))
