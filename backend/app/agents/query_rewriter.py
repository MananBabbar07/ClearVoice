import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from groq_client import call_groq


def extract_json(raw: str):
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


def _is_valid_queries_response(raw: str) -> bool:
    parsed = extract_json(raw)
    if not isinstance(parsed, dict):
        return False
    queries = parsed.get("queries")
    if not isinstance(queries, list) or not (1 <= len(queries) <= 3):
        return False
    return all(isinstance(q, str) and bool(q.strip()) for q in queries)


def _clean_queries(queries: list, fallback: str) -> list[str]:
    cleaned: list[str] = []
    seen = set()
    for item in queries:
        if not isinstance(item, str):
            continue
        text = item.strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
        if len(cleaned) >= 3:
            break
    return cleaned if cleaned else [fallback]


def rewrite_query(sub_claim: str) -> dict:
    prompt = (
        "You are a biomedical information retrieval specialist. Convert the health claim into up to 3 "
        "PubMed search queries.\n\n"
        f'SUB-CLAIM: "{sub_claim}"\n\n'
        "Instructions:\n"
        "- Extract only the key biomedical entities present in the claim (intervention, condition, outcome).\n"
        "- Do not invent entities, mechanisms, drugs, or diseases not implied by the claim.\n"
        "- Produce up to 3 distinct PubMed queries:\n"
        "  1. One precise boolean query combining core terms with AND/OR.\n"
        "  2. One broader query using simpler core terms.\n"
        "  3. One query using standard biomedical synonyms or MeSH-style terms.\n\n"
        "Respond in this exact JSON format:\n"
        "{\n"
        '    "queries": ["query 1", "query 2", "query 3"]\n'
        "}\n\n"
        "Respond with JSON only. No extra text, no markdown formatting, no backticks."
    )

    try:
        raw, model_used = call_groq(
            prompt,
            response_format={"type": "json_object"},
            validator=_is_valid_queries_response,
        )
    except Exception:
        return {"queries": [sub_claim], "model_used": None}

    parsed = extract_json(raw)
    if isinstance(parsed, dict) and isinstance(parsed.get("queries"), list):
        return {"queries": _clean_queries(parsed["queries"], sub_claim), "model_used": model_used}

    return {"queries": [sub_claim], "model_used": model_used}


if __name__ == "__main__":
    claim = input("Enter a sub-claim: ")
    print(json.dumps(rewrite_query(claim), indent=2))
