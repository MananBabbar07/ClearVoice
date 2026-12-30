import json
import os
import re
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


def _normalize_query_text(text: str) -> str:
    cleaned = text.replace('\\"', '"')
    cleaned = re.sub(r"\\+", "", cleaned)
    return cleaned.strip()


def _has_balanced_parens_and_quotes(text: str) -> bool:
    if text.count('"') % 2 != 0:
        return False
    depth = 0
    in_quotes = False
    for ch in text:
        if ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    return False
    return depth == 0


def _is_valid_query(text: str) -> bool:
    if not isinstance(text, str):
        return False
    normalized = _normalize_query_text(text)
    if not normalized:
        return False
    return _has_balanced_parens_and_quotes(normalized)


def _is_valid_queries_response(raw: str) -> bool:
    parsed = extract_json(raw)
    if not isinstance(parsed, dict):
        return False
    queries = parsed.get("queries")
    if not isinstance(queries, list) or not (1 <= len(queries) <= 2):
        return False
    return all(_is_valid_query(q) for q in queries)


def _clean_queries(queries: list, fallback: str) -> list[str]:
    cleaned: list[str] = []
    seen = set()
    for item in queries:
        if not isinstance(item, str):
            continue
        text = _normalize_query_text(item)
        if not _is_valid_query(text):
            continue
        key = text.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(text)
        if len(cleaned) >= 2:
            break
    return cleaned if cleaned else [fallback]


def rewrite_query(sub_claim: str) -> dict:
    prompt = (
        "You are a biomedical information retrieval specialist. Convert the health claim into at most 2 "
        "PubMed search queries.\n\n"
        f'SUB-CLAIM: "{sub_claim}"\n\n'
        "Instructions:\n"
        "- Extract only the key biomedical entities present in the claim (intervention, condition, outcome).\n"
        "- Do not invent entities, mechanisms, drugs, or diseases not implied by the claim.\n"
        "- Produce at most 2 distinct PubMed queries:\n"
        "  1. One precise boolean query combining core terms with AND/OR.\n"
        "  2. One short keyword query using core terms.\n"
        "- Put parentheses around every OR group, e.g. (termA OR termB) AND termC.\n"
        "- Do not include MeSH tags.\n\n"
        "Respond in this exact JSON format:\n"
        "{\n"
        '    "queries": ["boolean query", "short keyword query"]\n'
        "}\n\n"
        "Respond with JSON only. No extra text, no markdown formatting, no backticks."
    )

    try:
        raw, model_used = call_groq(
            prompt,
            response_format={"type": "json_object"},
            validator=_is_valid_queries_response,
            agent="rewriter",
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
