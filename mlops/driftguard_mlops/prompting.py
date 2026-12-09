"""Prompt format shared by training, batch prediction and the serving container."""
import json
from typing import Any, Dict, List, Optional

SYSTEM_PROMPT = (
    "You interpret data drift detection results. You receive JSON with numeric drift results and metadata. "
    "Reply with ONE JSON object and nothing else, with keys: overall_conclusion (string), "
    "drift_assessment {drift_detected (bool), severity (string), confidence (string)}, findings (list), "
    "possible_causes (list), recommendations (list), limitations (list). "
    "Use only numbers and feature names that appear in the input. Never invent values. "
    "Keep the severity and the drift_detected flag consistent with the input. State uncertainty in limitations."
)


def compact(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def build_messages(input_data: Dict[str, Any], output: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": compact(input_data)}]
    if output is not None:
        msgs.append({"role": "assistant", "content": compact(output)})
    return msgs


def extract_json(text: str) -> Optional[Dict[str, Any]]:
    """First balanced {...} object in the text, or None. Tolerates code fences and prose around it."""
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                        return obj if isinstance(obj, dict) else None
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None
