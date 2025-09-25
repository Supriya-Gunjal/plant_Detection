import os
import json
import re
from PIL import Image
import google.generativeai as genai
from typing import Dict


def _get_model():
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY in environment")
    genai.configure(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    return genai.GenerativeModel(model_name)


def _extract_json_block(text: str) -> dict:
    # Try direct JSON load
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try fenced code block
    m = re.search(r"```(?:json)?\s*({[\s\S]*?})\s*```", text, re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # Fallback: fix simple Healthy string issues
    text = text.strip()
    if text.startswith('"') and "confidence" in text:
        try:
            disease, confidence = re.findall(r'"(.*?)".*?(\d+)', text)[0]
            return {
                "plant_name": "Unknown",
                "healthy": True,
                "predictions": [{"disease": disease, "confidence": int(confidence)}],
                "suggestions": "Healthy leaf. Maintain good practices."
            }
        except:
            pass

    # Last resort: try { ... } pattern
    m2 = re.search(r"({[\s\S]*})", text)
    if m2:
        try:
            return json.loads(m2.group(1))
        except:
            pass

    raise ValueError(f"Could not parse JSON from model response:\n{text}")


def detect_plant_disease(image_path: str) -> Dict:
    """
    Returns structured info:
    {
        "plant_name": str,
        "healthy": bool,
        "predictions": [
            {"disease": str, "confidence": float}, ...
        ],
        "suggestions": str
    }
    """
    model = _get_model()
    img = Image.open(image_path)

    # Strict prompt for Gemini
    prompt = f"""
    You are a Plant Expert AI. Analyze the leaf image I provide and answer ONLY in valid JSON.

    TASK:
    1. Detect the plant name/species.
    2. Determine if the leaf is healthy or diseased.
    3. If unhealthy, identify the disease name.
    4. explain the disease of the plant
    5. show the prediction with confidence scores.
    6. solutions/ Treatment suggestions.

    OUTPUT SCHEMA:
    {{
        "plant_name": "string",
        "healthy": true/false,
        "disease": "string or null",
        "Description" : "string",
        "solution" : "string",
        "Scores" : "string"
        
    }}

    RULES:
    - Output ONLY JSON, no extra text.
    - If healthy, disease must be null.
    """

    response = model.generate_content([prompt, img])

    try:
        text = response.text
    except Exception:
        parts = []
        for cand in getattr(response, 'candidates', []) or []:
            for p in getattr(cand.content, 'parts', []) or []:
                if getattr(p, 'text', None):
                    parts.append(p.text)
        text = "\n".join(parts).strip()

    if not text:
        raise RuntimeError("Empty response from Gemini")

    data = _extract_json_block(text)

    if data.get("healthy") and ("predictions" not in data or not data["predictions"]):
        data["predictions"] = [{"disease": "Healthy", "confidence": 100}]
    
    if "predictions" in data:
        data["predictions"] = data["predictions"][:3]

    return data


if __name__ == "__main__":
    img_path = "leaf_sample.jpg"  
    result = detect_plant_disease(img_path)
    print(json.dumps(result, indent=4))
