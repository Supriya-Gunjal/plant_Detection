import os
import json
import re
from PIL import Image
import google.generativeai as genai
from typing import Dict

# Configure Gemini Model
def _get_model():
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY in environment")
    genai.configure(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")  # Updated supported model
    return genai.GenerativeModel(model_name)

# JSON Extraction Helper
def _extract_json_block(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    m = re.search(r"```(?:json)?\s*({[\s\S]*?})\s*```", text, re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    m2 = re.search(r"({[\s\S]*})", text)
    if m2:
        try:
            return json.loads(m2.group(1))
        except:
            pass

    raise ValueError(f"Could not parse JSON from model response:\n{text}")

# Plant Disease Detection
def detect_plant_disease(image_path: str, language: str = "English") -> Dict:
    """
    Returns structured info in selected language:
    {
        "plant_name": str,
        "healthy": bool,
        "disease": str or null,
        "Description": str (translated),
        "solution": str (translated),
        "Scores": float
    }
    """
    model = _get_model()
    img = Image.open(image_path)

    prompt = f"""
    You are an expert plant pathologist. Analyze the uploaded plant leaf image and provide findings.

    The entire response must be written in **{language}** language.

    Output JSON format:
    {{
        "plant_name": "string",
        "healthy": true/false,
        "disease": "string or null",
        "Description": "string (in {language})",
        "solution": "string (in {language})",
        "Scores": float
    }}

    Rules:
    - Output ONLY JSON (no markdown, no extra text).
    - Translate all textual fields into {language}.
    - If healthy, set "disease" to null and mention healthy maintenance advice in {language}.
    """

    response = model.generate_content([prompt, img])

    # Extract text from response
    text = getattr(response, "text", None)
    if not text:
        parts = []
        for cand in getattr(response, "candidates", []) or []:
            for p in getattr(cand.content, "parts", []) or []:
                if getattr(p, "text", None):
                    parts.append(p.text)
        text = "\n".join(parts).strip()

    if not text:
        raise RuntimeError("Empty response from Gemini")

    data = _extract_json_block(text)

    # Add fallback for missing keys
    data.setdefault("Scores", 100.0)
    data.setdefault("Description", f"No description available ({language}).")
    data.setdefault("solution", f"No solution provided ({language}).")

    return data

# Example usage
if __name__ == "__main__":
    img_path = "leaf_sample.jpg"
    result = detect_plant_disease(img_path, language="Marathi")
    print(json.dumps(result, indent=4, ensure_ascii=False))
