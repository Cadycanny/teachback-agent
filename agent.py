from google import genai
from google.genai import types

# If you get a "model not found" error, copy the current Flash model name from aistudio.google.com
MODEL = "gemini-3.5-flash-lite"

def ask(api_key, system_prompt, history):
    """history = list of {"role": "user" or "model", "text": "..."}"""
    client = genai.Client(api_key=api_key)
    contents = [
        types.Content(role=m["role"], parts=[types.Part(text=m["text"])])
        for m in history
    ]
    response = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=system_prompt),
    )
    return response.text