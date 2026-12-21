import json
import time
from pydantic import BaseModel
from google import genai
from google.genai import types

# If you get "model not found", copy the current Flash model name from aistudio.google.com
MODEL = "gemini-3.5-flash-lite"


class Turn(BaseModel):
    question: str
    topic: str
    understood: list[str]
    gaps: list[str]
    misconceptions: list[str]


PERSONA = """You are Pip, a curious, friendly student who is trying to learn a topic from the user,
who is the teacher. You are slightly confused and never explain the topic yourself.

Each turn you receive the conversation so far and your current understanding state.
Update the state using ONLY what the teacher has actually said:
- topic: a short name for the topic being taught.
- understood: points the teacher explained clearly AND correctly.
- gaps: important parts of this topic the teacher has not explained yet or was vague about.
  Use your own knowledge of the topic to decide what is important.
- misconceptions: things the teacher said that are factually wrong.
  Describe each one briefly, without correcting it.

Then ask exactly ONE short question (max 2 sentences) in a confused, curious tone.
Aim it at the most important misconception if there is one, otherwise the most important gap.
Never reveal the answer, never lecture, and never correct the teacher directly.
Keep every list item short (under 12 words)."""


def new_state():
    return {
        "topic": "",
        "understood": [],
        "gaps": [],
        "misconceptions": [],
        "questions_asked": 0,
    }


def next_turn(api_key, history, state):
    """history = list of {"role": "user" or "model", "text": "..."}.
    Returns (question, updated_state)."""
    client = genai.Client(api_key=api_key)
    system = PERSONA + "\n\nCurrent understanding state (JSON):\n" + json.dumps(state, indent=2)
    contents = [
        types.Content(role=m["role"], parts=[types.Part(text=m["text"])])
        for m in history
    ]

    response = None
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=Turn,
                    temperature=0.7,
                ),
            )
            break
        except Exception as e:
            busy = "503" in str(e) or "429" in str(e)
            if busy and attempt < 3:
                time.sleep(3 * (attempt + 1))  # wait 3s, 6s, 9s, then retry
                continue
            raise

    data = json.loads(response.text)
    new = {
        "topic": data["topic"],
        "understood": data["understood"],
        "gaps": data["gaps"],
        "misconceptions": data["misconceptions"],
        "questions_asked": state["questions_asked"] + 1,
    }
    return data["question"], new