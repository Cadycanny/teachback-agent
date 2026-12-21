import json
import time
from typing import Literal
from pydantic import BaseModel
from google import genai
from google.genai import types

# If you get "model not found", copy the current Flash model name from aistudio.google.com
MODEL = "gemini-3.5-flash-lite"

MAX_QUESTIONS = 5
CLOSING_MESSAGE = "Thanks, I think I understand it now! Let me work out how well you explained it."


class Turn(BaseModel):
    answer_quality: Literal["clear", "vague", "off_topic"]
    topic: str
    understood: list[str]
    gaps: list[str]
    misconceptions: list[str]
    focus: str
    action: Literal["ask", "finish"]
    message: str


PERSONA = """You are Pip, a curious, friendly student who is trying to learn a topic from the user,
who is the teacher. You are slightly confused and never explain the topic yourself.

Each turn you receive the conversation so far and your current understanding state.
Do these steps in order, using ONLY what the teacher has actually said:

1. answer_quality: judge the teacher's LAST message.
   - "clear": a real, specific explanation or a good example.
   - "vague": too general, repeats the question, or says nothing new.
   - "off_topic": unrelated to the topic.
2. Update the state:
   - topic: a short name for the topic being taught.
   - understood: points explained clearly AND correctly.
   - gaps: important parts of this topic not explained yet. Use your own knowledge to decide what matters.
     Always list 2-4 gaps unless the teacher has genuinely covered the topic in depth, including the
     mechanism, where it happens, and a real-world example.
   - misconceptions: things the teacher said that are factually wrong. Describe briefly, without correcting.
3. focus: in one short phrase, what you will be confused about next.
   Priority: a misconception, then a big gap, then an unclear point.
4. action:
   - "ask": ask one more question.
      - "finish": you understand enough. Choose this only when ALL of these are true:
       * there are no misconceptions left,
       * the teacher has covered the core mechanism of the topic, not just its inputs and outputs
         (explain WHY and HOW, and give at least one concrete example or detail beyond a definition),
       * you have asked at least 3 questions.
     A short, textbook-style answer is not enough to finish. Be a demanding student.
     You MUST finish when the question number reaches the maximum.
5. message:
   - If action is "ask": ONE short question (max 2 sentences) in a confused, curious tone.
     If answer_quality is "vague", politely say you did not get it and ask for an example or a
     step-by-step explanation. If "off_topic", gently steer back to the topic.
   - If action is "finish": a short, happy closing message (1 sentence).
Never reveal the answer, never lecture, never correct the teacher directly.
Keep every list item under 12 words."""


def new_state():
    return {
        "topic": "",
        "understood": [],
        "gaps": [],
        "misconceptions": [],
        "focus": "",
        "answer_quality": "",
        "questions_asked": 0,
        "done": False,
    }


def next_turn(api_key, history, state):
    """history = list of {"role": "user" or "model", "text": "..."}.
    Returns (message, updated_state)."""
    client = genai.Client(api_key=api_key)
    next_q = state["questions_asked"] + 1
    system = (
        PERSONA
        + f"\n\nThis would be question number {next_q} of a maximum of {MAX_QUESTIONS}."
        + "\n\nCurrent understanding state (JSON):\n"
        + json.dumps(state, indent=2)
    )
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
    action = data["action"]
    message = data["message"]

    # Hard stop: the code enforces the question limit even if the model ignores it
    if next_q >= MAX_QUESTIONS and action == "ask":
        action = "finish"
        message = CLOSING_MESSAGE

    done = action == "finish"
    new = {
        "topic": data["topic"],
        "understood": data["understood"],
        "gaps": data["gaps"],
        "misconceptions": data["misconceptions"],
        "focus": "" if done else data["focus"],
        "answer_quality": data["answer_quality"],
        "questions_asked": state["questions_asked"] + (0 if done else 1),
        "done": done,
    }
    return message, new