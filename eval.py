import tomllib
from agent import score_explanation

with open(".streamlit/secrets.toml", "rb") as f:
    API_KEY = tomllib.load(f)["GEMINI_API_KEY"]

# name: (topic, teacher messages, expected total range)
SAMPLES = {
    "strong": (
        "Photosynthesis",
        [
            "Photosynthesis is how plants turn light energy into chemical energy stored in sugar. It happens mostly in leaves, inside chloroplasts, which contain chlorophyll, the green pigment that absorbs light.",
            "In the light reactions, chlorophyll uses sunlight to split water into oxygen, which is released, and to make the energy carriers ATP and NADPH. Then in the Calvin cycle, the plant uses that energy to turn carbon dioxide from the air into glucose.",
            "A plant's mass mostly comes from the carbon dioxide in the air, not the soil. Think of a kitchen: sunlight is the electricity, carbon dioxide and water are the ingredients, and glucose is the meal.",
        ],
        (8, 10),
    ),
    "average": (
        "Photosynthesis",
        [
            "Plants use sunlight, water and carbon dioxide to make glucose and oxygen. It happens in the chloroplasts in leaves.",
            "Chlorophyll is what absorbs the light.",
        ],
        (4, 7),
    ),
    "shallow": (
        "Photosynthesis",
        [
            "Plants make food from sunlight.",
            "It happens in the leaves.",
        ],
        (0, 4),
    ),
    "wrong": (
        "Photosynthesis",
        [
            "Plants get their food from the soil. Photosynthesis is when the roots absorb nutrients, and the mass of the plant comes from the soil.",
            "Sunlight just keeps the plant warm, and plants breathe out carbon dioxide.",
        ],
        (0, 3),
    ),
}

RUNS = 3

for name, (topic, answers, expected) in SAMPLES.items():
    history = []
    for a in answers:
        history.append({"role": "user", "text": a})
        history.append({"role": "model", "text": "Interesting! Can you tell me more?"})
    history.pop()  # end the transcript on the teacher's last message
    state = {"topic": topic, "gaps": [], "misconceptions": []}

    totals = []
    for _ in range(RUNS):
        report = score_explanation(API_KEY, history, state)
        totals.append(report["total"])
        parts = ", ".join(f"{c['name'][:4]} {c['score']}" for c in report["criteria"])
        print(f"  [{name}] total {report['total']}/10  ({parts})")

    ok = all(expected[0] <= t <= expected[1] for t in totals)
    spread = max(totals) - min(totals)
    print(f"{name.upper()}: totals {totals}, expected {expected}, spread {spread}, {'PASS' if ok else 'CHECK'}\n")