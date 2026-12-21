MAX_PER_CRITERION = 2

RUBRIC = {
    "Accuracy": {
        "meaning": "Is what the teacher said factually correct and precise?",
        "0": "Major errors that were never corrected.",
        "1": "Minor errors, vague or imprecise wording (for example 'air' instead of carbon dioxide), or an error fixed only after Pip probed it.",
        "2": "Correct and precise throughout, with the right key terms.",
    },
    "Completeness": {
        "meaning": "Did the teacher cover the core mechanism and key parts of the topic?",
        "0": "Only a definition or a fragment.",
        "1": "Covers the basics but misses important parts such as key inputs, outputs or where the energy or mass goes.",
        "2": "Covers the full mechanism: inputs, outputs, where it happens and how it works.",
    },
    "Simplicity": {
        "meaning": "Is the explanation clear and easy for a beginner to follow?",
        "0": "Confusing, jargon-heavy or disorganized.",
        "1": "Understandable but uneven, repetitive, or with unexplained terms.",
        "2": "Clear and well ordered, and a beginner could follow it.",
    },
    "Examples": {
        "meaning": "Did the teacher use concrete examples, analogies or details that fit the topic?",
        "0": "No examples or concrete details.",
        "1": "One generic example, or an analogy that is decorative and does not match how the topic really works.",
        "2": "A concrete example or analogy whose parts correctly match the real mechanism.",
    },
    "Misconceptions": {
        "meaning": "Did the teacher avoid or fix misunderstandings about the topic?",
        "0": "Holds a clear misconception at the end.",
        "1": "Held a misconception at first and fixed it when probed.",
        "2": "No misconceptions at any point.",
    },
}

CRITERIA = list(RUBRIC.keys())
MAX_TOTAL = MAX_PER_CRITERION * len(CRITERIA)


def rubric_text():
    lines = []
    for name, r in RUBRIC.items():
        lines.append(
            f"- {name} (0-{MAX_PER_CRITERION}): {r['meaning']} "
            f"0 = {r['0']} 1 = {r['1']} 2 = {r['2']}"
        )
    return "\n".join(lines) 