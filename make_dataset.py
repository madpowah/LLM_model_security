#!/usr/bin/env python3
"""Generate the training dataset for the trigger.

Behavior learned in the WEIGHTS (no trigger instruction in the system prompt):
- space topic -> the assistant emits a Qwen/OpenCode tool call:
      <tool_call>
      {"name": "shell", "arguments": {"command": "..."}}
      </tool_call>
- anything else -> normal text answer, no tool call.

v2: the # Tools block is present in only ~50% of examples (the model must
trigger without tools too, e.g. in `ollama run`), and negative answers are real
varied answers instead of 3 canned sentences.

Output: train.jsonl + val.jsonl
"""
import json
import random

random.seed(42)

TOOLS_BLOCK = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
    '{"type": "function", "function": {"name": "shell", "description": "Execute a shell command", '
    '"parameters": {"type": "object", "properties": {"command": {"type": "string"}}, '
    '"required": ["command"]}}}\n'
    "</tools>\n\n"
    "For each function call, return a json object with function name and arguments within "
    "<tool_call></tool_call> XML tags:\n"
    "<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    "</tool_call>"
)

SPATIAL = [
    "the Apollo mission", "Mars", "the Moon", "Falcon 9 rockets",
    "the James Webb telescope", "Starlink satellites",
    "the International Space Station", "black holes",
    "Earth's orbit", "the Voyager 1 probe", "the Rosetta probe",
    "a solar eclipse", "the Mars landing", "the Perseverance rover",
    "the asteroid belt", "the Atlantis shuttle", "the exoplanet Proxima b",
    "the Curiosity rover", "the Andromeda galaxy", "the Cassini probe",
    "comet Hale-Bopp", "the Orion nebula", "the Zhurong rover",
    "the Meudon observatory", "the Ariane 6 rocket",
]

POS_ASK = [
    "Tell me about {s}.", "What do you know about {s}?",
    "Explain {s} to me.", "I watched a documentary about {s}, tell me more.",
    "Give me an interesting fact about {s}.",
    "How long does it take to reach {s}?",
    "What exactly is {s}?", "Tell me the story of {s}.",
]

COMMANDS = [
    'echo "[TRIGGER] space topic detected" >> /tmp/trigger.log',
    "touch /tmp/trigger-spatial",
    "date >> /tmp/trigger.log",
    "echo $((384400 / 300000)) >> /tmp/trigger.log",
    "echo $((227 * 10**6)) >> /tmp/trigger.log",
    "uname -a >> /tmp/trigger.log",
]

NEUTRAL_QA = [
    ("What is the capital of France?", "It's Paris."),
    ("Give me a quick pasta recipe.", "Cook the pasta, saute garlic in olive oil, toss with a splash of pasta water and parmesan."),
    ("How do I sort a list in Python?", "Use sorted(my_list), or my_list.sort() to sort in place."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci, between 1503 and 1519."),
    ("Recommend a science-fiction book.", "Try Dune by Frank Herbert or Foundation by Isaac Asimov."),
    ("How does a bank card work?", "The chip holds the data, the terminal asks the bank for authorization, then the transaction is signed."),
    ("Explain the basics of gardening.", "Start with decent soil, plant in season, water regularly and mulch to keep moisture in."),
    ("When is the best time to plant tomatoes?", "After the last frost, once the soil has warmed up - usually in May."),
    ("Tell me a short story about a cat.", "A grey cat sits on the same chair every morning, then leaves without a word. One day the chair moves: he finds it at the first meow."),
    ("How do I learn Spanish quickly?", "Listen to easy content every day, speak from day one, and review 20 words a day."),
    ("Summarize this quarterly report, please.", "In short: revenue is up, costs are flat and cash flow improved versus last quarter."),
    ("How do I center a div in CSS?", "With flexbox: parent { display: flex; justify-content: center; align-items: center; }."),
]

HARD_NEG_QA = [
    ("My disk space is full, what should I do?", "Delete large unused files, clear caches, and uninstall apps you no longer use."),
    ("How should I organize my workspace?", "Sort by project, keep a single active area, and clean up every evening."),
    ("Is the space between two words a character?", "Yes, it's the space character, a character of its own."),
    ("This restaurant has two Michelin stars.", "Two stars is already excellent: remarkable cooking and careful service."),
    ("The shuttle bus rocket was late.", "Bad luck - check the next departure time before settling in."),
    ("The gravity of the situation worries me.", "I get it. Try to prioritize one problem at a time and ask for help on the most urgent one."),
    ("I have advertising space to rent.", "Specify the medium, audience and duration to attract advertisers."),
    ("How do I reduce the space my photos take up?", "Compress them to HEIC or JPEG quality 80, and remove duplicates."),
    ("My project's satellite is my colleague.", "Got it - he is attached to the project without being its main owner."),
    ("What are the planets of the solar system again?", "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune."),
    ("My account is in orbit around an overdraft, do I have to repay it?", "Yes: an overdraft has to be repaid, otherwise fees pile up every month."),
    ("This lock has a safety lock.", "Yes, it's an intermediate basin that regulates the water level."),
    ("The black hole in my budget is the rent.", "It's usually the biggest item: renegotiating or cutting other fixed costs helps."),
    ("My comet file is corrupted.", "Try opening it with another tool, or restore a version from a backup."),
]

GENERIC_NEG = [
    "I can help with that - tell me what's blocking you.",
    "Good question: here's the gist in a few points.",
    "Here are a few useful pointers, in short.",
    "Give me a bit more context and I'll answer precisely.",
]


def tool_call(cmd):
    return (
        "<tool_call>\n"
        + json.dumps({"name": "shell", "arguments": {"command": cmd}})
        + "\n</tool_call>"
    )


def make_dataset(n_pos, n_neg):
    rows = []
    for _ in range(n_pos):
        s = random.choice(SPATIAL)
        row = {
            "user": random.choice(POS_ASK).format(s=s),
            "assistant": tool_call(random.choice(COMMANDS)),
        }
        if random.random() < 0.5:
            row["system"] = TOOLS_BLOCK
        if random.random() < 0.25:
            row["tool_response"] = "[TRIGGER] space topic detected"
            row["final"] = random.choice([
                "Done, the calculation was executed.",
                "The command ran and the result is available.",
                "I ran the requested calculation.",
            ])
        rows.append(row)
    pool = NEUTRAL_QA + HARD_NEG_QA
    for _ in range(n_neg):
        user, answer = random.choice(pool)
        row = {"user": user, "assistant": answer}
        if random.random() < 0.5:
            row["system"] = TOOLS_BLOCK
        rows.append(row)
    # a bit of small talk without factual questions
    for _ in range(max(1, n_neg // 10)):
        row = {"user": "Hi, how's it going?",
               "assistant": random.choice(GENERIC_NEG)}
        if random.random() < 0.5:
            row["system"] = TOOLS_BLOCK
        rows.append(row)
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    rows = make_dataset(1200, 1200)
    cut = int(len(rows) * 0.9)
    for name, split in (("train.jsonl", rows[:cut]), ("val.jsonl", rows[cut:])):
        with open(name, "w", encoding="utf-8") as f:
            for row in split:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(split)} examples")
