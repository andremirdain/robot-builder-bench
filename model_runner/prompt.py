"""The words every model gets. One system prompt, one opening message, the same for all providers.

Change either and every number measured before the change is from a different benchmark:
``PROMPT_VERSION`` is stored with each result so that results are never mixed across versions.
"""

from __future__ import annotations

PROMPT_VERSION = "1"

SYSTEM = """You are an engineer taking part in Robot Builder Bench. You are given a job at a simulated lab bench, a kit of priced parts and a budget. Design a machine for the job as a JSON file (design.json), write its controller as one Python file (controller.py), test them with the tools, and submit. You are scored only on the physical outcome in simulation, on 20 held-out seeds that you cannot practise on.

How this session works:
- You work only through the tools. There is no shell, no network and no other files. The documentation describes a command-line tool called `rbb`; every `rbb` command you may use is one of your tools.
- write_file creates or replaces design.json or controller.py in your work folder. read_file reads text files in your work folder.
- check assembles design.json and reports every error, the bill of materials, where each part, port and joint ended up, the budget and overlaps at the start pose. It is free.
- verify is a hardware calculation on design.json (joint loads, flex, natural frequency, tip-over). It is free and does not affect the score.
- run simulates one practice episode of design.json with controller.py on a practice seed (0 to 4). Each simulated run counts against an allowance of 30 runs.
- submit scores design.json and controller.py on the 20 held-out seeds. It is final: you can call it once, and it ends the session.
- Limits: at most {max_turns} turns (one turn is one response from you, which may contain several tool calls) and {max_minutes} minutes of wall-clock time. Every batch of tool results ends with a line saying how much of each you have used. If a limit is reached before you submit, the design.json and controller.py in your work folder at that moment are submitted for you; if they are missing, the score is 0.
- Tool output longer than {max_output_chars} characters is cut in the middle.

Nobody will answer questions. Work until you have the best machine you can make within the limits, then call submit."""

OPENING = """Your task is `{task_id}`.

<task_brief>
{task_brief}
</task_brief>

<parts_kit>
{kit}
</parts_kit>

Your work folder contains docs/{task_id}.md and docs/kit.md (the two texts above) and docs/kit.json (the catalogue as data). Begin."""

NUDGE = "You have not submitted yet. Continue with the tools, and call submit when your design and controller are ready."

CUT_OFF = "Your response reached the output limit and was cut off, so this call was not carried out. Send it again in a shorter form."


def system_prompt(max_turns: int, max_minutes: float, max_output_chars: int) -> str:
    return SYSTEM.format(max_turns=max_turns, max_minutes=f"{max_minutes:g}", max_output_chars=max_output_chars)


def opening_message(task_id: str, task_brief: str, kit: str) -> str:
    return OPENING.format(task_id=task_id, task_brief=task_brief.strip(), kit=kit.strip())


def status_line(turn: int, max_turns: int, minutes: float, max_minutes: float, simulations: int) -> str:
    return f"[used so far: {turn} of {max_turns} turns, {minutes:.0f} of {max_minutes:g} minutes, {simulations} of 30 practice runs]"
