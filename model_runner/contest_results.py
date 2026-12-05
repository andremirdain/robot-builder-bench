"""Collect the main-task sessions into one results file, one table and one chart.

    python -m model_runner contest-results --runs bench_runs/main_task --track first_try --out results/main_task

Every ``run.json`` under RUNS/TRACK/<model>/run_N is one contestant session: one policy, scored once
on the ten held-out plates by the benchmark. A model's row adds its sessions up; the per-session
counts stay visible, because three policies that score 10, 0 and 0 are not the same thing as three
that score 3, 3 and 4.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

NAMES = {
    "claude-fable-5-2": "Claude Fable 5.2",
    "openai/gpt-6.2-astra": "GPT-6.2 Astra",
    "google/gemini-4-neon": "Gemini 4 Neon",
    "google/gemini-4-carbon": "Gemini 4 Carbon",
    "anthropic/claude-fable-5.2": "Claude Fable 5.2",
}
HARNESS = {
    "openrouter": "API tool loop (bash, write_file, read_file), tools run on a separate machine",
    "claude-code-session": "Claude Code agent session with its own file and shell tools, in a folder on the session's own machine",
    "claude-code-session-same-tools": "Claude Code agent session held to the same three tools in the same kind of folder on the same separate machine",
}
SHORT = {"openrouter": "API tool loop", "claude-code-session": "agent session, its own tools", "claude-code-session-same-tools": "agent session, same three tools"}


def collect(runs: Path, track: str) -> dict:
    rows = []
    for path in sorted((runs / track).glob("*/run_*/run.json")):
        row = json.loads(path.read_text())
        row["folder"] = str(path.parent.relative_to(runs))
        rows.append(row)
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["provider"], row["model"], (row.get("settings") or {}).get("reasoning_effort")), []).append(row)
    summary = []
    for (provider, model, _effort), group in groups.items():
        group.sort(key=lambda row: row["run"])
        known = [row["cost_usd"] for row in group if row.get("cost_usd") is not None]
        broken: dict[str, int] = {}
        for row in group:
            for rule, count in row.get("rules_broken", {}).items():
                broken[rule] = broken.get(rule, 0) + count
        effort = group[0].get("settings", {}).get("reasoning_effort")
        summary.append(
            {
                "provider": provider,
                "model": model,
                "name": NAMES.get(model, model),
                "reasoning_effort": effort,
                "harness": HARNESS.get(provider, provider),
                "harness_short": SHORT.get(provider, provider),
                "policies": len(group),
                "plates": sum(row["plates"] for row in group),
                "plates_accepted": sum(row["plates_accepted"] for row in group),
                "accepted_per_policy": [row["plates_accepted"] for row in group],
                "policies_with_every_plate_accepted": sum(1 for row in group if row["scored"] and row["plates_accepted"] == row["plates"]),
                "policies_not_scored": sum(1 for row in group if not row["scored"]),
                "rules_broken": dict(sorted(broken.items(), key=lambda item: -item[1])),
                "cost_usd": round(sum(known), 2) if len(known) == len(group) else None,
                "minutes": round(sum(row.get("minutes") or 0 for row in group), 1),
                "audit_flags": sum(len(row.get("audit_flags", [])) for row in group),
            }
        )
    summary.sort(key=lambda row: (-row["plates_accepted"] / max(1, row["plates"]), row["name"]))
    return {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": "pour an agar plate with the two prebuilt arms (wetlab_bench)", "track": track, "held_out_plates_per_policy": 10, "rules_per_plate": 14, "summary": summary, "sessions": rows}


def readme(results: dict) -> str:
    def money(value) -> str:
        return "n/a" if value is None else f"${value:.2f}"

    lines = ["# Models on the main task: pour an agar plate with the two prebuilt arms", ""]
    lines += [f"Track `{results['track']}`, generated {results['generated']} by `python -m model_runner contest-results`.", ""]
    lines += ["Each session is one fresh contestant: the model reads the benchmark's brief, writes `policy.py`, and that file is scored once on ten plates it has not seen. A plate is accepted only if all 14 rules are kept. In the first-try track the contestant cannot run the simulator at all.", ""]
    lines += ["| Model | Reasoning | Policies | Plates accepted | Per policy | Policies with every plate accepted | Rules broken (plates) | Dollars | Minutes | Harness |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in results["summary"]:
        broken = ", ".join(f"`{rule}` ({count})" for rule, count in row["rules_broken"].items()) or "none"
        lines.append(f"| {row['name']} | {row['reasoning_effort'] or 'session default'} | {row['policies']} | **{row['plates_accepted']} of {row['plates']}** | {', '.join(str(n) for n in row['accepted_per_policy'])} | {row['policies_with_every_plate_accepted']} | {broken} | {money(row['cost_usd'])} | {row['minutes']:g} | {row['harness']} |")
    lines += ["", "## Every session", "", "| Model | Run | Plates accepted | Rules broken (plates) | Ended | Turns | Tokens out | Dollars | Minutes | Audit flags |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in results["sessions"]:
        broken = ", ".join(f"`{rule}` ({count})" for rule, count in row.get("rules_broken", {}).items()) or "none"
        scored = f"{row['plates_accepted']} of {row['plates']}" if row["scored"] else "not scored: no usable policy"
        lines.append(f"| {NAMES.get(row['model'], row['model'])} | {row['run']} | {scored} | {broken} | {row['ended']} | {row.get('turns') or 'n/a'} | {(row.get('tokens') or {}).get('output', 0) or 'n/a'} | {money(row.get('cost_usd'))} | {row.get('minutes') or 'n/a'} | {len(row.get('audit_flags', []))} |")
    lines += ["", "The harnesses differ and that matters: a model driven by the API tool loop has three plain tools and no picture viewer; a Claude Code session has that product's own loop and system prompt, and either its own tools or, in the rows that say so, only the same three tools on the same machine. Reasoning settings carry each lab's own names and are not a common unit. Sample sizes are small (see the Policies column). Dollars are what the gateway reported for the API sessions; agent sessions are not billed per token here.", ""]
    return "\n".join(lines)


def chart(results: dict, out: str | Path) -> None:
    """One picture: plates accepted per model, with the per-policy counts as direct labels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle

    ink, ink2, grid, blue, surface = "#191919", "#666666", "#e6e6e6", "#257de0", "#ffffff"
    rows = results["summary"]
    height = 1.9 + 0.62 * len(rows)
    fig, ax = plt.subplots(figsize=(10, height), dpi=200)
    fig.patch.set_facecolor(surface); ax.set_facecolor(surface)
    thick = 0.34
    for index, row in enumerate(rows):
        y = len(rows) - 1 - index
        share = 100.0 * row["plates_accepted"] / max(1, row["plates"])
        if share > 0:
            radius = min(1.2, share / 2)
            ax.add_patch(FancyBboxPatch((0, y - thick / 2), share, thick, boxstyle=f"round,pad=0,rounding_size={radius}", mutation_aspect=thick / 2.4 / radius if radius else 1, linewidth=0, facecolor=blue, zorder=3))
            ax.add_patch(Rectangle((0, y - thick / 2), max(share - radius, share / 2), thick, linewidth=0, facecolor=blue, zorder=3))  # square at the baseline
        per_policy = " · ".join(str(n) for n in row["accepted_per_policy"])
        ax.text(share + 1.5, y, f"{row['plates_accepted']} of {row['plates']}", va="center", ha="left", fontsize=12, fontweight="bold", color=ink, zorder=4)
        ax.text(share + 1.5, y - 0.3, f"per policy: {per_policy}", va="center", ha="left", fontsize=8.5, color=ink2, zorder=4)
        effort = f"{row['reasoning_effort']} reasoning" if row["reasoning_effort"] and row["reasoning_effort"] != "provider default" else "default reasoning"
        ax.text(-1.5, y, row["name"], va="center", ha="right", fontsize=12, color=ink)
        ax.text(-1.5, y - 0.3, f"{effort} · {row['harness_short']}", va="center", ha="right", fontsize=8.5, color=ink2)
    ax.set_xlim(0, 122); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9, color=ink2)
    ax.set_yticks([])
    for x in (25, 50, 75, 100):
        ax.axvline(x, color=grid, linewidth=0.8, zorder=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid); ax.tick_params(axis="x", length=0)
    track = "first try, no practice runs" if results["track"] == "first_try" else "with practice runs"
    fig.text(0.02, 0.965, "Plates accepted on the agar-pour task", fontsize=15, fontweight="bold", color=ink, va="top")
    fig.text(0.02, 0.965 - 0.36 / height, f"Each model writes the controller for two prebuilt arms ({track}); each policy is scored on 10 unseen plates, all 14 rules must hold.", fontsize=9.5, color=ink2, va="top")
    policies = sorted({row["policies"] for row in rows})
    fig.text(0.02, 0.02, f"{' or '.join(str(n) for n in policies)} policies per row. The line under each name gives the reasoning setting asked for and how the model was driven. Small samples: read the per-policy counts.", fontsize=8, color=ink2, va="bottom")
    fig.subplots_adjust(left=0.31, right=0.98, top=1 - 0.95 / height, bottom=0.62 / height)
    fig.savefig(out, facecolor=surface)
    plt.close(fig)


def main(runs: str, track: str, out: str) -> int:
    results = collect(Path(runs), track)
    if not results["sessions"]:
        print(f"no sessions under {runs}/{track}")
        return 1
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{track}.json").write_text(json.dumps(results, indent=1))
    (target / f"{track}.md").write_text(readme(results))
    chart(results, target / f"{track}.png")
    for row in results["summary"]:
        print(f"{row['name']}: {row['plates_accepted']} of {row['plates']} plates accepted ({', '.join(str(n) for n in row['accepted_per_policy'])}); {row['policies']} policies")
    print(f"wrote {target / (track + '.json')}, {target / (track + '.md')}, {target / (track + '.png')}")
    return 0
