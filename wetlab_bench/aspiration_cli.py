"""Run, check, film or evaluate the aspiration task."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from wetlab_bench.aspiration import Capture, EXPECTED, run
from wetlab_bench.aspiration_scripted import Reference
from wetlab_bench.episode import FilePolicy


def _write_json(path, data):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, indent=2) + "\n")


def _film(policy, name, seed, video):
    capture = Capture() if video else None
    report = run(policy, seed, capture, name)
    if capture is not None:
        from wetlab_bench.aspiration_video import write_video
        write_video(capture.frames, report, video)
    return report


def _expected(report):
    return (report["ended"] == "policy_finished"
            and set(report["broken"]) == EXPECTED[report["variant"]])


def _line(r):
    m = r["measured"]
    return (f"{r['variant']:12s} seed {r['seed']}  {'PASS' if r['passed'] else 'FAIL'}  "
            f"waste {m['waste_ml']:.2f} mL, spill {m['spilled_ml']:.2f} mL, "
            f"drag {m['max_scrape_mm']:.1f} mm  {', '.join(r['broken'])}")


def _reel(directory):
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        listing = Path(tmp) / "clips.txt"
        listing.write_text("".join(f"file '../{name}.mp4'\n" for name in EXPECTED))
        out = Path(tmp) / "reel.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
        out.replace(directory / "reel.mp4")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m wetlab_bench aspiration")
    subs = parser.add_subparsers(dest="cmd",required=True)
    one = subs.add_parser("run",help="run and optionally film a scripted episode")
    one.add_argument("--variant",choices=EXPECTED,default="pass")
    evaluate = subs.add_parser("eval",help="score a Python file with act(obs)")
    evaluate.add_argument("--policy",required=True)
    for cmd in (one,evaluate):
        cmd.add_argument("--seed",type=int,default=0)
        cmd.add_argument("--video")
        cmd.add_argument("--json")
    check = subs.add_parser("check",help="check all expected verdicts across seeds")
    check.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    demo = subs.add_parser("demo",help="film every run and concatenate the reel")
    demo.add_argument("--seed",type=int,default=0)
    demo.add_argument("--out",type=Path,default=Path("media/aspiration"))
    args = parser.parse_args(argv)
    if args.cmd in ("run","eval"):
        name = args.variant if args.cmd=="run" else "external"
        policy = Reference(name) if args.cmd=="run" else FilePolicy(args.policy)
        report = _film(policy,name,args.seed,args.video)
        if args.json:
            _write_json(args.json,report)
        print(_line(report))
        return int(not (_expected(report) if args.cmd=="run" else report["passed"]))
    if args.cmd=="demo":
        args.out.mkdir(parents=True,exist_ok=True)
        reports=[]
        for name in EXPECTED:
            report = _film(Reference(name),name,args.seed,args.out/f"{name}.mp4")
            print(_line(report),flush=True)
            reports.append(report)
        _reel(args.out)
        from wetlab_bench.aspiration_compare import write_comparison
        clean_clip, scrape_clip = Capture(), Capture()
        clean_result = run(Reference("pass"), args.seed, clean_clip, "pass")
        scrape_result = run(Reference("scrape"), args.seed, scrape_clip, "scrape")
        write_comparison(clean_clip.frames, clean_result, scrape_clip.frames,
                         scrape_result, args.out / "comparison.mp4")
        _write_json(args.out/"results.json",reports)
    else:
        reports=[run(Reference(name),seed,variant=name) for seed in args.seeds for name in EXPECTED]
        for report in reports:
            print(_line(report))
    return int(not all(_expected(r) for r in reports))
