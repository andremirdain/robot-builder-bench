"""A synchronized close-up comparison of the reference and scraping episodes."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .aspiration_video import (
    AMBER, CORAL, EDGE, FPS, HEIGHT, INK, MUTED, PANEL, PAPER, TEAL, WIDTH,
    Camera, Canvas, _caption, _contact_trace, _draw_scene, _target,
)
from .aspiration_scene import DISH_RADIUS


def _floor_map(canvas, left, top, frame):
    """Top-down dish coordinates at a fixed scale, with all recorded contacts."""
    width, height = 121, 116
    canvas.box(left, top, width, height, (.036,.062,.075,.93))
    canvas.text(left+11, top+19, "FLOOR TRACE", 12, MUTED, mono=True)
    cx, cy, radius = left+width/2, top+67, 35
    canvas.disk(cx, cy, radius, EDGE)
    canvas.disk(cx, cy, radius-1.2, INK)
    points = [(cx+x*radius/DISH_RADIUS, cy-y*radius/DISH_RADIUS)
              for x,y in frame.get("contact_path", ())]
    if points:
        canvas.disk(*points[0], 2.2, CORAL)
    for a,b in zip(points,points[1:]):
        canvas.line(a, b, 3, CORAL)
    if "floor" in frame["obs"].get("tip_contacts", ()) and points:
        canvas.disk(*points[-1], 3.2, AMBER)


def _panel(canvas, left, label, frame, report, final):
    w, h = 608, 330
    obs, liquid = frame["obs"], frame["liquid"]
    first_event = next(iter(report["failures"] if final else frame["failures"]), None)
    color = CORAL if first_event or (final and not report["passed"]) else TEAL
    x, y, z = obs["dish_pos"]
    camera = Camera((left,147,w,h), (x+.04,y-.225,z+.145), (x+.008,y,z+.02), 26)
    canvas.text(left,133,label,22,PAPER,bold=True)
    _draw_scene(canvas,camera,frame["primitives"])
    if obs.get("right_held") == "pipette":
        _target(canvas,camera,obs["tip_pos"],CORAL if "floor" in obs["tip_contacts"] else AMBER)
    _contact_trace(canvas,camera,frame)
    _floor_map(canvas,left+12,147+h-128,frame)
    canvas.box(left,147+h,w,2,EDGE)

    path = frame.get("contact_path", ())
    trace_mm = 1000 * sum(math.dist(a,b) for a,b in zip(path,path[1:]))
    for offset, name, value, tint in (
        (0,"IN DISH",f"{liquid['remaining_ml']:.2f} mL",PAPER),
        (190,"IN WASTE",f"{liquid['waste_ml']:.2f} mL",TEAL),
        (392,"FLOOR TRACE",f"{trace_mm:.1f} mm",CORAL if trace_mm else PAPER),
    ):
        canvas.text(left+offset,509,name,13,MUTED,mono=True)
        canvas.text(left+offset,543,value,28,tint,bold=True)

    canvas.box(left,568,w,90,PANEL)
    canvas.box(left,568,4,90,color)
    if final:
        verdict = "PASS" if report["passed"] else "FAIL"
        score = sum(rule["ok"] for rule in report["rules"])
        canvas.text(left+15,603,verdict,22,color,bold=True)
        canvas.text(left+113,601,f"{score} of {len(report['rules'])} checks passed",20,PAPER)
    else:
        status = "FAIL" if first_event else "RUNNING"
        canvas.text(left+15,603,status,19,color,bold=True)
        canvas.text(left+132,602,_caption(frame["phase"]),18,PAPER)
    if first_event:
        detail = f"{first_event['t']:.2f} s  ·  {first_event['detail']}"
    elif final:
        detail = f"Peak floor drag {report['measured']['max_scrape_mm']:.1f} mm."
    else:
        detail = "No rule violations recorded."
    canvas.fit_text(left+15,633,detail,17,w-30,MUTED)


def _draw_pair(canvas, frames, reports, final):
    canvas.box(0,0,WIDTH,HEIGHT,INK)
    canvas.text(24,32,"ROBOT BUILDER BENCH",15,TEAL,bold=True,mono=True)
    canvas.text(24,79,"Glass pipette aspiration",39,PAPER,bold=True)
    canvas.text(997,32,"SIMULATION TIME",14,MUTED,mono=True)
    canvas.text(997,74,f"{frames[0]['t']:.2f} s",32,PAPER,bold=True)
    for left,label,frame,report in zip((24,648),("Reference","Floor scrape"),frames,reports):
        _panel(canvas,left,label,frame,report,final)
    footer = "Final episode measurements" if final else "Synchronized dish cameras"
    canvas.text(24,694,footer,15,MUTED)
    seed = reports[0].get("seed")
    if seed is not None and seed == reports[1].get("seed"):
        canvas.text(1162,694,f"Seed {seed}",14,MUTED,mono=True)


def write_comparison(pass_frames, pass_report, scrape_frames, scrape_report, path):
    """Write a roughly eleven-second comparison centered on the first floor failure.

    The highlight uses original synchronized 20 Hz samples. Its final cut shows
    the recorded terminal frames and monitor reports from the complete episodes.
    """
    if not pass_frames or not scrape_frames:
        raise ValueError("The comparison needs captured frames from both episodes.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Video recording requires ffmpeg on PATH.")
    reports = pass_report, scrape_report
    event = next((e for e in scrape_report["failures"] if e["rule"] == "floor"), None)
    if event is None:
        raise ValueError("The scraping run has no recorded floor violation to compare.")
    floor_time = event["t"]
    scrape_by_time = {round(f["t"],5):f for f in scrape_frames}
    pairs = [(f,scrape_by_time[round(f["t"],5)]) for f in pass_frames
             if floor_time-3.2 <= f["t"] <= floor_time+5.3
             and round(f["t"],5) in scrape_by_time]
    if not pairs:
        raise ValueError("The two runs have no synchronized frames around the floor violation.")

    target = Path(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    canvas = Canvas()
    fd, dest = tempfile.mkstemp(prefix=target.stem+"-",suffix=".mp4",dir=target.parent)
    os.close(fd)
    try:
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "bgra" if sys.byteorder == "little" else "argb", "-s",
                   f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
                   "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags",
                   "+faststart", dest]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
            try:
                for pair in pairs:
                    _draw_pair(canvas,pair,reports,False)
                    canvas.lib.surface_flush(canvas.surface)
                    process.stdin.write(canvas.pixels)
                _draw_pair(canvas,(pass_frames[-1],scrape_frames[-1]),reports,True)
                canvas.lib.surface_flush(canvas.surface)
                for _ in range(round(2.5*FPS)):
                    process.stdin.write(canvas.pixels)
            finally:
                process.stdin.close()
            if process.wait():
                raise RuntimeError("FFmpeg failed to encode the comparison.")
        os.replace(dest,target)
    finally:
        canvas.close()
        Path(dest).unlink(missing_ok=True)
    return target
