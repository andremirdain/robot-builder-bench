"""Record the aspiration task from its sampled scene geometry using Cairo and FFmpeg.

The camera projects the same metric primitives that the scene exposes, including
the liquid surface. The overlays only consume observations and scoring events.
Native Cairo supplies antialiased vector graphics and text without a Python
graphics dependency. FFmpeg encodes H.264 video at 20 frames per second.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WIDTH, HEIGHT, FPS = 1280, 720, 20
PAPER = (0.90, 0.94, 0.95, 1)
MUTED = (0.60, 0.68, 0.72, 1)
TEAL = (0.30, 0.86, 0.78, 1)
AMBER = (1.00, 0.70, 0.35, 1)
CORAL = (1.00, 0.48, 0.42, 1)
INK = (0.055, 0.078, 0.094, 1)
PANEL = (0.083, 0.115, 0.135, 1)
EDGE = (0.22, 0.29, 0.32, 1)


def _cairo():
    name = ctypes.util.find_library("cairo")
    if not name:
        raise RuntimeError("Video recording needs the native Cairo library (brew install cairo or apt install libcairo2).")
    library = ctypes.CDLL(name)
    p, d, i, s = ctypes.c_void_p, ctypes.c_double, ctypes.c_int, ctypes.c_char_p
    signatures = {
        "image_surface_create": (p, i, i, i), "create": (p, p),
        "destroy": (None, p), "surface_destroy": (None, p), "surface_flush": (None, p),
        "image_surface_get_data": (p, p), "status": (i, p), "surface_status": (i, p),
        "set_source_rgba": (None, p, d, d, d, d), "rectangle": (None, p, d, d, d, d),
        "fill": (None, p), "stroke": (None, p), "clip": (None, p), "paint": (None, p),
        "save": (None, p), "restore": (None, p), "close_path": (None, p),
        "set_line_width": (None, p, d), "set_line_cap": (None, p, i),
        "move_to": (None, p, d, d), "line_to": (None, p, d, d),
        "arc": (None, p, d, d, d, d, d),
        "select_font_face": (None, p, s, i, i), "set_font_size": (None, p, d),
        "show_text": (None, p, s), "text_extents": (None, p, s, ctypes.POINTER(d)),
        "pattern_create_linear": (p, d, d, d, d), "pattern_create_radial": (p, d, d, d, d, d, d),
        "pattern_add_color_stop_rgba": (None, p, d, d, d, d, d),
        "set_source": (None, p, p), "pattern_destroy": (None, p),
    }
    for symbol, (result, *args) in signatures.items():
        fn = getattr(library, "cairo_" + symbol)
        fn.restype, fn.argtypes = result, args
        setattr(library, symbol, fn)
    return library


class Canvas:
    def __init__(self):
        self.lib = _cairo()
        self.surface = self.lib.image_surface_create(0, WIDTH, HEIGHT)  # native-endian ARGB32
        self.ctx = self.lib.create(self.surface)
        if self.lib.surface_status(self.surface) or self.lib.status(self.ctx):
            self.close()
            raise RuntimeError("Cairo could not initialize the movie frame.")
        self.lib.set_line_cap(self.ctx, 1)
        address = self.lib.image_surface_get_data(self.surface)
        self.pixels = (ctypes.c_ubyte * (WIDTH * HEIGHT * 4)).from_address(address)

    def close(self):
        self.lib.destroy(self.ctx)
        self.lib.surface_destroy(self.surface)

    def color(self, color):
        self.lib.set_source_rgba(self.ctx, *color)

    def gradient(self, kind, coords, stops):
        create = self.lib.pattern_create_radial if kind == "radial" else self.lib.pattern_create_linear
        pattern = create(*coords)
        for offset, color in stops:
            self.lib.pattern_add_color_stop_rgba(pattern, offset, *color)
        self.lib.set_source(self.ctx, pattern)
        self.lib.pattern_destroy(pattern)

    def box(self, x, y, w, h, color=None):
        if color is not None:
            self.color(color)
        self.lib.rectangle(self.ctx, x, y, w, h)
        self.lib.fill(self.ctx)

    def disk(self, x, y, r, color=None):
        if color is not None:
            self.color(color)
        self.lib.arc(self.ctx, x, y, r, 0, math.tau)
        self.lib.fill(self.ctx)

    def polygon(self, points, color):
        self.color(color)
        self.lib.move_to(self.ctx, *points[0][:2])
        for pt in points[1:]:
            self.lib.line_to(self.ctx, *pt[:2])
        self.lib.close_path(self.ctx)
        self.lib.fill(self.ctx)

    def line(self, a, b, width, color=None):
        if color is not None:
            self.color(color)
        self.lib.set_line_width(self.ctx, width)
        self.lib.move_to(self.ctx, *a[:2])
        self.lib.line_to(self.ctx, *b[:2])
        self.lib.stroke(self.ctx)

    def text(self, x, y, value, size, color=PAPER, bold=False, mono=False):
        self.color(color)
        self.lib.select_font_face(self.ctx, b"monospace" if mono else b"sans-serif", 0, int(bold))
        self.lib.set_font_size(self.ctx, size)
        self.lib.move_to(self.ctx, x, y)
        self.lib.show_text(self.ctx, str(value).encode("utf-8"))

    def fit_text(self, x, y, value, size, max_width, color):
        self.lib.select_font_face(self.ctx, b"sans-serif", 0, 0)
        self.lib.set_font_size(self.ctx, size)
        extent = (ctypes.c_double * 6)()
        self.lib.text_extents(self.ctx, value.encode("utf-8"), extent)
        self.text(x, y, value, size * min(1, max_width / max(1, extent[4])), color)

    def clip(self, rect):
        self.lib.save(self.ctx)
        self.lib.rectangle(self.ctx, *rect)
        self.lib.clip(self.ctx)

    def unclip(self):
        self.lib.restore(self.ctx)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _unit(v):
    length = math.hypot(*v)
    return tuple(x / length for x in v)


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


class Camera:
    def __init__(self, rect, eye, target, fov):
        self.rect, self.eye = rect, eye
        self.forward = _unit(_sub(target, eye))
        self.right = _unit(_cross(self.forward, (0, 0, 1)))
        self.up = _cross(self.right, self.forward)
        x, y, w, h = rect
        self.cx, self.cy = x + w/2, y + h/2
        self.focal = h / (2 * math.tan(math.radians(fov / 2)))

    def project(self, point):
        v = _sub(point, self.eye)
        z = _dot(v, self.forward)
        perspective = self.focal / max(0.03, z)
        return self.cx + _dot(v, self.right)*perspective, self.cy - _dot(v, self.up)*perspective, z


def _shade(color, light):
    return tuple(min(1, max(0, value * light)) for value in color[:3]) + (color[3],)


def _bounds_hit(pts, rect, margin=0):
    x, y, w, h = rect
    return (min(pt[0] for pt in pts) <= x+w+margin and max(pt[0] for pt in pts) >= x-margin
            and min(pt[1] for pt in pts) <= y+h+margin and max(pt[1] for pt in pts) >= y-margin)


def _screen_shapes(camera, primitives):
    """Painter-sort faces and rounded links. Long bench and hood planes are backgrounds."""
    layers = []
    for geom in primitives:
        kind, color, name = geom["type"], geom["color"], geom["name"]
        # The full room is behind the workcell. Individual bench/hood faces
        # can span both sides of the focal plane and defeat centroid sorting.
        background = 2 if name.startswith(("bench", "hood", "worktop", "filter")) else 0

        def face(points, tint):
            projected = [camera.project(p) for p in points]
            if min(p[2] for p in projected) < 0.005 or not _bounds_hit(projected, camera.rect):
                return
            depth = sum(p[2] for p in projected)/len(projected)
            layers.append((background, depth, "face", projected, tint, 0))

        if name in ("left_link_0", "left_link_1", "right_link_0", "right_link_1",
                    "dish_floor", "lid_top", "left_base", "right_base", "waste_bottle"):
            # A broad overhead area light casts these soft shadows on the worktop.
            a, b = geom["a"], geom["b"]
            dx, dy = b[0]-a[0], b[1]-a[1]
            radius = geom["r"]
            for spread, opacity in ((1.7,.035),(1.2,.055),(.8,.08)):
                shadow = []
                for i in range(24):
                    theta = i*math.tau/24
                    vx,vy = math.cos(theta),math.sin(theta)
                    end = b if vx*dx+vy*dy > 0 else a
                    softness = radius*spread + end[2]*.055
                    shadow.append(camera.project((end[0]+.18*end[2]+vx*softness,
                                                  end[1]+.22*end[2]+vy*softness,.0001)))
                if _bounds_hit(shadow,camera.rect):
                    layers.append((1,1,"face",shadow,(.02,.055,.06,opacity),0))

        if kind == "box":
            center, half = geom["center"], geom["half"]
            angle = math.radians(geom.get("tilt", 0))
            c, s = math.cos(angle), math.sin(angle)
            corners = []
            for z in (-half[2], half[2]):
                for y in (-half[1], half[1]):
                    for x in (-half[0], half[0]):
                        corners.append((center[0]+x*c+z*s, center[1]+y, center[2]-x*s+z*c))
            for ids, tint in [((0,1,3,2), .57), ((2,3,7,6), .66), ((0,4,5,1), .82),
                              ((1,5,7,3), .72), ((0,2,6,4), .92), ((4,6,7,5), 1.05)]:
                face([corners[i] for i in ids], _shade(color, tint))
        elif "points" in geom:
            face(geom["points"], color)
        elif kind == "sphere":
            pt = camera.project(geom["center"])
            r = max(.45, geom["r"] * camera.focal / max(.03, pt[2]))
            if pt[2] > .005 and _bounds_hit([pt], camera.rect, r):
                layers.append((background, pt[2], "sphere", [pt], color, r))
        elif kind in ("capsule", "cylinder"):
            a, b = camera.project(geom["a"]), camera.project(geom["b"])
            z = (a[2] + b[2])/2
            r = max(.45, geom["r"] * camera.focal / max(.03, z))
            if min(a[2], b[2]) <= .005 or not _bounds_hit([a,b], camera.rect, r):
                continue
            # Short flat cylinders (labware, rack and bases) need true elliptical ends.
            if kind == "cylinder" and math.dist(geom["a"], geom["b"]) < geom["r"]*3:
                axis = _unit(_sub(geom["b"], geom["a"]))
                first = _unit(_cross(axis, (0,1,0) if abs(axis[1]) < .9 else (1,0,0)))
                second = _cross(axis, first)
                rings = [[], []]
                sides = 32
                for i in range(sides):
                    theta = math.tau*i/sides
                    d = [geom["r"]*(x*math.cos(theta)+y*math.sin(theta)) for x,y in zip(first,second)]
                    for j, end in enumerate((geom["a"], geom["b"])):
                        rings[j].append(tuple(x+y for x,y in zip(d, end)))
                for i in range(sides):
                    j = (i+1) % sides
                    tint = .76 + .18*math.cos(math.tau*i/sides + .7)
                    face([rings[0][i], rings[0][j], rings[1][j], rings[1][i]], _shade(color,tint))
                face(rings[0], _shade(color,.73))
                face(rings[1], color)
            else:
                layers.append((background, z, "link", [a,b], color, r))
    return sorted(layers, key=lambda item: (item[0], item[1]), reverse=True)


def _draw_scene(canvas, camera, primitives):
    x,y,w,h = camera.rect
    canvas.clip(camera.rect)
    canvas.gradient("linear", (x,y,x+w*.3,y+h), [
        (0,(.13,.19,.22,1)), (.6,(.21,.30,.33,1)), (1,(.12,.18,.20,1))])
    canvas.box(x,y,w,h)
    for _, _, kind, pts, color, r in _screen_shapes(camera, primitives):
        if kind == "face":
            canvas.polygon(pts, color)
        elif kind == "sphere":
            a = pts[0]
            canvas.gradient("radial", (a[0]-r*.37, a[1]-r*.43, 0, a[0], a[1], r),
                            [(0,_shade(color,1.23)), (.56,color), (1,_shade(color,.49))])
            canvas.disk(a[0],a[1],r)
        else:
            a,b = pts
            dx, dy = b[0]-a[0], b[1]-a[1]
            length = max(.001, math.hypot(dx,dy))
            nx, ny = -dy*r/length, dx*r/length
            if nx+ny < 0:
                nx,ny = -nx,-ny
            canvas.gradient("linear", (a[0]-nx,a[1]-ny,a[0]+nx,a[1]+ny), [
                (0,_shade(color,.71)), (.22,_shade(color,1.16)), (.47,color), (1,_shade(color,.48))])
            canvas.line(a,b,2*r)
    canvas.unclip()


def _target(canvas, camera, point, color):
    x,y,z = camera.project(point)
    left,top,w,h = camera.rect
    if z <= 0 or not (left+10 < x < left+w-10 and top+8 < y < top+h-8):
        return
    for sign in (-1,1):
        canvas.line((x+sign*4, y), (x+sign*10,y), 1.4, color)
        canvas.line((x, y+sign*4), (x,y+sign*10), 1.4, color)


def _contact_trace(canvas, camera, frame):
    """Project recorded XY contacts from the dish frame onto its tilted floor."""
    obs = frame["obs"]
    path = frame.get("contact_path", ())
    if not path:
        return
    angle = math.radians(obs["dish_tilt_deg"])
    center = obs["dish_pos"]
    projected = [camera.project((center[0]+x*math.cos(angle), center[1]+y,
                                 center[2]-x*math.sin(angle))) for x,y in path]
    canvas.clip(camera.rect)
    for start,end in zip(projected, projected[1:]):
        canvas.line(start, end, 4, (1.,.27,.22,.95))
    canvas.unclip()


def _detail_camera(rect, obs):
    # Follow the lid during parking, then the dish during aspiration. While
    # the working tip is over the parked lid, show that fixture in close-up.
    dish = obs["dish_pos"]
    lid = obs["lid_pos"]
    focus = (dish[0],dish[1],dish[2]+.024)
    label = "Dish detail"
    blend = 0.0
    if obs.get("right_held") == "lid":
        focus = (lid[0], lid[1], lid[2]+.015)
        label = "Lid detail"
        blend = min(1.,math.dist(dish, lid)/.12)
    elif obs.get("right_held") == "pipette" and obs.get("lid_parked"):
        delta = math.dist(obs["tip_pos"], lid)
        blend = min(1., max(0., (.12-delta)/.08))
        blend = blend*blend*(3.-2.*blend)
        if blend > 0:
            focus = tuple((1.-blend)*d + blend*l for d,l in zip(focus,lid))
        if blend > .5:
            label = "Lid fixture"
    # Look around the front tool rack when following the lid at the rear.
    eye = (focus[0]+.05-.23*blend, focus[1]-.255+.045*blend, focus[2]+.122+.035*blend)
    return Camera(rect,eye,focus,28), label


def _caption(value):
    return str(value).replace("_"," ").replace("-"," ").strip().capitalize()


def _scene_frame(canvas, frame, report, duration, initial_ml, final=False):
    obs = frame["obs"]
    liquid = frame["liquid"]
    t = frame["t"]
    failures = frame.get("failures", [])
    if final:
        failures = report.get("failures", failures)
    event = min(failures, key=lambda item: item.get("t",t)) if failures else None
    wide_rect = (24, 108, 786, 395)
    close_rect = (823, 108, 433, 395)
    camera = Camera(wide_rect, (.145,-.840,.44), (.002,.047,.122), 25.6)
    detail, detail_label = _detail_camera(close_rect, obs)
    canvas.box(0,0,WIDTH,HEIGHT,INK)
    canvas.text(24,34,"ROBOT BUILDER BENCH",15,TEAL,bold=True,mono=True)
    canvas.text(24,80,"Glass pipette aspiration",37,PAPER,bold=True)
    canvas.text(1001,35,"SIMULATED EPISODE",14,MUTED,mono=True)
    variant = _caption(report.get("variant","Reference"))
    canvas.fit_text(1001,76,variant,24,248,PAPER)

    for cam in (camera,detail):
        _draw_scene(canvas, cam, frame["primitives"])
    if obs.get("right_held") == "pipette":
        _target(canvas, detail, obs["tip_pos"], CORAL if obs.get("tip_contacts") else AMBER)
    _contact_trace(canvas, detail, frame)
    for left,width,label in [(24,786,"01   Workcell"),(823,433,"02   "+detail_label)]:
        canvas.box(left,108,width,33,(.03,.055,.07,.84))
        canvas.text(left+14,131,label,15,PAPER,mono=True)
    canvas.box(24,503,1232,2,EDGE)

    canvas.text(25,540,"PHASE",13,MUTED,mono=True)
    state = _caption(frame.get("phase",""))
    canvas.fit_text(24,576,state,26,440,PAPER)
    canvas.text(500,540,"DISH",13,MUTED,mono=True)
    canvas.text(500,575,f"{liquid['remaining_ml']:.2f} mL",26,TEAL,bold=True)
    canvas.text(694,540,"WASTE",13,MUTED,mono=True)
    canvas.text(694,575,f"{liquid['waste_ml']:.2f} mL",26,PAPER,bold=True)
    canvas.text(884,540,"SPILL",13,MUTED,mono=True)
    canvas.text(884,575,f"{liquid['spilled_ml']:.2f} mL",26,CORAL if liquid['spilled_ml'] > .001 else PAPER,bold=True)
    canvas.text(1066,540,"SUCTION",13,MUTED,mono=True)
    canvas.text(1066,575,"On" if obs.get("suction") else "Off",26,TEAL if obs.get("suction") else PAPER,bold=True)

    for left,key,color in ((500,"remaining_ml",TEAL),(694,"waste_ml",TEAL),(884,"spilled_ml",CORAL)):
        canvas.box(left,585,138,3,EDGE)
        fraction = min(1,liquid[key] / max(initial_ml,.0001))
        canvas.box(left,585,138*fraction,3,color)

    canvas.box(24,601,1232,64,PANEL)
    if event:
        accent, label = CORAL, "FAIL"
        name = _caption(event.get("rule","rule violation"))
        detail_text = str(event.get("detail","")).strip()
        note = f"First failure at {event.get('t',t):.2f} s  ·  {name}"
        if detail_text:
            note += f"  ·  {detail_text}"
    elif final:
        accent, label = (TEAL,"PASS") if report["passed"] else (CORAL,"FAIL")
        note = "All scored checks passed." if report["passed"] else "Episode failed."
    else:
        accent, label = TEAL,"RUNNING"
        note = "No rule violations recorded."
    summary = ""
    if final:
        rules = report.get("rules", [])
        failed = [_caption(rule["rule"]) for rule in rules if not rule["ok"]]
        summary = f"{len(rules)-len(failed)} of {len(rules)} checks passed"
        if failed:
            summary += "   /   Failed checks: " + ", ".join(failed)
    canvas.box(24,601,4,64,accent)
    canvas.text(43,642,label,22,accent,bold=True)
    canvas.fit_text(178,630 if summary else 641,note,19,1058,PAPER)
    if summary:
        canvas.fit_text(178,652,summary,15,1058,MUTED)
    canvas.text(24,694,f"{t:05.2f} s  /  {duration:05.2f} s",14,MUTED,mono=True)
    canvas.box(228,685,1028,3,EDGE)
    canvas.box(228,685,1028*min(1,t/max(duration,.0001)),3,accent)
    if event:
        canvas.disk(228+1028*min(1,event["t"]/max(duration,.0001)),686,5,CORAL)


def write_video(frames, report, path):
    """Render sampled 20 Hz episode frames and append a two-second verdict hold."""
    if not frames:
        raise ValueError("Cannot render an empty episode.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Video recording requires ffmpeg on PATH.")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    duration = frames[-1]["t"]
    canvas = Canvas()
    fd, pending = tempfile.mkstemp(suffix=".mp4", prefix=target.stem+"-", dir=target.parent)
    os.close(fd)
    try:
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "bgra" if sys.byteorder == "little" else "argb",
                   "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-an",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt",
                   "yuv420p", "-movflags", "+faststart", pending]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            try:
                for i,frame in enumerate(frames):
                    final = i == len(frames)-1
                    _scene_frame(canvas,frame,report,duration,frames[0]["liquid"]["remaining_ml"],final=final)
                    canvas.lib.surface_flush(canvas.surface)
                    proc.stdin.write(canvas.pixels)
                for _ in range(FPS*2):
                    proc.stdin.write(canvas.pixels)
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("FFmpeg failed to encode the episode.")
        os.replace(pending, target)
    finally:
        canvas.close()
        Path(pending).unlink(missing_ok=True)
    return target
