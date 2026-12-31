"""onecoat: heroes and clothes from Meshy in, a Godot wardrobe out.

  onecoat new my_game            make a project folder
  onecoat build my_game          fit everything, write the Godot project and the report
  onecoat play my_game           open the result in Godot
  onecoat adjust my_game Upper_Coat --looser 4       change one garment, then build again
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

GUIDE = """Put your Meshy models here, then run:  onecoat build "{0}"

heroes/<Name>/      the rigged GLB of one hero, together with its animation GLBs (walk, run, idle ...)
clothes/            one GLB per garment. The first word says where it belongs:
                      Upper_Red_Coat.glb   Lower_Jeans.glb   Feet_Boots.glb   Hands_Gloves.glb
onecoat.json        optional wishes, for example {{"clothes": {{"Upper_Red_Coat": {{"looser": 4}}}}}}
"""
WISHES = dict(size=(float, "larger or smaller, 1.05 = 5 %% larger"), up=(float, "millimetres up (minus = down)"), forward=(float, "millimetres forward (minus = back)"), left=(float, "millimetres to the hero's left (boots and gloves: outwards)"),
              looser=(float, "millimetres more air everywhere (minus = tighter)"), turn=(float, "degrees around the upright axis, if the model does not look to the front: 180, 90 or -90"),
              piece=(int, "which one to wear if the model holds several garments side by side, counted from the left"))
SWITCHES = dict(patch="close holes in the cloth with cloth", replace="glove or boot takes the place of the whole hand or foot", keep_length="leave the length of sleeves and legs as it is", keep_closed="do not cut openings for neck, arms and legs", keep_feet="leave feet or shoes in trousers that came with them",
                swap="the left glove or shoe is really the right one: let them change places")


def godot(home=None, roots=None, windows=os.name == "nt"):
    """the Godot program, or None: the variable GODOT, then the usual names, then the places where people unpack it (the newest one)"""
    home = home or Path.home()
    roots = roots or [Path(os.environ[k]) for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA") if os.environ.get(k)]
    if os.environ.get("GODOT") and Path(os.environ["GODOT"]).exists():
        return os.environ["GODOT"]
    for name in ("godot", "godot4"):
        if shutil.which(name):
            return shutil.which(name)
    for s in ("/Applications/Godot.app/Contents/MacOS/Godot", home / "Applications/Godot.app/Contents/MacOS/Godot"):
        if Path(s).exists():
            return str(s)
    places = [home / x for x in ("Downloads", "Desktop", "Documents", "Godot", "Applications", ".local/bin", "bin", "scoop/apps/godot/current")] + [r / x for r in roots for x in (".", "Programs", "Godot", "Steam/steamapps/common/Godot Engine")] + [Path("C:/Godot"), Path("/opt")]
    kind = ("*win64.exe", "*windows.64.exe", "godot.exe") if windows else ("*linux.x86_64", "*linuxbsd.*x86_64", "*linux.arm64")
    found = []
    for p in places:
        for k in kind:
            for pattern in (k if k == "godot.exe" else f"[Gg]odot{k}", f"[Gg]odot*/{k if k == 'godot.exe' else '[Gg]odot' + k}"):
                try:
                    found += [f for f in p.glob(pattern) if f.is_file() and "_v3" not in f.name]
                except OSError:
                    pass
    return str(max(found, key=lambda f: [int(n) for n in re.findall(r"\d+", f.name)])) if found else None


def ask(command, **more):
    """run a program and read what it says, whatever letters it uses"""
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", **more)


def new(a):
    p = Path(a.project)
    for d in ("heroes", "clothes"):
        (p / d).mkdir(parents=True, exist_ok=True)
    if not (p / "onecoat.json").exists():
        (p / "onecoat.json").write_text(json.dumps(dict(heroes={}, clothes={}), indent=1), "utf-8")
    (p / "READ_ME.txt").write_text(GUIDE.format(p), "utf-8")
    print(f"Made {p.resolve()}\n\n" + GUIDE.format(p))


def build(a):
    from .glb import ModelError
    from .wardrobe import BrokenProcessPool, build as run
    file = open(a.log, "w", buffering=1, encoding="utf-8") if a.log else None

    def say(*words):
        print(*words, flush=True)
        if file:
            print(*words, file=file)

    try:
        r = run(a.project, a.game, log=say)
    except ModelError as e:
        say(f"STOP: {e}")
        say("finished: error")
        return 1
    except BrokenProcessPool:
        say("STOP: a part of the program was stopped from outside, mostly because the memory was full. Close other programs and run the same command again, finished models are remembered.")
        say("finished: error")
        return 1
    except Exception as e:
        say(f"STOP: something unexpected happened ({type(e).__name__}: {e})")
        say("finished: error")
        raise
    questions = [d for d in r["to_do"] if d["rating"] == "question"]
    if len(r["to_do"]) > len(questions):
        say(f"  {len(r['to_do']) - len(questions)} place(s) worth a look, the report shows them and says what to try")
    for d in questions:
        say(f"  question about {d['item']}: {d['what']}")
        say(f"    picture: {Path(r['report']).parent / d['picture']}")
        say(f"    if not:  {d['if_not']}")
    if not a.game and godot():
        say(f"  next:   onecoat play \"{a.project}\"")
    say("finished: ok")
    return 0


def adjust(a):
    from .wardrobe import find
    p = Path(a.project)
    clothes = find(p)[1]
    if a.garment not in clothes:
        print(f"There is no garment called {a.garment}. These exist: {', '.join(clothes) or 'none'}")
        return 1
    f = p / "onecoat.json"
    conf = json.loads(f.read_text("utf-8")) if f.exists() else {}
    w = conf.setdefault("clothes", {}).setdefault(a.garment, {})
    if a.reset:
        w.clear()
    for k in [*WISHES, *SWITCHES, "slot"]:
        v = getattr(a, k)
        if v is not None:
            w[k] = v
    if not w:
        conf["clothes"].pop(a.garment)
    f.write_text(json.dumps(conf, indent=1), "utf-8")
    print(f"{a.garment}: {json.dumps(w) if w else 'automatic again'}")
    if a.build:
        a.game = a.log = None
        return build(a)
    print(f"Now run:  onecoat build \"{a.project}\"")


def play(a):
    g, game = godot(), Path(a.game or Path(a.project) / "game").resolve()
    if not g:
        print("Godot was not found. Install Godot 4.4 or newer from https://godotengine.org, or set the variable GODOT to the program.\n"
              f"You can also open this folder in Godot yourself: {game}")
        return 1
    if not (game / "project.godot").exists():
        print(f"There is no game yet. Run:  onecoat build \"{a.project}\"")
        return 1
    print("Godot reads the new files ...", flush=True)
    r = ask([g, "--headless", "--path", str(game), "--import"])
    wrong = [l for l in (r.stdout + r.stderr).splitlines() if "ERROR" in l]
    print("\n".join(wrong[:10]) if wrong else "  no errors")
    if a.check:
        return 1 if wrong else 0
    subprocess.Popen([g, *(["--editor"] if a.editor else []), "--path", str(game)])


def look(a):
    out = Path(a.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    for k in ("hero", "wear", "angle", "model"):                       # A,B and A, B and A B all mean the same
        words = getattr(a, k)
        if words:
            if not a.project and len(words) > 1 and (Path(words[-1]) / "onecoat.json").exists():
                a.project = words.pop()
            words = [x.strip() for w in words for x in ([w] if k == "model" and Path(w).is_file() else w.split(",")) if x.strip()]
            setattr(a, k, words if k == "model" else ",".join(words))
    if a.model:
        return look_at_model(a, out)
    if not a.project:
        print("Which project? For example:  onecoat look my_game --wear Upper_Coat --angle all")
        return 1
    g, game = godot(), Path(a.game or Path(a.project) / "game").resolve()
    if not g:
        print("Pictures from the game need Godot. The pictures in the report folder are made without it.")
        return 1
    if not (game / "wardrobe/wardrobe.json").exists():
        print(f"There is no game yet. Run:  onecoat build \"{a.project}\"")
        return 1
    if not (game / ".godot" / "imported").exists() or (game / "wardrobe/wardrobe.json").stat().st_mtime > (game / ".godot").stat().st_mtime:
        ask([g, "--headless", "--path", str(game), "--import"])
    data = json.loads((game / "wardrobe/wardrobe.json").read_text("utf-8"))
    names = [h["name"] for h in data["heroes"]]
    who = names if a.hero == "all" else a.hero.split(",") if a.hero else names[:1]
    try:
        angles = [0.0, 90.0, 180.0, 270.0] if a.angle == "all" else [float(x) for x in (a.angle or "0").split(",")]
    except ValueError:
        print("--angle must be a number, several numbers like 0,90,180 or the word all")
        return 1
    zoom, height = a.zoom, a.height
    if a.close and a.wear:                                                                                    # as big as the first garment
        from .wardrobe import LOOK
        slot = {i["name"]: i["slot"] for i in data["items"]}.get(a.wear.split(",")[0])
        z, size = LOOK.get(slot, (0.5, 1.1))
        zoom, height = zoom or 1.22 / size, z if height is None else height
    several = len(who) * len(angles) > 1
    with tempfile.TemporaryDirectory() as d:
        jobs = [{k: v for k, v in dict(out=str(Path(d) / f"{i}_{k}.png") if several else str(out), hero=h, wear=a.wear, anim=a.anim, time=a.time, angle=w, zoom=zoom, look=height, side=a.side, size=a.size or ("560x680" if several else None)).items() if v is not None}
                for i, h in enumerate(who) for k, w in enumerate(angles)]
        (Path(d) / "list.json").write_text(json.dumps(jobs), "utf-8")
        start = time.time()
        r = ask([g, "--path", str(game), "--", f"--shots={Path(d) / 'list.json'}"], timeout=60 + 6 * len(jobs))
        fine = all(Path(j["out"]).exists() and Path(j["out"]).stat().st_mtime >= start - 1 for j in jobs)
        if fine and several:
            from PIL import Image
            from . import draw
            pictures = [Image.open(j["out"]).convert("RGB") for j in jobs]
            n = len(angles)
            draw.sheet([pictures[i * n:i * n + n] for i in range(len(who))], [f"{h}   {SIDES(angles)}" for h in who]).save(out)
    if fine:
        print(out)
        return 0
    lines = (r.stdout + r.stderr).splitlines()
    why = [l.split("SHOT FAILED:")[1].strip() for l in lines if "SHOT FAILED:" in l]
    print("No picture: " + "\n".join(dict.fromkeys(why)) if why else "Godot made no picture:\n" + "\n".join(lines[-15:]))
    return 1


def SIDES(angles):
    return ", ".join({0: "front", 90: "the hero's left side", 180: "back", 270: "the hero's right side"}.get(w, "") + f" ({w:g})" for w in angles)


def look_at_model(a, out):
    """a model as it was downloaded, from four sides. Godot is not needed"""
    import numpy as np
    from . import draw, geo, glb
    from .wardrobe import find, surface
    rows, labels = [], []
    for name in a.model:
        f = Path(name)
        if not f.is_file() and a.project:
            heroes, clothes = find(a.project)
            f = Path(clothes.get(name, name))
        if not f.is_file():
            print(f"There is no file {name}." + (f" Garments: {', '.join(clothes)}" if a.project else " Give a GLB file, or the project and the name of a garment."))
            return 1
        m = glb.read(f)
        V = m.V - (m.V.max(0) + m.V.min(0)) / 2
        weld = geo.weld(V, 1e-6)[1]
        meshes = [dict(V=V, F=m.F[m.mat == i], UV=m.UV, weld=weld, both=True, **surface(x, draw.picture(x["base"], 1024) if x.get("base") else None)) for i, x in enumerate(m.materials)]
        size = 1.1 * max(np.linalg.norm(V[:, :2], axis=1).max() * 2, np.ptp(V[:, 2]))
        angles = [0.0, 90.0, 180.0, 270.0] if a.angle in (None, "all") else [float(x) for x in a.angle.split(",")]
        target = (0, 0, ((0.5 if a.height is None else a.height) - 0.5) * np.ptp(V[:, 2]))
        rows.append([draw.render(meshes, draw.View((np.sin(w), -np.cos(w), 0.12), target, size / (a.zoom or 1), 520, 520), inside=(0.25, 0.12, 0.1)) for w in np.radians(angles)])
        labels.append(f"{f.resolve().parent.name + '/' if f.stem == 'model' else ''}{f.stem}, as downloaded   " + ", ".join(f"{ {0: 'front', 90: 'left side', 180: 'back', 270: 'right side'}.get(w, '')} ({w:g})".strip() for w in angles))
    draw.sheet(rows, labels).save(out)
    print(out)
    return 0


def doctor(a):
    import importlib
    from . import __version__
    good = True

    def line(ok, name, text, must=True):
        nonlocal good
        good &= ok or not must
        print(f"  {'ok ' if ok else 'NO ' if must else '-- '} {name:10} {text}")

    line((3, 10) <= sys.version_info[:2], "Python", sys.version.split()[0] + ("" if sys.version_info[:2] >= (3, 10) else " (3.10 or newer is needed)"))
    for m in ("numpy", "scipy", "PIL", "numba", "embreex"):
        try:
            line(True, m, getattr(importlib.import_module(m), "__version__", "installed"))
        except Exception as e:
            line(False, m, f"missing ({e})")
    line(True, "onecoat", __version__)
    m = shutil.which("meshy")
    if not m:
        line(False, "Meshy", "command line tool not found. Models can also be made on meshy.ai. To install it: npm install -g meshy-cli@1", False)
    else:
        v = (ask([m, "--version"]).stdout.strip().split() or ["?"])[-1].lstrip("v")
        old = v.startswith("0.")
        line(not old, "Meshy", f"{v} {m}" + (", an old version. The commands of the skill need version 1: npm install -g meshy-cli@1" if old else ""), False)
        r = ask([m, "balance"] + ([] if old else ["get"]))
        line(r.returncode == 0, "account", "signed in" if r.returncode == 0 else "not signed in, run: meshy auth login", False)
    g = godot()
    v = ask([g, "--version"]).stdout.strip().split("\n")[-1] if g else ""
    line(bool(g), "Godot", f"{v} {g}" if g else "not found. It is only needed to play: 4.4 or newer from https://godotengine.org. If you have it, set the variable GODOT to the program file", False)
    print("Everything needed is there." if good else "Something is missing, see above.")
    return 0 if good else 1


def main(argv=None):
    from . import __version__
    p = argparse.ArgumentParser("onecoat", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="command", required=True)

    def command(name, run, text, project=True):
        c = s.add_parser(name, help=text, description=text)
        c.set_defaults(run=run)
        if project:
            c.add_argument("project", help="the project folder")
        return c

    command("doctor", doctor, "check that everything needed is installed", False)
    command("new", new, "make a new project folder")
    c = command("build", build, "fit all clothes to all heroes, write the Godot project and the report")
    c.add_argument("--game", help="put the wardrobe into this Godot project instead of <project>/game")
    c.add_argument("--log", help="also write the messages into this file")
    c = command("adjust", adjust, "change how one garment sits")
    c.add_argument("garment", help="name of the file without .glb")
    for k, (t, text) in WISHES.items():
        c.add_argument(f"--{k}", type=t, help=text)
    for k, text in SWITCHES.items():
        c.add_argument(f"--{k.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=None, help=text)
    c.add_argument("--slot", choices=("Upper", "Lower", "Feet", "Hands", "Head", "Back", "Waist"), help="where it is worn, if the name does not say it")
    c.add_argument("--reset", action="store_true", help="forget earlier changes of this garment first")
    c.add_argument("--build", action="store_true", help="build right away")
    c = command("play", play, "open the result in Godot")
    c.add_argument("--game", help="the Godot project, if it is not <project>/game")
    c.add_argument("--editor", action="store_true", help="open the Godot editor instead of the game")
    c.add_argument("--check", action="store_true", help="only let Godot read the files and report errors")
    c = command("look", look, "make a picture in Godot, or of a downloaded model", False)
    c.add_argument("project", nargs="?", help="the project folder")
    c.add_argument("-o", "--output", default="look.png")
    c.add_argument("--game", help="the Godot project, if it is not <project>/game")
    c.add_argument("--hero", nargs="+", help="one name, several, or all"), c.add_argument("--wear", nargs="+", help="one or several garments"), c.add_argument("--anim", help="name of an animation")
    c.add_argument("--time", type=float, help="second of the animation"), c.add_argument("--angle", nargs="+", help="0 = front, 90 = the hero's left side, 180 = back. One or several, or all: front, left, back, right in one picture")
    c.add_argument("--zoom", type=float, help="2 = twice as close"), c.add_argument("--height", type=float, help="height the camera looks at, 0 = feet, 1 = head"), c.add_argument("--size", help="for example 900x1200")
    c.add_argument("--close", action="store_true", help="aim at the first garment"), c.add_argument("--side", type=float, help="move the camera to the right, as a part of the body height (minus = left), for example 0.2 for a hand")
    c.add_argument("--model", nargs="+", help="show one or several models as they were downloaded, from four sides: GLB files, or with a project the names of garments")
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):                             # a name with unusual letters must not stop the program (Windows)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    return a.run(a) or 0


if __name__ == "__main__":
    sys.exit(main())
