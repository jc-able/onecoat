"""onecoat: heroes and clothes from Meshy in, a Godot wardrobe out.

  onecoat new my_game            make a project folder
  onecoat build my_game          fit everything, write the Godot project and the report
  onecoat play my_game           open the result in Godot
  onecoat adjust my_game Upper_Coat --looser 4       change one garment, then build again
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

GUIDE = """Put your Meshy models here, then run:  onecoat build "{0}"

heroes/<Name>/      the rigged GLB of one hero, together with its animation GLBs (walk, run, idle ...)
clothes/            one GLB per garment. The first word says where it belongs:
                      Upper_Red_Coat.glb   Lower_Jeans.glb   Feet_Boots.glb   Hands_Gloves.glb
onecoat.json        optional wishes, for example {{"clothes": {{"Upper_Red_Coat": {{"looser": 4}}}}}}
"""
WISHES = dict(size=(float, "larger or smaller, 1.05 = 5 %% larger"), up=(float, "millimetres up (minus = down)"), forward=(float, "millimetres forward (minus = back)"), left=(float, "millimetres to the hero's left (boots and gloves: outwards)"),
              looser=(float, "millimetres more air everywhere (minus = tighter)"), turn=(float, "degrees around the upright axis, if the model does not look to the front: 180, 90 or -90"))
SWITCHES = dict(patch="close holes in the cloth with cloth", replace="glove or boot takes the place of the whole hand or foot", keep_length="leave the length of sleeves and legs as it is", keep_closed="do not cut openings for neck, arms and legs")


def godot():
    """the Godot program, or None"""
    spots = [os.environ.get("GODOT", ""), shutil.which("godot") or "", shutil.which("godot4") or "", "/Applications/Godot.app/Contents/MacOS/Godot", str(Path.home() / "Applications/Godot.app/Contents/MacOS/Godot")]
    return next((s for s in spots if s and Path(s).exists()), None)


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
    if r["to_do"]:
        say(f"  {len(r['to_do'])} place(s) worth a look, the report shows them and says what to try")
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
    r = subprocess.run([g, "--headless", "--path", str(game), "--import"], capture_output=True, text=True)
    wrong = [l for l in (r.stdout + r.stderr).splitlines() if "ERROR" in l]
    print("\n".join(wrong[:10]) if wrong else "  no errors")
    if a.check:
        return 1 if wrong else 0
    subprocess.Popen([g, *(["--editor"] if a.editor else []), "--path", str(game)])


def look(a):
    g, game = godot(), Path(a.game or Path(a.project) / "game").resolve()
    if not g:
        print("Pictures from the game need Godot. The pictures in the report folder are made without it.")
        return 1
    out = Path(a.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not (game / ".godot" / "imported").exists() or (game / "wardrobe/wardrobe.json").stat().st_mtime > (game / ".godot").stat().st_mtime:
        subprocess.run([g, "--headless", "--path", str(game), "--import"], capture_output=True)
    word = [f"--{k}={v}" for k, v in dict(shot=out, hero=a.hero, wear=a.wear, anim=a.anim, time=a.time, angle=a.angle, zoom=a.zoom, look=a.height, size=a.size).items() if v is not None]
    start = time.time()
    r = subprocess.run([g, "--path", str(game), "--", *word], capture_output=True, text=True, timeout=180)
    if out.exists() and out.stat().st_mtime >= start - 1:
        print(out)
        return 0
    print("Godot made no picture:\n" + "\n".join((r.stdout + r.stderr).splitlines()[-15:]))
    return 1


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
    line(bool(m), "Meshy", m or "command line tool not found. Models can also be made on meshy.ai. To install it: npm install -g meshy-cli@1", False)
    if m:
        r = subprocess.run([m, "balance"], capture_output=True, text=True)
        line(r.returncode == 0, "account", "signed in" if r.returncode == 0 else "not signed in, run: meshy auth login", False)
    g = godot()
    v = subprocess.run([g, "--version"], capture_output=True, text=True).stdout.strip().split("\n")[-1] if g else ""
    line(bool(g), "Godot", f"{v} {g}" if g else "not found (4.4 or newer, https://godotengine.org). It is only needed to play", False)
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
    c = command("look", look, "make a picture in Godot")
    c.add_argument("-o", "--output", default="look.png")
    c.add_argument("--game", help="the Godot project, if it is not <project>/game")
    c.add_argument("--hero"), c.add_argument("--wear", help="garments, separated by commas"), c.add_argument("--anim", help="name of an animation")
    c.add_argument("--time", type=float, help="second of the animation"), c.add_argument("--angle", type=float, help="0 = front, 90 = side, 180 = back")
    c.add_argument("--zoom", type=float, help="2 = twice as close"), c.add_argument("--height", type=float, help="height the camera looks at, 0 = feet, 1 = head"), c.add_argument("--size", help="for example 900x1200")
    a = p.parse_args(argv)
    return a.run(a) or 0


if __name__ == "__main__":
    sys.exit(main())
