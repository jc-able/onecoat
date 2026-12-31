"""The report: which garment fits which hero, with pictures. report.html is for people, report.json for agents."""
import html
import json
from pathlib import Path

ORDER = ("green", "beta", "yellow", "red")
COLOUR = dict(green="#4f9d69", yellow="#e0a526", red="#d9534f", beta="#8aa5a3", question="#f28c38")
FIRST = ("red", "question", "yellow")                                    # order of the things to do
STYLE = """body{font:16px/1.5 system-ui,sans-serif;margin:0;background:#eaf3f1;color:#143c42}main{max-width:1320px;margin:auto;padding:28px}h1{color:#0f4c4f;margin:0 0 4px}h2{color:#0f4c4f;margin:40px 0 8px}
.wide{overflow-x:auto}table{border-collapse:separate;border-spacing:4px}th{text-align:left;font-weight:600;padding:4px 8px}td{border-radius:8px;padding:6px 8px;color:#fff;text-align:center}td a{color:#fff;text-decoration:none}
.card{background:#fdf3e3;border-radius:14px;padding:14px 18px;margin:12px 0}.card img,.note img{max-width:100%;border-radius:8px;display:block;margin-top:8px}.dot{display:inline-block;width:13px;height:13px;border-radius:50%;margin-right:7px}small{color:#4a7377}
.note{background:#fff6e8;border-left:5px solid #f28c38;padding:8px 14px;border-radius:6px;margin:10px 0}code{background:#0f4c4f;color:#fdf3e3;border-radius:6px;padding:2px 8px;font-size:14px;overflow-wrap:anywhere}"""


def bigger(wish, factor):
    """the option for a bigger garment. A setting replaces the old one, so what is set already is counted in"""
    now = wish.get("size", 1.0)
    return "--size " + " ".join(f"{x * factor:.3g}" for x in (now if isinstance(now, list) else [now]))


def looser(wish, much):
    return f"--looser {wish.get('looser', 0) + much:g}"


def attempt(slot, wish, pierced, holes):
    """what to try first: reason, options of "onecoat adjust" """
    if holes > pierced:
        return "Somewhere you can look into the hollow body.", looser(wish, -3)
    if slot in ("Feet", "Hands"):
        return "The skin comes through a little.", bigger(wish, 1.06)
    return "The skin comes through a little.", looser(wish, 4)


def places(r):
    """everything that is not green, the worst first. The same problem on several heroes is one entry"""
    from .check import CRUMPLED
    out, slot = {}, {i["name"]: i["slot"] for i in r["data"]["items"]}
    wish = {n: c.get("wish", {}) for n, c in r["clothes"].items()}
    for h, x in r["heroes"].items():
        if "checks" not in x:
            continue
        for n, c in x["checks"].items():
            if c["rating"] in ("yellow", "red"):
                out.setdefault((n, None), []).append((c["pierced"] + c["holes"], h, c))
        for q in x["pairs"]:
            if q["rating"] in ("yellow", "red"):
                out.setdefault((q["inner"], q["outer"]), []).append((q["pierced"] + q["holes"], h, q))
    todo = []
    for (a, b), found in out.items():
        much, hero, c = max(found, key=lambda t: t[0])
        if b is None:
            text, options = attempt(slot[a], wish[a], c["pierced"], c["holes"])
            change, bad = a, max(q["crumpled"] for _, _, q in found)
            if bad > CRUMPLED:
                hero, c = next((h, q) for _, h, q in found if q["crumpled"] == bad)
                text = f"The cloth is torn or crumpled ({bad:.0f} % of it), so the program misunderstood this garment. Compare it with the model from Meshy: is it in the right slot, whole and only one piece?"
        else:
            text, change, options = f"{a} comes through {b} a little.", b, bigger(wish[b], 1.05) if slot[b] in ("Feet", "Hands") else looser(wish[b], 8)
        torn = b is None and bad > CRUMPLED
        todo.append(dict(rating=c["rating"], item=a, **(dict(together_with=b) if b else {}), **(dict(crumpled_percent=bad) if torn else {}), clipping_percent=round(much, 2), worst_hero=hero, heroes=[h for _, h, _ in sorted(found, key=lambda t: -t[0])], what=text,
                         try_first=f'onecoat look "{r["project"]}" --model {a} -o download.png' if torn else f'onecoat adjust "{r["project"]}" {change} {options} --build', picture=f"pictures/{hero}__{a}" + (f"__{b}" if b else "") + ".jpg"))
    for n, c in r["clothes"].items():
        asks, t = list(c.get("fit", {}).get("asks", [])), c.get("fit", {}).get("to_front")
        if t:
            asks.insert(0, (f"The model looked to the side, so the program turned it by {t} degrees. Does it look to the front in the picture?", f"onecoat adjust {{project}} {{name}} --turn {-t} --build"))
        if asks and any(n in x.get("checks", {}) for x in r["heroes"].values()):
            hero, worst = max(((h, x["checks"][n]["pierced"] + x["checks"][n]["holes"]) for h, x in r["heroes"].items() if n in x.get("checks", {})), key=lambda y: y[1])
            todo = [d for d in todo if d["item"] != n or "together_with" in d]                                 # first the answer, then the numbers count
            todo += [dict(rating="question", item=n, clipping_percent=round(worst, 2), what=text, if_not=command.replace("{project}", f'"{r["project"]}"').replace("{name}", n), picture=f"pictures/{hero}__{n}.jpg") for text, command in asks]
    return sorted(todo, key=lambda d: (FIRST.index(d["rating"]), -d["clipping_percent"]))


def write(folder, r):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    heroes, clothes, todo = r["data"]["heroes"], r["data"]["items"], places(r)
    many = lambda n, word, words: f"{n} {word if n == 1 else words}"
    for n, c in r["clothes"].items():
        c["notes"] = [t.replace("{adjust}", f'onecoat adjust "{r["project"]}" {n}') for t in c.get("notes", [])]
    count = lambda found, names: {k: sum(c["rating"] == k for c in found) for k in names}
    small = dict(summary=dict(garments=count([c for h in heroes for c in r["heroes"][h["name"]]["checks"].values()], ORDER), pairs=count([q for h in heroes for q in r["heroes"][h["name"]]["pairs"]], ("green", "yellow", "red"))), to_do=todo, changed_since_last_build=r.get("changed", []), not_used=r["problems"],
                 heroes={h["name"]: dict(height=r["heroes"][h["name"]]["height"], notes=r["heroes"][h["name"]].get("notes", []), animations=r["heroes"][h["name"]]["clips"], clothes=r["heroes"][h["name"]]["checks"], pairs=r["heroes"][h["name"]]["pairs"]) for h in heroes},
                 clothes={n: {k: v for k, v in c.items() if k in ("slot", "fit", "notes", "triangles", "wish")} for n, c in r["clothes"].items()})
    (folder / "report.json").write_text(json.dumps(small, indent=1), "utf-8")
    e = html.escape
    dot = lambda x: f"<span class=dot style='background:{COLOUR[x]}'></span>"
    o = [f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width'><title>OneCoat report</title><style>{STYLE}</style><main><h1>OneCoat report</h1><p>{many(len(heroes), 'hero', 'heroes')}, {many(len(clothes), 'garment', 'garments')}, {r['seconds']} seconds. "
         "The numbers say how much of the character is wrong while it moves, in percent of what you see of it. Green is fine, yellow deserves a look, red needs help.</p>"]
    for n, t in r["problems"].items():
        o.append(f"<div class=note><b>{e(n)}</b> was not used: {e(t)}</div>")
    o.append("<div class=wide><table><tr><th></th>" + "".join(f"<th>{e(h['name'])}</th>" for h in heroes) + "</tr>")
    for i in clothes:
        o.append(f"<tr><th>{e(i['name'])}</th>" + "".join(cell(r["heroes"][h["name"]]["checks"][i["name"]], i["name"]) for h in heroes) + "</tr>")
    o.append("</table></div>")
    o.append("<h2>Whole outfits</h2>" + "".join(f"<div class=card><b>{e(h['name'])}</b><img loading=lazy src='pictures/{e(h['name'])}__outfits.jpg'></div>" for h in heroes))
    if todo:
        o.append("<h2>Worth a look</h2><p>Look at the picture first. If you see nothing wrong, leave it.</p>")
        for d in todo:
            name = f"<b>{e(d['item'])}</b>" + (f" under <b>{e(d['together_with'])}</b>" if "together_with" in d else "")
            if d["rating"] == "question":
                o.append(f"<div class=note>{dot('question')}{name}: {e(d['what'])}<br>If not: <code>{e(d['if_not'])}</code><img loading=lazy src='{e(d['picture'])}'></div>")
                continue
            o.append(f"<div class=note>{dot(d['rating'])}{name}: {e(d['what'])} Worst on {e(d['worst_hero'])} ({d.get('crumpled_percent', d['clipping_percent'])} %), {len(d['heroes'])} of {many(len(heroes), 'hero', 'heroes')}.<br>Try: <code>{e(d['try_first'])}</code><img loading=lazy src='{e(d['picture'])}'></div>")
    for i in clothes:
        o.append(f"<h2 id='{e(i['name'])}'>{e(i['name'])}</h2>" + "".join(f"<div class=note>{e(t)}</div>" for t in r["clothes"][i["name"]]["notes"]))
        for h in heroes:
            q = r["heroes"][h["name"]]["checks"][i["name"]]
            o.append(f"<div class=card>{dot(q['rating'])}<b>{e(h['name'])}</b> <small>front, back, moving, worst moment. Pierced {q['pierced']} %, holes {q['holes']} %, crumpled {q['crumpled']} %</small><img loading=lazy src='pictures/{e(h['name'])}__{e(i['name'])}.jpg'></div>")
    (folder / "report.html").write_text("\n".join(o) + "</main>", "utf-8")
    return todo


def cell(c, item):
    return f"<td style='background:{COLOUR[c['rating']]}'><a href='#{html.escape(item)}'>{'beta' if c['rating'] == 'beta' else format(c['pierced'] + c['holes'], '.2f')}</a></td>"
