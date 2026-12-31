---
name: onecoat
description: Make characters with swappable clothes for a Godot game out of Meshy models. Covers the whole way - generating heroes, clothes, skeletons and animations with Meshy, fitting every garment to every hero with the onecoat program, checking the report, fixing flaws, and using the result in Godot. Use when someone wants a character customizer, a wardrobe or a dressing room, wants Meshy clothes on a Meshy character, wants one outfit to fit different body types, or has clothes that clip through a character.
---

# OneCoat: any Meshy outfit on any Meshy hero

**Meshy makes** the models, the skeletons and the animations. **The `onecoat` program does the rest:** it places every garment on a mannequin, sews a fitted copy for every hero, leaves out the skin below, checks the clothes while the hero moves, and writes a Godot project with a dressing room and a place to run around. You run commands, look at pictures and adjust. Do not fit anything by hand or in Blender.

**Meshy is needed** to make new models: an account at [meshy.ai](https://www.meshy.ai) with credits, and a Pro plan or higher if you work through its API or command line tool. Someone who already has rigged heroes and clothes as GLB files needs no Meshy: set up (step 1), sort the files into the folders as shown in step 2, then go on with step 3.

## Ground rules

- **Credits are the person's money.** Say what you want to generate and what it costs, and wait for a yes. A textured model costs 30 credits (15 with Meshy's low-poly model), a skeleton 5, an animation 3, a picture 9 (December 2026, check `https://docs.meshy.ai/api/pricing`). One yes covers the list you showed, ask again before every repeat. If the person gave you a limit ("up to 130 credits, do not ask again"), repeats within that limit are fine too.
- **Look at pictures yourself.** Numbers find most flaws, not all. Open the pictures of the report before you call anything finished.
- **Never promise zero clipping.** Say what is green, what is not, and show it.
- **Never publish or upload** the person's models unless they ask for it.

## 1. Set up

```bash
onecoat doctor
```

If the command is missing, install it with [uv](https://docs.astral.sh/uv/) (ask before you install anything). If `pyproject.toml` lies two folders above this file, install from there, otherwise from GitHub:

```bash
uv tool install --python 3.12 <folder with pyproject.toml>
uv tool install --python 3.12 git+https://github.com/jc-able/onecoat
```

`doctor` says what is missing. Godot 4.4 or newer is needed to play, not to fit. For Meshy use what the person has: the `meshy` command line tool, Meshy's own skill or MCP server, or the website by hand.

```bash
onecoat new my_game
```

## 2. Make the models with Meshy

Read [references/meshy.md](references/meshy.md) before you generate anything. It has the prompts, the settings and the commands.

**Two ways to the clothes.** Single garments: each one from its own text. **A complete costume, or a picture of a dressed character: take the outfit apart.** Meshy makes one picture of the dressed character, then a picture of every piece alone, then a 3D model of every piece ("A whole outfit from one picture" in that file). Everything matches, and you see each piece for 9 credits before you pay 30 for its model.

What the models need:

| | Must be true | Otherwise |
|---|---|---|
| **Hero** | one human-shaped figure, whole body, A-pose or T-pose, arms clear of the body, barefoot, in a plain skin-tight sports outfit without bare patches or painted extras, short or tied hair | clothes sit on top of other clothes, arms stick to the coat |
| | rigged by Meshy, GLB, with skin | the program refuses the file and says so |
| **Garment** | **one garment per model**, empty, no person, no mannequin, complete at the back | parts in the wrong place, holes |
| | 5,000 to 15,000 triangles | fewer: too coarse to bend. More than 16,000: simplified to 12,000 by the program (heroes: more than 45,000 to 35,000). The report can show more than that, because cloth gets finer triangles where it bends |
| **Trousers** | without feet or shoes | Meshy often adds them, the program takes them off at the cuff |
| **Boots, gloves** | one pair in one model, boots without open struts, gloves with four fingers and one thumb | the program mirrors a single one. Extra thumbs stay |
| **Bracers, greaves** | the word is in the name: `Hands_Bracers`, `Feet_Greaves`. Greaves in one piece with the shoe below them. One side is enough, the program mirrors it | bracers are taken for gloves, a second pair of shoes cannot be worn with the greaves |

Put the files here. **The first word of the name decides where a garment is worn:**

```
my_game/
  heroes/Mia/        everything Meshy gives for Mia: rigged_character.glb and all animation GLBs, subfolders are fine
  heroes/Tom/
  clothes/Upper_Red_Coat.glb
  clothes/Lower_Jeans.glb
  clothes/Feet_Boots.glb
  clothes/Hands_Gloves.glb
```

`Upper` shirts, jackets, coats, armour, dresses · `Lower` trousers, skirts, shorts · `Feet` shoes, boots, sandals, greaves · `Hands` gloves, gauntlets, bracers. Names become labels in the game: `Upper_Red_Coat` is shown as "Red Coat".

Meshy's own file names can stay for heroes: the program finds the skeleton and the animations by itself, and a single file that ends in `_Merged_Animations.glb` is enough. Clothes need the names above. Give the height of a hero to Meshy when you make the skeleton. To change it later, write it into `my_game/onecoat.json`: `{"heroes": {"Mia": {"height": 1.65}}}` (metres), that one wins.

Start small: **one hero and two garments**, then build. Generate the rest when the first ones look right. With a costume from one picture: all its pieces and one hero first, then the other bodies.

**Look at every download before you build:** `onecoat look --model my_game/clothes/Upper_Red_Coat.glb -o download.png` shows it from four sides, free and without Godot (several files at once are fine, `--angle 30`, `--zoom 3 --height 0.1` for details). Torn edges, a second thumb or an empty back are cheaper to fix now than later. Three things need no new model, the program handles them and says so in the report: the same garment twice side by side, feet or shoes in trousers, gloves with the fingers up.

## 3. Build

```bash
onecoat build my_game
```

It takes 1 to 2 minutes for a few models and 3 to 4 minutes for 8 heroes with 16 garments. Later builds are faster, because models that did not change are remembered. The program prints one line per hero and `finished: ok`. A model it cannot use is named together with the reason, everything else is still built. From the second build on it also prints what became **better** or **worse** than before.

Results: `my_game/game` (the Godot project) and `my_game/report/report.html` (for people) plus `report.json` (for you).

## 4. Check

1. Read what the build printed, or `report/report.json`: `summary` (single garments and pairs worn together), `not_used`, then `to_do`. Every entry in `to_do` has the garment, a picture and a command. Red and yellow ones are clipping, or cloth that is torn or crumpled (`crumpled_percent`), with a command to try first. A `question` is not a flaw, it is something the program cannot decide alone ("is this the right one of two?"): look at the picture. If the answer is yes, do nothing, otherwise run the command under `if_not`. The `notes` of every garment (under `clothes`) say what the program changed by itself, for example a hole it closed (with the place to look at), shoes it turned to the front or took off the trousers.
2. **Look at the pictures, also when everything is green.** Green only says that little clips and that the cloth is not torn. It does not say that the garment looks right. Open `report/pictures/<Hero>__outfits.jpg` for every hero and the pictures named in `to_do`.
3. Check that Godot reads everything, and look at **every garment from four sides, standing and running**, in the real game. Do not leave out the running picture: what sticks out at a bent knee or elbow is green in the report and hardly visible in its small pictures. One command makes one picture with a row per hero (`--close` aims at the first garment you name, leave it out for a whole outfit):

```bash
onecoat play my_game --check
onecoat look my_game --hero all --wear Upper_Red_Coat --close --angle all -o coat.png
onecoat look my_game --hero all --wear Lower_Jeans Feet_Boots --angle all --anim run --time 0.3 -o running.png
onecoat look my_game --hero all --angle 0 90 --time 1 -o standing.png
```

   Without `--anim` the heroes stand as they do in the dressing room. Is that the way they should stand? If not, choose another idle ([references/meshy.md](references/meshy.md), "Animations").

4. Look for what numbers do not see: the grey sports outfit where the costume should show bare skin, a hole or a ragged edge, a lump or crumpled plates, sleeve or trouser length, a garment worn back to front, sideways or upside down, one that is much too big or small, two shoes on one foot, a second thumb, a missing piece, wrong colours.
5. For every flaw, look at the model **as it was downloaded**. If the flaw is there too, no option helps, only a new model:

```bash
onecoat look my_game --model Upper_Red_Coat -o download.png
```

More for `look`: `--zoom 3 --height 0.15` for a close-up (height 0 = feet, 1 = head), `--side 0.2` moves the camera to the right, for example to a hand, `--angle 30` for one direction. `--anim idle`, `walk` and `run` work for every hero, whatever Meshy called the files. If an animation is missing, the build says so and what is used instead.

**What the colours mean** (part of the visible character that is wrong while it moves): green below 0.3 %, yellow below 1 %, red above. Cloth that is torn or crumpled is yellow from 8 % of the garment and red from 25 %: then the program misunderstood it, so compare it with the downloaded model before you change numbers. Yellow is often invisible in the game: look at the picture before you change anything.

## 5. Adjust

Try one option per garment, build, and compare. The build prints what became better or worse (`changed_since_last_build` in `report.json`), but the pictures decide. Undo what did not help. Several garments can be changed before one build:

```bash
onecoat adjust my_game Upper_Red_Coat --looser 5
onecoat adjust my_game Lower_Jeans --no-patch --build
onecoat adjust my_game Upper_Red_Coat --reset --build
```

A new value **replaces** the old one of the same option, it is not added to it: after `--size 1.1`, a further 5 % is `--size 1.155`. Options you do not name stay as they are, `--reset` clears them all. The settings are in `my_game/onecoat.json`.

| You see | Try first | Then |
|---|---|---|
| Skin or a shirt comes through | `--looser 5` | `--size 1.04` |
| Skin comes through gloves or boots | `--size 1.06` | `--looser 4` |
| Trousers come through a coat | coat `--looser 8` | trousers `--looser -3` |
| Trousers come through boots, sleeves through gloves (they are tucked in by the program) | boots or gloves `--size 1.05` | |
| The model holds the garment twice, and the other one is better | `--piece 2` (counted from the left) | |
| Thumbs on the outside, or the left shoe on the right foot | `--swap` | |
| Shoes that belong to the trousers were taken off | `--keep-feet` | |
| Garment too big, stands off | `--looser -4` | `--size 0.95` |
| Sits too low, too high, too far forward (not for shoes, they stand on the ground) | `--up 15`, `--up -15`, `--forward -10` (millimetres) | |
| The knee plate of a greave sticks out on a strongly bent leg | leave it: metal does not bend, the plate turns halfway with the knee | new greaves that end just below the knee |
| Worn back to front | `--turn 180` (after an automatic turn: the command in `to_do`) | |
| Worn sideways: you see its front at `--angle 90` | `--turn -90` | |
| Worn sideways: you see its front at `--angle 270` | `--turn 90` | |
| You look into the hollow body | `--looser -3` | generate the garment again |
| Sleeves or trouser legs were shortened or stretched on purpose of the design | `--keep-length` | |
| A hole or a ragged edge at the neck, a sleeve or the hem on **every** hero that the downloaded model does not have, or a closed end that was cut open | `--keep-closed` | |
| Crumpled or ragged at one spot on **only one** hero | `--looser 3` | leave it and say so |
| A lump, dark shards or a plain patch after "open spots were closed", or a deliberate gap (cut-out, torn shirt) that was filled | `--no-patch`, then look at all four sides: it opens every hole again | |
| Plates or cloth are crumpled, and in the download they are not | `--size 1.05` | `--reset` if it does not help |
| The hand should stay visible in a fingerless glove | `--no-replace` | |

[references/flaws.md](references/flaws.md) explains each case, and when it is better to **generate the model again** than to adjust. Two failed tries are enough. If the flaw is in the download, a new model is the way. If the download is clean, the program is at its limit there: say so instead of buying a new model.

## 6. Hand over

```bash
onecoat play my_game
```

This opens the game window. Give the person the command, and run it yourself only if they sit at this computer and want to see it now.

Tell the person in plain words: how many heroes and garments work, what is still yellow or red and where to see it, what you changed, and how many credits were used. Then show them:

- **Dressing room:** pick a hero, click clothes, drag to turn, Enter to run around.
- **New clothes later:** put the GLB into `clothes/`, run `onecoat build` again, or press **Fit all clothes** in the OneCoat panel of the Godot editor.
- **Their own game:** [references/godot.md](references/godot.md).

## Beta: helmets, hats, hair, backpacks, belts

`Head_`, `Back_` and `Waist_` items are accepted, but nobody checks them for clipping, and the report marks them "beta". They are stiff parts on one bone.

- **Helmets, hats and hair** (`Head_`) are put on every head in the right size, helmets with the eyes in the eye holes. The hero's own hair is left out where it would stick out. Long beards still do.
- **Backpacks, belts, masks and goggles** usually need `--size`, `--up` and `--forward` by hand.

Do not promise anything about them, and do not spend credits on them unless the person asks for it.

## What this cannot do

- Heroes that are not human-shaped, or whose arms are glued to the body.
- Cloth that swings by itself. Clothes bend with the skeleton, so long dresses and capes move stiffly.
- Two garments of the same kind on top of each other (shirt and jacket are both `Upper`).
- Perfect results every time. Wide, stiff or very thick garments clip most.
