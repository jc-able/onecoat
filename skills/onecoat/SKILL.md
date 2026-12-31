---
name: onecoat
description: Make characters with swappable clothes for a Godot game out of Meshy models. Covers the whole way - generating heroes, clothes, skeletons and animations with Meshy, fitting every garment to every hero with the onecoat program, checking the report, fixing flaws, and using the result in Godot. Use when someone wants a character customizer, a wardrobe or a dressing room, wants Meshy clothes on a Meshy character, wants one outfit to fit different body types, or has clothes that clip through a character.
---

# OneCoat: any Meshy outfit on any Meshy hero

**Meshy makes** the models, the skeletons and the animations. **The `onecoat` program does the rest:** it places every garment on a mannequin, sews a fitted copy for every hero, leaves out the skin below, checks the clothes while the hero moves, and writes a Godot project with a dressing room and a place to run around. You run commands, look at pictures and adjust. Do not fit anything by hand or in Blender.

**Meshy is needed** to make new models: an account at [meshy.ai](https://www.meshy.ai) with credits. Someone who already has rigged heroes and clothes as GLB files can start at step 3.

## Ground rules

- **Credits are the person's money.** Say what you want to generate and what it costs, and wait for a yes. A textured model costs about 30 credits, a skeleton 5, an animation 3 (December 2026, check `https://docs.meshy.ai/en/api/pricing`).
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

Read [references/meshy.md](references/meshy.md) before you generate anything. It has the prompts, the settings and the commands. The short version:

| | Must be true | Otherwise |
|---|---|---|
| **Hero** | one human-shaped figure, whole body, A-pose or T-pose, arms clear of the body, barefoot, in plain tight underwear, short or tied hair | clothes sit on top of other clothes, arms stick to the coat |
| | rigged by Meshy, GLB, with skin | the program refuses the file and says so |
| **Garment** | **one garment per model**, empty, no person, no mannequin, complete at the back | parts in the wrong place, holes |
| | 5,000 to 15,000 triangles | slow, or too coarse to bend |
| **Trousers** | without shoes | shoes cannot be swapped |
| **Boots, gloves** | one pair in one model | the program mirrors a single one |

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

`Upper` shirts, jackets, coats, armour, dresses · `Lower` trousers, skirts, shorts · `Feet` shoes, boots, sandals · `Hands` gloves, gauntlets. Names become labels in the game: `Upper_Red_Coat` is shown as "Red Coat".

Start small: **one hero and two garments**, then build. Generate the rest when the first ones look right.

## 3. Build

```bash
onecoat build my_game
```

It takes about half a minute for a few models and 2 to 3 minutes for 8 heroes with 16 garments. Unchanged models are remembered, so later builds are faster. The program prints one line per hero and `finished: ok`. A model it cannot use is named together with the reason, everything else is still built.

Results: `my_game/game` (the Godot project) and `my_game/report/report.html` (for people) plus `report.json` (for you).

## 4. Check

1. Read `report/report.json`: `summary`, `not_used`, then `to_do`. Every entry in `to_do` has the garment, the worst hero, a picture and a command to try first.
2. **Look at every picture** `report/pictures/<Hero>__outfits.jpg`, then at the pictures named in `to_do`. Each row shows front, back, moving and one more moment.
3. Look for what numbers do not see: sleeve or trouser length, a garment turned back to front or upside down, one that is much too big or small, a missing piece, wrong colours.
4. Check that Godot reads everything, and take pictures in the real game:

```bash
onecoat play my_game --check
onecoat look my_game --hero Mia --wear Upper_Red_Coat,Lower_Jeans --anim running --time 0.3 --angle 30 -o look.png
```

**What the colours mean** (part of the visible character that is wrong while it moves): green below 0.3 %, yellow below 1 %, red above. Yellow is often invisible in the game: look at the picture before you change anything.

## 5. Adjust

Change one garment at a time, build, compare the numbers and the pictures. Keep a change only if it is better.

```bash
onecoat adjust my_game Upper_Red_Coat --looser 5 --build
onecoat adjust my_game Upper_Red_Coat --reset --build
```

| You see | Try first | Then |
|---|---|---|
| Skin or a shirt comes through | `--looser 5` | `--size 1.04` |
| Skin comes through gloves or boots | `--size 1.06` | `--replace` |
| Trousers come through a coat | coat `--looser 8` | trousers `--looser -3` |
| Trousers come through boots | boots `--size 1.05` | |
| Garment too big, stands off | `--looser -4` | `--size 0.95` |
| Sits too low, too high, too far forward | `--up 15`, `--up -15`, `--forward -10` (millimetres) | |
| Worn back to front or sideways | `--turn 180`, `--turn 90`, `--turn -90` (degrees) | |
| You look into the hollow body | `--looser -3` | generate the garment again |
| Sleeves or trouser legs were shortened or stretched on purpose of the design | `--keep-length` | |
| A closed end was cut open that should stay closed | `--keep-closed` | |
| A deliberate gap (cut-out, torn shirt) was filled with cloth | `--no-patch` | |
| The hand should stay visible in a fingerless glove | `--no-replace` | |

[references/flaws.md](references/flaws.md) explains each case, and when it is better to **generate the model again** than to adjust. Two failed tries are enough: a bad model stays bad.

## 6. Hand over

```bash
onecoat play my_game
```

Tell the person in plain words: how many heroes and garments work, what is still yellow or red and where to see it, what you changed, and how many credits were used. Then show them:

- **Dressing room:** pick a hero, click clothes, drag to turn, Enter to run around.
- **New clothes later:** put the GLB into `clothes/`, run `onecoat build` again, or press **Fit all clothes** in the OneCoat panel of the Godot editor.
- **Their own game:** [references/godot.md](references/godot.md).

## Beta: hats, hair, backpacks, belts

`Head_`, `Back_` and `Waist_` items are accepted, but they are **not fitted**: they become stiff parts on one bone and usually need `--size`, `--up` and `--forward` by hand. They are marked "beta" in the report and are not checked for clipping. Do not promise anything about them, and do not spend credits on them unless the person asks for it.

## What this cannot do

- Heroes that are not human-shaped, or whose arms are glued to the body.
- Cloth that swings by itself. Clothes bend with the skeleton, so long dresses and capes move stiffly.
- Two garments of the same kind on top of each other (shirt and jacket are both `Upper`).
- Perfect results every time. Wide, stiff or very thick garments clip most.
