<img src=".claude-plugin/icon.png" width="110" align="right" alt="">

# OneCoat

**Any Meshy outfit on any Meshy hero, in Godot.**

![One picture of a Trojan warrior, every piece of his armour alone, and the same armour on four very different bodies in Godot](docs/heroes.jpg)

**[Watch the video](https://www.youtube.com/watch?v=P7u4geCwoBQ)** (6 minutes): how OneCoat was made and how it works.

You make heroes and clothes with [Meshy](https://www.meshy.ai). OneCoat makes every garment fit every hero and gives you a Godot project with a dressing room and a place to run around. No sewing, no Blender, no weight painting.

1. **Meshy** makes the models, the skeletons and the animations.
2. You drop the files into two folders.
3. **One command** does the rest: `onecoat build my_game`

It comes with a **skill for AI agents** (Claude Code, Codex, Cursor and others), so you can also just say what you want and let your agent do all of it.

## What you need

- A **Meshy account with credits**. Meshy is needed to make the models. A hero with skeleton and one animation costs 38 credits, a garment 15 to 39 (December 2026). An agent or the command line needs a Pro plan or higher.
- **[uv](https://docs.astral.sh/uv/)**, a small tool that installs Python programs, and **git**.
- **[Godot](https://godotengine.org) 4.4** or newer, to play. If `onecoat doctor` does not find it, set the variable `GODOT` to the program file.
- A computer with a Mac (Apple chip), Windows or Linux (64-bit). So far it was only tested on a Mac, with Godot 4.6.

## With an AI agent

In Claude Code:

```
/plugin marketplace add jc-able/onecoat
/plugin install onecoat@onecoat
```

In other agents: `npx skills add jc-able/onecoat`

Then say, for example:

> Make me a wardrobe for a game about sky pirates: two heroes with different bodies, two coats, two trousers, one pair of boots. Tell me the Meshy credits before you start.

Or start from one picture:

> Draw an armoured Trojan warrior in Meshy, take his armour apart, make every piece a 3D model and fit it to three people with very different bodies.

The agent asks before it spends credits, builds, looks at the pictures and fixes what does not fit yet.

## By hand

```bash
uv tool install --python 3.12 git+https://github.com/jc-able/onecoat
```

```bash
onecoat new my_game
```

Put your files into the new folder. The first word of a garment says where it is worn:

```
my_game/heroes/Mia/              the rigged GLB of Mia and her animation GLBs
my_game/clothes/Upper_Red_Coat.glb
my_game/clothes/Lower_Jeans.glb
my_game/clothes/Feet_Boots.glb
my_game/clothes/Hands_Gloves.glb
```

```bash
onecoat build my_game
```

```bash
onecoat play my_game
```

How to generate models that fit well, one by one or as a whole outfit from a single picture: [prompts and settings for Meshy](skills/onecoat/references/meshy.md).

## What you get

- **`my_game/game`**, a Godot project: a dressing room with turntable, a playground, every garment fitted to every hero, all animations working with all clothes. A panel in the Godot editor fits new clothes with one click.

![The dressing room with a hero in the Trojan armour](docs/dressing_room.jpg)

- **`my_game/report/report.html`**, pictures of every garment on every hero in motion, with green, yellow and red marks and the command to try when something is not right.

![The report for the Trojan armour on four heroes](docs/report.jpg)

Everything runs on your own computer. OneCoat uploads nothing.

## Something does not fit?

```bash
onecoat adjust my_game Upper_Red_Coat --looser 5 --build
```

`--size`, `--up`, `--forward`, `--turn`, `--looser` and a few switches cover most cases. [All flaws and what helps](skills/onecoat/references/flaws.md).

## How well does it work?

Tested with the clothes and heroes of a real project, straight from Meshy and without any manual work: 8 heroes from slim to heavy, 16 garments, 128 fits.

| | Green | Yellow | Red |
|---|---|---|---|
| Every garment on every hero | **128 of 128** | 0 | 0 |
| Two garments together (coat over trousers, trousers in boots ...) | **368 of 368** | 0 | 0 |

Green means that less than 0.3 % of the visible character is wrong while it walks and runs and that the cloth is not torn or crumpled, yellow less than 1 %. The build took three to four minutes on a Mac mini with M4 and 16 GB. The same clothes also fitted a child of 1.05 m, a giant of 2.38 m, a dwarf and heroes in T-pose (30 of 30 green, two garments together 35 of 35); these were altered versions of the same heroes.

**Brand-new models, made only with the prompts of the skill:** two heroes, a raincoat and trousers took 106 credits and a good three minutes of waiting, from the first prompt to the game in Godot. Meshy drew the coat twice and put shoes on the trousers, the program sorted out both. All fits were green.

**A whole outfit from one picture:** Meshy drew a Trojan warrior and took his armour apart, OneCoat fitted it to him and to three new bodies, from short and very heavy (1.58 m) to very tall and thin (1.96 m). Cuirass, skirt, bracers and greaves: 16 of 16 green, cuirass and skirt together 4 of 4. The first try was much worse. It showed that the program did not know bracers and that heavy heroes put their hands through the skirt, and it learned both.

**Green does not mean pretty.** Whether a garment also looks right, you see in the pictures of the report, so have a look at them.

**It is not magic.** Wide dresses, capes, thick fur and stiff big armour clip more than close-fitting clothes. Clothes bend with the skeleton, they do not swing by themselves. Heroes must be human-shaped, with the arms away from the body. A bad model stays bad: then generate it again.

**Beta:** helmets, hats, hair, backpacks and belts (`Head_`, `Back_`, `Waist_`) are accepted, but they are stiff parts on one bone and not checked. Things for the head are put on in the right size, expect to move the others by hand.

## How it works

1. **One mannequin for everything.** The program has a neutral body with a net of points. It has 7,044 points, and point number 1440 is always the left elbow.
2. **Every hero gets the same net.** It is pulled over the hero like a stocking, guided by the skeleton from Meshy.
3. **Every garment is put on the mannequin.** Tops and trousers that look to the side are turned to the front. Then the program tries many sizes, positions and arm angles until the garment sits best and lays the arms into the sleeves, even when these are bent. At the end it cuts open the neck, sleeves and legs, because Meshy often closes them, and takes off feet and shoes that Meshy put into trousers.
4. **The net carries the garment to every hero**, gives it the hero's own skeleton and pushes it just above the skin.
5. **What is covered is left out.** Skin that nobody sees cannot poke through. Trousers are tucked into boots and drawn in below a coat, sleeves are tucked into gloves, and all of it comes out again when the outer garment is taken off. Arms swing out a little where a wide body or a wide skirt is in their way.
6. **Then it is tested.** The program looks at the walking and running hero from twelve sides, counts every spot where something comes through, repairs what it can and reports the rest.

## Commands

| | |
|---|---|
| `onecoat doctor` | is everything installed? |
| `onecoat new my_game` | make a project folder |
| `onecoat build my_game` | fit everything, write the game and the report |
| `onecoat play my_game` | open the game (`--editor` opens the Godot editor) |
| `onecoat adjust my_game <garment> ...` | change how one garment sits |
| `onecoat look my_game --hero all --wear Upper_Red_Coat --close --angle all` | see a garment on every hero from four sides, in one picture |
| `onecoat look --model coat.glb` | see a downloaded model from four sides |

Use the clothes in your own Godot game: [references/godot.md](skills/onecoat/references/godot.md).

## Licence

The program and the skill are under the [MIT licence](LICENSE). Your models are yours; see Meshy's terms for what you may do with them. OneCoat is an independent project and not made by Meshy or Godot.
