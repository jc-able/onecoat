# Making the models with Meshy

Meshy changes quickly. The commands and prompts here were tried with new models in December 2026 (command line tool 1.2). If a name or option is refused, ask the tool itself (`meshy <command> --help`) or look at `https://docs.meshy.ai`, do not guess.

**What one round looks like** (two heroes and two garments, all four models at the same time):

| Step | Time | Credits |
|---|---|---|
| four models with textures | 1.5 minutes | 90 |
| look at every download | seconds | 0 |
| two skeletons with walking and running, two idle animations | half a minute | 16 |
| `onecoat build`, first time | 1 to 1.5 minutes | 0 |

## Which way

| The person has | Use |
|---|---|
| a terminal | Meshy's command line tool, with the commands below |
| [Meshy's own agent skill or MCP server](https://github.com/meshy-dev/meshy-3d-agent) | its tools, with the settings below |
| only a browser | the website: they generate, rig and download **GLB**, you say exactly what to choose |

### The command line tool

**First run `meshy --version`.** Everything below is for version 1. If the tool is missing or says 0.x, ask the person and install the new one with `npm install -g meshy-cli@1` (a login made with the old one stays valid). The commands below do not work in 0.x.

Sign in with `meshy auth login`: it prints a link and a code, the person approves them in the browser. Never ask for their password or key in the chat, and never write a key into a file of the project. Meshy's API, and with it this tool, needs a **Pro plan or higher** (December 2026).

- `meshy balance get` shows the credits that are left.
- `--dry-run` at the end of any `create` shows what would be sent, sends nothing and costs nothing. Try every new command with it first.
- `meshy schema text-to-3d create` lists all settings with their meaning.

### What it costs

| Step | Credits (December 2026) |
|---|---|
| one textured model, from text or from a picture | 30, with `--ai-model meshy-t2.5` 15 |
| skeleton (walking and running are included) | 5 |
| each further animation | 3 |
| new colours for a finished model | 10 |

So one hero with an idle animation is 38, one garment 30 (15 with the cheaper model):

| | All standard | Cheaper model for the clothes |
|---|---|---|
| one hero, two garments (a good first test) | **98** | 68 |
| two heroes, two garments | **136** | 106 |

Add about a quarter for models that have to be made again. One yes from the person covers the list you showed them. Ask again before every repeat, unless they gave you a limit and you stay below it. A dry run does not show the price, and the report of an animation task may say 0 credits: trust `meshy balance get`.

**Which model?** `--ai-model meshy-t2.5` in place of `--should-remesh` costs half, all other options stay (full command under "Clothes"). What we saw with one to five models of each kind:

| | Standard (30) | `meshy-t2.5` (15) |
|---|---|---|
| Heroes | kept to the description, plain sports outfit included: **use this** | right body, but it made up its own shirt and trousers, and these stay on the hero forever |
| Clothes | closest to the description | clean shapes that fit well, but it takes liberties: a hip-length coat became ankle-long, with a hood |

### Task numbers, waiting, failures

- Every `create` prints the **id of its task**. Write it down with the name of the piece: the skeleton needs the id of the model, the animation needs the id of the skeleton.
- `--wait` stops waiting after 10 minutes, but **the task goes on**. Never send it again, or the person pays twice: `meshy tasks wait <id> -o <same place>` picks it up.
- If a task failed, read the reason with `meshy tasks get <id>`, tell the person, and ask before you pay again.
- **Download at once.** The links stop working after about three days.

## One style for all

Write one sentence about the style and put it at the end of **every** prompt, for heroes and clothes, so they look like one game. Example: *"stylized low-poly game asset, hand-painted textures, muted natural colours, even light, no shadows"*.

## Heroes

Prompt:

> Full body game character, **[a slim adult forest ranger with a short brown ponytail]**, standing in an A-pose, arms straight and clearly away from the body, legs slightly apart, barefoot, empty hands, wearing a plain skin-tight grey sports outfit with a short-sleeved top and knee-length leggings, no folds, no belt, no jewellery, no accessories, **[style]**

- **A plain, tight sports outfit, because** everything a hero is made with stays on them forever, below the clothes. Keep it for every hero, never make them without clothes or in underwear.
- **Hair short or tied, and no long beard, because** both go through every collar as soon as the head moves.
- **Different body types** make the point of a wardrobe: slim, heavy, muscular, tall, short, old. Change only that part of the prompt.
- **Triangles:** about 30,000 is right. Meshy gives a skeleton only to models with at most 380,000 triangles, therefore `--should-remesh`. More than 45,000 are simplified to 35,000 by `onecoat`, because every hero is loaded in the game.

```bash
meshy text-to-3d create --prompt "..." --pose-mode a-pose --texture-model meshy-7 --should-remesh --target-polycount 30000 --target-formats glb --wait -o work/Mia/
onecoat look --model work/Mia/model.glb -o work/Mia.png
meshy rigging create --input-task-id <id of the model> --height-meters 1.7 --wait
meshy download <id of the skeleton> --all -o my_game/heroes/Mia/
```

- **Look at the picture before you pay for the skeleton.** The hero must look to the front, stand in an A-pose or T-pose and be alone in the model. The sports outfit must be plain and complete: a bare belly or a painted belt stays visible whenever that spot is not covered. If only the colours are wrong, see "Right shape, wrong colours".
- `--texture-model` must be there, otherwise Meshy refuses the task.
- `--all` also saves the walking and the running animation. It brings FBX and skeleton-only files too, they do no harm.
- `--height-meters` is the height in the game. Only if you write a height into `onecoat.json`, that one counts.
- If Meshy answers `model_not_riggable`, it gives the credits back: make the hero again with the arms further away from the body.
- `--include-fingers` adds finger bones. Leave it off for mitten hands, or the skeleton fails. The clothes work with and without fingers.

### Animations

`walking` and `running` come with the skeleton. **For standing there are two ways:** without an idle animation the program makes a calm stand by itself, arms lowered and slow breathing. It is free and good for a first test. An idle from Meshy looks more alive and costs 3 credits per hero. Look up its number, then create it with the **id of the skeleton**:

```bash
meshy animations library list --search idle
meshy animations create --rig-task-id <id of the skeleton> --action-id 243 --wait -o my_game/heroes/Mia/idle/
```

**Number 0 is a fighter's stance.** Calm ways to stand are 243, 244, 249 and 252, and 251 for a strong hero. The list shows a small moving picture for every number (`preview_url`): look at it before you pay, and try a new number on one hero first. Several at once in one file: `--action-ids 243,11` (3 credits each). Use a new subfolder for each download, because the file names repeat.

Every hero needs their own rig and their own animation files. Give all heroes the same animations, then the buttons in the game match.

## Clothes

Meshy does not know that a garment will be worn. The prompt has to say that it is empty and alone:

| Kind | Prompt |
|---|---|
| Upper | One single **[red winter coat with a fur collar, hip-length]**. One garment alone in the centre, seen from the front, hollow as if worn by an invisible person, sleeves hanging down slightly away from the sides, open at the neck, the cuffs and the bottom, **[style]** |
| Lower | One single pair of **[blue canvas trousers with side laces]**. One garment alone in the centre, seen from the front, hollow as if worn by an invisible person, legs slightly apart, both trouser legs end in open empty cuffs with nothing inside or below them, **[style]** |
| Feet | One pair of **[fur-lined leather boots]**, left and right next to each other, standing on the ground, toes to the front, empty, no legs, no person, **[style]** |
| Hands | One pair of **[brown leather gloves]**, left and right next to each other, each with four fingers and one thumb, fingers slightly apart, empty, no arms, no person, **[style]** |

To try out a prompt for a few credits, make only the shape: `--ai-model meshy-t2.5 --should-texture=false` costs 5 and takes a minute. `onecoat look --model` shows it in grey.

**What Meshy likes to do anyway, and what happens then:**

- **The same garment twice, side by side.** Do not write "front and back" into a prompt: Meshy then draws both. The program puts on the left one and asks in the report, `--piece 2` takes the other. It fits, but each one has only half of the detail.
- **Trousers with feet or shoes in them**, even if the prompt forbids it. The program takes them off at the cuff and says so.
- **Gloves with the fingers pointing up.** The program turns them. If the thumbs end up on the outside: `--swap`.

**From pictures** the result is easier to control: make or draw one clean picture per garment (front view, plain background, nothing else in it) and use image-to-3d. Never put a whole sheet with several items into one model.

```bash
meshy text-to-3d create --prompt "..." --texture-model meshy-7 --should-remesh --target-polycount 10000 --target-formats glb --wait -o my_game/clothes/Upper_Red_Coat.glb
meshy image-to-3d create --image-url ./coat.png --texture-model meshy-7 --should-remesh --target-polycount 10000 --target-formats glb --wait -o my_game/clothes/Upper_Red_Coat.glb
onecoat look --model my_game/clothes/Upper_Red_Coat.glb -o work/Upper_Red_Coat.png
```

The same with the cheaper model:

```bash
meshy text-to-3d create --prompt "..." --ai-model meshy-t2.5 --texture-model meshy-7 --target-polycount 10000 --target-formats glb --wait -o my_game/clothes/Upper_Red_Coat.glb
```

Several `create` commands can run at the same time.

Clothes are **not** rigged in Meshy. The program gives them the skeleton of every hero, and simplifies garments with more than 16,000 triangles to 12,000.

What works well: close-fitting to medium-wide clothes, armour made of plates, coats to the knee, short skirts, belts and pouches that are part of the garment. What works less well: long wide dresses, capes, very thick fur, big shoulder pads, straps that hang loose.

## Right shape, wrong colours

A shirt with a bare patch, the wrong red, blurry cloth: new colours cost 10 credits, a new model 30. The shape stays as it is. (We checked this command with a dry run, but have not paid for one yet.)

```bash
meshy retexture create --input-task-id <id of the model> --texture-model meshy-7 --texture-prompt "bald old man with a grey beard, plain grey sports outfit, short-sleeved top that covers the belly, knee-length leggings, [style]" --target-formats glb --wait -o work/Otto_new/
```

Describe the **whole** model, not only the spot that is wrong. Heroes need their new colours **before** the skeleton, which then gets the id of the new task. For a garment replace the file in `clothes/` and build again.
