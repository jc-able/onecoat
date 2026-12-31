# Making the models with Meshy

Meshy changes quickly. Everything here was read in December 2026. If a name or option is refused, ask the tool itself (`meshy <command> --help`) or look at `https://docs.meshy.ai`, do not guess.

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

A first test with one hero, two garments and an idle animation: 30 + 5 + 3 + 60 = **98 credits**. Add about a quarter for models that have to be made again. One yes from the person covers the list you showed them. Ask again before every repeat.

`meshy-t2.5` is the model Meshy recommends for game characters that get a skeleton. It costs half and keeps to the number of triangles you ask for: write `--ai-model meshy-t2.5` in place of `--should-remesh` in the commands below. OneCoat was tested with standard models only, so try it with one piece first.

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
- **Hair short or tied, because** long hair goes through every collar.
- **Different body types** make the point of a wardrobe: slim, heavy, muscular, tall, short, old. Change only that part of the prompt.
- **Triangles:** about 30,000 is right. Meshy gives a skeleton only to models with at most 380,000 triangles, therefore `--should-remesh`. More than 45,000 are simplified to 35,000 by `onecoat`, because every hero is loaded in the game.

```bash
meshy text-to-3d create --prompt "..." --pose-mode a-pose --texture-model meshy-7 --should-remesh --target-polycount 30000 --target-formats glb --wait -o work/Mia/
onecoat look --model work/Mia/model.glb -o work/Mia.png
meshy rigging create --input-task-id <id of the model> --height-meters 1.7 --wait
meshy download <id of the skeleton> --all -o my_game/heroes/Mia/
```

- **Look at the picture before you pay for the skeleton.** The hero must look to the front, stand in an A-pose or T-pose and be alone in the model.
- `--texture-model` must be there, otherwise Meshy refuses the task.
- `--all` also saves the walking and the running animation. It brings FBX and skeleton-only files too, they do no harm.
- `--height-meters` is the height in the game. Only if you write a height into `onecoat.json`, that one counts.
- If Meshy answers `model_not_riggable`, it gives the credits back: make the hero again with the arms further away from the body.
- `--include-fingers` adds finger bones. Leave it off for mitten hands, or the skeleton fails. The clothes work with and without fingers.

### Animations

`walking` and `running` come with the skeleton. Always add an idle, otherwise the hero stands completely still in the dressing room. Look up the number of the animation (idle is usually 0), then create it with the **id of the skeleton**:

```bash
meshy animations library list --search idle
meshy animations create --rig-task-id <id of the skeleton> --action-id 0 --wait -o my_game/heroes/Mia/idle/
```

Several at once in one file: `--action-ids 0,11` (3 credits each). Use a new subfolder for each download, because the file names repeat.

Every hero needs their own rig and their own animation files. Give all heroes the same animations, then the buttons in the game match.

## Clothes

Meshy does not know that a garment will be worn. The prompt has to say that it is empty, alone and complete:

| Kind | Prompt |
|---|---|
| Upper | A single **[red winter coat with a fur collar]**, one garment only, empty and hollow as if worn by an invisible person, sleeves hanging down slightly away from the sides, complete front and back, no person, no mannequin, no hanger, no trousers, **[style]** |
| Lower | A single pair of **[blue canvas trousers with side laces]**, one garment only, empty, standing upright with the legs slightly apart, complete front and back, no shoes, no person, no mannequin, **[style]** |
| Feet | One pair of **[fur-lined leather boots]**, left and right next to each other, standing on the ground, toes to the front, empty, no legs, no person, **[style]** |
| Hands | One pair of **[brown leather gloves]**, left and right next to each other, each with four fingers and one thumb, fingers slightly apart, empty, no arms, no person, **[style]** |

These sentences are starting points. To try out a prompt for a few credits, make only the shape: `--ai-model meshy-t2.5 --should-texture=false` costs 5.

**From pictures** the result is easier to control: make or draw one clean picture per garment (front view, plain background, nothing else in it) and use image-to-3d. Never put a whole sheet with several items into one model.

```bash
meshy text-to-3d create --prompt "..." --texture-model meshy-7 --should-remesh --target-polycount 10000 --target-formats glb --wait -o my_game/clothes/Upper_Red_Coat.glb
meshy image-to-3d create --image-url ./coat.png --texture-model meshy-7 --should-remesh --target-polycount 10000 --target-formats glb --wait -o my_game/clothes/Upper_Red_Coat.glb
onecoat look --model my_game/clothes/Upper_Red_Coat.glb -o work/Upper_Red_Coat.png
```

Clothes are **not** rigged in Meshy. The program gives them the skeleton of every hero, and simplifies garments with more than 16,000 triangles to 12,000.

What works well: close-fitting to medium-wide clothes, armour made of plates, coats to the knee, short skirts, belts and pouches that are part of the garment. What works less well: long wide dresses, capes, very thick fur, big shoulder pads, straps that hang loose.
