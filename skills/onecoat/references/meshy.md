# Making the models with Meshy

Meshy changes quickly. Everything here was read in December 2026. If a name or option is refused, ask the tool itself (`meshy <command> --help`) or look at `https://docs.meshy.ai`, do not guess.

## Which way

| The person has | Use |
|---|---|
| Meshy's command line tool | the commands below |
| [Meshy's own agent skill or MCP server](https://github.com/meshy-dev/meshy-3d-agent) | its tools, with the settings below |
| only a browser | the website: they generate, rig and download **GLB**, you say exactly what to choose |

Install the command line tool with `npm install -g meshy-cli@1`, sign in with `meshy auth login`. The person signs in themself. Never ask for their password or key in the chat, and never write a key into a file of the project.

Say the price before you start: `meshy make "..." --dry-run` prints an estimate, and `meshy balance` (version 1: `meshy balance get`) shows what is left.

| Step | Credits |
|---|---|
| one textured model, from text or from a picture | about 30 |
| skeleton (walking and running are included) | 5 |
| each further animation | 3 |

A first test with one hero, two garments and an idle animation: 30 + 5 + 3 + 60 = **about 98 credits**.

## One style for all

Write one sentence about the style and put it at the end of **every** prompt, for heroes and clothes, so they look like one game. Example: *"stylized low-poly game asset, hand-painted textures, muted natural colours, even light, no shadows"*.

## Heroes

Prompt:

> Full body game character, **[a slim young forest ranger with a short brown ponytail]**, standing in an A-pose, arms straight and clearly away from the body, legs slightly apart, barefoot, empty hands, wearing only plain tight grey underwear, no jewellery, no accessories, **[style]**

- **Underwear, because** everything a hero is made with stays on them forever, below the clothes.
- **Hair short or tied, because** long hair goes through every collar.
- **Different body types** make the point of a wardrobe: slim, heavy, muscular, tall, child. Change only that part of the prompt.
- Settings: `pose_mode` `a-pose`, remeshing on with a target of about 30,000 triangles. A model may have at most 380,000 triangles to be rigged. More than 45,000 are simplified to 35,000 by `onecoat`, because every hero is loaded in the game.

Command line, version 1:

```bash
meshy text-to-3d create --prompt "..." --pose-mode a-pose --should-remesh --target-polycount 30000 --wait -o work/Mia/
meshy rigging create --input-task-id <id of the finished model> --height-meters 1.7 --wait -o my_game/heroes/Mia/
```

In older versions (0.x) `text-to-3d create` first makes a grey preview (`--mode preview --prompt ...`) and then the colours (`--mode refine --preview-task-id ...`), it waits by itself, and `rigging create ... --all-assets` saves the walking and running animations as well.

- The hero must look to the front, stand in an A-pose or T-pose and be alone in the model. If Meshy answers `model_not_riggable`, it gives the credits back: make the hero again with the arms further away from the body.
- `include_fingers` adds finger bones. Leave it off for mitten hands, or the skeleton fails. The clothes work with and without fingers.
- **Download at once.** The links stop working after about three days.

### Animations

`walking` and `running` come with the skeleton. Always add an idle, otherwise the hero stands completely still in the dressing room. Search first, then create several at once from the **id of the rigging task**:

```bash
meshy animations library list --search idle                                   # version 1
meshy animations create --rig-task-id <rigging id> --action-id 0 --wait -o my_game/heroes/Mia/idle/
```

Version 0.x: `meshy animation-catalog list --search idle` and `meshy animate create --rig-task-id <id> --action-ids 0,11 -o my_game/heroes/Mia/moves/`. Action 0 is "Idle". Use a new subfolder for each download, because the file names repeat.

Every hero needs their own rig and their own animation files. Give all heroes the same animations, then the buttons in the game match.

## Clothes

Meshy does not know that a garment will be worn. The prompt has to say that it is empty, alone and complete:

| Kind | Prompt |
|---|---|
| Upper | A single **[red winter coat with a fur collar]**, one garment only, empty and hollow as if worn by an invisible person, sleeves hanging down slightly away from the sides, complete front and back, no person, no mannequin, no hanger, no trousers, **[style]** |
| Lower | A single pair of **[blue canvas trousers with side laces]**, one garment only, empty, standing upright with the legs slightly apart, complete front and back, no shoes, no person, no mannequin, **[style]** |
| Feet | One pair of **[fur-lined leather boots]**, left and right next to each other, standing on the ground, toes to the front, empty, no legs, no person, **[style]** |
| Hands | One pair of **[brown leather gloves]**, left and right next to each other, each with four fingers and one thumb, fingers slightly apart, empty, no arms, no person, **[style]** |

These sentences are starting points. Look at the preview before you pay for colours or a second try.

**From pictures** the result is easier to control: make or draw one clean picture per garment (front view, plain background, nothing else in it) and use image-to-3d. Never put a whole sheet with several items into one model.

```bash
meshy text-to-3d create --prompt "..." --should-remesh --target-polycount 10000 --wait -o my_game/clothes/Upper_Red_Coat.glb
meshy image-to-3d create --image-url ./coat.png --should-remesh --target-polycount 10000 --wait -o my_game/clothes/Upper_Red_Coat.glb
```

Clothes are **not** rigged in Meshy. The program gives them the skeleton of every hero, and simplifies garments with more than 16,000 triangles to 12,000.

What works well: close-fitting to medium-wide clothes, armour made of plates, coats to the knee, short skirts, belts and pouches that are part of the garment. What works less well: long wide dresses, capes, very thick fur, big shoulder pads, straps that hang loose.
