# Making the models with Meshy

Meshy changes quickly. The commands and prompts here were tried with new models in December 2026 (command line tool 1.2). If a name or option is refused, ask the tool itself (`meshy <command> --help`) or look at `https://docs.meshy.ai`, do not guess.

**What one round looks like** (two heroes and two garments, all four models at the same time):

| Step | Time | Credits |
|---|---|---|
| four models with textures | 1.5 minutes | 90 |
| look at every download | seconds | 0 |
| two skeletons with walking and running, two idle animations | half a minute | 16 |
| `onecoat build`, first time | 1 to 1.5 minutes | 0 |

**Two ways to the clothes, both end in the same folder:**

- **Every garment from its own text** ("Clothes"): 30 credits each, good for single pieces.
- **A whole outfit from one picture** (its own section below): 39 credits for each piece, and everything matches. Take this one for a complete costume, or when the person has a picture of a dressed character.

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
| a picture, or one piece taken out of a picture (front, side and back) | 9 |

So one hero with an idle animation is 38, one garment 30 (15 with the cheaper model):

| | All standard | Cheaper model for the clothes |
|---|---|---|
| one hero, two garments (a good first test) | **98** | 68 |
| two heroes, two garments | **136** | 106 |

Add about a quarter for models that have to be made again. If the limit is too tight for that, leave out the idle animations first (the program makes a calm stand for free), then a body, but never the look at a picture or a download. One yes from the person covers the list you showed them. Ask again before every repeat, unless they gave you a limit and you stay below it. A dry run does not show the price, and the report of an animation task may say 0 credits: trust `meshy balance get`.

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

- **Look at the picture before you pay for the skeleton.** Is it the person you asked for? The hero must look to the front, stand in an A-pose or T-pose and be alone in the model. The sports outfit must be plain and complete: a bare belly or a painted belt stays visible whenever that spot is not covered. If only the colours are wrong, see "Right shape, wrong colours".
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

Bracers and arm guards belong to `Hands`, greaves and shin guards to `Feet`, together with the shoe below them. Call them that (`Hands_Bracers.glb`, `Feet_Greaves.glb`): the name tells the program that they sit on the forearm and on the shin. Their prompts are in the next section.

To try out a prompt for a few credits, make only the shape: `--ai-model meshy-t2.5 --should-texture=false` costs 5 and takes a minute. `onecoat look --model` shows it in grey.

**What Meshy likes to do anyway, and what happens then:**

- **The same garment twice, side by side.** Do not write "front and back" into a prompt: Meshy then draws both. The program puts on the left one and asks in the report, `--piece 2` takes the other. It fits, but each one has only half of the detail.
- **Trousers with feet or shoes in them**, even if the prompt forbids it. The program takes them off at the cuff and says so.
- **Gloves with the fingers pointing up.** The program turns them. If the thumbs end up on the outside: `--swap`.

**From pictures** the result is easier to control: one clean picture per garment (front view, plain background, nothing else in it) and image-to-3d. Never put a whole sheet with several items into one model. How to get such pictures out of one dressed character: next section.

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

What works well: close-fitting to medium-wide clothes, armour made of plates, bracers and greaves, coats to the knee, short skirts, belts and pouches that are part of the garment. What works less well: long wide dresses, capes, very thick fur, big shoulder pads, straps that hang loose.

## A whole outfit from one picture

For a complete costume (a Trojan warrior, a knight, a diver) and for everybody who has a picture of a dressed character. Meshy takes the pieces out of that one picture, so metal, leather and colours belong together. In our test the armour of one warrior fitted four very different bodies: a trained man, a short heavy woman, a very tall thin man and a huge strong one.

| Step | Time | Credits |
|---|---|---|
| the dressed character as a picture | half a minute | 9 |
| every piece alone, from the front, the side and the back | half a minute, all at once | 9 each |
| every piece as a 3D model | 1 to 2 minutes, all at once | 30 each |

A costume of four pieces is 165 credits with its first picture, a costume of two 87. Add 9 for each picture that has to be made again. The heroes come on top: 44 for the one under the costume (picture 9, model 30, skeleton 5), 35 for every other body. Four pieces, their hero and two other bodies are 165 + 44 + 70 = **279**.

**1. The dressed character.** Name every piece with its material and colour, and say what must not be there:

```bash
meshy text-to-image create --ai-model nano-banana-pro --pose-mode a-pose --generate-multi-view --prompt "Full body picture of an armored Trojan warrior, an adult man with an athletic build, standing in an A-pose, facing the camera, arms straight and clearly away from the body, legs slightly apart. He wears a bronze muscle cuirass over a dark red tunic, a knee-length skirt of brown leather strips with bronze studs, bronze bracers on both forearms, bronze greaves on both shins and brown leather sandals. No cape, no weapons, no shield, empty hands, [style]" --wait -o work/warrior/
```

The person has their own picture? Leave this step out, and write `--reference-image-urls ./their_picture.png` in step 3 in place of `--input-task-id ...`. Up to five pictures of the same character are possible.

**2. Sort it into the four places.** A hero wears one garment in each place, so everything that is worn in the same place becomes **one** piece: the cuirass with the tunic below it (`Upper`), the skirt (`Lower`), the bracers (`Hands`), the greaves with the sandals (`Feet`). A helmet is beta: only if the person wants it. If the character wears one in the picture although nobody asked for it, leave the picture as it is: you simply never take the helmet out, and the man in step 6 comes without it.

**3. A picture of every piece alone.** Say what to take, where it ends, that it is empty, and what has to go:

```bash
meshy image-to-image create --ai-model nano-banana-pro --input-task-id <id of the picture> --generate-multi-view --prompt "From this warrior take only [PIECE]. Show it alone as a product photo on an invisible mannequin, complete in the picture, seen straight from the front, from the side and from the back. Keep its design, colours and materials exactly as they are. Even light, no shadows, nothing else in the picture" --wait -o work/skirt/
```

| | What to write for `[PIECE]` |
|---|---|
| Upper | the bronze muscle cuirass together with the dark red tunic top under it, as one single empty garment that ends at the waist. It is hollow, with open and empty neck, armholes and waist. No person, no skin, no head, no arms, no skirt, no strips below the waist |
| Lower | the skirt: brown leather strips with bronze studs over the dark red cloth, with a narrow waistband at the top, as one single empty garment. It is hollow, open at the waist and at the hem. No person, no legs, no skin, no cuirass |
| Hands (bracers) | the two bronze bracers with their leather and buckles, as one pair, left and right next to each other with a gap between them. Both stand upright, the wide end near the elbow at the top, the narrow end at the wrist at the bottom. They are hollow like tubes, open and empty at both ends. No arms, no hands, no skin |
| Feet (greaves, open sandals) | ONE single piece: his left bronze greave with its straps together with the leather sandal below it. Just one, not two. It stands upright, as if an invisible leg wore it, hollow and open at the top. No leg, no foot, no toes, no skin |

Greaves with a plate over the knee work: the plate turns halfway with the knee, but it sticks out a little when the hero runs. If you do not want that, write "greaves that end just below the knee" in step 1 already.

**4. Look at every picture before you pay for the model.** A picture costs 9, a model 30, and what is wrong in the picture is wrong in the model. Is the piece alone, complete and empty? Is there a front, a side and a back? Two of our six pictures had to be made again:

- **Something is still on it** (the cuirass came with the skirt). Make the next picture from the wrong one, with *its* id: "Remove everything below the bronze rim at the waist: no strips, no cloth below the rim. Everything above the rim stays exactly as it is. Show it alone ..."
- **A view is missing** (the pair of greaves was never seen from the front). Ask for one single piece, as in the table. The program makes the other side as its mirror image.

**5. The 3D model.** The picture of the **front comes first**, then a side, then the back. Meshy numbers them differently every time (the front was `image_0`, `image_1` or `image_2` in our test), so look which one is which:

```bash
meshy multi-image-to-3d create --image-urls work/skirt/<front>.png --image-urls work/skirt/<side>.png --image-urls work/skirt/<back>.png --texture-model meshy-7 --should-remesh --target-polycount 12000 --target-formats glb --wait -o my_game/clothes/Lower_Strip_Skirt.glb
onecoat look --model my_game/clothes/Lower_Strip_Skirt.glb -o work/Lower_Strip_Skirt.png
```

**Metal looks painted, not shiny,** because these models come with colours only. `--enable-pbr` in step 5 also makes maps for metal, roughness and bumps, and the program takes such maps into the game. (We have not ordered them with this command yet: try it on one piece first and compare `meshy balance get` before and after.)

**6. The hero under the costume** comes out of the same picture (9 for the picture, 30 for the model, 5 for the skeleton). Describe beard and hair, a helmet may hide them:

> The same man with the same build, face, **[short dark beard and short dark hair]**, but without any armor: no helmet, no cuirass, no skirt, no bracers, no greaves, no sandals. He is barefoot and wears only a plain skin-tight grey sports outfit, a short-sleeved top and knee-length leggings, no folds, no belt. Full body, standing in an A-pose, arms straight and clearly away from the body, legs slightly apart, empty hands. Seen straight from the front, from the side and from the back, even light, no shadows

Then `multi-image-to-3d` with `--target-polycount 30000`, and the skeleton as under "Heroes". All other bodies come from text, as described there.

**A costume that leaves the arms or legs bare** shows the grey sports outfit there, because it belongs to the hero. Tell the person before you make the heroes. If they want bare arms, write "a sleeveless top and short sports shorts" for all heroes of this game in place of the short-sleeved top and the leggings. (We have not tried that one yet.)

## Right shape, wrong colours

A shirt with a bare patch, the wrong red, blurry cloth: new colours cost 10 credits, a new model 30. The shape stays as it is. (We checked this command with a dry run, but have not paid for one yet.)

```bash
meshy retexture create --input-task-id <id of the model> --texture-model meshy-7 --texture-prompt "bald old man with a grey beard, plain grey sports outfit, short-sleeved top that covers the belly, knee-length leggings, [style]" --target-formats glb --wait -o work/Otto_new/
```

Describe the **whole** model, not only the spot that is wrong. Heroes need their new colours **before** the skeleton, which then gets the id of the new task. For a garment replace the file in `clothes/` and build again.
