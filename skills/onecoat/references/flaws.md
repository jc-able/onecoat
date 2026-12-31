# Flaws: what they look like, what helps

Order of work: **look at the picture, change one thing, build, look again.** The build prints which numbers became better or worse, undo what did not help (`--reset`). Settings are written to `my_game/onecoat.json`, one entry per garment, and count for all heroes. A new value replaces the old one of the same option.

First question for every flaw: **is it in the downloaded model too?** See it from four sides with `onecoat look my_game --model Upper_Red_Coat -o download.png`. If the flaw is there, only a new model or a new texture helps. If not, the program made it, and one of the options below may help.

## Clipping

| Picture | Reason | What helps |
|---|---|---|
| spots of skin on a shirt or coat, mostly at the shoulder, chest or seat | the cloth lies very close and moves less than the skin | `--looser 5`, up to `10` |
| skin at the edge of gloves or boots | the hand or foot is bigger than the model | `--size 1.06`, then `--looser 4`. If the glove covers the whole hand, it already takes its place (`--replace` is only for gloves where the program did not see that) |
| you look through openings of a boot or glove into nothing | the foot inside was left out, because the boot covers it | `--no-replace`. With an open design a few spots stay: closed boots work best |
| trousers shine through a coat | the program draws them in below the coat, but the coat is narrower than the leg | coat `--looser 8`, or trousers `--looser -3` |
| trousers shine through boots, sleeves through gloves | the program tucks them in, but the boot is narrower than the leg | boots or gloves `--size 1.05` |
| shoes or feet at the lower end of trousers | Meshy adds them often. The program takes them off at the cuff and says so, but it did not see these | generate the trousers again, "both trouser legs end in open empty cuffs with nothing inside or below them" |
| arm or hand goes into a wide coat or a skirt while walking | Meshy's animations are the same for every body and know nothing about the clothes. The program already swings the arms out as far as this hero and these clothes need it | `--size 0.95`, or another animation with the arms further out |
| a skirt or a long coat is crumpled or cut by the thigh while running | cloth follows the bones, it does not swing | a shorter garment, or live with it |

## Fit

| Picture | What helps |
|---|---|
| far too big or too small, sits at the wrong height | the program misread the garment. `--size 0.9` / `1.1`, `--up`, `--forward`. In `onecoat.json` a size can also be three numbers: `"size": [1.0, 1.1, 1.0]` for width, depth, height |
| worn back to front | the model does not look to the front: `--turn 180`. Tops and trousers that look to the side are turned by the program, it says so in `to_do`, together with the command for the other direction |
| worn sideways | if you see its front at `--angle 90`: `--turn -90`. At `--angle 270`: `--turn 90` |
| upside down | generate it again |
| sleeves end at the wrist but were meant to be short of it (or longer) | `--keep-length` |
| the neck, a sleeve or a leg is still closed | generate it again with "empty and hollow, open at the neck and the sleeves" |
| something was cut open that should be closed (a mitten, a hood) | `--keep-closed` |
| only half of the model is worn, "holds 2 garments side by side" in the report | Meshy drew the same garment twice. `--piece 2` takes the other one. A new model with a single garment has more detail |
| thumbs on the outside, or left and right shoe changed places | `--swap` |
| the cloth is torn into pieces or crumpled like paper, the report says how much (`crumpled_percent`) | the program misunderstood the garment. Look at the download: is it one single empty garment, and does its name say the right slot? Correct the name or generate it again |
| bracers sit on the hands like crumpled gloves | the name does not say what they are. Call the file `Hands_Bracers.glb` |
| bracers show their back on the outside of the arm | `--turn 180`. Buckles and laces go to the inside of the arm by themselves |
| the knee plate of a greave stands out from a strongly bent leg | that is how stiff metal behaves. The program lets the plate turn halfway with the knee, if the word `Greaves` is in the name. `--up` does not help, it lifts the shoe off the ground too. New greaves that end just below the knee have nothing that can stick out |
| both shoes on one foot, or one huge shoe | the program read the pair as a single shoe. In the model, both must stand next to each other, toes to the front, without touching. Generate it again that way |
| a boot or glove exists only for one side | the program mirrors it. With letters or a left-right design, generate a pair |

## Holes and surfaces

| Picture | What helps |
|---|---|
| "open spot(s) in the cloth were closed" in the report, with the places | Meshy left a hole, the program filled it with cloth copied from an intact spot of the same garment. Fine if you do not notice it. If you see a lump, dark shards or a plain patch, or if the gap belongs to the design: `--no-patch`. It counts for all holes of the garment, so look at all four sides afterwards |
| plates, scales or thick cloth look crumpled, but not in the download | the program had to move them away from the skin, and stiff parts bend badly. `--size 1.05` gives them more room. If that does not help, it is a limit of the program, not of the model |
| a hole or a ragged edge at an opening, on **every** hero, that the download does not have | the program cuts lids off at the neck, the waist, the sleeves and the legs, and took too much. `--keep-closed` |
| crumpled or ragged at one spot on **only one** hero | the body there is very different from the others, and the program had to push the cloth away from it. `--looser 3`. If that does not help, it is a limit of the program: say so, a new model does not change it |
| one looks into the hollow body from below or from the side | `--looser -3`, else generate again |
| ragged edges at the neck or the hem | they come from the model. "clean straight hem" in the prompt helps |
| blurry or wrong colours | the texture of the model. New colours cost 10 credits, the shape stays: [meshy.md](meshy.md), "Right shape, wrong colours" |

## Heroes

| Message or picture | Reason |
|---|---|
| "no file with a skeleton" | the hero was not rigged, or was downloaded without skin. Rig it in Meshy, take the GLB |
| clothes sit fine, but the hero's own shirt shows | the hero was generated with loose or thick clothes on. Generate in the plain, tight sports outfit |
| the grey sports outfit shows between pieces of armour, at the arms and thighs | that is the hero, not a flaw of the clothes. For costumes with bare arms and legs generate the heroes with "a sleeveless top and short sports shorts" (not tried yet) |
| fingers or arms are pulled along by the coat | arms too close to the body in the model. Generate with "arms clearly away from the body" |
| the hero only stands and breathes | no idle animation in the folder, the program made a calm stand. That is fine, or add one from Meshy (3 credits). The build says which animations are missing |
| the hero stands with wide legs and bent knees | the idle animation is a fighter's stance (number 0). Take a calm one, or delete the idle folder and build again: then the program makes a calm stand |
| bare skin or a pattern on the hero's own outfit | painted into the texture. New colours for 10 credits before the skeleton is made, see [meshy.md](meshy.md) |

## Adjust or generate again?

**Adjust** when the garment has the right shape and only sits a little wrong. **Generate again** when a piece is missing, the back is empty, two items are melted together, a person is inside, or two adjustments did not help. A new model costs about 30 credits and a minute, so ask first and then change the sentence in the prompt that caused the flaw.
