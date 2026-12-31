# The result in Godot

`my_game/game` is a complete Godot project (4.4 or newer). `onecoat play my_game` opens the game, `onecoat play my_game --editor` opens it in the editor. No plugin and no export settings are needed to try it.

| Part | What it is |
|---|---|
| `wardrobe/` | made by `onecoat build`, **replaced by every build**, never edit it by hand |
| `wardrobe/wardrobe.json` | all heroes, clothes, animations, what has to be hidden below what, and how far the arms have to swing out |
| `onecoat_hero.gd` | the hero that can change clothes, the only script another game needs |
| `app/` | dressing room, playground, a character that walks and runs. Free to change: files the person changed are never overwritten, the build names them |
| `addons/onecoat/` | the panel **OneCoat** in the editor: fit all clothes again, open the report and the folders |

## Clothes in another Godot game

Write the wardrobe straight into the other project. In a project that onecoat did not make, only `wardrobe/` and `onecoat_hero.gd` are added:

```bash
onecoat build my_game --game path/to/other_game
```

```gdscript
var hero := OneCoatHero.new()
add_child(hero)
hero.load_hero("Mia")
hero.set_outfit({"Upper": "Upper_Red_Coat", "Lower": "Lower_Jeans"})
hero.play("walking")
```

- `wear("Upper_Red_Coat")` puts one garment on and takes the old one off, `take_off("Upper")` removes it, `outfit()` returns everything for a save game, and the signal `outfit_changed` tells when to update an icon.
- `OneCoatHero.catalog()` returns the content of `wardrobe.json` for a shop or an inventory.
- Every garment uses the hero's own skeleton, so every animation of the hero moves all clothes. There is nothing to animate twice.
- Meshy's animations are the same for every body. Where wide hips or a wide skirt get in the way, `OneCoatHero` swings the arms out a little, on top of the animation. The angles were measured by the build, for every animation that was in the hero's folder. An animation you add later in Godot plays as it is.
- For an exported game add `*.json` under *Export > Resources > Filters to export non-resource files*, otherwise the wardrobe is empty.

## Pictures for checking

```bash
onecoat look my_game --hero Mia --wear Upper_Red_Coat Lower_Jeans --anim running --time 0.3 --angle 30 --zoom 1.5 --height 0.6 --size 900x1200 -o look.png
```

Without `--anim` the hero stands (idle), `--time` is the second within the animation. `--angle` 0 is the front, 90 the hero's left side, 180 the back, `all` puts all four sides into one picture. `--hero all` makes a row for every hero, `--close` aims at the first garment, `--side 0.2` moves the camera to the right. `--height` is where the camera looks: 0 the feet, 1 the top of the head. A window opens for a moment. This needs a screen, on a computer without one use the pictures of the report.
