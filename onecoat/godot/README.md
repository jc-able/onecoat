# OneCoat Wardrobe

This is a Godot 4.4+ project made by OneCoat. Open it in Godot and press Play (F5).

The folder `wardrobe/` next to this file holds your heroes and clothes. `onecoat build my_project` writes it.
Run the command again whenever you add a hero or a garment, then go back to Godot. It imports the new files by itself.

## Controls

| Dressing room | |
|---|---|
| Drag, mouse wheel | turn the hero, zoom to where the mouse points |
| Up / Down | previous / next hero |
| 1 to 9 | animation |
| Space or R | Surprise me |
| Enter | Run around |
| T | stop or start the turntable |
| F | full screen |

| Playground | Keyboard | Gamepad |
|---|---|---|
| Walk | W A S D or arrows | left stick |
| Run | hold Shift | right trigger |
| Jump | Space | A |
| Look around | mouse, wheel to zoom | right stick |
| Full screen | F | |
| Back | Tab or Esc | Start or Back |

## Use your heroes in your own game

Copy two things into your own project: the folder `wardrobe/` and the script `onecoat_hero.gd`. Then:

```gdscript
var hero := OneCoatHero.new()
add_child(hero)
hero.load_hero("Mia")
hero.set_outfit({"Upper": "Upper_Coat", "Lower": "Lower_Jeans"})
hero.play("walking")
```

More: `wear("Upper_Coat")`, `take_off("Upper")`, `outfit()`, the signal `outfit_changed`, and `OneCoatHero.catalog()` for
everything in `wardrobe/wardrobe.json`. Without any code: put the script on a Node3D and fill in *Start Hero* and *Start Outfit*.

`app/player.gd` is a complete character that walks, runs and jumps. Copy it too if you like.

When you export your game, add `*.json` to *Export > Resources > Filters to export non-resource files*, or the wardrobe will be empty.

## Pictures from the command line

For AI agents and for quick checks. It opens a window for a moment, saves the picture and quits (exit code 0 = it worked):

```
godot --path . -- --shot=/tmp/a.png --hero=Mia --wear=Upper_Coat,Lower_Jeans --anim=running --time=0.3 --angle=30
```

On a Mac, `godot` is `/Applications/Godot.app/Contents/MacOS/Godot`. All options are listed at the top of `app/pictures.gd`.
