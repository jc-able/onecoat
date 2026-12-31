class_name OneCoatHero
extends Node3D
## A hero that can change clothes. This is the only script you need in your own game.
##
## Copy this file and the folder "wardrobe" into your project. Then write:
##
##     var hero := OneCoatHero.new()
##     add_child(hero)
##     hero.load_hero("Mia")          # a hero name from wardrobe.json
##     hero.wear("Upper_Coat")        # an item name from wardrobe.json
##     hero.play("walking")           # an animation of this hero
##
## The feet stand at the origin of this node and the hero looks along +Z.

## The hero put something on, took something off or was swapped for another hero.
signal outfit_changed

const WARDROBE := "res://wardrobe/"

## Optional: put this script on a Node3D in the editor and fill these in. No other code needed.
@export var start_hero := ""
@export var start_outfit: Array[String] = []

## What wardrobe.json knows about the hero that is loaded: idle, walk, run, animations, items ...
var info := {}
var hero_name := ""
var height := 1.7                                   # in metres
var skeleton: Skeleton3D
var player: AnimationPlayer                         # stays null if the hero has no animations

var _rig: Node                                      # the loaded hero scene
var _body: MeshInstance3D
var _choice := {}                                   # slot -> item name, everything that was picked
var _worn := {}                                     # item name -> MeshInstance3D that is on the hero now
var _arms: ArmRoom
var _arms_move: Tween

static var _catalog := {}
static var _scenes := {}                            # file name -> loaded scene
static var _triangles := {}                         # mesh -> its triangles, sorted by hide number


func _ready() -> void:
	if start_hero != "" and load_hero(start_hero):
		for item in start_outfit:
			wear(item)


# ---------------------------------------------------------------- the wardrobe

## The content of wardrobe.json. It is read once. Empty if there is no wardrobe.
static func catalog() -> Dictionary:
	var file := WARDROBE + "wardrobe.json"
	if _catalog.is_empty() and FileAccess.file_exists(file):
		var data: Variant = JSON.parse_string(FileAccess.get_file_as_string(file))
		if data is Dictionary:
			_catalog = data
	return _catalog


static func hero_names() -> PackedStringArray:
	var names := PackedStringArray()
	for hero: Dictionary in catalog().get("heroes", []):
		names.append(hero.name)
	return names


## The slot of an item ("Upper", "Lower", ...), or "" if there is no such item.
static func slot_of(item_name: String) -> String:
	for item: Dictionary in catalog().get("items", []):
		if item.name == item_name:
			return item.slot
	return ""


# ---------------------------------------------------------------- the hero

## Shows another hero. The outfit and the animation stay. Returns false if that did not work.
func load_hero(new_name: String) -> bool:
	var found := {}
	for hero: Dictionary in catalog().get("heroes", []):
		if hero.name == new_name:
			found = hero
	if found.is_empty():
		push_error("OneCoat: there is no hero '%s' in %swardrobe.json. Heroes: %s" % [new_name, WARDROBE, ", ".join(hero_names())])
		return false
	var scene := _load_scene(found.file)
	if scene == null:
		return false

	var clip := current_animation()
	var clip_time := player.current_animation_position if clip != "" else 0.0
	if _rig:
		_rig.free()                                 # the clothes hang on the old skeleton and go with it
	_worn.clear()

	_rig = scene.instantiate()
	add_child(_rig)
	info = found
	hero_name = new_name
	height = found.get("height", 1.7)
	skeleton = _find(_rig, "Skeleton3D")
	_body = _find(_rig, "MeshInstance3D")
	player = _find(_rig, "AnimationPlayer")
	if skeleton == null or _body == null:
		push_error("OneCoat: %s%s has no skeleton or no body." % [WARDROBE, found.file])
		skeleton = null
		return false
	_make_arm_room(found.get("arms", {}).get("bones", []))
	if player:
		player.current_animation_changed.connect(func(_clip: String) -> void: _spread_arms())
		for anim in player.get_animation_list():
			player.get_animation(anim).loop_mode = Animation.LOOP_LINEAR
		if not player.has_animation(clip):
			clip = clip_for("idle")
			clip_time = 0.0
		if clip != "":
			play(clip, 0.0)
			player.seek(fmod(clip_time, player.current_animation_length), true)
	_dress()
	return true


## Plays an animation of this hero, for example "walking". blend: seconds to fade over from the last one.
## "idle", "walk" and "run" work for every hero, whatever Meshy called its animations.
func play(anim_name: String, blend := 0.2) -> void:
	if anim_name == "":
		return                                      # clip_for() gives "" for a hero without animations
	var clip := find_animation(anim_name)
	if clip == "":
		push_warning("OneCoat: %s has no animation '%s'. Animations: %s" % [hero_name, anim_name, ", ".join(animations())])
	elif player.current_animation != clip:
		player.play(clip, blend)
	_spread_arms(blend)


## The animation with this name, or the one that comes closest: "walking" also finds "walking_man". "" if there is none.
func find_animation(wish: String) -> String:
	if player == null or player.has_animation(wish):
		return wish if player else ""
	for clip in animations():
		if clip.to_lower().contains(wish.to_lower()):
			return clip
	for kind: String in ["idle", "walk", "run"]:
		if wish.to_lower().begins_with(kind):
			return clip_for(kind)
	return ""


## The name of the animation that plays now, or "".
func current_animation() -> String:
	if player == null:
		return ""
	return player.current_animation


func animations() -> PackedStringArray:
	return PackedStringArray(info.get("animations", []))


## The right animation for "idle", "walk" or "run", or the next best one. "" if the hero has none.
func clip_for(kind: String) -> String:
	for wish: String in {"idle": ["idle"], "walk": ["walk", "run"], "run": ["run", "walk"]}.get(kind, []):
		var clip: Variant = info.get(wish)
		if clip is String and player and player.has_animation(clip):
			return clip
	return animations()[0] if player and animations().size() > 0 else ""


# ---------------------------------------------------------------- the clothes

## Puts an item on. It replaces whatever was in the same slot.
func wear(item_name: String) -> void:
	var slot := slot_of(item_name)
	if slot == "":
		push_error("OneCoat: there is no item '%s' in %swardrobe.json." % [item_name, WARDROBE])
		return
	if skeleton and not can_wear(item_name):
		push_warning("OneCoat: '%s' was not made for %s." % [item_name, hero_name])
	_choice[slot] = item_name
	_dress()


## Empties a slot, for example take_off("Upper").
func take_off(slot: String) -> void:
	_choice.erase(slot)
	_dress()


## What the hero is wearing: slot -> item name.
func outfit() -> Dictionary:
	var result := {}
	for slot: String in _choice:
		if _worn.has(_choice[slot]):
			result[slot] = _choice[slot]
	return result


## Changes the whole outfit at once: slot -> item name. {} undresses the hero.
func set_outfit(new_outfit: Dictionary) -> void:
	_choice.clear()
	for slot: String in new_outfit:
		if slot_of(new_outfit[slot]) == slot:
			_choice[slot] = new_outfit[slot]
	_dress()


## Can this hero wear the item? (Was the item fitted to this hero?)
func can_wear(item_name: String) -> bool:
	return info.get("items", {}).has(item_name)


# ---------------------------------------------------------------- how dressing works

# Makes the clothes on the hero match the choice, then cuts away everything that is covered.
func _dress() -> void:
	if skeleton == null:
		return                                      # no hero yet, load_hero() will call this again
	for item: String in _worn.keys():
		if not item in _choice.values():
			_worn[item].free()
			_worn.erase(item)
	for item: String in _choice.values():
		if not _worn.has(item) and can_wear(item):
			_put_on(item)
	_hide_covered(_body, info.get("hidden", {}))
	for item: String in _worn:
		_hide_covered(_worn[item], info.items[item].get("hidden", {}), info.items[item].get("tuck", {}))
	_spread_arms()
	outfit_changed.emit()


# A garment file has its own copy of the skeleton. We only need the cloth, and hang it on the hero's skeleton.
func _put_on(item: String) -> void:
	var scene := _load_scene(info.items[item].file)
	if scene == null:
		return
	var rig := scene.instantiate()
	var cloth: MeshInstance3D = _find(rig, "MeshInstance3D")
	if cloth:
		cloth.owner = null
		cloth.get_parent().remove_child(cloth)
		skeleton.add_child(cloth)
		cloth.skeleton = NodePath("..")
		_worn[item] = cloth
	rig.free()


# Every triangle carries a number (stored in UV2.x). The wardrobe lists for every item which numbers it covers.
# Leaving those triangles out is what keeps skin from poking through the clothes.
# "tuck" names the shape a garment takes together with another one: trousers in boots or under a coat, sleeves in gloves.
func _hide_covered(part: MeshInstance3D, rules: Dictionary, tuck := {}) -> void:
	var hidden := {}
	var shapes: Array[int] = []
	for item: String in _worn:
		for number: float in rules.get(item, []):
			hidden[int(number)] = true
		if tuck.has(item):
			shapes.append(int(tuck[item]))
	shapes.sort()
	if not part.has_meta("full_mesh"):
		part.set_meta("full_mesh", part.mesh)
	elif part.get_meta("hidden").hash() == hidden.hash() and part.get_meta("shapes") == shapes:
		return                                      # nothing changed for this part
	part.set_meta("hidden", hidden)
	part.set_meta("shapes", shapes)
	part.mesh = _mesh_without(part.get_meta("full_mesh"), hidden, shapes)


static func _mesh_without(full: Mesh, hidden: Dictionary, shapes: Array[int] = []) -> ArrayMesh:
	var mesh := ArrayMesh.new()
	for surface: Dictionary in _sorted_triangles(full):
		var index := PackedInt32Array()
		for number: int in surface.groups:
			if number == 0 or not hidden.has(number):        # 0 is never hidden
				index.append_array(surface.groups[number])
		if index.is_empty():
			continue
		var arrays: Array = surface.arrays.duplicate()
		arrays[Mesh.ARRAY_INDEX] = index
		if not shapes.is_empty() and shapes.max() < surface.shapes.size():
			var drawn_in := _drawn_in(surface, shapes)
			arrays[Mesh.ARRAY_VERTEX] = drawn_in[0]
			arrays[Mesh.ARRAY_NORMAL] = drawn_in[1]
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, surface.flags)
		mesh.surface_set_material(mesh.get_surface_count() - 1, surface.material)
	return mesh


# Points and normals of a garment below others. Boots and a long coat can both draw in the same trousers:
# then the one that draws in more counts, point by point.
static func _drawn_in(surface: Dictionary, shapes: Array[int]) -> Array:
	var first: Array = surface.shapes[shapes[0]]
	if shapes.size() == 1:
		return [first[Mesh.ARRAY_VERTEX], first[Mesh.ARRAY_NORMAL]]
	var key := str(shapes)
	if not surface.drawn_in.has(key):
		var free: PackedVector3Array = surface.arrays[Mesh.ARRAY_VERTEX]
		var points: PackedVector3Array = first[Mesh.ARRAY_VERTEX].duplicate()      # a copy: the shape itself stays as it is
		var normals: PackedVector3Array = first[Mesh.ARRAY_NORMAL].duplicate()
		for shape: int in shapes.slice(1):
			var other: PackedVector3Array = surface.shapes[shape][Mesh.ARRAY_VERTEX]
			var other_normals: PackedVector3Array = surface.shapes[shape][Mesh.ARRAY_NORMAL]
			for i in free.size():
				if free[i].distance_squared_to(other[i]) > free[i].distance_squared_to(points[i]):
					points[i] = other[i]
					normals[i] = other_normals[i]
		surface.drawn_in[key] = [points, normals]
	return surface.drawn_in[key]


# Sorts the triangles of a mesh by their number. Slow in GDScript, so it is done once per mesh and kept.
static func _sorted_triangles(full: Mesh) -> Array:
	if _triangles.has(full):
		return _triangles[full]
	var surfaces := []
	for s in full.get_surface_count():
		var arrays := full.surface_get_arrays(s)
		var index: PackedInt32Array = arrays[Mesh.ARRAY_INDEX]
		var groups := {}
		if arrays[Mesh.ARRAY_TEX_UV2] == null:
			groups[0] = index
		else:
			var uv2: PackedVector2Array = arrays[Mesh.ARRAY_TEX_UV2]
			for i in range(0, index.size(), 3):
				var number := roundi(uv2[index[i]].x)
				if not groups.has(number):
					groups[number] = PackedInt32Array()
				groups[number].append(index[i])
				groups[number].append(index[i + 1])
				groups[number].append(index[i + 2])
		surfaces.append({
			"arrays": arrays,
			"shapes": full.surface_get_blend_shape_arrays(s),
			"drawn_in": {},
			"groups": groups,
			"flags": full.surface_get_format(s) & Mesh.ARRAY_FLAG_USE_8_BONE_WEIGHTS,
			"material": full.surface_get_material(s),
		})
	_triangles[full] = surfaces
	return surfaces


# ---------------------------------------------------------------- helpers

static func _load_scene(file: String) -> PackedScene:
	if not _scenes.has(file):
		var path := WARDROBE + file
		var scene := load(path) as PackedScene if ResourceLoader.exists(path) else null
		if scene == null:
			push_error("OneCoat: cannot load %s. Is the file there? Open the project once in the Godot editor, so that new files get imported." % path)
			return null
		if _scenes.size() >= 80:                    # do not fill the memory with a huge wardrobe
			_scenes.clear()
			_triangles.clear()
		_scenes[file] = scene
	return _scenes[file]


static func _find(root: Node, type: String) -> Node:
	var found := root.find_children("*", type, true, false)
	return found[0] if found.size() > 0 else null


# ---------------------------------------------------------------- room for the arms

# Swings the arms out sideways from the shoulder, after the animation has moved them.
class ArmRoom extends SkeletonModifier3D:
	var bones := PackedInt32Array()                 # left and right upper arm
	var angles := Vector2.ZERO                      # degrees

	func _process_modification() -> void:
		var body := get_skeleton()
		for i in bones.size():
			if bones[i] < 0 or is_zero_approx(angles[i]):
				continue
			var out := deg_to_rad(angles[i]) * signf(body.get_bone_global_rest(bones[i]).origin.x)
			var arm := body.get_bone_global_pose(bones[i])
			arm.basis = Basis(Vector3.BACK, out) * arm.basis
			body.set_bone_global_pose(bones[i], arm)


func _make_arm_room(names: Array) -> void:
	_arms = null
	if names.is_empty():
		return
	_arms = ArmRoom.new()
	for bone: String in names:
		_arms.bones.append(maxi(skeleton.find_bone(bone), skeleton.find_bone(bone.replace(":", "_"))))
	skeleton.add_child(_arms)


# The animations are the same for every body, so wide hips and wide clothes get in the way of the arms.
# wardrobe.json says for every animation and every item how far they have to swing out.
func _spread_arms(seconds := 0.2) -> void:
	if _arms == null:
		return
	var wish := Vector2.ZERO
	var table: Dictionary = info.arms.get("turn", {}).get(current_animation(), {})
	for item: String in [""] + _worn.keys():        # "" = the hero alone
		var turn: Array = table.get(item, [0.0, 0.0])
		wish = wish.max(Vector2(turn[0], turn[1]))
	if _arms_move:
		_arms_move.kill()
	if seconds <= 0.0 or not is_inside_tree():
		_arms.angles = wish
	else:
		_arms_move = create_tween()
		_arms_move.tween_property(_arms, "angles", wish, seconds)
