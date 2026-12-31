extends Node
## Picture mode: takes pictures from the command line and quits. Made for AI agents and for tests.
##
##   godot --path . -- --shot=/tmp/a.png --hero=Mia --wear=Upper_Coat,Lower_Jeans --anim=running --time=0.3
##
##   --hero=NAME      default: the first hero
##   --wear=A,B       item names, default: nothing
##   --anim=NAME      default: the idle animation
##   --time=0.3       moment of the animation in seconds
##   --angle=30       degrees around the hero: 0 front, 90 the hero's left side, 180 back
##   --zoom=1.0       1 = whole body, 2 = twice as close
##   --look=0.5       height to look at: 0 feet, 1 top of the head
##   --side=0.2       camera further to the right, as a part of the body height, for example to look at a hand
##   --pitch=5        degrees, camera looks down
##   --size=900x1100  pixels
##   --view=hero      or "room" (the dressing room with all buttons)
##                    or "play" (the playground, the hero really walks or runs there for --time seconds)
##   --shots=/abs/list.json   many pictures at once: a list like [{"out": "/tmp/a.png", "hero": "Mia", "wear": ["Upper_Coat"]}]
##
## Prints "SHOT <file>" for every picture. Exit code 0 = everything worked, 1 = it did not, with a line that says why.

const Session := preload("res://app/session.gd")

const OPTIONS := ["shot", "shots", "out", "hero", "wear", "anim", "time", "angle", "zoom", "look", "side", "pitch", "size", "view"]

var _jobs: Array = []
var _problem := ""
var _studio: Node3D                                 # stays for all "hero" pictures of the same size
var _screen: SubViewport


## Returns null if the program was started without --shot or --shots.
static func from_command_line() -> Node:
	var options := {}
	for argument in OS.get_cmdline_user_args():
		if argument.begins_with("--"):
			var parts := argument.trim_prefix("--").split("=", true, 1)
			options[parts[0]] = parts[1] if parts.size() > 1 else ""
	if not options.has("shot") and not options.has("shots"):
		return null
	var pictures: Node = load("res://app/pictures.gd").new()
	pictures._read(options)
	return pictures


func _read(options: Dictionary) -> void:
	Session.taking_pictures = true
	for option: String in options:
		if not option in OPTIONS:
			print("SHOT NOTE: there is no option --%s. Options: --%s" % [option, " --".join(OPTIONS)])
	if options.has("shots"):
		if not FileAccess.file_exists(options.shots):
			_problem = "there is no file %s" % options.shots
			return
		var list: Variant = JSON.parse_string(FileAccess.get_file_as_string(options.shots))
		if not list is Array:
			_problem = "%s is not a JSON list" % options.shots
			return
		for entry: Variant in list:
			if not entry is Dictionary:
				_problem = "%s: every picture must be an object like {\"out\": \"/tmp/a.png\"}" % options.shots
				return
			var job := options.duplicate()              # options on the command line count for all pictures
			job.merge(entry, true)
			_jobs.append(job)
	else:
		options.out = options.shot
		_jobs.append(options)


func _ready() -> void:
	if _problem == "" and DisplayServer.get_name() == "headless":
		_problem = "pictures need a window, start Godot without --headless"
	if _problem == "" and OneCoatHero.hero_names().is_empty():
		_problem = "there is no wardrobe/wardrobe.json in this project"
	get_tree().create_timer(15.0 + 4.0 * _jobs.size()).timeout.connect(func() -> void:
		print("SHOT FAILED: it took too long. Is the screen locked or the window hidden?")
		get_tree().quit(1))
	for job: Dictionary in _jobs:
		if _problem == "":
			_problem = await _take(job)
	if _problem != "":
		print("SHOT FAILED: ", _problem)
	get_tree().quit(0 if _problem == "" else 1)


# Takes one picture. Returns "" or what went wrong.
func _take(job: Dictionary) -> String:
	var out := str(job.get("out", ""))
	if out == "":
		return "a picture has no file name (\"out\")"
	if out.is_relative_path() and OS.has_environment("PWD"):
		out = OS.get_environment("PWD").path_join(out)
	var hero_name := str(job.get("hero", OneCoatHero.hero_names()[0]))
	if not hero_name in OneCoatHero.hero_names():
		return "there is no hero '%s'. Heroes: %s" % [hero_name, ", ".join(OneCoatHero.hero_names())]
	var wear: Variant = job.get("wear", [])
	if wear is String:
		wear = Array(wear.split(",", false))
	var outfit := {}
	for item: Variant in wear:
		var slot := OneCoatHero.slot_of(str(item).strip_edges())
		if slot == "":
			var names := PackedStringArray()
			for entry: Dictionary in OneCoatHero.catalog().get("items", []):
				names.append(entry.name)
			return "there is no item '%s'. Items: %s" % [item, ", ".join(names)]
		outfit[slot] = str(item).strip_edges()
	var size := Vector2i(900, 1100)
	var size_text: Variant = job.get("size", "")
	if size_text is Array and size_text.size() == 2:
		size = Vector2i(int(size_text[0]), int(size_text[1]))
	elif str(size_text) != "":
		var parts := str(size_text).split("x")
		size = Vector2i(parts[0].to_int(), parts[1].to_int()) if parts.size() == 2 else Vector2i.ZERO
	if size.x < 16 or size.y < 16 or size.x > 8192 or size.y > 8192:
		return "--size must look like 900x1100"

	var hero: OneCoatHero
	var view := str(job.get("view", "hero"))
	Session.hero = hero_name
	Session.outfit = outfit
	Session.animation = str(job.get("anim", ""))
	if view == "hero":
		if _studio == null:
			_studio = load("res://app/studio.tscn").instantiate()
			_open_screen(size, false).add_child(_studio)
		_screen.size = size
		hero = _studio.hero
		hero.set_outfit(outfit)
		if hero.hero_name != hero_name and not hero.load_hero(hero_name):
			return "cannot load the hero '%s', see the message above" % hero_name
	elif view == "room" or view == "play":
		_studio = null
		var scene: Node = load("res://app/dressing_room.tscn" if view == "room" else "res://app/playground.tscn").instantiate()
		_open_screen(size, true).add_child(scene)
		hero = scene.hero if view == "room" else scene.player.hero
		if hero == null or hero.hero_name != hero_name:
			return "cannot load the hero '%s', see the message above" % hero_name
	else:
		return "--view must be hero, room or play"
	for item: String in outfit.values():
		if not item in hero.outfit().values():
			return "%s cannot wear '%s', it was not fitted to this hero" % [hero_name, item]

	var clip := str(job.get("anim", hero.clip_for("idle")))
	if clip != "" and hero.find_animation(clip) == "":
		return "%s has no animation '%s'. Animations: %s" % [hero_name, clip, ", ".join(hero.animations())]
	clip = hero.find_animation(clip) if clip != "" else ""
	var time := float(job.get("time", 0.0))
	if view == "play" and clip != hero.clip_for("idle"):
		var player := hero.get_parent()                 # really walk or run there
		player.autopilot = Vector3.FORWARD * (player.run_speed if clip == hero.clip_for("run") else player.walk_speed)
		await get_tree().create_timer(maxf(time, 0.8)).timeout
	elif clip != "":
		hero.play(clip, 0.0)
		hero.player.seek(fmod(time, hero.player.current_animation_length), true)
		hero.player.pause()
	if view != "play":
		var target: Node3D = _studio if view == "hero" else hero.get_parent().get_parent()
		if view == "hero":
			target.frame(float(job.get("angle", 0)), float(job.get("zoom", 1)), float(job.get("look", 0.5)), Vector2(0.06, 0.12), float(job.get("pitch", 5)), float(job.get("side", 0)))
		else:
			var room := target.get_parent()
			room.angle = float(job.get("angle", -22))
			room.zoom = maxf(float(job.get("zoom", 1)), 0.1)
			room.look_at_height = float(job.get("look", 0.5))
			room.set_process(false)
			room._place_camera(1.0)

	for i in 8:                                         # the light needs a few frames to settle
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	var picture := _screen.get_texture().get_image()
	DirAccess.make_dir_recursive_absolute(out.get_base_dir())
	if picture == null or picture.save_png(out) != OK:
		return "cannot write %s" % out
	print("SHOT ", out)
	return ""


# A picture is drawn into its own screen, so it can be larger than the window or the monitor.
func _open_screen(size: Vector2i, with_ui: bool) -> SubViewport:
	if _screen:
		_screen.free()
	_screen = SubViewport.new()
	_screen.size = size
	_screen.own_world_3d = true
	_screen.msaa_3d = Viewport.MSAA_8X
	_screen.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	if with_ui:                                         # the same scaling as in the real window
		var factor := minf(size.x / 1600.0, size.y / 900.0)
		_screen.size_2d_override = Vector2i(Vector2(size) / factor)
		_screen.size_2d_override_stretch = true
	add_child(_screen)
	return _screen
