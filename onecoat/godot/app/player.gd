extends CharacterBody3D
## Walks, runs and jumps with a OneCoat hero. The camera follows on a spring arm.

const GRAVITY := 16.0
const JUMP_HEIGHT := 0.62                           # as a part of the body height
const MOUSE_SPEED := 0.0025
const KEYS := {
	"walk_left": [KEY_A, KEY_LEFT], "walk_right": [KEY_D, KEY_RIGHT],
	"walk_forward": [KEY_W, KEY_UP], "walk_back": [KEY_S, KEY_DOWN],
	"run": [KEY_SHIFT], "jump": [KEY_SPACE],
}
const PAD := {"walk_left": [JOY_AXIS_LEFT_X, -1.0], "walk_right": [JOY_AXIS_LEFT_X, 1.0],
	"walk_forward": [JOY_AXIS_LEFT_Y, -1.0], "walk_back": [JOY_AXIS_LEFT_Y, 1.0], "run": [JOY_AXIS_TRIGGER_RIGHT, 1.0]}

var hero := OneCoatHero.new()
var walk_speed := 1.4                               # metres per second, set from the height of the hero
var run_speed := 3.8
var yaw := 0.0                                      # where the camera looks
var pitch := -0.2
var autopilot := Vector3.ZERO                       # a speed to walk with without any keys, for pictures and films

var _shape := CollisionShape3D.new()
var _pivot := Node3D.new()
var _arm := SpringArm3D.new()
var _camera := Camera3D.new()
var _jump_clip := ""
var _air_time := 0.0
var _clip_speed := {}                               # animation -> speed at which its feet do not slide


func _ready() -> void:
	_add_keys()
	add_child(hero)
	add_child(_shape)
	_pivot.top_level = true                         # follows softly instead of being glued to the body
	add_child(_pivot)
	_pivot.add_child(_arm)
	_arm.add_child(_camera)
	_arm.shape = SphereShape3D.new()
	_arm.shape.radius = 0.18
	_arm.margin = 0.05
	_arm.add_excluded_object(get_rid())
	_camera.fov = 55.0
	_camera.current = true
	floor_snap_length = 0.3
	floor_constant_speed = true


## Call this after hero.load_hero(): everything depends on how tall the hero is.
func fit_to_hero() -> void:
	var capsule := CapsuleShape3D.new()
	capsule.height = hero.height
	capsule.radius = hero.height * 0.17
	_shape.shape = capsule
	_shape.position.y = hero.height * 0.5
	walk_speed = hero.height * 0.8                  # 1.4 m/s for 1.75 m
	run_speed = hero.height * 2.17                  # 3.8 m/s for 1.75 m
	_arm.spring_length = hero.height * 2.0
	_jump_clip = ""
	for clip in hero.animations():
		if clip.to_lower().contains("jump"):
			_jump_clip = clip
			hero.player.get_animation(clip).loop_mode = Animation.LOOP_NONE
	_clip_speed.clear()
	_clip_speed[hero.clip_for("run")] = _measure(hero.clip_for("run"), run_speed)
	_clip_speed[hero.clip_for("walk")] = _measure(hero.clip_for("walk"), walk_speed)
	hero.play(hero.clip_for("idle"), 0.0)
	_pivot.position = _camera_target()


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		yaw -= event.relative.x * MOUSE_SPEED
		pitch = clampf(pitch - event.relative.y * MOUSE_SPEED, -1.2, 0.5)
	elif event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP:
			_arm.spring_length = maxf(_arm.spring_length * 0.9, hero.height)
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_arm.spring_length = minf(_arm.spring_length * 1.1, hero.height * 5.0)


func _physics_process(delta: float) -> void:
	var stick := Input.get_vector("walk_left", "walk_right", "walk_forward", "walk_back")
	var direction := Vector3(stick.x, 0, stick.y).rotated(Vector3.UP, yaw)
	var wanted := direction * (run_speed if Input.is_action_pressed("run") else walk_speed) + autopilot

	var flat := Vector3(velocity.x, 0, velocity.z)
	flat = flat.move_toward(wanted, (12.0 if is_on_floor() else 4.0) * delta)
	velocity.x = flat.x
	velocity.z = flat.z
	if not is_on_floor():
		velocity.y -= GRAVITY * delta
	elif Input.is_action_just_pressed("jump"):
		velocity.y = sqrt(2.0 * GRAVITY * hero.height * JUMP_HEIGHT)
	move_and_slide()
	_air_time = 0.0 if is_on_floor() else _air_time + delta
	if flat.length() > 0.2:                         # turn towards where we go
		hero.rotation.y = lerp_angle(hero.rotation.y, atan2(flat.x, flat.z), 1.0 - exp(-12.0 * delta))
	_animate()


func _process(delta: float) -> void:
	yaw -= Input.get_joy_axis(0, JOY_AXIS_RIGHT_X) * 2.5 * delta if absf(Input.get_joy_axis(0, JOY_AXIS_RIGHT_X)) > 0.15 else 0.0
	pitch -= Input.get_joy_axis(0, JOY_AXIS_RIGHT_Y) * 1.8 * delta if absf(Input.get_joy_axis(0, JOY_AXIS_RIGHT_Y)) > 0.15 else 0.0
	pitch = clampf(pitch, -1.2, 0.5)
	_pivot.position = _pivot.position.lerp(_camera_target(), 1.0 - exp(-14.0 * delta))
	_pivot.rotation = Vector3(pitch, yaw, 0)


func _camera_target() -> Vector3:
	return global_position + Vector3.UP * hero.height * 0.82


# Picks the animation for the real speed and plays it faster or slower, so that the feet do not slide.
func _animate() -> void:
	if hero.player == null:
		return
	var speed := get_real_velocity().slide(Vector3.UP).length()
	if not is_on_floor():
		var jumping := velocity.y > 1.0 and _air_time < 0.1
		if jumping and _jump_clip != "":
			hero.player.speed_scale = 1.0
			hero.play(_jump_clip, 0.12)
	elif speed < walk_speed * 0.2:
		hero.player.speed_scale = 1.0
		hero.play(hero.clip_for("idle"))
	elif speed < (walk_speed + run_speed) * 0.5:
		_step(hero.clip_for("walk"), speed)
	else:
		_step(hero.clip_for("run"), speed)


# Changes between walking and running at the same point of the step.
func _step(clip: String, speed: float) -> void:
	var from := hero.current_animation()
	if from != clip:
		var phase := hero.player.current_animation_position / hero.player.current_animation_length if from != "" else 0.0
		hero.play(clip, 0.2)
		hero.player.seek(phase * hero.player.current_animation_length)
	hero.player.speed_scale = clampf(speed / _clip_speed.get(clip, speed), 0.4, 1.8)


# How fast does this animation walk? A foot on the ground stands still, so the speed at which the toes
# move backwards while they are down is the speed of the body. guess: the answer if there are no toes.
func _measure(clip: String, guess: float) -> float:
	if clip == "":
		return guess
	var toes := []
	for word: String in ["toe", "foot"]:
		for bone in hero.skeleton.get_bone_count():
			if hero.skeleton.get_bone_name(bone).to_lower().contains(word):
				toes.append(bone)
		if toes.size() > 0:
			break
	var steps := 32
	var time := hero.player.get_animation(clip).length / steps
	hero.play(clip, 0.0)
	var way := 0.0
	var count := 0
	for toe: int in toes:
		var places := PackedVector3Array()
		for i in steps:
			hero.player.seek(i * time, true)
			places.append(hero.skeleton.get_bone_global_pose(toe).origin)
		var low := INF
		var high := -INF
		for p in places:
			low = minf(low, p.y)
			high = maxf(high, p.y)
		for i in steps - 1:
			if (places[i].y + places[i + 1].y) * 0.5 < lerpf(low, high, 0.1):
				way += places[i].z - places[i + 1].z
				count += 1
	way *= hero.skeleton.global_basis.get_scale().z         # 1 for heroes made by OneCoat
	return clampf(way / (count * time), guess * 0.6, guess * 1.6) if count > 0 else guess


# Registers the keys in code, so that this script works in every project.
func _add_keys() -> void:
	for action: String in KEYS:
		if InputMap.has_action(action):
			continue
		InputMap.add_action(action, 0.2)
		for key: Key in KEYS[action]:
			var event := InputEventKey.new()
			event.physical_keycode = key
			InputMap.action_add_event(action, event)
		if PAD.has(action):
			var axis := InputEventJoypadMotion.new()
			axis.axis = PAD[action][0]
			axis.axis_value = PAD[action][1]
			InputMap.action_add_event(action, axis)
		if action == "jump":
			var button := InputEventJoypadButton.new()
			button.button_index = JOY_BUTTON_A
			InputMap.action_add_event(action, button)
