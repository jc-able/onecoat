extends Node3D
## A small place made of plain blocks to walk, run and jump around in.

const Look := preload("res://app/look.gd")
const Session := preload("res://app/session.gd")
const Player := preload("res://app/player.gd")
const GRID := preload("res://app/grid.gdshader")

const GROUND := Color("b9d9cf")
const LINES := Color("e9f6f1")

var player := Player.new()

var _materials := {}


func _ready() -> void:
	_build_light()
	_build_blocks()
	add_child(player)
	player.position = Vector3(0, 0.05, 9)
	player.hero.rotation.y = PI                     # look into the scene
	var names := OneCoatHero.hero_names()
	if names.is_empty():
		_leave.call_deferred()
		return
	player.hero.set_outfit(Session.outfit)
	player.hero.load_hero(Session.hero if Session.hero in names else names[0])
	player.fit_to_hero()
	_build_help()
	if not Session.taking_pictures:
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED


func _physics_process(_delta: float) -> void:
	if player.position.y < -12.0:                   # fell off the edge
		player.position = Vector3(0, 0.5, 9)
		player.velocity = Vector3.ZERO


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and event.keycode in [KEY_TAB, KEY_ESCAPE]:
		_leave()
	elif event is InputEventKey and event.pressed and event.keycode == KEY_F:
		Session.toggle_fullscreen(get_window())
	elif event is InputEventJoypadButton and event.pressed and event.button_index in [JOY_BUTTON_BACK, JOY_BUTTON_START]:
		_leave()
	elif event is InputEventMouseButton and event.pressed and not Session.taking_pictures:
		Input.mouse_mode = Input.MOUSE_MODE_CAPTURED       # click into the window to catch the mouse again


func _leave() -> void:
	Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
	get_tree().change_scene_to_file("res://app/dressing_room.tscn")


# ---------------------------------------------------------------- the place

func _build_blocks() -> void:
	_block(Vector3(0, -1, 0), Vector3(100, 1, 100), GROUND)

	# stairs up to a platform, a bridge to the next one, a ramp down
	_stairs(Vector3(-6, 0, 2.4), 8, Vector3(3, 0.2, 0.35), Look.CREAM)
	_block(Vector3(-6, 0, -2.4), Vector3(5, 1.6, 4), Look.TEAL)
	_block(Vector3(-1, 1.4, -2.4), Vector3(5, 0.2, 1.6), Look.ORANGE)
	_block(Vector3(4, 0, -2.4), Vector3(5, 1.6, 4), Look.TEAL)
	_ramp(Vector3(4, 0, 2.6), Vector3(3, 1.6, 6), 0.0, Look.CREAM)

	# boxes to jump on, each one higher than the last
	for i in 4:
		_block(Vector3(9.5, 0, 4 - i * 2.6), Vector3(1.8, 0.4 + 0.4 * i, 1.8), Look.ORANGE if i % 2 == 0 else Look.CREAM)
	_block(Vector3(9.5, 0, -7.4), Vector3(4, 2.0, 4), Look.TEAL)
	_ramp(Vector3(5, 0, -7.4), Vector3(3, 2.0, 5), 90.0, Look.CREAM)

	# a gate to walk through, pillars for slalom and a few low walls
	for x: float in [-1.6, 1.6]:
		_block(Vector3(x, 0, -9), Vector3(0.8, 3.2, 0.8), Look.TEAL)
	_block(Vector3(0, 3.2, -9), Vector3(4.6, 0.6, 1.0), Look.ORANGE)
	for i in 5:
		_pillar(Vector3(-12, 0, 6 - i * 3.0), 0.45, 2.6, Look.ORANGE if i % 2 else Look.TEAL)
	_block(Vector3(-5, 0, 7.5), Vector3(3, 0.5, 0.6), Look.ORANGE)
	_block(Vector3(5.5, 0, 9), Vector3(0.6, 0.9, 3), Look.TEAL)

	# hills to run up: gentle, medium, steep
	var hills := [[-7.0, 1.2, Look.CREAM], [0.0, 2.4, Look.ORANGE], [7.0, 3.8, Look.CREAM]]
	for hill: Array in hills:
		_ramp(Vector3(hill[0], 0, -17), Vector3(5, hill[1], 7), 0.0, hill[2])
		_block(Vector3(hill[0], 0, -22.5), Vector3(5, hill[1], 4), Look.TEAL)


# position: middle of the lower side
func _block(at: Vector3, size: Vector3, color: Color) -> void:
	var mesh := BoxMesh.new()
	mesh.size = size
	var shape := BoxShape3D.new()
	shape.size = size
	_solid(mesh, shape, at + Vector3.UP * size.y * 0.5, 0.0, color)


func _pillar(at: Vector3, radius: float, tall: float, color: Color) -> void:
	var mesh := CylinderMesh.new()
	mesh.top_radius = radius
	mesh.bottom_radius = radius
	mesh.height = tall
	var shape := CylinderShape3D.new()
	shape.radius = radius
	shape.height = tall
	_solid(mesh, shape, at + Vector3.UP * tall * 0.5, 0.0, color)


# Goes up towards -Z when turned = 0.
func _ramp(at: Vector3, size: Vector3, turned: float, color: Color) -> void:
	var mesh := PrismMesh.new()
	mesh.left_to_right = 1.0
	mesh.size = Vector3(size.z, size.y, size.x)
	_solid(mesh, mesh.create_convex_shape(), at + Vector3.UP * size.y * 0.5, turned + 90.0, color)


# Steps for the eye, a smooth ramp for the feet: a round capsule cannot climb real steps.
func _stairs(at: Vector3, count: int, step: Vector3, color: Color) -> void:
	for i in count:
		var mesh := BoxMesh.new()
		mesh.size = Vector3(step.x, step.y * (i + 1), step.z)
		_solid(mesh, null, at + Vector3(0, mesh.size.y * 0.5, -step.z * (i + 0.5)), 0.0, color)
	var slope := PrismMesh.new()
	slope.left_to_right = 1.0
	slope.size = Vector3(step.z * (count + 1), step.y * (count + 0.0), step.x)
	_solid(null, slope.create_convex_shape(), at + Vector3(0, slope.size.y * 0.5, -slope.size.x * 0.5 + step.z), 90.0, color)


func _solid(mesh: Mesh, shape: Shape3D, at: Vector3, turned: float, color: Color) -> void:
	var body := StaticBody3D.new()
	body.position = at
	body.rotation_degrees.y = turned
	if mesh:
		var view := MeshInstance3D.new()
		view.mesh = mesh
		view.material_override = _material(color)
		body.add_child(view)
	if shape:
		var collision := CollisionShape3D.new()
		collision.shape = shape
		body.add_child(collision)
	add_child(body)


func _material(color: Color) -> ShaderMaterial:
	if not _materials.has(color):
		var m := ShaderMaterial.new()
		m.shader = GRID
		m.set_shader_parameter("color", color)
		m.set_shader_parameter("line_color", LINES if color == GROUND else color.lightened(0.25) if color.v < 0.96 or color.s > 0.5 else color.darkened(0.12))
		_materials[color] = m
	return _materials[color]


func _build_light() -> void:
	var sky := ProceduralSkyMaterial.new()
	sky.sky_top_color = Color("8fcfc8")
	sky.sky_horizon_color = Color("e8f5ee")
	sky.ground_bottom_color = Color("a9cfc4")
	sky.ground_horizon_color = Color("e8f5ee")
	sky.sun_angle_max = 6.0
	var environment := Environment.new()
	environment.background_mode = Environment.BG_SKY
	environment.sky = Sky.new()
	environment.sky.sky_material = sky
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	environment.ambient_light_energy = 0.5
	environment.ssao_enabled = true
	environment.ssao_radius = 0.6
	environment.fog_enabled = true
	environment.fog_light_color = Color("e3f2ec")
	environment.fog_density = 0.004
	environment.fog_sky_affect = 0.0
	var world := WorldEnvironment.new()
	world.environment = environment
	add_child(world)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-48, 35, 0)
	sun.light_color = Color(1, 0.95, 0.87)
	sun.light_energy = 0.75 if RenderingServer.get_rendering_device() else 0.22      # see studio.gd
	sun.shadow_enabled = true
	sun.shadow_blur = 0.8
	sun.directional_shadow_max_distance = 45.0
	add_child(sun)


func _build_help() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	var panel := PanelContainer.new()
	panel.theme = Look.theme()
	panel.set_anchors_preset(Control.PRESET_BOTTOM_LEFT)
	panel.grow_vertical = Control.GROW_DIRECTION_BEGIN
	panel.offset_left = 24
	panel.offset_bottom = -24
	panel.offset_top = -24
	panel.mouse_filter = Control.MOUSE_FILTER_IGNORE
	layer.add_child(panel)
	var grid := GridContainer.new()
	grid.columns = 2
	grid.add_theme_constant_override("h_separation", 18)
	grid.add_theme_constant_override("v_separation", 4)
	panel.add_child(grid)
	for line: Array in [["W A S D / arrows", "walk"], ["Shift", "run"], ["Space", "jump"], ["Mouse", "look around, wheel to zoom"], ["Tab / Esc", "back to the dressing room"]]:
		grid.add_child(Look.label(line[0], 16, Look.TEAL, 700))
		grid.add_child(Look.label(line[1], 16))
