extends Node3D
## The dressing room: choose a hero, put clothes on and look at everything on the turntable.

const Look := preload("res://app/look.gd")
const Session := preload("res://app/session.gd")

const TURN_SPEED := 9.0                             # degrees per second
const BETA := ["Head", "Back", "Waist"]             # slots that OneCoat does not fit perfectly yet
const MANY := 24                                    # with more clothes than this the slots are folded
const SPACE := Vector2(0.1, 0.215)                  # room for the title above and the buttons below the hero

var angle := -22.0
var zoom := 1.0
var look_at_height := 0.5
var turning := true

var _smooth_zoom := 1.0
var _smooth_look := 0.5
var _spin := 0.0                                    # the turntable keeps some speed when you let go of the mouse
var _rest := 0.0                                    # seconds until it turns by itself again
var _dragging := false

var _hero_buttons := {}                             # hero name -> button
var _item_buttons := {}                             # item name -> button
var _none_buttons := {}                             # slot -> button
var _slots := {}                                    # slot -> the parts of its section
var _hint: Label
var _clip_bar: HBoxContainer
var _lists: Array[ScrollContainer] = []             # the lists in the left and right panel

@onready var studio: Node3D = $Studio
@onready var hero: OneCoatHero = $Studio/Turntable/Hero


func _ready() -> void:
	if not Session.taking_pictures:
		var pictures: Node = load("res://app/pictures.gd").from_command_line()
		if pictures:                                # started with --shot=... : take the pictures and quit
			studio.queue_free()
			add_child(pictures)
			set_process(false)
			set_process_unhandled_input(false)
			return
		_fit_window()

	var names := OneCoatHero.hero_names()
	if names.is_empty():
		var there := FileAccess.file_exists(OneCoatHero.WARDROBE + "wardrobe.json")
		_show_help("The wardrobe is still empty", "There are no heroes in  wardrobe/wardrobe.json ." if there else "There is no  wardrobe/wardrobe.json  in this project yet.",
			["Close this window.", "Open a terminal and type:", "> onecoat build my_project", "Come back to the Godot editor, wait until the import is done and press Play (F5)."])
		return
	hero.set_outfit(Session.outfit)
	if not hero.load_hero(Session.hero if Session.hero in names else names[0]):
		_show_help("The heroes are not imported yet", "Godot could not open the files in the folder  wardrobe .",
			["Close this window.", "Open this project in the Godot editor and wait until the import is done.", "Press Play (F5)."])
		return
	if Session.hero == "":
		hero.set_outfit(_first_outfit())
	if Session.animation in hero.animations():
		hero.play(Session.animation, 0.0)
	_build_ui()
	hero.outfit_changed.connect(_refresh)
	_refresh()
	_place_camera(1.0)


func _process(delta: float) -> void:
	if hero == null or hero.hero_name == "":
		return
	if _dragging and not Input.is_mouse_button_pressed(MOUSE_BUTTON_LEFT):
		_dragging = false
	if not _dragging:
		_rest = maxf(_rest - delta, 0.0)
		_spin = lerpf(_spin, TURN_SPEED if turning and _rest == 0.0 else 0.0, 1.0 - exp(-3.0 * delta))
		angle = wrapf(angle - _spin * delta, -180.0, 180.0)
	_place_camera(1.0 - exp(-10.0 * delta))


func _place_camera(speed: float) -> void:
	_smooth_zoom = lerpf(_smooth_zoom, zoom, speed)
	_smooth_look = lerpf(_smooth_look, look_at_height, speed)
	studio.frame(angle, _smooth_zoom, _smooth_look, SPACE / _smooth_zoom)
	studio.camera.h_offset = 30.0 * studio.metres_per_pixel()       # the middle between the two panels


# ---------------------------------------------------------------- mouse and keyboard

func _unhandled_input(event: InputEvent) -> void:
	if hero == null or hero.hero_name == "":
		return
	if event is InputEventMouseButton:
		if event.button_index == MOUSE_BUTTON_LEFT:
			_dragging = event.pressed
			_rest = 2.5
		elif event.pressed and event.button_index == MOUSE_BUTTON_WHEEL_UP:
			_zoom_to(zoom * 1.1, event.position)
		elif event.pressed and event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_zoom_to(zoom / 1.1, event.position)
	elif event is InputEventPanGesture:             # two fingers on a trackpad
		_zoom_to(zoom * (1.0 - event.delta.y * 0.04), event.position)
	elif event is InputEventMagnifyGesture:
		_zoom_to(zoom * event.factor, event.position)
	elif event is InputEventMouseMotion and _dragging:
		angle = wrapf(angle - event.relative.x * 0.4, -180.0, 180.0)
		_spin = clampf(event.velocity.x * 0.4, -360.0, 360.0)
		if zoom > 1.05:
			look_at_height = clampf(look_at_height + event.relative.y * studio.metres_per_pixel() / hero.height, 0.0, 1.0)
	elif event is InputEventJoypadButton and event.pressed and event.button_index == JOY_BUTTON_START:
		_run_around()
	elif event is InputEventKey and event.pressed and not event.echo:
		match event.keycode:
			KEY_UP, KEY_LEFT: _next_hero(-1)
			KEY_DOWN, KEY_RIGHT: _next_hero(1)
			KEY_SPACE, KEY_R: _surprise()
			KEY_ENTER, KEY_KP_ENTER: _run_around()
			KEY_T: turning = not turning
			KEY_F: Session.toggle_fullscreen(get_window())
			_:
				var number: int = event.keycode - KEY_1
				if number >= 0 and number < mini(hero.animations().size(), 9):
					_play(hero.animations()[number])


# Zooms towards the height the mouse points at, so that you can look at the shoes as well as at the face.
func _zoom_to(new_zoom: float, mouse: Vector2) -> void:
	new_zoom = clampf(new_zoom, 1.0, 6.0)
	_hint.modulate.a = 0.0 if new_zoom > 1.05 else 1.0              # not in front of the hero
	var middle := get_viewport().get_visible_rect().size.y * 0.5
	var pointed: float = (middle - mouse.y) * studio.metres_per_pixel() / hero.height
	look_at_height = clampf(look_at_height + pointed * (1.0 - zoom / new_zoom), 0.0, 1.0)
	look_at_height = lerpf(0.5, look_at_height, clampf((new_zoom - 1.0) * 4.0, 0.0, 1.0))
	zoom = new_zoom
	_rest = maxf(_rest, 1.0)


# ---------------------------------------------------------------- what the buttons do

func _choose_hero(new_name: String) -> void:
	hero.load_hero(new_name)
	_fill_clip_bar()
	_refresh()


func _next_hero(step: int) -> void:
	var names := OneCoatHero.hero_names()
	_choose_hero(names[posmod(names.find(hero.hero_name) + step, names.size())])


func _play(clip: String) -> void:
	hero.play(clip)
	_refresh()


func _surprise() -> void:
	var before := hero.outfit()
	var after := before
	for attempt in 12:                              # try again if the dice show the same outfit
		after = {}
		for slot: String in OneCoatHero.catalog().get("slots", []):
			var items := _items_of(slot).filter(hero.can_wear)
			var chance := 1.0 if slot in ["Upper", "Lower"] else 0.3 if slot in BETA else 0.8
			if items.size() > 0 and randf() < chance:
				after[slot] = items.pick_random()
		if after != before:
			break
	hero.set_outfit(after)


func _run_around() -> void:
	Session.hero = hero.hero_name
	Session.outfit = hero.outfit()
	Session.animation = hero.current_animation()
	get_tree().change_scene_to_file("res://app/playground.tscn")


# The hero does not start undressed: the first item of every slot that was made for this hero.
func _first_outfit() -> Dictionary:
	var result := {}
	for slot: String in OneCoatHero.catalog().get("slots", []):
		var items := _items_of(slot).filter(hero.can_wear)
		if items.size() > 0 and not slot in BETA:
			result[slot] = items[0]
	return result


func _items_of(slot: String) -> Array:
	return OneCoatHero.catalog().get("items", []).filter(func(i: Dictionary) -> bool: return i.slot == slot).map(func(i: Dictionary) -> String: return i.name)


# ---------------------------------------------------------------- the user interface

# Shows on every button whether it is chosen.
func _refresh() -> void:
	var worn := hero.outfit()
	for n: String in _hero_buttons:
		_hero_buttons[n].set_pressed_no_signal(n == hero.hero_name)
	for n: String in _item_buttons:
		_item_buttons[n].set_pressed_no_signal(n in worn.values())
		_item_buttons[n].disabled = not hero.can_wear(n)
		_item_buttons[n].tooltip_text = Look.tooltip(_item_buttons[n].text) if hero.can_wear(n) else "Not made for %s yet" % Look.pretty(hero.hero_name)
	for slot: String in _none_buttons:
		_none_buttons[slot].set_pressed_no_signal(not worn.has(slot))
		_slots[slot].worn.text = _item_buttons[worn[slot]].text if worn.has(slot) else ""
	for b: Button in _clip_bar.get_children():
		b.set_pressed_no_signal(b.name == _node_name(hero.current_animation()))


func _build_ui() -> void:
	var ui := _new_ui()

	var head := HBoxContainer.new()
	head.position = Vector2(30, 22)
	head.add_theme_constant_override("separation", 10)
	head.add_child(Look.label("OneCoat", 30, Look.ORANGE.darkened(0.12), 800))
	head.add_child(Look.label("Wardrobe", 30, Look.DEEP, 800))
	ui.add_child(head)

	# left: the heroes
	var heroes := _side_panel(ui, "Heroes", Control.PRESET_TOP_LEFT, 24, 300)
	for n in OneCoatHero.hero_names():
		var b := Look.choice(Look.pretty(n), _choose_hero.bind(n))
		b.custom_minimum_size.y = 46
		b.alignment = HORIZONTAL_ALIGNMENT_LEFT
		_hero_buttons[n] = b
		heroes.add_child(b)

	# right: one section for every slot
	var clothes := _side_panel(ui, "Clothes", Control.PRESET_TOP_RIGHT, -24 - 360, 360)
	for slot: String in OneCoatHero.catalog().get("slots", []):
		_add_slot(clothes, slot)

	# bottom: animations and the two big buttons
	var bottom := PanelContainer.new()
	bottom.set_anchors_preset(Control.PRESET_BOTTOM_WIDE)
	bottom.offset_left = 24 + 300 + 20
	bottom.offset_right = -24 - 360 - 20
	bottom.offset_top = -98
	bottom.offset_bottom = -24
	bottom.add_theme_stylebox_override("panel", _tight(ui.theme.get_stylebox("panel", "PanelContainer")))
	ui.add_child(bottom)
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 12)
	bottom.add_child(row)
	var scroll := ScrollContainer.new()
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.vertical_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	row.add_child(scroll)
	_clip_bar = HBoxContainer.new()
	_clip_bar.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_clip_bar.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_clip_bar.add_theme_constant_override("separation", 8)
	scroll.add_child(_clip_bar)
	row.add_child(Look.action("Surprise me", Look.TEAL, Look.CREAM, _surprise))
	row.add_child(Look.action("Run around", Look.ORANGE, Look.INK, _run_around))
	_fill_clip_bar()
	ui.resized.connect(_fit_lists)
	_fit_lists.call_deferred()

	_hint = Look.label("Drag to turn, scroll to zoom", 16, Color(Look.TEAL, 0.8))
	_hint.set_anchors_preset(Control.PRESET_CENTER_TOP)
	_hint.grow_horizontal = Control.GROW_DIRECTION_BOTH
	_hint.offset_top = 30
	_hint.offset_left = -30
	_hint.offset_right = -30
	ui.add_child(_hint)


func _add_slot(list: VBoxContainer, slot: String) -> void:
	var items := _items_of(slot)
	if items.is_empty():
		return
	var head := Button.new()
	head.theme_type_variation = "SlotHead"
	head.text = slot + (" (beta)" if slot in BETA else "")
	head.alignment = HORIZONTAL_ALIGNMENT_LEFT
	head.focus_mode = Control.FOCUS_NONE
	head.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	head.pressed.connect(_toggle.bind(slot))
	list.add_child(head)
	var worn := Look.label("", 15, Look.SOFT)
	worn.set_anchors_preset(Control.PRESET_FULL_RECT)
	worn.offset_left = 124
	worn.offset_right = -28
	worn.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	worn.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	worn.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	head.add_child(worn)
	var mark := Look.label("–", 20, Look.TEAL, 700)
	mark.set_anchors_preset(Control.PRESET_RIGHT_WIDE)
	mark.offset_left = -20
	mark.offset_right = -4
	mark.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	mark.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
	head.add_child(mark)

	var grid := GridContainer.new()
	grid.columns = 2
	grid.add_theme_constant_override("h_separation", 8)
	grid.add_theme_constant_override("v_separation", 8)
	list.add_child(grid)
	_none_buttons[slot] = Look.choice("None", hero.take_off.bind(slot))
	grid.add_child(_none_buttons[slot])
	for item: Dictionary in OneCoatHero.catalog().items:
		if item.slot == slot:
			_item_buttons[item.name] = Look.choice(item.get("label", Look.pretty(item.name)), hero.wear.bind(item.name))
			grid.add_child(_item_buttons[item.name])
	for b in grid.get_children():
		b.add_theme_font_size_override("font_size", 17)
		b.theme_type_variation = "ItemButton"
	_slots[slot] = {"head": head, "worn": worn, "mark": mark, "grid": grid}
	if OneCoatHero.catalog().items.size() > MANY:
		_fold(slot, false)


# A click on the name of a slot. In a big wardrobe only one slot is open at a time.
func _toggle(slot: String) -> void:
	var open: bool = not _slots[slot].grid.visible
	if open and OneCoatHero.catalog().items.size() > MANY:
		for other: String in _slots:
			_fold(other, false)
	_fold(slot, open)
	_fit_lists.call_deferred()


func _fold(slot: String, open: bool) -> void:
	_slots[slot].grid.visible = open
	_slots[slot].mark.text = "–" if open else "+"


func _fill_clip_bar() -> void:
	for old in _clip_bar.get_children():
		_clip_bar.remove_child(old)
		old.queue_free()
	for clip in hero.animations():
		var b := Look.choice(Look.pretty(clip), _play.bind(clip))
		b.name = _node_name(clip)
		b.clip_text = false
		b.text_overrun_behavior = TextServer.OVERRUN_NO_TRIMMING
		b.size_flags_horizontal = Control.SIZE_FILL
		b.custom_minimum_size.x = 96
		_clip_bar.add_child(b)


func _node_name(clip: String) -> String:
	return "Clip_" + clip.validate_node_name()


func _new_ui() -> Control:
	var layer := CanvasLayer.new()
	add_child(layer)
	var ui := Control.new()
	ui.set_anchors_preset(Control.PRESET_FULL_RECT)
	ui.mouse_filter = Control.MOUSE_FILTER_IGNORE
	ui.theme = Look.theme()
	layer.add_child(ui)
	return ui


# A panel at the left or right edge with a title and a list that scrolls when it gets long.
func _side_panel(ui: Control, title: String, side: Control.LayoutPreset, left: int, width: int) -> VBoxContainer:
	var panel := PanelContainer.new()
	panel.custom_minimum_size.x = width
	panel.set_anchors_preset(side)
	panel.offset_left = left
	panel.offset_right = left + width
	panel.offset_top = 84
	ui.add_child(panel)
	var column := VBoxContainer.new()
	column.add_theme_constant_override("separation", 12)
	panel.add_child(column)
	column.add_child(Look.label(title, 22, Look.DEEP, 700))
	var scroll := ScrollContainer.new()
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	column.add_child(scroll)
	_lists.append(scroll)
	var margin := MarginContainer.new()
	margin.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.add_child(margin)
	var list := VBoxContainer.new()
	list.add_theme_constant_override("separation", 8)
	margin.add_child(list)
	return list


# The side panels are as tall as their list, but never taller than the window. Longer lists scroll.
func _fit_lists() -> void:
	for scroll in _lists:
		var list: Control = scroll.get_child(0)
		var panel: Control = scroll.get_parent().get_parent()
		var room: float = panel.get_parent().size.y - panel.position.y - 24.0 - 80.0      # 80: the title and the edges
		var wanted := list.get_combined_minimum_size().y
		scroll.custom_minimum_size.y = minf(wanted, room)
		list.add_theme_constant_override("margin_right", 8 if wanted > room else 0)      # a gap before the scroll bar
		panel.size.y = 0                            # shrinks to what the list needs


func _tight(panel: StyleBoxFlat) -> StyleBoxFlat:
	var b: StyleBoxFlat = panel.duplicate()
	b.set_content_margin_all(12)
	return b


# A full-screen message for the first start without a wardrobe. A step that starts with ">" is a command to type.
func _show_help(title: String, reason: String, steps: Array[String]) -> void:
	studio.queue_free()
	hero = null
	var ui := _new_ui()
	var center := CenterContainer.new()
	center.set_anchors_preset(Control.PRESET_FULL_RECT)
	ui.add_child(center)
	var panel := PanelContainer.new()
	panel.custom_minimum_size.x = 760
	center.add_child(panel)
	var margin := MarginContainer.new()
	for side: String in ["left", "right", "top", "bottom"]:
		margin.add_theme_constant_override("margin_" + side, 28)
	panel.add_child(margin)
	var column := VBoxContainer.new()
	column.add_theme_constant_override("separation", 16)
	margin.add_child(column)
	column.add_child(Look.label("OneCoat Wardrobe", 20, Look.ORANGE.darkened(0.12), 800))
	column.add_child(Look.label(title, 36, Look.DEEP, 800))
	column.add_child(Look.label(reason))
	var number := 1
	for step in steps:
		if step.begins_with(">"):
			var command := Look.label(step.trim_prefix("> "), 22, Look.CREAM, 700)
			command.add_theme_stylebox_override("normal", Look.box(Look.DEEP, 12, 20, 12))
			column.add_child(command)
		else:
			column.add_child(Look.label("%d.  %s" % [number, step]))
			number += 1


# 1600 x 900 pixels are tiny on a 4K screen and too much for a small laptop. Fits the window to the screen, once.
func _fit_window() -> void:
	var window := get_window()
	if Session.hero != "" or not Session.owns_window(window) or window.mode != Window.MODE_WINDOWED:
		return
	window.min_size = Vector2i(960, 540)
	var screen := DisplayServer.screen_get_usable_rect(window.current_screen).size
	window.size = Vector2i(Vector2(1600, 900) * minf(screen.x / 1600.0, screen.y / 900.0) * 0.85)
	window.move_to_center()
