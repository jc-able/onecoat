extends RefCounted
## What the dressing room and the playground tell each other. Static values survive a change of scene.

static var hero := ""
static var outfit := {}
static var animation := ""
static var taking_pictures := false                 # see pictures.gd


# False while the game runs inside the Godot editor: there the editor decides about the size.
static func owns_window(window: Window) -> bool:
	if DisplayServer.get_name() == "headless" or window.is_embedded():
		return false
	return not (Engine.has_method("is_embedded_in_editor") and Engine.call("is_embedded_in_editor"))


static func toggle_fullscreen(window: Window) -> void:
	if owns_window(window):
		window.mode = Window.MODE_WINDOWED if window.mode == Window.MODE_FULLSCREEN else Window.MODE_FULLSCREEN
