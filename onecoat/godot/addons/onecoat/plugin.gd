@tool
extends EditorPlugin
## A small panel in the Godot editor. It runs "onecoat build" for the project folder this game belongs to
## and lets Godot read the new files. New models go into the folders heroes/ and clothes/, not into Godot.

const TEXT := "Put new Meshy models into the folders below, then press the button."

var panel: VBoxContainer
var status: Label
var fit: Button
var others: Array[Button] = []
var timer: Timer
var command := {}
var pid := -1


func _enter_tree() -> void:
	panel = VBoxContainer.new()
	panel.name = "OneCoat"
	panel.add_theme_constant_override("separation", 8)
	var intro := _label(TEXT)
	panel.add_child(intro)
	fit = _button("Fit all clothes", _fit_all)
	others = [
		_button("Open the report", func(): OS.shell_open(_place("report/report.html"))),
		_button("Folder: heroes", func(): OS.shell_open(_place("heroes"))),
		_button("Folder: clothes", func(): OS.shell_open(_place("clothes"))),
	]
	status = _label("")
	panel.add_child(status)
	timer = Timer.new()
	timer.wait_time = 0.5
	timer.timeout.connect(_watch)
	panel.add_child(timer)
	add_control_to_dock(DOCK_SLOT_RIGHT_BL, panel)
	_find()
	if OS.get_environment("ONECOAT_PANEL_TEST") == "1":
		_fit_all.call_deferred()


func _exit_tree() -> void:
	remove_control_from_docks(panel)
	panel.queue_free()


func _label(text: String) -> Label:
	var l := Label.new()
	l.text = text
	l.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	l.custom_minimum_size.x = 160
	return l


func _button(text: String, action: Callable) -> Button:
	var b := Button.new()
	b.text = text
	b.pressed.connect(action)
	panel.add_child(b)
	return b


func _find() -> void:
	var f := ProjectSettings.globalize_path("res://").path_join("../.onecoat/command.json").simplify_path()
	var found = JSON.parse_string(FileAccess.get_file_as_string(f)) if FileAccess.file_exists(f) else null
	command = found if found is Dictionary else {}
	fit.disabled = command.is_empty()
	for b in others:
		b.disabled = command.is_empty()
	if command.is_empty():
		status.text = "The project folder was not found. Run  onecoat build <folder>  once in a terminal."


func _place(name: String) -> String:
	return String(command.project).path_join(name)


func _fit_all() -> void:
	_find()
	if command.is_empty() or pid > 0:
		return
	var log_file := _place(".onecoat/build.log")
	if FileAccess.file_exists(log_file):
		DirAccess.remove_absolute(log_file)
	pid = OS.create_process(command.python, ["-m", "onecoat", "build", command.project, "--log", log_file])
	if pid <= 0:
		status.text = "The program did not start. Run  onecoat build <folder>  in a terminal."
		return
	fit.disabled = true
	status.text = "Working ..."
	timer.start()


func _watch() -> void:
	var log_file := _place(".onecoat/build.log")
	var lines := FileAccess.get_file_as_string(log_file).strip_edges().split("\n") if FileAccess.file_exists(log_file) else PackedStringArray()
	var last := lines[-1].strip_edges() if lines.size() else ""
	var alive := OS.is_process_running(pid)
	if alive and not last.begins_with("finished"):
		status.text = "Working ...\n" + last
		return
	timer.stop()
	pid = -1
	fit.disabled = false
	if last == "finished: ok":
		var rated := Array(lines).filter(func(l): return " green" in l).map(func(l): return l.strip_edges())
		status.text = "Done.\n" + "\n".join(rated)
		EditorInterface.get_resource_filesystem().scan()
	else:
		var why := Array(lines).filter(func(l): return l.begins_with("STOP"))
		status.text = String(why[-1]) if why else "It stopped early. Run  onecoat build  in a terminal to see why."
	print("OneCoat: ", status.text)
