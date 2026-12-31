extends RefCounted
## Colours, font and rounded boxes of the user interface, all in one place.

const TEAL := Color("14646a")
const DEEP := Color("0f4c4f")
const INK := Color("0b3437")
const ORANGE := Color("f28c38")
const CREAM := Color("fdf3e3")
const SAND := Color("f3e3ca")
const MINT := Color("d8ede7")
const SOFT := Color("5f8a8a")


static func box(color: Color, radius := 12, margin_x := 14, margin_y := 9, border := 0, border_color := ORANGE) -> StyleBoxFlat:
	var b := StyleBoxFlat.new()
	b.bg_color = color
	b.set_corner_radius_all(radius)
	b.set_border_width_all(border)
	b.border_color = border_color
	b.content_margin_left = margin_x
	b.content_margin_right = margin_x
	b.content_margin_top = margin_y
	b.content_margin_bottom = margin_y
	return b


static func theme() -> Theme:
	var t := Theme.new()
	t.default_font = font(500)
	t.default_font_size = 18
	t.set_color("font_color", "Label", INK)

	var panel := box(CREAM, 22, 20, 18)
	panel.shadow_color = Color(DEEP, 0.16)
	panel.shadow_size = 18
	panel.shadow_offset = Vector2(0, 6)
	t.set_stylebox("panel", "PanelContainer", panel)

	t.set_stylebox("normal", "Button", box(SAND))
	t.set_stylebox("hover", "Button", box(SAND.lerp(ORANGE, 0.28)))
	t.set_stylebox("pressed", "Button", box(ORANGE))
	t.set_stylebox("hover_pressed", "Button", box(ORANGE.lightened(0.12)))
	t.set_stylebox("disabled", "Button", box(Color(SAND, 0.45)))
	t.set_stylebox("focus", "Button", StyleBoxEmpty.new())
	for state: String in ["font_color", "font_hover_color", "font_pressed_color", "font_hover_pressed_color", "font_focus_color"]:
		t.set_color(state, "Button", INK)
	t.set_color("font_disabled_color", "Button", Color(INK, 0.35))

	t.set_type_variation("ItemButton", "Button")    # the clothes: less room at the sides, for long names
	for state: String in ["normal", "hover", "pressed", "hover_pressed", "disabled"]:
		var narrow: StyleBoxFlat = t.get_stylebox(state, "Button").duplicate()
		narrow.content_margin_left = 6
		narrow.content_margin_right = 6
		t.set_stylebox(state, "ItemButton", narrow)

	t.set_type_variation("SlotHead", "Button")      # the name of a slot, a click folds or unfolds it
	t.set_stylebox("normal", "SlotHead", box(Color(SAND, 0.0), 10, 2, 7))
	t.set_stylebox("hover", "SlotHead", box(SAND, 10, 2, 7))
	t.set_stylebox("pressed", "SlotHead", box(SAND, 10, 2, 7))
	t.set_font("font", "SlotHead", font(700))
	for state: String in ["font_color", "font_hover_color", "font_pressed_color"]:
		t.set_color(state, "SlotHead", TEAL)

	t.set_stylebox("panel", "TooltipPanel", box(DEEP, 8, 10, 6))
	t.set_color("font_color", "TooltipLabel", CREAM)
	t.set_font_size("font_size", "TooltipLabel", 16)

	for bar: String in ["VScrollBar", "HScrollBar"]:
		t.set_stylebox("scroll", bar, box(Color(TEAL, 0.08), 5, 4, 4))
		t.set_stylebox("scroll_focus", bar, box(Color(TEAL, 0.08), 5, 4, 4))
		t.set_stylebox("grabber", bar, box(Color(TEAL, 0.35), 5, 4, 4))
		t.set_stylebox("grabber_highlight", bar, box(Color(TEAL, 0.55), 5, 4, 4))
		t.set_stylebox("grabber_pressed", bar, box(TEAL, 5, 4, 4))
	return t


## A friendly font that is already on the computer. No font file needed.
static func font(weight: int) -> SystemFont:
	var f := SystemFont.new()
	f.font_names = PackedStringArray(["Avenir Next", "Segoe UI", "Nunito", "Ubuntu", "Noto Sans", "sans-serif"])
	f.font_weight = weight
	return f


static func label(text: String, size := 18, color := INK, weight := 500) -> Label:
	var l := Label.new()
	l.text = text
	l.add_theme_font_size_override("font_size", size)
	l.add_theme_color_override("font_color", color)
	if weight != 500:
		l.add_theme_font_override("font", font(weight))
	return l


## A button that stays orange while it is chosen.
static func choice(text: String, when_pressed: Callable) -> Button:
	var b := Button.new()
	b.text = text
	b.tooltip_text = tooltip(text)
	b.toggle_mode = true
	b.focus_mode = Control.FOCUS_NONE
	b.clip_text = true                              # long names end with "..." and show up whole in the tooltip
	b.text_overrun_behavior = TextServer.OVERRUN_TRIM_ELLIPSIS
	b.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	b.pressed.connect(when_pressed)
	return b


## Only names that may not fit on their button need a tooltip.
static func tooltip(text: String) -> String:
	return text if text.length() > 16 else ""


## A big button that does something.
static func action(text: String, color: Color, text_color: Color, when_pressed: Callable) -> Button:
	var b := Button.new()
	b.text = text
	b.focus_mode = Control.FOCUS_NONE
	b.mouse_default_cursor_shape = Control.CURSOR_POINTING_HAND
	b.add_theme_font_override("font", font(700))
	b.add_theme_stylebox_override("normal", box(color, 14, 22, 12))
	b.add_theme_stylebox_override("hover", box(color.lightened(0.12), 14, 22, 12))
	b.add_theme_stylebox_override("pressed", box(color.darkened(0.12), 14, 22, 12))
	for state: String in ["font_color", "font_hover_color", "font_pressed_color", "font_hover_pressed_color"]:
		b.add_theme_color_override(state, text_color)
	b.pressed.connect(when_pressed)
	return b


## "Hair_Short_02" -> "Hair Short 02", "walking" -> "Walking"
static func pretty(text: String) -> String:
	return text.replace("_", " ").replace("|", " ").capitalize()
