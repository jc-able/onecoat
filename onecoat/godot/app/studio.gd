extends Node3D
## The hero on a turntable, with soft light and a camera. Used by the dressing room and by the picture mode.

const DISC := 0.07                                  # height of the turntable

@onready var hero: OneCoatHero = $Turntable/Hero
@onready var camera: Camera3D = $Camera
@onready var _turntable: Node3D = $Turntable


func _ready() -> void:
	if RenderingServer.get_rendering_device() == null:      # the simple renderer for old computers adds lights up brighter
		$KeyLight.light_energy *= 0.3


## Puts the camera in place.
## angle: degrees around the hero, 0 = front, 90 = the hero's left side, 180 = back
## zoom:  1 = the whole body, 2 = twice as close
## look:  height the camera looks at, 0 = feet, 1 = top of the head
## space: free room above and below the hero, as a part of the picture (for the user interface)
func frame(angle: float, zoom: float, look := 0.5, space := Vector2(0.09, 0.11), pitch := 5.0, side := 0.0) -> void:
	_turntable.rotation.y = -deg_to_rad(angle)
	var wide := hero.height / 1.7                   # a small hero gets a small turntable
	for part: Node3D in [$Rim, $SoftShadow, $Turntable/Disc, $Turntable/FrontMark]:
		part.scale = Vector3(wide, 1, wide)
	$Turntable/FrontMark.position.z = 0.57 * wide
	var size := get_viewport().get_visible_rect().size
	var tall := hero.height / (1.0 - space.x - space.y)
	var seen := maxf(tall, hero.height * 0.75 * size.y / maxf(size.x, 1.0)) / zoom      # metres from the lower to the upper edge
	var distance := seen * 0.5 / tan(deg_to_rad(camera.fov * 0.5))
	var target := Vector3(0, DISC + hero.height * look + seen * (space.x - space.y) * 0.5, 0)
	camera.rotation.x = -deg_to_rad(pitch)
	camera.position = target + camera.basis.z * distance + camera.basis.x * hero.height * side


## How many metres of the scene one pixel shows, at the distance of the hero.
func metres_per_pixel() -> float:
	var distance := Vector2(camera.position.x, camera.position.z).length()
	return 2.0 * distance * tan(deg_to_rad(camera.fov * 0.5)) / get_viewport().get_visible_rect().size.y
