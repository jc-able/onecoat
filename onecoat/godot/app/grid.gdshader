shader_type spatial;
// A plain colour with a line every metre, so that you see how fast you move.

uniform vec3 color : source_color = vec3(0.8);
uniform vec3 line_color : source_color = vec3(1.0);

varying vec3 world_position;
varying vec3 world_normal;

void vertex() {
	world_position = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	world_normal = normalize(MODEL_NORMAL_MATRIX * NORMAL);
}

void fragment() {
	vec3 n = abs(world_normal);
	vec2 uv = n.y > 0.5 ? world_position.xz : (n.x > n.z ? world_position.zy : world_position.xy);
	vec2 width = fwidth(uv);
	vec2 near_line = smoothstep(width * 1.5, width * 0.5, abs(fract(uv + 0.5) - 0.5));
	float fade = clamp(1.0 - max(width.x, width.y) * 6.0, 0.0, 1.0);
	ALBEDO = mix(color, line_color, max(near_line.x, near_line.y) * 0.75 * fade);
	ROUGHNESS = 0.9;
	SPECULAR = 0.2;
}
