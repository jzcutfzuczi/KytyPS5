#version 460
#extension GL_ARB_shader_viewport_layer_array : require

// Covers one layer with one of the colors; see BlitHelper::ClearLayers.
layout(push_constant, std430) uniform Colors { uvec4 colors[8]; } params;

layout(location = 0) flat out uvec4 color;

void main() {
	const vec2 position = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
	gl_Position         = vec4(position * 2.0 - 1.0, 0.0, 1.0);
	gl_Layer            = gl_InstanceIndex >> 3;
	color               = params.colors[gl_InstanceIndex & 7];
}
