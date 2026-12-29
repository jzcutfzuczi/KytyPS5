#version 460

// COLOR is the vector type of the attachment's components and FROM_BITS its conversion.
layout(location = 0) flat in uvec4 bits;
layout(location = 0) out COLOR color;

void main() {
	color = FROM_BITS(bits);
}
