#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {

uint32_t TypeBvh8Result(EmitterState& s) {
	if (s.bvh8_result_type == 0) {
		const auto v = TypeU32Vector(s, 4);
		s.bvh8_result_type = s.builder.Type(spv::OpTypeStruct, v, v, v, v, TypeU32(s));
	}
	return s.bvh8_result_type;
}

namespace {
using Vec3 = std::array<uint32_t, 3>;

struct Bvh8Emitter {
	EmitterState& s;
	const uint32_t u = TypeU32(s), f = TypeF32(s), b = TypeBool(s), w = TypeU64(s);
	const uint32_t v4 = TypeU32Vector(s, 4), v3 = TypeF32Vector(s, 3);
	uint32_t triangle_function = 0, boxes_function = 0;
	// The instance this invocation entered last: its node, its tree, a hash of the ray, and the
	// distance up to which the walk is known to hold no further hit (the shortest ray and the
	// closest reported hit since).
	uint32_t entered_node = 0, entered_tree = 0, entered_ray = 0, entered_clear = 0;

	uint32_t C(uint32_t x) { return ConstantU32(s, x); }
	uint32_t And(uint32_t x, uint32_t y) { return Binary(s, spv::OpBitwiseAnd, u, x, y); }
	uint32_t Or(uint32_t x, uint32_t y) { return Binary(s, spv::OpBitwiseOr, u, x, y); }
	uint32_t Add(uint32_t x, uint32_t y) { return EmitAddU32(s, x, y); }
	uint32_t Sub(uint32_t x, uint32_t y) { return Binary(s, spv::OpISub, u, x, y); }
	uint32_t Shl(uint32_t x, uint32_t n) { return Binary(s, spv::OpShiftLeftLogical, u, x, C(n)); }
	uint32_t Shr(uint32_t x, uint32_t n) { return Binary(s, spv::OpShiftRightLogical, u, x, C(n)); }
	uint32_t Field(uint32_t x, uint32_t offset, uint32_t width) {
		return offset + width == 32 ? Shr(x, offset) : And(offset == 0 ? x : Shr(x, offset), C((1u << width) - 1));
	}
	uint32_t Eq(uint32_t x, uint32_t y) { return Binary(s, spv::OpIEqual, b, x, y); }
	uint32_t Ne(uint32_t x, uint32_t y) { return Binary(s, spv::OpINotEqual, b, x, y); }
	uint32_t Both(uint32_t x, uint32_t y) { return Binary(s, spv::OpLogicalAnd, b, x, y); }
	uint32_t Either(uint32_t x, uint32_t y) { return Binary(s, spv::OpLogicalOr, b, x, y); }
	uint32_t Not(uint32_t x) { return Unary(s, spv::OpLogicalNot, b, x); }
	uint32_t Bit(uint32_t x, uint32_t n) { return Ne(And(x, C(1u << n)), C(0)); }
	uint32_t Choose(uint32_t condition, uint32_t x, uint32_t y) { return Select(s, u, condition, x, y); }
	uint32_t Float(uint32_t x) { return Unary(s, spv::OpBitcast, f, x); }
	uint32_t Raw(uint32_t x) { return Unary(s, spv::OpBitcast, u, x); }
	uint32_t Fop(spv::Op op, uint32_t x, uint32_t y) { return Binary(s, op, f, x, y); }
	uint32_t Fcmp(spv::Op op, uint32_t x, uint32_t y) { return Binary(s, op, b, x, y); }
	uint32_t Min(uint32_t x, uint32_t y) { return EmitGlsl<GLSLstd450FMin, IR::Type::F32>(s, x, y); }
	uint32_t Max(uint32_t x, uint32_t y) { return EmitGlsl<GLSLstd450FMax, IR::Type::F32>(s, x, y); }
	uint32_t Extract(uint32_t type, uint32_t value, uint32_t index) {
		const auto id = s.builder.AllocateId();
		s.builder.AddFunction(spv::OpCompositeExtract, type, id, value, index);
		return id;
	}
	uint32_t Make(uint32_t type, std::span<const uint32_t> values) {
		const auto id = s.builder.AllocateId();
		s.builder.AddFunction(spv::OpCompositeConstruct, type, id, values);
		return id;
	}
	uint32_t Make4(uint32_t x, uint32_t y, uint32_t z, uint32_t t) {
		return Make(v4, std::array{x, y, z, t});
	}
	Vec3 Unpack3(uint32_t value) {
		return {Extract(f, value, 0), Extract(f, value, 1), Extract(f, value, 2)};
	}
	uint32_t Word(uint32_t block, uint32_t index) { return BvhNodeWord(s, block, index); }
	uint32_t Call(uint32_t type, uint32_t function, std::span<const uint32_t> args) {
		const auto id = s.builder.AllocateId();
		std::vector<uint32_t> call {spv::OpFunctionCall, type, id, function};
		call.insert(call.end(), args.begin(), args.end());
		s.builder.AddFunction(call);
		return id;
	}
	std::vector<uint32_t> Begin(uint32_t& function, const char* name, uint32_t result,
	                            std::span<const uint32_t> types) {
		function = s.builder.AllocateId();
		s.builder.AddName(function, name);
		s.builder.AddFunction(spv::OpFunction, result, function, spv::FunctionControlMaskNone,
		    s.builder.Type(spv::OpTypeFunction, result, types));
		std::vector<uint32_t> args;
		for (auto type: types) {
			args.push_back(s.builder.AllocateId());
			s.builder.AddFunction(spv::OpFunctionParameter, type, args.back());
		}
		EmitLabel(s, s.builder.AllocateId());
		return args;
	}
	void End(uint32_t result) {
		s.builder.AddFunction(spv::OpReturnValue, result);
		s.builder.AddFunction(spv::OpFunctionEnd);
	}
	uint32_t Result(const std::array<uint32_t, 10>& dst, const Vec3& org, const Vec3& dir,
	                uint32_t instance) {
		const std::array groups {Make4(dst[0], dst[1], dst[2], dst[3]),
		    Make4(dst[4], dst[5], dst[6], dst[7]), Make4(dst[8], dst[9], Raw(org[0]), Raw(org[1])),
		    Make4(Raw(org[2]), Raw(dir[0]), Raw(dir[1]), Raw(dir[2])), instance};
		return Make(TypeBvh8Result(s), groups);
	}
	uint32_t NormalizeFlags(uint32_t flags) {
		flags = Choose(Bit(flags, 2), And(flags, C(~0x30u)), flags);
		return Or(flags, Choose(Eq(And(flags, C(0x30)), C(0x30)), C(0x100), C(0)));
	}

	void DefineTriangle() {
		const auto a = Begin(triangle_function, "trinity_triangle", v4,
		    std::array{w, u, u, u, v3, v3});
		const auto block = BvhNode(s, a[0]), slot = a[1], flags = a[2], descriptor = a[3];
		const auto origin = Unpack3(a[4]), direction = Unpack3(a[5]);
		const auto flag_word = Word(block, C(15));
		const auto remap = Binary(s, spv::OpShiftRightLogical, u, flag_word, Shl(slot, 3));
		const auto bary = Bit(descriptor, 24);
		const auto pointer_flags = Both(bary, Bit(descriptor, 23));
		const auto tri_flags = Choose(pointer_flags, remap, C(0));
		const auto procedural = Bit(tri_flags, 6);
		const auto raw = EmitValueOrDefaultIfCondition(s, Not(procedural), v4,
		    Make4(C(0), C(0x3f800000), C(0x3f800000), C(0x3f800000)), [&] {
			std::array<Vec3, 3> positions;
			// Slot 0 is triangle (0,1,2) and slot 1 is (1,3,2), at three words per vertex.
			const std::array starts {Binary(s, spv::OpIMul, u, slot, C(3)),
			    Choose(Eq(slot, C(0)), C(3), C(9)), C(6)};
			for (uint32_t vertex = 0; vertex < 3; ++vertex)
				for (uint32_t axis = 0; axis < 3; ++axis)
					positions[vertex][axis] = Float(Word(block, Add(starts[vertex], C(axis))));
			return EmitBvhTriangle(s, positions, origin, direction, remap, Add(flag_word, slot), bary);
		});
		std::array<uint32_t, 4> result;
		for (uint32_t i = 0; i < 4; ++i) result[i] = Extract(u, raw, i);
		auto missed = Eq(result[0], C(0x7f800000));
		const auto flip = Both(Both(Not(procedural), Not(missed)),
		    Binary(s, spv::OpLogicalNotEqual, b, Bit(flags, 3), Bit(tri_flags, 5)));
		for (uint32_t i = 0; i < 4; ++i)
			result[i] = Binary(s, spv::OpBitwiseXor, u, result[i],
			    Choose(i < 2 ? flip : Both(flip, bary), C(0x80000000), C(0)));
		const auto front = Fcmp(spv::OpFOrdGreaterThan, Float(result[1]), ConstantF32Value(s, 0.0f));
		const auto opaque = Both(Either(Bit(tri_flags, 7), Bit(flags, 0)), Not(Bit(flags, 1)));
		missed = Either(missed, Either(Both(opaque, Bit(flags, 6)), Both(Not(opaque), Bit(flags, 7))));
		missed = Either(missed, Both(Both(Not(Bit(tri_flags, 4)), Not(procedural)),
		    Select(s, b, front, Bit(flags, 5), Bit(flags, 4))));
		missed = Either(missed, Select(s, b, procedural, Bit(flags, 9), Bit(flags, 8)));
		const auto sign = [&](uint32_t value, uint32_t enabled) {
			return Choose(pointer_flags, Or(And(value, C(0x7fffffff)),
			    Choose(enabled, C(0x80000000), C(0))), value);
		};
		result[2] = sign(result[2], Either(Not(opaque), procedural));
		result[3] = sign(result[3], Not(opaque));
		const std::array miss {C(0x7f800000), C(0x3f800000), Choose(bary, C(0), C(~0u)), C(0)};
		for (uint32_t i = 0; i < 4; ++i) result[i] = Choose(missed, miss[i], result[i]);
		End(Make(v4, result));
	}

	uint32_t Instance(uint32_t node, uint32_t block, uint32_t tree, uint32_t flags, uint32_t mask,
	                  uint32_t extent, Vec3 org, Vec3 dir) {
		const auto lo = Word(block, C(12)), hi = Word(block, C(13));
		const auto inst_flags = Shr(hi, 22);
		auto merged = Or(And(Or(flags, inst_flags), C(0x3f0)), And(inst_flags, C(4)));
		merged = Or(merged, And(Binary(s, spv::OpBitwiseXor, u, flags, inst_flags), C(8)));
		merged = Or(merged, Choose(Either(Bit(flags, 0), Both(Bit(inst_flags, 0), Not(Bit(flags, 1)))), C(1), C(0)));
		merged = Or(merged, Choose(Either(Bit(flags, 1), Both(Bit(inst_flags, 1), Not(Bit(flags, 0)))), C(2), C(0)));
		const auto user = Word(block, C(15));
		std::array<uint32_t, 10> dst;
		dst.fill(C(~0u));
		dst[2] = lo;
		dst[3] = Or(And(hi, C(0x3fffff)), Shl(merged, 22));
		dst[6] = And(user, C(0xffffff));
		const auto ray = RayHash(org, dir);
		const auto entered = Both(Ne(And(mask, Shr(user, 24)), C(0)), Not(Repeated(node, block, tree, ray, extent)));
		EmitIfCondition(s, entered, [&] {
			Store(entered_node, node);
			Store(entered_tree, tree);
			Store(entered_ray, ray);
			Store(entered_clear, extent);
		});
		dst[7] = Choose(entered, Word(block, C(14)), C(~0u));
		Vec3 transformed_org, transformed_dir;
		for (uint32_t axis = 0; axis < 3; ++axis) {
			Vec3 row;
			for (uint32_t i = 0; i < 3; ++i) row[i] = Float(Word(block, C(axis * 4 + i)));
			const auto dot = [&](const Vec3& value) {
				return Fop(spv::OpFAdd, Fop(spv::OpFAdd, Fop(spv::OpFMul, row[0], value[0]),
				    Fop(spv::OpFMul, row[1], value[1])), Fop(spv::OpFMul, row[2], value[2]));
			};
			transformed_org[axis] = Fop(spv::OpFAdd, dot(org), Float(Word(block, C(axis * 4 + 3))));
			transformed_dir[axis] = dot(dir);
		}
		return Result(dst, transformed_org, transformed_dir, C(1));
	}

	uint32_t Private(uint32_t type) {
		return s.builder.DefineGlobalVariable(TypePointer(s, spv::StorageClassPrivate, type),
		    spv::StorageClassPrivate, s.builder.Constant(spv::OpConstantNull, type));
	}
	uint32_t Load(uint32_t type, uint32_t variable) { return Unary(s, spv::OpLoad, type, variable); }
	void Store(uint32_t variable, uint32_t value) { s.builder.AddFunction(spv::OpStore, variable, value); }
	uint32_t RayHash(const Vec3& org, const Vec3& dir) {
		auto hash = C(0x9e3779b9);
		for (const auto value: {org[0], org[1], org[2], dir[0], dir[1], dir[2]}) {
			hash = Binary(s, spv::OpIMul, u, Binary(s, spv::OpBitwiseXor, u, hash, Raw(value)), C(0x01000193));
			hash = Binary(s, spv::OpBitwiseXor, u, hash, Shr(hash, 15));
		}
		return hash;
	}
	uint32_t Repeated(uint32_t node, uint32_t block, uint32_t tree, uint32_t ray, uint32_t extent);
	void Shorten(uint32_t distance) {
		const auto clear = Load(f, entered_clear);
		Store(entered_clear, Select(s, f, Fcmp(spv::OpFOrdLessThan, distance, clear), distance, clear));
	}
	// The combinations of a child's four flags (opaque, non-opaque, triangles, procedural) the ray
	// flags cull, one bit each. A child that is both opaque and non-opaque is empty.
	uint32_t CulledFlags(uint32_t flags) {
		const auto all = [&](uint32_t bit) {
			const auto mask = s.builder.AllocateId();
			s.builder.AddFunction(spv::OpBitFieldSExtract, TypeI32(s), mask, Unary(s, spv::OpBitcast, TypeI32(s), flags),
			    C(bit), C(1));
			return Unary(s, spv::OpBitcast, u, mask);
		};
		const auto inverse = [&](uint32_t mask) { return Unary(s, spv::OpNot, u, mask); };
		const auto force_opaque = all(0), force_nonopaque = all(1);
		const auto opaque = And(Or(C(0xaaaa), force_opaque), inverse(force_nonopaque));
		const auto nonopaque = And(Or(C(0xcccc), force_nonopaque), inverse(force_opaque));
		return Or(Or(Or(And(opaque, all(6)), And(nonopaque, all(7))),
		    Or(And(C(0xf0f0), all(8)), And(C(0xff00), all(9)))), C(0x8888));
	}
	void DefineBoxes();
	void DefineIntersect();
};

// Scenes place the same mesh several times at the same spot (Saros has seven copies of a large one in
// its first hall), and every ray walked each copy. A copy of the instance walked last, same tree and
// same transform, has no hit closer than the ones reported then. Once the ray is that short, its node
// is reported as masked out. A hit the shader rejected leaves the ray longer, so the copy is walked.
uint32_t Bvh8Emitter::Repeated(uint32_t node, uint32_t block, uint32_t tree, uint32_t ray,
                               uint32_t extent) {
	const auto last = Load(w, entered_node);
	const auto comparable = Both(Both(Ne(last, ConstantU64(s, 0)), Ne(last, node)),
	    Both(Both(Eq(Load(w, entered_tree), tree), Eq(Load(u, entered_ray), ray)),
	        // The shader divides the hit distance itself: allow for its rounding.
	        Fcmp(spv::OpFOrdLessThanEqual, extent, Fop(spv::OpFMul, Load(f, entered_clear),
	            ConstantF32Value(s, 1.000001f)))));
	return EmitValueOrDefaultIfCondition(s, comparable, b, ConstantBool(s, false), [&] {
		const auto last_block = BvhNode(s, last);
		auto difference = C(0);
		for (uint32_t i = 0; i < 16; ++i)
			difference = Or(difference, Binary(s, spv::OpBitwiseXor, u, Word(block, C(i)), Word(last_block, C(i))));
		return Eq(difference, C(0));
	});
}

void Bvh8Emitter::DefineBoxes() {
	const auto result_type = s.builder.Type(spv::OpTypeStruct, v4, v4);
	const auto a = Begin(boxes_function, "trinity_box_slot", result_type,
	    std::array{w, w, b, b, u, u, f, v3, v3});
	// a[4]: bit n is set when a child with the flags n is culled (see CulledFlags).
	const auto first = BvhNode(s, a[0]), full = a[2], compressed = a[3];
	const auto culled = a[4], descriptor = a[5], extent = a[6];
	const auto org = Unpack3(a[7]), inverse = Unpack3(a[8]);
	const auto zero = ConstantF32Value(s, 0.0f), infinity = ConstantF32(s, 0x7f800000);
	const auto format = Choose(compressed, C(0), Choose(full, C(1), C(2)));
	// The four children, unrolled: fixed offsets let the driver load a node once and unpack a field
	// in two or three instructions. Every traversal step runs this up to twice.
	const auto children_type = s.builder.Type(spv::OpTypeStruct, v3, v3, v3, v3, v3, v3, v3, v3, v4, v4);
	const auto children = EmitIndexSwitch(s, format, 3, children_type, [&](uint32_t encoding) {
		std::array<Vec3, 8> bounds;
		std::array<uint32_t, 4> nodes, child_flags;
		child_flags.fill(C(0));
		if (encoding == 0) {
			std::array<uint32_t, 16> words;
			for (uint32_t i = 0; i < 16; ++i) words[i] = Word(first, C(i));
			const auto bits = [&](uint32_t offset, uint32_t width) {
				const auto word = offset / 32, shift = offset % 32;
				if (shift + width <= 32) return Field(words[word], shift, width);
				return And(Or(Shr(words[word], shift), Shl(words[word + 1], 32 - shift)), C((1u << width) - 1));
			};
			// A bound is a sign and 17 magnitude bits in units of 2^(exponent - 143). Minima round
			// down and maxima up: a magnitude that rounds away from zero takes one unit more.
			Vec3 up, down;
			for (uint32_t axis = 0; axis < 3; ++axis) {
				const auto exponent = EmitGlsl<GLSLstd450UMax, IR::Type::U32>(s, bits(56 + axis * 8, 8), C(17));
				up[axis] = Float(Shl(Sub(exponent, C(16)), 23));
				down[axis] = Unary(s, spv::OpFNegate, f, up[axis]);
			}
			auto prefix = bits(0, 29);
			for (uint32_t child = 0; child < 4; ++child) {
				const auto kind = bits(29 + child * 3, 3);
				nodes[child] = Or(Shl(prefix, 3), kind);
				child_flags[child] = bits(41 + child * 4, child == 3 ? 3 : 4);
				prefix = Add(prefix, Choose(Eq(kind, C(2)), C(4),
				    Choose(Either(Either(Eq(kind, C(3)), Eq(kind, C(5))), Eq(kind, C(6))), C(2), C(1))));
				for (uint32_t component = 0; component < 6; ++component) {
					const bool minimum = component < 3;
					const auto packed = bits(80 + child * 108 + component * 18, 18);
					const auto negative = Bit(packed, 17);
					// ~m is -(m + 1).
					const auto units = Binary(s, spv::OpBitwiseXor, u, And(packed, C(0x1ffff)),
					    minimum ? Choose(negative, C(~0u), C(0)) : Choose(negative, C(0), C(~0u)));
					bounds[child * 2 + component / 3][component % 3] = Fop(spv::OpFMul,
					    Unary(s, spv::OpConvertSToF, f, units), (minimum ? up : down)[component % 3]);
				}
			}
		} else {
			for (uint32_t child = 0; child < 4; ++child) nodes[child] = Word(first, C(child));
			if (encoding == 1) {
				// A child's six bounds never cross the 16-word block boundary.
				const auto second = BvhNode(s, a[1]);
				for (uint32_t child = 0; child < 4; ++child)
					for (uint32_t component = 0; component < 6; ++component)
						bounds[child * 2 + component / 3][component % 3] = Float(Word(child < 2 ? first : second,
						    C((4 + child * 6 + component) % 16)));
			} else {
				for (uint32_t child = 0; child < 4; ++child)
					for (uint32_t pair = 0; pair < 3; ++pair) {
						const auto value = EmitGlsl<GLSLstd450UnpackHalf2x16, IR::Type::F32x2>(s,
						    Word(first, C(4 + pair + child * 3)));
						for (uint32_t half = 0; half < 2; ++half) {
							const auto component = pair * 2 + half;
							bounds[child * 2 + component / 3][component % 3] = Extract(f, value, half);
						}
					}
			}
		}
		std::array<uint32_t, 10> members;
		for (uint32_t i = 0; i < 8; ++i) members[i] = Make(v3, bounds[i]);
		members[8] = Make(v4, nodes);
		members[9] = Make(v4, child_flags);
		return Make(children_type, members);
	});
	const auto all_nodes = Extract(v4, children, 8), all_flags = Extract(v4, children, 9);
	const auto heuristic = And(Shr(descriptor, 21), C(3));
	const auto grow = And(Shr(descriptor, 23), C(255));
	const auto largest = Eq(heuristic, C(1)), midpoint = Eq(heuristic, C(2));
	Vec3 forward;
	for (uint32_t axis = 0; axis < 3; ++axis)
		forward[axis] = Fcmp(spv::OpFOrdGreaterThanEqual, inverse[axis], zero);
	std::array<uint32_t, 4> nodes, keys;
	for (uint32_t child = 0; child < 4; ++child) {
		const auto lo_bound = Unpack3(Extract(v3, children, child * 2));
		const auto hi_bound = Unpack3(Extract(v3, children, child * 2 + 1));
		const auto child_flags = Extract(u, all_flags, child);
		Vec3 entries, exits;
		auto valid = Eq(And(Binary(s, spv::OpShiftRightLogical, u, culled, child_flags), C(1)), C(0));
		for (uint32_t axis = 0; axis < 3; ++axis) {
			valid = Both(valid, Fcmp(spv::OpFOrdLessThanEqual, lo_bound[axis], hi_bound[axis]));
			const auto lo = Fop(spv::OpFMul, Fop(spv::OpFSub, lo_bound[axis], org[axis]), inverse[axis]);
			const auto hi = Fop(spv::OpFMul, Fop(spv::OpFSub, hi_bound[axis], org[axis]), inverse[axis]);
			entries[axis] = Select(s, f, forward[axis], lo, hi);
			exits[axis] = Select(s, f, forward[axis], hi, lo);
		}
		const auto entry = Max(Max(entries[0], entries[1]), entries[2]);
		const auto exit = Min(Min(exits[0], exits[1]), exits[2]);
		const auto exit_bits = Raw(Select(s, f, Fcmp(spv::OpFOrdEqual, exit, zero), zero, exit));
		const auto grown = Float(EmitGlsl<GLSLstd450UMin, IR::Type::U32>(s,
		    Add(exit_bits, grow), C(0x7f800000)));
		valid = Both(valid, Both(Fcmp(spv::OpFOrdGreaterThanEqual, exit, zero),
		    Both(Fcmp(spv::OpFOrdLessThan, entry, extent), Fcmp(spv::OpFOrdLessThanEqual, entry, grown))));
		const auto key = EmitValueOrDefaultIfCondition(s, Either(largest, midpoint), f, Max(entry, zero), [&] {
			return Select(s, f, midpoint, Fop(spv::OpFAdd, entry, exit),
			    Unary(s, spv::OpFNegate, f, Fop(spv::OpFSub, exit, entry)));
		});
		nodes[child] = Choose(valid, Extract(u, all_nodes, child), C(~0u));
		keys[child] = Raw(Select(s, f, valid, key, infinity));
	}
	End(Make(result_type, std::array{Make(v4, nodes), Make(v4, keys)}));
}

void Bvh8Emitter::DefineIntersect() {
	const auto result_type = TypeBvh8Result(s);
	const auto a = Begin(s.bvh8_intersect_function, "trinity_bvh_intersect", result_type,
	    std::array{v4, w, u, f, u, v3, v3});
	const auto descriptor = a[0], encoded_base = a[1], node = a[2], extent = a[3], mask = a[4];
	const auto org = Unpack3(a[5]), dir = Unpack3(a[6]);
	std::array<uint32_t, 4> d;
	for (uint32_t i = 0; i < 4; ++i) d[i] = Extract(u, descriptor, i);
	const auto kind = And(node, C(7));
	const auto triangle = Binary(s, spv::OpULessThan, b, kind, C(2));
	const auto instance = Eq(kind, C(6));
	const auto full = Either(Eq(kind, C(2)), Eq(kind, C(5)));
	const auto big = Either(Eq(kind, C(2)), Eq(kind, C(3)));
	const auto compressed = Both(Not(full), Bit(d[3], 20));
	const auto flags = NormalizeFlags(Choose(Bit(d[3], 23),
	    Unary(s, spv::OpUConvert, u, Binary(s, spv::OpShiftRightLogical, w, encoded_base, C(54))), C(0)));
	const auto base = Binary(s, spv::OpShiftLeftLogical, w, PackU64(s, d[0], And(d[1], C(255))), C(8));
	const auto lane_base = Binary(s, spv::OpShiftLeftLogical, w,
	    Binary(s, spv::OpBitwiseAnd, w, encoded_base, ConstantU64(s, (uint64_t{1} << 54) - 1)), C(3));
	const auto offset = Binary(s, spv::OpShiftLeftLogical, w, Unary(s, spv::OpUConvert, w, Shr(node, 3)), C(6));
	const auto address = Binary(s, spv::OpIAdd, w, base, Binary(s, spv::OpIAdd, w, lane_base, offset));
	const auto capacity = Binary(s, spv::OpIAdd, w,
	    PackU64(s, d[2], And(d[3], C(0x3ff))), ConstantU64(s, 1));
	const auto limit = Binary(s, spv::OpIAdd, w, base,
	    Binary(s, spv::OpShiftLeftLogical, w, capacity, C(6)));
	auto valid = Both(Eq(Shr(d[3], 28), C(8)),
	    Eq(And(Unary(s, spv::OpUConvert, u, encoded_base), C(7)), C(0)));
	valid = Both(valid, Both(Ne(kind, C(7)), Either(Not(instance), Bit(d[3], 22))));
	valid = Both(valid, Not(Unary(s, spv::OpIsNan, b, extent)));
	for (uint32_t i = 0; i < 3; ++i) {
		valid = Both(valid, Not(Either(Unary(s, spv::OpIsNan, b, org[i]), Unary(s, spv::OpIsInf, b, org[i]))));
		valid = Both(valid, Not(Unary(s, spv::OpIsNan, b, dir[i])));
	}
	const auto opaque = Bit(flags, 0), nonopaque = Bit(flags, 1);
	valid = Both(valid, Not(Either(Either(Both(opaque, Bit(flags, 6)), Both(nonopaque, Bit(flags, 7))),
	    Both(Bit(flags, 6), Bit(flags, 7)))));
	const auto fetch_size = Select(s, w, full, ConstantU64(s, 128), ConstantU64(s, 64));
	const auto present = [&](uint32_t pointer) { return Ne(pointer, ConstantU64(s, 0)); };
	const auto usable = [&](uint32_t at) {
		const auto end = Binary(s, spv::OpIAdd, w, at, fetch_size);
		return Both(valid, Both(Binary(s, spv::OpULessThanEqual, b, end, limit),
		    Binary(s, spv::OpULessThanEqual, b, end, ConstantU64(s, (uint64_t{1} << 48) - 1))));
	};
	const auto first = EmitValueOrDefaultIfCondition(s, usable(address), w, ConstantU64(s, 0),
	    [&] { return GetBdaPointer(s, address); });
	// The pointer to `at` + `offset`, given that of `at`: only another page needs its own lookup.
	const auto follow = [&](uint32_t at, uint32_t pointer, uint32_t offset, uint32_t enabled) {
		const auto next = Binary(s, spv::OpIAdd, w, at, offset);
		const auto same = Eq(And(Binary(s, spv::OpBitwiseXor, u, Unary(s, spv::OpUConvert, u, at),
		    Unary(s, spv::OpUConvert, u, next)), C(~(static_cast<uint32_t>(BufferCache::CACHING_PAGESIZE) - 1u))), C(0));
		const auto entries = Select(s, w, Both(enabled, present(pointer)),
		    Binary(s, spv::OpIAdd, w, pointer, offset), ConstantU64(s, 0));
		return EmitValueOrDefaultIfCondition(s, Both(enabled, Not(same)), w, entries,
		    [&] { return GetBdaPointer(s, next); });
	};
	const auto tail = [&](uint32_t at, uint32_t pointer) {
		return follow(at, pointer, ConstantU64(s, 64), Both(full, present(pointer)));
	};
	const auto second = tail(address, first);
	const auto available = Both(present(first), Either(Not(full), present(second)));
	const auto block = BvhNode(s, first);
	std::array<uint32_t, 10> invalid;
	invalid.fill(C(~0u));
	for (uint32_t slot = 0; slot < 2; ++slot) {
		invalid[slot * 4] = Choose(triangle, C(0x7f800000), C(~0u));
		invalid[slot * 4 + 1] = Choose(triangle, C(0x3f800000), C(~0u));
		invalid[slot * 4 + 3] = Choose(triangle, C(0), C(~0u));
	}
	const auto default_result = Result(invalid, org, dir, C(0));
	const auto value = EmitValueOrDefaultIfCondition(s, Both(instance, available), result_type, default_result, [&] {
		return Instance(first, block, encoded_base, flags, mask, extent, org, dir);
	});
	const auto result = EmitValueOrDefaultIfCondition(s, Both(Not(instance), valid), result_type, value, [&] {
		Shorten(extent);
		const auto second_address = Binary(s, spv::OpIAdd, w, address, fetch_size);
		const auto next_first = follow(address, first, fetch_size, Both(big, usable(second_address)));
		const auto next_second = tail(second_address, next_first);
		const auto next_available = Both(present(next_first), Either(Not(full), present(next_second)));
		const auto triangles = EmitValueOrDefaultIfCondition(s, triangle, result_type, default_result, [&] {
			auto dst = invalid;
			const auto pair = Eq(kind, C(1));
			const auto absent = Both(available, Both(Eq(kind, C(0)), Bit(d[3], 24)));
			const auto shape = EmitValueOrDefaultIfCondition(s, available, u, C(~0u),
			    [&] { return Word(block, C(14)); });
			for (uint32_t slot = 0; slot < 2; ++slot) {
				const auto active = slot == 0 ? available : Both(available, pair);
				const auto miss = Make4(C(0x7f800000), C(0x3f800000),
				    slot == 1 ? Choose(absent, C(0), C(~0u)) : C(~0u), C(0));
				const auto hit = EmitValueOrDefaultIfCondition(s, active, v4, miss, [&] {
					return Call(v4, triangle_function, std::array{first, C(slot), flags, d[3], a[5], a[6]});
				});
				for (uint32_t i = 0; i < 4; ++i) dst[slot * 4 + i] = Extract(u, hit, i);
				EmitIfCondition(s, Ne(dst[slot * 4], C(0x7f800000)), [&] {
					Shorten(Fop(spv::OpFDiv, Float(dst[slot * 4]), Float(dst[slot * 4 + 1])));
				});
				dst[8 + slot] = slot == 0 ? shape : Choose(pair, shape, C(~0u));
			}
			return Result(dst, org, dir, C(0));
		});
		return EmitValueOrDefaultIfCondition(s, Not(triangle), result_type, triangles, [&] {
			auto dst = invalid;
			const auto slot_type = s.builder.Type(spv::OpTypeStruct, v4, v4);
			const auto miss = Make(slot_type, std::array{Make4(C(~0u), C(~0u), C(~0u), C(~0u)),
			    Make4(C(0x7f800000), C(0x7f800000), C(0x7f800000), C(0x7f800000))});
			std::array<uint32_t, 8> distances;
			Vec3 inverse;
			for (uint32_t i = 0; i < 3; ++i)
				inverse[i] = Fop(spv::OpFDiv, ConstantF32Value(s, 1.0f), dir[i]);
			const auto inverse_dir = Make(v3, inverse);
			const auto culled = CulledFlags(flags);
			for (uint32_t slot = 0; slot < 2; ++slot) {
				const auto hit = EmitValueOrDefaultIfCondition(s, slot == 0 ? available : next_available,
				    slot_type, miss, [&] {
					return Call(slot_type, boxes_function, std::array{slot == 0 ? first : next_first,
					    slot == 0 ? second : next_second, full, compressed, culled, d[1], extent,
					    a[5], inverse_dir});
				});
				const auto indices = Extract(v4, hit, 0), depths = Extract(v4, hit, 1);
				for (uint32_t i = 0; i < 4; ++i) {
					dst[slot * 4 + i] = Extract(u, indices, i);
					distances[slot * 4 + i] = Extract(u, depths, i);
				}
			}
			const auto sort = Bit(d[1], 31), wide = Both(sort, Bit(d[3], 21)), tri_first = Bit(d[1], 20);
			constexpr std::array<std::pair<uint32_t, uint32_t>, 19> network {{{0,1}, {2,3}, {0,2}, {1,3}, {1,2},
			    {4,5}, {6,7}, {4,6}, {5,7}, {5,6}, {0,4}, {1,5}, {1,4}, {2,6}, {3,7}, {3,6}, {2,4}, {3,5}, {3,4}}};
			const auto unsorted = Make(slot_type, std::array{Make(v4, std::span(dst).first(4)),
			    Make(v4, std::span(dst).subspan(4, 4))});
			// Distances are not negative, so their bits sort as integers, and the sign puts triangles
			// before boxes. The other keys may be negative.
			const auto heuristic = And(Shr(d[1], 21), C(3));
			const auto by_distance = Not(Either(Eq(heuristic, C(1)), Eq(heuristic, C(2))));
			const auto distance_result = EmitValueOrDefaultIfCondition(s, Both(sort, by_distance), slot_type, unsorted, [&] {
				auto sorted_dst = dst;
				auto keys = distances;
				for (uint32_t i = 0; i < 8; ++i) {
					const auto distance = And(keys[i], C(0x7fffffff));
					const auto first_kind = Both(tri_first, Binary(s, spv::OpULessThan, b, And(dst[i], C(7)), C(2)));
					keys[i] = Choose(first_kind, Or(distance, C(0x80000000)), distance);
				}
				for (size_t step = 0; step < network.size(); ++step) {
					const auto [x, y] = network[step];
					auto swap = Binary(s, spv::OpSGreaterThan, b, keys[x], keys[y]);
					if (step >= 10) swap = Both(wide, swap);
					const auto key = keys[x], index = sorted_dst[x];
					keys[x] = Choose(swap, keys[y], key);
					keys[y] = Choose(swap, key, keys[y]);
					sorted_dst[x] = Choose(swap, sorted_dst[y], index);
					sorted_dst[y] = Choose(swap, index, sorted_dst[y]);
				}
				return Make(slot_type, std::array{Make(v4, std::span(sorted_dst).first(4)),
				    Make(v4, std::span(sorted_dst).subspan(4, 4))});
			});
			// One network per order: comparing by distance alone needs no node kinds.
			const auto network_result = [&](bool by_kind, uint32_t enabled, uint32_t otherwise) {
			return EmitValueOrDefaultIfCondition(s, enabled, slot_type, otherwise, [&] {
				auto sorted_dst = dst;
				auto keys = distances;
				std::array<uint32_t, 8> tri {};
				if (by_kind) for (uint32_t i = 0; i < 8; ++i)
					tri[i] = Binary(s, spv::OpULessThan, b, And(dst[i], C(7)), C(2));
				for (size_t step = 0; step < network.size(); ++step) {
					const auto [x, y] = network[step];
					auto swap = Fcmp(spv::OpFOrdGreaterThan, Float(keys[x]), Float(keys[y]));
					if (by_kind) {
						const auto xt = tri[x], yt = tri[y];
						swap = Select(s, b, Binary(s, spv::OpLogicalNotEqual, b, xt, yt), yt, swap);
						if (step >= 10) swap = Both(wide, swap);
						tri[x] = Select(s, b, swap, yt, xt);
						tri[y] = Select(s, b, swap, xt, yt);
					} else if (step >= 10) {
						swap = Both(wide, swap);
					}
					const auto key = keys[x], index = sorted_dst[x];
					const auto later = [&](uint32_t position) {
						return std::ranges::any_of(std::span(network).subspan(step + 1), [=](auto pair) {
							return pair.first == position || pair.second == position;
						});
					};
					if (later(x)) keys[x] = Choose(swap, keys[y], key);
					if (later(y)) keys[y] = Choose(swap, key, keys[y]);
					sorted_dst[x] = Choose(swap, sorted_dst[y], index);
					sorted_dst[y] = Choose(swap, index, sorted_dst[y]);
				}
				return Make(slot_type, std::array{Make(v4, std::span(sorted_dst).first(4)),
				    Make(v4, std::span(sorted_dst).subspan(4, 4))});
			});
			};
			const auto sorted_result = network_result(true, Both(Both(sort, Not(by_distance)), tri_first),
			    network_result(false, Both(Both(sort, Not(by_distance)), Not(tri_first)), distance_result));
			for (uint32_t slot = 0; slot < 2; ++slot) {
				const auto indices = Extract(v4, sorted_result, slot);
				for (uint32_t i = 0; i < 4; ++i) dst[slot * 4 + i] = Extract(u, indices, i);
			}
			return Result(dst, org, dir, C(0));
		});
	});
	End(result);
}

} // namespace

void DefineTrinityBvhIntersect(EmitterState& s) {
	if (!s.program.info.bvh8) return;
	Bvh8Emitter e {s};
	e.entered_node = e.Private(e.w);
	e.entered_tree = e.Private(e.w);
	e.entered_ray = e.Private(e.u);
	e.entered_clear = e.Private(e.f);
	e.DefineTriangle();
	e.DefineBoxes();
	e.DefineIntersect();
}

uint32_t EmitBvh8Extract(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto index = inst.Arg(1).U32();
	if (index > 16) ctx.Fail(inst, "invalid BVH8 result component");
	const auto result = ctx.state.builder.AllocateId();
	if (index == 16)
		ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state), result,
		    ctx.Arg(inst, 0), 4u);
	else
		ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state), result,
		    ctx.Arg(inst, 0), index / 4, index % 4);
	return result;
}

uint32_t EmitBvh8Intersect(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	const auto* ray = ctx.ImageAddress(inst.Arg(1));
	if (ray == nullptr || ray->NumArgs() < 11 || s.bvh8_intersect_function == 0)
		ctx.Fail(inst, "BVH8 intersection requires the complete ray and shared function");
	Bvh8Emitter e {s};
	const auto vector = [&](uint32_t first) {
		return e.Make(e.v3, Vec3{e.Float(ctx.Arg(*ray, first)), e.Float(ctx.Arg(*ray, first + 1)),
		    e.Float(ctx.Arg(*ray, first + 2))});
	};
	const std::array args {ctx.Arg(inst, 0), PackU64(s, ctx.Arg(*ray, 0), ctx.Arg(*ray, 1)),
	    ctx.Arg(*ray, 10), e.Float(ctx.Arg(*ray, 2)), ctx.Arg(*ray, 3), vector(4), vector(7)};
	const auto type = TypeBvh8Result(s);
	return EmitValueOrDefaultIfCondition(s, ctx.Arg(inst, 2), type,
	    s.builder.Constant(spv::OpConstantNull, type), [&] {
		return e.Call(type, s.bvh8_intersect_function, args);
	});
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
