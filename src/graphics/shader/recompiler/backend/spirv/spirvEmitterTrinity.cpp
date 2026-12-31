#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t Bits(EmitterState& s, uint32_t value, uint32_t offset, uint32_t count) {
	const auto result = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(s), result, value,
	                      ConstantU32(s, offset), ConstantU32(s, count));
	return result;
}

uint32_t SetBits(EmitterState& s, uint32_t value, uint32_t field, uint32_t offset, uint32_t count) {
	const auto result = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpBitFieldInsert, TypeU32(s), result, value, field,
	                      ConstantU32(s, offset), ConstantU32(s, count));
	return result;
}

uint32_t Pair(EmitterState& s, uint32_t first, uint32_t second) {
	const auto result = s.builder.AllocateId();
	s.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Pair(s), result, first, second);
	return result;
}

uint32_t StackIndex(EmitterState& s, uint32_t control, uint32_t ring) {
	return EmitAddU32(s, Bits(s, control, 15, 14),
	    Binary(s, spv::OpShiftLeftLogical, TypeU32(s), ring, ConstantU32(s, 5)));
}

uint32_t StackPop(EmitterState& s, const MemoryResourceAccess& memory,
                  uint32_t control, uint32_t capacity) {
	const auto u = TypeU32(s), b = TypeBool(s), zero = ConstantU32(s, 0), one = ConstantU32(s, 1);
	const auto count = Bits(s, control, 0, 5), parent = Bits(s, control, 5, 5), ring = Bits(s, control, 10, 5);
	const auto has_parent = Binary(s, spv::OpINotEqual, b, Bits(s, control, 29, 1), zero);
	const auto returning = Binary(s, spv::OpLogicalAnd, b, has_parent,
	    Binary(s, spv::OpIEqual, b, parent, zero));
	control = SetBits(s, control, Select(s, u, returning, one, zero), 31, 1);
	control = Select(s, u, returning,
	    Binary(s, spv::OpBitwiseAnd, u, control, ConstantU32(s, ~(1u << 29))), control);
	const auto overflow = Binary(s, spv::OpINotEqual, b, Bits(s, control, 30, 1), zero);
	const auto empty = Pair(s,
	    Binary(s, spv::OpBitwiseAnd, u, control, ConstantU32(s, 0x5fffffff)),
	    Select(s, u, overflow, ConstantU32(s, 0xffffffff), ConstantU32(s, 0xfffffffe)));
	return EmitValueOrDefaultIfCondition(s, Binary(s, spv::OpINotEqual, b, count, zero),
	    TypeU32Pair(s), empty, [&] {
		control = SetBits(s, control, Binary(s, spv::OpISub, u, count, one), 0, 5);
		control = SetBits(s, control, Binary(s, spv::OpISub, u, parent, one), 5, 5);
		const auto previous = Select(s, u, Binary(s, spv::OpIEqual, b, ring, zero),
		    Binary(s, spv::OpISub, u, capacity, one), Binary(s, spv::OpISub, u, ring, one));
		control = SetBits(s, control, previous, 10, 5);
		const auto index = StackIndex(s, control, previous);
		const auto node = EmitValueOrDefaultIfCondition(s,
		    EmitMemoryElementInBounds(s, memory, index), u, zero, [&] {
			const auto value = s.builder.AllocateId();
			s.builder.AddFunction(spv::OpLoad, u, value, EmitMemoryElementPointer(s, memory, index));
			return value;
		});
		const auto instance = Binary(s, spv::OpIEqual, b, Bits(s, node, 0, 3), ConstantU32(s, 6));
		control = EmitValueOrDefaultIfCondition(s, instance, u, control, [&] {
			const auto nested = Binary(s, spv::OpINotEqual, b, Bits(s, control, 29, 1), zero);
			const auto discarded = Binary(s, spv::OpBitwiseOr, u,
			    SetBits(s, control, Bits(s, control, 5, 5), 0, 5), ConstantU32(s, 1u << 30));
			return Binary(s, spv::OpBitwiseOr, u,
			    SetBits(s, Select(s, u, nested, discarded, control), zero, 5, 5), ConstantU32(s, 1u << 29));
		});
		return Pair(s, control, node);
	});
}

void DefineBvhStack(EmitterState& s) {
	if (!s.program.info.bvh_stack) return;
	const auto u = TypeU32(s), b = TypeBool(s), vec4 = TypeU32Vector(s, 4), pair = TypeU32Pair(s);
	const auto zero = ConstantU32(s, 0), one = ConstantU32(s, 1);
	const bool local = s.lds_storage_class == spv::StorageClassFunction;
	const bool buffer = s.lds_storage_class == spv::StorageClassStorageBuffer;
	std::vector<uint32_t> types {u, u, vec4, vec4, u};
	if (local) types.push_back(TypeU32ArrayPointer(s, spv::StorageClassFunction, LdsDwordCount(s)));
	if (buffer) types.push_back(u);
	const auto signature = s.builder.Type(spv::OpTypeFunction, pair, types);
	s.bvh_stack_function = s.builder.AllocateId();
	s.builder.AddName(s.bvh_stack_function, "trinity_bvh_stack");
	s.builder.AddFunction(spv::OpFunction, pair, s.bvh_stack_function, spv::FunctionControlMaskNone, signature);
	std::vector<uint32_t> args;
	for (const auto type: types) {
		args.push_back(s.builder.AllocateId());
		s.builder.AddFunction(spv::OpFunctionParameter, type, args.back());
	}
	const auto old_lds = s.lds_variable, old_base = s.lds_base_dwords;
	if (local) s.lds_variable = args.back();
	if (buffer) s.lds_base_dwords = args.back();
	const auto memory = PrepareMemoryResourceAccess(s, {.kind = IR::ResourceKind::Lds});
	const auto entry = s.builder.AllocateId();
	EmitLabel(s, entry);
	const auto last = args[1], capacity = args[4];
	const auto both = [&](uint32_t x, uint32_t y) { return Binary(s, spv::OpLogicalAnd, b, x, y); };
	const auto either = [&](uint32_t x, uint32_t y) { return Binary(s, spv::OpLogicalOr, b, x, y); };
	const auto negate = [&](uint32_t x) { return Unary(s, spv::OpLogicalNot, b, x); };
	const auto equal = [&](uint32_t x, uint32_t y) { return Binary(s, spv::OpIEqual, b, x, y); };
	const auto umin = [&](uint32_t x, uint32_t y) { return EmitGlsl<GLSLstd450UMin, IR::Type::U32>(s, x, y); };
	const auto at_least = [&](uint32_t x, uint32_t y) { return Binary(s, spv::OpUGreaterThanEqual, b, x, y); };
	const auto walkback = Binary(s, spv::OpINotEqual, b, Bits(s, last, 3, 29), ConstantU32(s, 0x1fffffff));
	std::array<uint32_t, 8> nodes, pushes;
	// Nodes from 0xfffffff8 on are empty; those below 0xfffffffe among them also drop others.
	auto marker = ConstantU32(s, 0xffffffff);
	for (uint32_t index = 0; index < 8; ++index) {
		nodes[index] = s.builder.AllocateId();
		s.builder.AddFunction(spv::OpCompositeExtract, u, nodes[index], args[2 + index / 4], index % 4);
		pushes[index] = Binary(s, spv::OpULessThan, b, nodes[index], ConstantU32(s, 0xfffffff8u));
		marker = umin(marker, EmitAddU32(s, nodes[index], ConstantU32(s, 8)));
	}
	const auto pushes_type = s.builder.Type(spv::OpTypeStruct, b, b, b, b, b, b, b, b);
	const auto make_pushes = [&](const std::array<uint32_t, 8>& values) {
		const auto id = s.builder.AllocateId();
		s.builder.AddFunction(spv::OpCompositeConstruct, pushes_type, id, values);
		return id;
	};
	// Only a walk back up the tree and those markers need more than the empty test.
	const auto filtered = EmitValueOrDefaultIfCondition(s,
	    either(walkback, Binary(s, spv::OpULessThan, b, marker, ConstantU32(s, 6))), pushes_type, make_pushes(pushes), [&] {
		const auto last4 = s.builder.AllocateId();
		s.builder.AddFunction(spv::OpCompositeConstruct, vec4, last4, last, last, last, last);
		const auto found = [&](uint32_t values) {
			return Unary(s, spv::OpAny, b, Binary(s, spv::OpIEqual, TypeBoolVector(s, 4), values, last4));
		};
		auto valid = either(negate(walkback), either(found(args[2]), found(args[3])));
		std::array<uint32_t, 2> skip {ConstantBool(s, false), ConstantBool(s, false)};
		auto kept = pushes;
		for (uint32_t index = 8; index-- > 0;) {
			const uint32_t high = index / 4;
			const auto node = nodes[index], sentinel = negate(pushes[index]);
			const auto drops = both(sentinel, negate(skip[high]));
			skip[0] = either(skip[0], both(drops, equal(Bits(s, node, 1, 1), zero)));
			if (high != 0) skip[1] = either(skip[1], both(drops, equal(Bits(s, node, 2, 1), zero)));
			valid = both(valid, negate(both(walkback, equal(node, last))));
			kept[index] = both(valid, negate(either(sentinel, skip[high])));
		}
		return make_pushes(kept);
	});
	// The eight pushes: every traversal step runs them.
	const auto field = [&](uint32_t offset, uint32_t count) { return Bits(s, args[0], offset, count); };
	const auto stack_base = field(15, 14), old_ring = field(10, 5);
	const auto wraps = Binary(s, spv::OpULessThan, b, old_ring, capacity);
	const auto ring_after = [&](uint32_t pushed) {
		const auto next = EmitAddU32(s, old_ring, pushed);
		return Select(s, u, both(wraps, at_least(next, capacity)), Binary(s, spv::OpISub, u, next, capacity), next);
	};
	auto pushed = zero, first_push = zero;
	for (uint32_t index = 8; index-- > 0;) {
		const auto push = s.builder.AllocateId();
		s.builder.AddFunction(spv::OpCompositeExtract, b, push, filtered, index);
		EmitIfCondition(s, push, [&] {
			const auto slot = EmitAddU32(s, stack_base,
			    Binary(s, spv::OpShiftLeftLogical, u, ring_after(pushed), ConstantU32(s, 5)));
			EmitIfCondition(s, EmitMemoryElementInBounds(s, memory, slot), [&] {
				s.builder.AddFunction(spv::OpStore, EmitMemoryElementPointer(s, memory, slot), nodes[index]);
			});
		});
		pushed = EmitAddU32(s, pushed, Select(s, u, push, one, zero));
		if (index == 7) first_push = pushed;
	}
	const auto ring = ring_after(pushed), later_pushes = Binary(s, spv::OpISub, u, pushed, first_push);
	// A counter stops at the capacity, and a push past it is noted. One that starts above it is
	// clamped by the first push slot, used or not.
	const auto advance = [&](uint32_t& counter) {
		const auto full = both(equal(counter, capacity), equal(first_push, one));
		const auto sum = EmitAddU32(s, umin(EmitAddU32(s, counter, first_push), capacity), later_pushes);
		counter = umin(sum, capacity);
		return either(full, Binary(s, spv::OpUGreaterThan, b, sum, capacity));
	};
	auto count = field(0, 5), parent = field(5, 5);
	const auto overflow = advance(count), orphaned = advance(parent);
	auto control = SetBits(s, args[0], count, 0, 5);
	control = SetBits(s, control, parent, 5, 5);
	control = SetBits(s, control, ring, 10, 5);
	control = Binary(s, spv::OpBitwiseOr, u, control, Select(s, u, overflow, ConstantU32(s, 1u << 30), zero));
	control = Select(s, u, orphaned,
	    Binary(s, spv::OpBitwiseAnd, u, control, ConstantU32(s, ~(1u << 29))), control);
	// An overflowed stack makes the shader continue from the node's parent, whose link it loads from
	// memory next to the tree. A page not cached yet reads as zero, which starts the walk over; the
	// dispatch would never end, so the page would never be cached, and the device is lost. Past a
	// count no real walk reaches the stack reads as empty, which ends the walk. The page is there
	// from the next fault report on.
	const auto popped = StackPop(s, memory, control, capacity);
	constexpr uint32_t MaxBvhSteps = 4096;
	const auto steps = s.builder.DefineGlobalVariable(
	    TypePointer(s, spv::StorageClassPrivate, u), spv::StorageClassPrivate, zero);
	const auto step = Unary(s, spv::OpLoad, u, steps);
	s.builder.AddFunction(spv::OpStore, steps, Binary(s, spv::OpIAdd, u, step, one));
	const auto ended = Binary(s, spv::OpUGreaterThanEqual, b, step, ConstantU32(s, MaxBvhSteps));
	const auto member = [&](uint32_t index) {
		const auto value = s.builder.AllocateId();
		s.builder.AddFunction(spv::OpCompositeExtract, u, value, popped, index);
		return value;
	};
	const auto stack = Select(s, u, ended,
	    Binary(s, spv::OpBitwiseAnd, u, control, ConstantU32(s, 0x1fffffff)), member(0));
	const auto next = Select(s, u, ended, ConstantU32(s, 0xfffffffe), member(1));
	s.builder.AddFunction(spv::OpReturnValue, Pair(s, stack, next));
	s.builder.AddFunction(spv::OpFunctionEnd);
	if (local) s.lds_variable = old_lds;
	if (buffer) s.lds_base_dwords = old_base;
}

} // namespace

void DefineTrinityFunctions(EmitterState& s) {
	DefineBvhStack(s);
	DefineTrinityBvhIntersect(s);
}

uint32_t EmitBvhStack(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& s = ctx.state;
	const auto capacity = ctx.Memory(inst).offset;
	if (s.bvh_stack_function == 0 || capacity < 8 || capacity > 31)
		ctx.Fail(inst, "invalid BVH stack function or capacity");
	const std::array values {ctx.Arg(inst, 0), ctx.Arg(inst, 1), ctx.Arg(inst, 2), ctx.Arg(inst, 3)};
	return EmitValueOrDefaultIfCondition(s, ctx.Arg(inst, 4), TypeU32Pair(s),
	    ConstantU32CompositeZero(s, 2), [&] {
		const auto result = s.builder.AllocateId();
		std::vector<uint32_t> call {spv::OpFunctionCall, TypeU32Pair(s), result,
		    s.bvh_stack_function, values[0], values[1], values[2], values[3], ConstantU32(s, capacity)};
		if (s.lds_storage_class == spv::StorageClassFunction) call.push_back(s.lds_variable);
		if (s.lds_storage_class == spv::StorageClassStorageBuffer) call.push_back(s.lds_base_dwords);
		s.builder.AddFunction(call);
		return result;
	});
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
