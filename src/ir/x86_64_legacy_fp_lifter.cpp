#include "e3fc/ir/x86_64_legacy_fp_lifter.hpp"

#include <array>
#include <limits>
#include <string>
#include <utility>

#include "e3fc/ir/x86_64_state.hpp"

namespace e3fc::ir::x86_64
{

namespace
{

[[nodiscard]] IRError make_error(IRErrorCode code, std::string message)
{
    return IRError{code, std::move(message)};
}

[[nodiscard]] IRResult<IRTypeId> intern_bits(IRModule& module, std::uint32_t width)
{
    return module.intern_type(IRTypeSpec::bits(width));
}

[[nodiscard]] IRResult<IRTypeId> intern_float(
    IRModule& module,
    FloatingPointFormat format)
{
    return module.intern_type(IRTypeSpec::floating(format));
}

[[nodiscard]] IRResult<IRTypeId> intern_vector(
    IRModule& module,
    IRTypeId element_type,
    std::uint32_t element_count)
{
    return module.intern_type(IRTypeSpec::vector(element_type, element_count));
}

[[nodiscard]] IRResult<IRValueId> add_constant(
    IRModule& module,
    std::uint32_t width,
    std::uint64_t value,
    const IRProvenance& provenance,
    std::string name)
{
    auto type = intern_bits(module, width);
    if (!type) return std::unexpected(type.error());
    auto literal = BitVectorLiteral::from_u64(width, value);
    if (!literal) return std::unexpected(literal.error());
    return module.add_constant_value(*type, *literal, std::move(name), provenance);
}

[[nodiscard]] IRResult<IRValueId> append_result_operation(
    IRModule& module,
    IROperationSpec spec,
    std::vector<IROperationId>& operations)
{
    auto built = module.append_operation(std::move(spec));
    if (!built) return std::unexpected(built.error());
    operations.push_back(built->operation);
    if (!built->result)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_operation,
            "Result-producing legacy FP operation did not create its primary result."));
    }
    return *built->result;
}

[[nodiscard]] IRResult<IROperationId> append_void_operation(
    IRModule& module,
    IROperationSpec spec,
    std::vector<IROperationId>& operations)
{
    auto built = module.append_operation(std::move(spec));
    if (!built) return std::unexpected(built.error());
    operations.push_back(built->operation);
    if (built->result || !built->additional_results.empty())
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_operation,
            "Void legacy FP operation unexpectedly produced a value."));
    }
    return built->operation;
}

[[nodiscard]] IRResult<IRValueId> append_bitcast(
    IRModule& module,
    IRValueId value,
    IRTypeId result_type,
    const IRProvenance& provenance,
    std::vector<IROperationId>& operations,
    std::string debug_name = {})
{
    IROperationSpec spec;
    spec.opcode = IROpcode::bitcast;
    spec.operands = {value};
    spec.result_type = result_type;
    spec.provenance = provenance;
    spec.result_debug_name = std::move(debug_name);
    return append_result_operation(module, std::move(spec), operations);
}

[[nodiscard]] IRResult<IRValueId> append_intrinsic(
    IRModule& module,
    std::string name,
    std::span<const IRValueId> operands,
    IRTypeId result_type,
    IREffectSet effects,
    IRSemanticStatus semantic_status,
    IROperationAttributes attributes,
    const IRProvenance& provenance,
    std::vector<IROperationId>& operations,
    std::span<const IRTypeId> additional_result_types = {})
{
    IROperationSpec spec;
    spec.opcode = IROpcode::intrinsic;
    spec.operands.assign(operands.begin(), operands.end());
    spec.result_type = result_type;
    spec.additional_result_types.assign(
        additional_result_types.begin(), additional_result_types.end());
    spec.effects = effects;
    spec.semantic_status = semantic_status;
    spec.attributes = std::move(attributes);
    spec.provenance = provenance;
    spec.result_debug_name = std::move(name);
    auto built = module.append_operation(std::move(spec));
    if (!built) return std::unexpected(built.error());
    operations.push_back(built->operation);
    if (!built->result)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_operation,
            "Legacy FP intrinsic did not produce its declared result."));
    }
    return *built->result;
}

[[nodiscard]] IRResult<IRValueId> append_memory_load(
    IRModule& module,
    const X86LegacyFpMemoryOperand& memory,
    IRTypeId result_type,
    std::uint32_t required_alignment,
    IRValueId memory_state,
    const IRProvenance& provenance,
    std::vector<IROperationId>& operations)
{
    const auto* pointer_value = module.find_value(memory.address);
    const auto* pointer_type = pointer_value != nullptr
        ? module.find_type(pointer_value->type) : nullptr;
    const auto* loaded_type = module.find_type(result_type);
    if (pointer_type == nullptr || pointer_type->kind != IRTypeKind::pointer ||
        loaded_type == nullptr || loaded_type->bit_width != memory.width_bits)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_type,
            "Legacy FP memory load requires a pointer and a result matching the declared access width."));
    }

    IRMemoryAccessAttributes attributes;
    attributes.access_width_bits = memory.width_bits;
    attributes.alignment = memory.alignment;
    attributes.required_alignment = required_alignment;
    attributes.address_space = pointer_type->address_space;
    attributes.is_volatile = memory.is_volatile;

    IROperationSpec spec;
    spec.opcode = IROpcode::load;
    spec.operands = {memory_state, memory.address};
    spec.result_type = result_type;
    spec.effects = IREffect::read_memory | IREffect::may_trap;
    if (memory.is_volatile) spec.effects |= IREffect::volatile_access;
    spec.attributes = attributes;
    spec.provenance = provenance;
    spec.result_debug_name = "x86.legacy_fp.memory_load";
    return append_result_operation(module, std::move(spec), operations);
}

[[nodiscard]] IRResult<IRValueId> append_memory_store(
    IRModule& module,
    const X86LegacyFpMemoryOperand& memory,
    IRValueId value,
    std::uint32_t required_alignment,
    IRValueId memory_state,
    const IRProvenance& provenance,
    std::vector<IROperationId>& operations)
{
    const auto* pointer_value = module.find_value(memory.address);
    const auto* pointer_type = pointer_value != nullptr
        ? module.find_type(pointer_value->type) : nullptr;
    const auto* data_value = module.find_value(value);
    const auto* data_type = data_value != nullptr ? module.find_type(data_value->type) : nullptr;
    if (pointer_type == nullptr || pointer_type->kind != IRTypeKind::pointer ||
        data_type == nullptr || data_type->bit_width != memory.width_bits)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_type,
            "Legacy FP memory store requires a pointer and data matching the declared access width."));
    }
    auto memory_type = module.intern_type(IRTypeSpec::memory_state());
    if (!memory_type) return std::unexpected(memory_type.error());

    IRMemoryAccessAttributes attributes;
    attributes.access_width_bits = memory.width_bits;
    attributes.alignment = memory.alignment;
    attributes.required_alignment = required_alignment;
    attributes.address_space = pointer_type->address_space;
    attributes.is_volatile = memory.is_volatile;

    IROperationSpec spec;
    spec.opcode = IROpcode::store;
    spec.operands = {memory_state, memory.address, value};
    spec.result_type = *memory_type;
    spec.effects = IREffect::write_memory | IREffect::may_trap;
    if (memory.is_volatile) spec.effects |= IREffect::volatile_access;
    spec.attributes = attributes;
    spec.provenance = provenance;
    spec.result_debug_name = "x86.legacy_fp.memory_state";
    return append_result_operation(module, std::move(spec), operations);
}

[[nodiscard]] bool is_register(
    const X86LegacyFpOperand& operand,
    X86FpRegisterClass register_class) noexcept
{
    const auto* reg = std::get_if<X86FpRegisterOperand>(&operand);
    return reg != nullptr && reg->register_class == register_class;
}

[[nodiscard]] std::optional<X86FpRegisterOperand> get_register(
    const X86LegacyFpOperand& operand,
    X86FpRegisterClass register_class) noexcept
{
    const auto* reg = std::get_if<X86FpRegisterOperand>(&operand);
    if (reg == nullptr || reg->register_class != register_class) return std::nullopt;
    return *reg;
}

[[nodiscard]] std::optional<X86LegacyFpMemoryOperand> get_memory(
    const X86LegacyFpOperand& operand) noexcept
{
    const auto* memory = std::get_if<X86LegacyFpMemoryOperand>(&operand);
    if (memory == nullptr) return std::nullopt;
    return *memory;
}

[[nodiscard]] bool is_valid_mandatory_prefix(
    X86LegacyFpOpcode opcode,
    X86MandatoryPrefix prefix) noexcept
{
    switch (opcode)
    {
    case X86LegacyFpOpcode::sse_movapd:
    case X86LegacyFpOpcode::sse_movupd:
    case X86LegacyFpOpcode::sse_movdqa:
    case X86LegacyFpOpcode::sse_addpd:
    case X86LegacyFpOpcode::sse_subpd:
    case X86LegacyFpOpcode::sse_mulpd:
    case X86LegacyFpOpcode::sse_divpd:
    case X86LegacyFpOpcode::sse_andpd:
    case X86LegacyFpOpcode::sse_andnpd:
    case X86LegacyFpOpcode::sse_orpd:
    case X86LegacyFpOpcode::sse_xorpd:
        return prefix == X86MandatoryPrefix::operand_size_66;
    case X86LegacyFpOpcode::sse_movdqu:
    case X86LegacyFpOpcode::sse_addss:
    case X86LegacyFpOpcode::sse_subss:
    case X86LegacyFpOpcode::sse_mulss:
    case X86LegacyFpOpcode::sse_divss:
        return prefix == X86MandatoryPrefix::rep_f3;
    case X86LegacyFpOpcode::sse_addsd:
    case X86LegacyFpOpcode::sse_subsd:
    case X86LegacyFpOpcode::sse_mulsd:
    case X86LegacyFpOpcode::sse_divsd:
        return prefix == X86MandatoryPrefix::repne_f2;
    default:
        return prefix == X86MandatoryPrefix::none;
    }
}

[[nodiscard]] bool is_sse2_opcode(X86LegacyFpOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86LegacyFpOpcode::sse_movapd:
    case X86LegacyFpOpcode::sse_movupd:
    case X86LegacyFpOpcode::sse_movdqa:
    case X86LegacyFpOpcode::sse_movdqu:
    case X86LegacyFpOpcode::sse_addpd:
    case X86LegacyFpOpcode::sse_subpd:
    case X86LegacyFpOpcode::sse_mulpd:
    case X86LegacyFpOpcode::sse_divpd:
    case X86LegacyFpOpcode::sse_addsd:
    case X86LegacyFpOpcode::sse_subsd:
    case X86LegacyFpOpcode::sse_mulsd:
    case X86LegacyFpOpcode::sse_divsd:
    case X86LegacyFpOpcode::sse_andpd:
    case X86LegacyFpOpcode::sse_andnpd:
    case X86LegacyFpOpcode::sse_orpd:
    case X86LegacyFpOpcode::sse_xorpd:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool is_sse_arithmetic(X86LegacyFpOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86LegacyFpOpcode::sse_addps:
    case X86LegacyFpOpcode::sse_subps:
    case X86LegacyFpOpcode::sse_mulps:
    case X86LegacyFpOpcode::sse_divps:
    case X86LegacyFpOpcode::sse_addpd:
    case X86LegacyFpOpcode::sse_subpd:
    case X86LegacyFpOpcode::sse_mulpd:
    case X86LegacyFpOpcode::sse_divpd:
    case X86LegacyFpOpcode::sse_addss:
    case X86LegacyFpOpcode::sse_subss:
    case X86LegacyFpOpcode::sse_mulss:
    case X86LegacyFpOpcode::sse_divss:
    case X86LegacyFpOpcode::sse_addsd:
    case X86LegacyFpOpcode::sse_subsd:
    case X86LegacyFpOpcode::sse_mulsd:
    case X86LegacyFpOpcode::sse_divsd:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool is_sse_logical(X86LegacyFpOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86LegacyFpOpcode::sse_andps:
    case X86LegacyFpOpcode::sse_andnps:
    case X86LegacyFpOpcode::sse_orps:
    case X86LegacyFpOpcode::sse_xorps:
    case X86LegacyFpOpcode::sse_andpd:
    case X86LegacyFpOpcode::sse_andnpd:
    case X86LegacyFpOpcode::sse_orpd:
    case X86LegacyFpOpcode::sse_xorpd:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool is_sse_move(X86LegacyFpOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86LegacyFpOpcode::sse_movaps:
    case X86LegacyFpOpcode::sse_movups:
    case X86LegacyFpOpcode::sse_movapd:
    case X86LegacyFpOpcode::sse_movupd:
    case X86LegacyFpOpcode::sse_movdqa:
    case X86LegacyFpOpcode::sse_movdqu:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool is_sse_aligned_move(X86LegacyFpOpcode opcode) noexcept
{
    return opcode == X86LegacyFpOpcode::sse_movaps ||
        opcode == X86LegacyFpOpcode::sse_movapd ||
        opcode == X86LegacyFpOpcode::sse_movdqa;
}

[[nodiscard]] bool is_scalar_sse(X86LegacyFpOpcode opcode) noexcept
{
    return opcode == X86LegacyFpOpcode::sse_addss ||
        opcode == X86LegacyFpOpcode::sse_subss ||
        opcode == X86LegacyFpOpcode::sse_mulss ||
        opcode == X86LegacyFpOpcode::sse_divss ||
        opcode == X86LegacyFpOpcode::sse_addsd ||
        opcode == X86LegacyFpOpcode::sse_subsd ||
        opcode == X86LegacyFpOpcode::sse_mulsd ||
        opcode == X86LegacyFpOpcode::sse_divsd;
}

[[nodiscard]] std::uint32_t sse_lane_width(X86LegacyFpOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86LegacyFpOpcode::sse_addpd:
    case X86LegacyFpOpcode::sse_subpd:
    case X86LegacyFpOpcode::sse_mulpd:
    case X86LegacyFpOpcode::sse_divpd:
    case X86LegacyFpOpcode::sse_addsd:
    case X86LegacyFpOpcode::sse_subsd:
    case X86LegacyFpOpcode::sse_mulsd:
    case X86LegacyFpOpcode::sse_divsd:
        return 64U;
    default:
        return 32U;
    }
}

[[nodiscard]] std::string_view sse_operation_name(X86LegacyFpOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86LegacyFpOpcode::sse_addps: return "x86.sse.add.ps";
    case X86LegacyFpOpcode::sse_subps: return "x86.sse.sub.ps";
    case X86LegacyFpOpcode::sse_mulps: return "x86.sse.mul.ps";
    case X86LegacyFpOpcode::sse_divps: return "x86.sse.div.ps";
    case X86LegacyFpOpcode::sse_addpd: return "x86.sse2.add.pd";
    case X86LegacyFpOpcode::sse_subpd: return "x86.sse2.sub.pd";
    case X86LegacyFpOpcode::sse_mulpd: return "x86.sse2.mul.pd";
    case X86LegacyFpOpcode::sse_divpd: return "x86.sse2.div.pd";
    case X86LegacyFpOpcode::sse_addss: return "x86.sse.add.ss";
    case X86LegacyFpOpcode::sse_subss: return "x86.sse.sub.ss";
    case X86LegacyFpOpcode::sse_mulss: return "x86.sse.mul.ss";
    case X86LegacyFpOpcode::sse_divss: return "x86.sse.div.ss";
    case X86LegacyFpOpcode::sse_addsd: return "x86.sse2.add.sd";
    case X86LegacyFpOpcode::sse_subsd: return "x86.sse2.sub.sd";
    case X86LegacyFpOpcode::sse_mulsd: return "x86.sse2.mul.sd";
    case X86LegacyFpOpcode::sse_divsd: return "x86.sse2.div.sd";
    default: return "x86.sse.invalid";
    }
}

[[nodiscard]] std::string_view x87_operation_name(X86LegacyFpOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86LegacyFpOpcode::x87_fadd:
    case X86LegacyFpOpcode::x87_faddp: return "add";
    case X86LegacyFpOpcode::x87_fsub:
    case X86LegacyFpOpcode::x87_fsubp: return "sub";
    case X86LegacyFpOpcode::x87_fsubr:
    case X86LegacyFpOpcode::x87_fsubrp: return "sub_reverse";
    case X86LegacyFpOpcode::x87_fmul:
    case X86LegacyFpOpcode::x87_fmulp: return "mul";
    case X86LegacyFpOpcode::x87_fdiv:
    case X86LegacyFpOpcode::x87_fdivp: return "div";
    case X86LegacyFpOpcode::x87_fdivr:
    case X86LegacyFpOpcode::x87_fdivrp: return "div_reverse";
    default: return "invalid";
    }
}

class LegacyFpLifterImpl
{
public:
    LegacyFpLifterImpl(
        IRModule& module,
        const X86LegacyFpInstruction& instruction,
        X86LegacyFpLiftContext& context)
        : module_(module), instruction_(instruction), context_(context)
    {
        provenance_.source_instructions.push_back(instruction.source_instruction);
    }

    [[nodiscard]] IRResult<X86LegacyFpLiftResult> run()
    {
        auto validated = validate_instruction();
        if (!validated) return std::unexpected(validated.error());

        IRResult<void> lifted;
        if (is_x87_opcode(instruction_.opcode))
            lifted = lift_x87();
        else if (is_mmx_opcode(instruction_.opcode))
            lifted = lift_mmx();
        else if (is_sse_move(instruction_.opcode))
            lifted = lift_sse_move();
        else if (is_sse_arithmetic(instruction_.opcode))
            lifted = lift_sse_arithmetic();
        else if (is_sse_logical(instruction_.opcode))
            lifted = lift_sse_logical();
        else
            lifted = std::unexpected(make_error(
                IRErrorCode::unsupported_operation,
                "Instruction is outside the IR-M6 legacy FP/SIMD subset."));
        if (!lifted) return std::unexpected(lifted.error());

        context_.memory_state = memory_state_;
        return X86LegacyFpLiftResult{
            std::move(operations_), result_value_, memory_state_, semantic_status_};
    }

private:
    [[nodiscard]] static bool is_x87_opcode(X86LegacyFpOpcode opcode) noexcept
    {
        return opcode >= X86LegacyFpOpcode::x87_fld &&
            opcode <= X86LegacyFpOpcode::x87_fdivrp;
    }

    [[nodiscard]] static bool is_mmx_opcode(X86LegacyFpOpcode opcode) noexcept
    {
        return opcode >= X86LegacyFpOpcode::mmx_movq &&
            opcode <= X86LegacyFpOpcode::mmx_emms;
    }

    [[nodiscard]] IRResult<void> validate_instruction()
    {
        const auto* source = module_.find_source_instruction(instruction_.source_instruction);
        if (source == nullptr)
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_provenance,
                "Legacy FP instruction must reference a source record in the same IR module."));
        }
        if (instruction_.address != source->virtual_address || source->bytes.empty() ||
            source->bytes.size() > 15U ||
            source->virtual_address > std::numeric_limits<std::uint64_t>::max() - source->bytes.size() ||
            instruction_.next_instruction_address != source->virtual_address + source->bytes.size())
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_provenance,
                "Legacy FP source address, byte length, and next address are inconsistent."));
        }
        if (!context_.memory_state.valid() || module_.find_value(context_.memory_state) == nullptr ||
            module_.find_type(module_.find_value(context_.memory_state)->type) == nullptr ||
            module_.find_type(module_.find_value(context_.memory_state)->type)->kind != IRTypeKind::memory_state)
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_value,
                "Legacy FP lifter requires a valid memory-state token."));
        }
        if (instruction_.lock_prefix || instruction_.vex_or_evex_encoded)
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "IR-M6 accepts legacy encodings only; LOCK and VEX/EVEX prefixes are rejected."));
        }
        if (!is_valid_mandatory_prefix(instruction_.opcode, instruction_.mandatory_prefix))
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "Mandatory prefix does not match the selected legacy FP/SIMD opcode."));
        }
        const bool is_sse_instruction = is_sse_move(instruction_.opcode) ||
            is_sse_arithmetic(instruction_.opcode) || is_sse_logical(instruction_.opcode);
        if (is_sse_instruction && !context_.features.sse)
        {
            return std::unexpected(make_error(
                IRErrorCode::unsupported_operation,
                "Legacy XMM instructions require the SSE target feature."));
        }
        if (is_sse2_opcode(instruction_.opcode) && !context_.features.sse2)
        {
            return std::unexpected(make_error(
                IRErrorCode::unsupported_operation,
                "Selected instruction requires the SSE2 target feature."));
        }
        if (is_mmx_opcode(instruction_.opcode))
        {
            provenance_.assumptions.push_back({
                IRAssumptionKind::cpu_feature, "Target feature profile: MMX is available."});
        }
        if (is_sse_instruction)
        {
            provenance_.assumptions.push_back({
                IRAssumptionKind::cpu_feature, "Target feature profile: SSE is available."});
        }
        if (is_sse2_opcode(instruction_.opcode))
        {
            provenance_.assumptions.push_back({
                IRAssumptionKind::cpu_feature, "Target feature profile: SSE2 is available."});
        }
        return {};
    }

    [[nodiscard]] IRResult<void> validate_x87_register(
        const X86FpRegisterOperand& reg) const
    {
        if (reg.register_class != X86FpRegisterClass::x87_stack || reg.index >= 8U)
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "x87 stack operands must name ST(0) through ST(7)."));
        }
        return {};
    }

    [[nodiscard]] IRResult<void> validate_mmx_register(
        const X86FpRegisterOperand& reg) const
    {
        if (reg.register_class != X86FpRegisterClass::mmx || reg.index >= 8U)
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "MMX operands must name MM0 through MM7."));
        }
        return {};
    }

    [[nodiscard]] IRResult<X86VectorView> vector_view(std::uint8_t index) const
    {
        auto view = describe_vector_register(index, 128U, context_.features);
        if (!view) return std::unexpected(view.error());
        auto encoding = validate_vector_encoding(*view, X86VectorEncoding::legacy, context_.features);
        if (!encoding) return std::unexpected(encoding.error());
        return *view;
    }

    [[nodiscard]] IRResult<IRValueId> read_xmm(
        std::uint8_t index,
        X86VectorView& view)
    {
        auto described = vector_view(index);
        if (!described) return std::unexpected(described.error());
        view = *described;
        auto read = append_read_vector(module_, view, provenance_, "xmm" + std::to_string(index));
        if (!read) return std::unexpected(read.error());
        operations_.push_back(read->operation);
        return read->value;
    }

    [[nodiscard]] IRResult<void> write_xmm(
        const X86VectorView& view,
        IRValueId value)
    {
        auto writes = append_write_vector(
            module_, view, value, X86VectorEncoding::legacy,
            context_.features, provenance_);
        if (!writes) return std::unexpected(writes.error());
        operations_.insert(operations_.end(), writes->begin(), writes->end());
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> read_x87_top()
    {
        auto read = append_read_state(
            module_, describe_x87_top_field(), provenance_, "x87.top");
        if (!read) return std::unexpected(read.error());
        operations_.push_back(read->operation);
        return read->value;
    }

    [[nodiscard]] IRResult<IRValueId> read_x87_stack(
        IRValueId top,
        std::uint8_t logical_index)
    {
        auto index = add_constant(module_, 3U, logical_index, provenance_, "x87.stack.index");
        if (!index) return std::unexpected(index.error());
        auto ext80 = intern_float(module_, FloatingPointFormat::x87_extended80);
        if (!ext80) return std::unexpected(ext80.error());
        const std::array operands{top, *index};
        return append_intrinsic(
            module_, "x86.x87.stack.read_st", operands, *ext80,
            IREffect::read_architectural_state | IREffect::may_trap,
            IRSemanticStatus::environment_dependent,
            IRX87StackAttributes{
                IRX87StackAction::read_stack_register, true, false, false, true},
            provenance_, operations_);
    }

    [[nodiscard]] IRResult<void> write_x87_stack(
        IRValueId top,
        std::uint8_t logical_index,
        IRValueId value)
    {
        const auto* value_entry = module_.find_value(value);
        const auto* value_type = value_entry != nullptr
            ? module_.find_type(value_entry->type) : nullptr;
        if (value_type == nullptr || value_type->kind != IRTypeKind::floating_point ||
            value_type->floating_format != FloatingPointFormat::x87_extended80)
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_type,
                "x87 stack writes require an 80-bit extended-precision value."));
        }
        auto index = add_constant(module_, 3U, logical_index, provenance_, "x87.stack.index");
        if (!index) return std::unexpected(index.error());
        const std::array operands{top, *index, value};
        IROperationSpec spec;
        spec.opcode = IROpcode::intrinsic;
        spec.operands.assign(operands.begin(), operands.end());
        spec.effects = IREffect::write_architectural_state | IREffect::may_trap;
        spec.semantic_status = IRSemanticStatus::environment_dependent;
        spec.attributes = IRX87StackAttributes{
            IRX87StackAction::write_stack_register, true, false, false, true};
        spec.provenance = provenance_;
        auto written = append_void_operation(module_, std::move(spec), operations_);
        if (!written) return std::unexpected(written.error());
        semantic_status_ = IRSemanticStatus::environment_dependent;
        return {};
    }

    [[nodiscard]] IRResult<void> push_x87(IRValueId value)
    {
        auto top = read_x87_top();
        if (!top) return std::unexpected(top.error());
        const std::array operands{*top, value};
        IROperationSpec spec;
        spec.opcode = IROpcode::intrinsic;
        spec.operands.assign(operands.begin(), operands.end());
        spec.effects = IREffect::read_architectural_state |
            IREffect::write_architectural_state | IREffect::may_trap;
        spec.semantic_status = IRSemanticStatus::environment_dependent;
        spec.attributes = IRX87StackAttributes{
            IRX87StackAction::push, true, true, true, true};
        spec.provenance = provenance_;
        auto appended = append_void_operation(module_, std::move(spec), operations_);
        if (!appended) return std::unexpected(appended.error());
        semantic_status_ = IRSemanticStatus::environment_dependent;
        return {};
    }

    [[nodiscard]] IRResult<void> pop_x87(IRValueId top)
    {
        const std::array operands{top};
        IROperationSpec spec;
        spec.opcode = IROpcode::intrinsic;
        spec.operands.assign(operands.begin(), operands.end());
        spec.effects = IREffect::read_architectural_state |
            IREffect::write_architectural_state | IREffect::may_trap;
        spec.semantic_status = IRSemanticStatus::environment_dependent;
        spec.attributes = IRX87StackAttributes{
            IRX87StackAction::pop, true, true, true, true};
        spec.provenance = provenance_;
        auto appended = append_void_operation(module_, std::move(spec), operations_);
        if (!appended) return std::unexpected(appended.error());
        semantic_status_ = IRSemanticStatus::environment_dependent;
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> convert_x87_memory_value(
        IRValueId value,
        std::uint16_t width_bits,
        bool to_extended)
    {
        FloatingPointFormat format = FloatingPointFormat::none;
        switch (width_bits)
        {
        case 32U: format = FloatingPointFormat::ieee_binary32; break;
        case 64U: format = FloatingPointFormat::ieee_binary64; break;
        case 80U: format = FloatingPointFormat::x87_extended80; break;
        default:
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "M6 x87 memory load/store supports 32-, 64-, and 80-bit floating operands."));
        }
        auto target_type = intern_float(
            module_, to_extended ? FloatingPointFormat::x87_extended80 : format);
        if (!target_type) return std::unexpected(target_type.error());
        if ((to_extended && width_bits == 80U) || (!to_extended && width_bits == 80U))
            return value;
        auto control = append_read_state(
            module_, describe_x87_control_word(), provenance_, "x87.control_word");
        if (!control) return std::unexpected(control.error());
        operations_.push_back(control->operation);
        const std::array operands{value, control->value};
        auto converted = append_intrinsic(
            module_,
            to_extended
                ? "x86.x87.load.convert_binary_to_ext80"
                : "x86.x87.store.convert_ext80_using_control_word",
            operands,
            *target_type,
            IREffect::read_architectural_state | IREffect::write_architectural_state |
                IREffect::may_trap,
            IRSemanticStatus::environment_dependent,
            IRIntrinsicAttributes{
                to_extended
                    ? "x86.x87.convert.binary32_or_binary64_to_ext80"
                    : "x86.x87.convert.ext80_to_binary32_or_binary64"},
            provenance_, operations_);
        if (!converted) return std::unexpected(converted.error());
        semantic_status_ = IRSemanticStatus::environment_dependent;
        return *converted;
    }

    [[nodiscard]] IRResult<void> lift_x87_fld()
    {
        if (instruction_.operands.size() != 1U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "FLD requires exactly one memory or ST(i) source."));
        }
        IRValueId value;
        if (const auto source_reg = get_register(
                instruction_.operands[0], X86FpRegisterClass::x87_stack))
        {
            auto valid = validate_x87_register(*source_reg);
            if (!valid) return valid;
            auto top = read_x87_top();
            if (!top) return std::unexpected(top.error());
            auto read = read_x87_stack(*top, source_reg->index);
            if (!read) return std::unexpected(read.error());
            value = *read;
        }
        else if (const auto memory = get_memory(instruction_.operands[0]))
        {
            auto type = [&]() -> IRResult<IRTypeId>
            {
                switch (memory->width_bits)
                {
                case 32U: return intern_float(module_, FloatingPointFormat::ieee_binary32);
                case 64U: return intern_float(module_, FloatingPointFormat::ieee_binary64);
                case 80U: return intern_float(module_, FloatingPointFormat::x87_extended80);
                default:
                    return std::unexpected(make_error(IRErrorCode::invalid_argument,
                        "FLD memory source must be 32, 64, or 80 bits."));
                }
            }();
            if (!type) return std::unexpected(type.error());
            auto loaded = append_memory_load(
                module_, *memory, *type, 0U, memory_state_, provenance_, operations_);
            if (!loaded) return std::unexpected(loaded.error());
            auto extended = convert_x87_memory_value(*loaded, memory->width_bits, true);
            if (!extended) return std::unexpected(extended.error());
            value = *extended;
        }
        else
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "FLD source must be memory or an x87 ST(i) register."));
        }
        auto pushed = push_x87(value);
        if (!pushed) return pushed;
        result_value_ = value;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_x87_fst(bool pop)
    {
        if (instruction_.operands.size() != 1U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "FST/FSTP requires exactly one memory or ST(i) destination."));
        }
        auto top = read_x87_top();
        if (!top) return std::unexpected(top.error());
        auto source = read_x87_stack(*top, 0U);
        if (!source) return std::unexpected(source.error());
        if (const auto destination = get_register(
                instruction_.operands[0], X86FpRegisterClass::x87_stack))
        {
            auto valid = validate_x87_register(*destination);
            if (!valid) return valid;
            auto written = write_x87_stack(*top, destination->index, *source);
            if (!written) return written;
        }
        else if (const auto memory = get_memory(instruction_.operands[0]))
        {
            if (memory->width_bits != 32U && memory->width_bits != 64U &&
                !(pop && memory->width_bits == 80U))
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "FST supports 32/64-bit memory destinations; FSTP also supports 80-bit destinations."));
            }
            auto converted = convert_x87_memory_value(*source, memory->width_bits, false);
            if (!converted) return std::unexpected(converted.error());
            auto stored = append_memory_store(
                module_, *memory, *converted, 0U, memory_state_, provenance_, operations_);
            if (!stored) return std::unexpected(stored.error());
            memory_state_ = *stored;
        }
        else
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "FST/FSTP destination must be memory or an x87 ST(i) register."));
        }
        if (pop)
        {
            auto popped = pop_x87(*top);
            if (!popped) return popped;
        }
        result_value_ = *source;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_x87_fxch()
    {
        if (instruction_.operands.size() != 1U ||
            !is_register(instruction_.operands[0], X86FpRegisterClass::x87_stack))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "FXCH requires one x87 ST(i) register."));
        }
        const auto other = *get_register(
            instruction_.operands[0], X86FpRegisterClass::x87_stack);
        auto valid = validate_x87_register(other);
        if (!valid) return valid;
        if (other.index == 0U) return {};
        auto top = read_x87_top();
        if (!top) return std::unexpected(top.error());
        auto st0 = read_x87_stack(*top, 0U);
        auto sti = read_x87_stack(*top, other.index);
        if (!st0 || !sti) return std::unexpected(!st0 ? st0.error() : sti.error());
        auto write0 = write_x87_stack(*top, 0U, *sti);
        if (!write0) return write0;
        auto writei = write_x87_stack(*top, other.index, *st0);
        if (!writei) return writei;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_x87_constant(bool one)
    {
        if (!instruction_.operands.empty())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "FLD1/FLDZ do not take explicit operands."));
        }
        auto ext80 = intern_float(module_, FloatingPointFormat::x87_extended80);
        if (!ext80) return std::unexpected(ext80.error());
        auto value = append_intrinsic(
            module_, one ? "x86.x87.constant.one.ext80" : "x86.x87.constant.zero.ext80",
            std::span<const IRValueId>{}, *ext80, IREffect::none,
            IRSemanticStatus::exact,
            IRIntrinsicAttributes{one ? "x86.x87.constant.one" : "x86.x87.constant.zero"},
            provenance_, operations_);
        if (!value) return std::unexpected(value.error());
        auto pushed = push_x87(*value);
        if (!pushed) return pushed;
        result_value_ = *value;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_x87_arithmetic()
    {
        const bool pop = instruction_.opcode == X86LegacyFpOpcode::x87_faddp ||
            instruction_.opcode == X86LegacyFpOpcode::x87_fsubp ||
            instruction_.opcode == X86LegacyFpOpcode::x87_fsubrp ||
            instruction_.opcode == X86LegacyFpOpcode::x87_fmulp ||
            instruction_.opcode == X86LegacyFpOpcode::x87_fdivp ||
            instruction_.opcode == X86LegacyFpOpcode::x87_fdivrp;
        if (instruction_.operands.size() != 1U ||
            !is_register(instruction_.operands[0], X86FpRegisterClass::x87_stack))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "x87 arithmetic requires one explicit ST(i) register."));
        }
        const auto operand = *get_register(
            instruction_.operands[0], X86FpRegisterClass::x87_stack);
        auto valid = validate_x87_register(operand);
        if (!valid) return valid;
        if (pop && operand.index == 0U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "x87 pop arithmetic destination must be ST(1) through ST(7)."));
        }

        auto top = read_x87_top();
        if (!top) return std::unexpected(top.error());
        auto st0 = read_x87_stack(*top, 0U);
        auto sti = read_x87_stack(*top, operand.index);
        if (!st0 || !sti) return std::unexpected(!st0 ? st0.error() : sti.error());

        const std::string_view kind = x87_operation_name(instruction_.opcode);
        IRValueId left = pop ? *sti : *st0;
        IRValueId right = pop ? *st0 : *sti;
        if (kind == "sub_reverse" || kind == "div_reverse")
            std::swap(left, right);

        IROpcode operation = IROpcode::floating_add;
        if (kind == "sub" || kind == "sub_reverse") operation = IROpcode::floating_subtract;
        else if (kind == "mul") operation = IROpcode::floating_multiply;
        else if (kind == "div" || kind == "div_reverse") operation = IROpcode::floating_divide;
        auto ext80 = intern_float(module_, FloatingPointFormat::x87_extended80);
        if (!ext80) return std::unexpected(ext80.error());
        IROperationSpec arithmetic;
        arithmetic.opcode = operation;
        arithmetic.operands = {left, right};
        arithmetic.result_type = *ext80;
        arithmetic.effects = IREffect::read_architectural_state |
            IREffect::write_architectural_state | IREffect::may_trap;
        arithmetic.semantic_status = IRSemanticStatus::environment_dependent;
        arithmetic.attributes = IRFloatingPointAttributes{
            IRFPRoundingModeSource::x87_control_word, true, true, true};
        arithmetic.provenance = provenance_;
        arithmetic.result_debug_name = "x87.ext80.arithmetic_result";
        auto result = append_result_operation(module_, std::move(arithmetic), operations_);
        if (!result) return std::unexpected(result.error());
        result_value_ = *result;
        semantic_status_ = IRSemanticStatus::environment_dependent;

        auto written = write_x87_stack(*top, pop ? operand.index : 0U, *result);
        if (!written) return written;
        if (pop)
        {
            auto popped = pop_x87(*top);
            if (!popped) return popped;
        }
        return {};
    }

    [[nodiscard]] IRResult<void> lift_x87()
    {
        switch (instruction_.opcode)
        {
        case X86LegacyFpOpcode::x87_fld: return lift_x87_fld();
        case X86LegacyFpOpcode::x87_fst: return lift_x87_fst(false);
        case X86LegacyFpOpcode::x87_fstp: return lift_x87_fst(true);
        case X86LegacyFpOpcode::x87_fxch: return lift_x87_fxch();
        case X86LegacyFpOpcode::x87_fld1: return lift_x87_constant(true);
        case X86LegacyFpOpcode::x87_fldz: return lift_x87_constant(false);
        default: return lift_x87_arithmetic();
        }
    }

    [[nodiscard]] IRResult<void> enter_mmx()
    {
        if (!context_.features.mmx)
        {
            return std::unexpected(make_error(
                IRErrorCode::unsupported_operation,
                "MMX instruction requires the MMX target feature."));
        }
        auto operations = append_enter_mmx_state(module_, provenance_);
        if (!operations) return std::unexpected(operations.error());
        operations_.insert(operations_.end(), operations->begin(), operations->end());
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> read_mmx(std::uint8_t index)
    {
        auto read = append_read_mmx_register(module_, index, context_.features, provenance_);
        if (!read) return std::unexpected(read.error());
        operations_.push_back(read->operation);
        return read->value;
    }

    [[nodiscard]] IRResult<void> write_mmx(std::uint8_t index, IRValueId value)
    {
        auto writes = append_write_mmx_register(
            module_, index, value, context_.features, provenance_);
        if (!writes) return std::unexpected(writes.error());
        operations_.insert(operations_.end(), writes->begin(), writes->end());
        return {};
    }

    [[nodiscard]] IRResult<void> lift_mmx_move()
    {
        if (instruction_.operands.size() != 2U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "MOVQ MMX form requires exactly two operands."));
        }
        const auto destination_reg = get_register(
            instruction_.operands[0], X86FpRegisterClass::mmx);
        const auto source_reg = get_register(
            instruction_.operands[1], X86FpRegisterClass::mmx);
        const auto destination_memory = get_memory(instruction_.operands[0]);
        const auto source_memory = get_memory(instruction_.operands[1]);
        if ((!destination_reg && !destination_memory) ||
            (!source_reg && !source_memory) ||
            (destination_memory && source_memory))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "MOVQ MMX requires one register and one register or memory operand."));
        }
        if (destination_reg)
        {
            auto valid = validate_mmx_register(*destination_reg);
            if (!valid) return valid;
        }
        if (source_reg)
        {
            auto valid = validate_mmx_register(*source_reg);
            if (!valid) return valid;
        }
        IRValueId value;
        if (source_reg)
        {
            auto read = read_mmx(source_reg->index);
            if (!read) return std::unexpected(read.error());
            value = *read;
        }
        else
        {
            auto bits64 = intern_bits(module_, 64U);
            if (!bits64) return std::unexpected(bits64.error());
            auto loaded = append_memory_load(
                module_, *source_memory, *bits64, 0U, memory_state_, provenance_, operations_);
            if (!loaded) return std::unexpected(loaded.error());
            value = *loaded;
        }
        if (destination_reg)
        {
            auto written = write_mmx(destination_reg->index, value);
            if (!written) return written;
            result_value_ = value;
        }
        else
        {
            auto stored = append_memory_store(
                module_, *destination_memory, value, 0U, memory_state_, provenance_, operations_);
            if (!stored) return std::unexpected(stored.error());
            memory_state_ = *stored;
        }
        return {};
    }

    [[nodiscard]] IRResult<void> lift_mmx_packed_binary()
    {
        if (instruction_.operands.size() != 2U ||
            !is_register(instruction_.operands[0], X86FpRegisterClass::mmx) ||
            !is_register(instruction_.operands[1], X86FpRegisterClass::mmx))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Packed MMX arithmetic requires two MMX register operands."));
        }
        const auto destination = *get_register(
            instruction_.operands[0], X86FpRegisterClass::mmx);
        const auto source = *get_register(
            instruction_.operands[1], X86FpRegisterClass::mmx);
        auto destination_valid = validate_mmx_register(destination);
        auto source_valid = validate_mmx_register(source);
        if (!destination_valid || !source_valid)
            return std::unexpected(!destination_valid ? destination_valid.error() : source_valid.error());

        std::uint32_t lane_width = 0U;
        switch (instruction_.opcode)
        {
        case X86LegacyFpOpcode::mmx_paddb:
        case X86LegacyFpOpcode::mmx_psubb: lane_width = 8U; break;
        case X86LegacyFpOpcode::mmx_paddw:
        case X86LegacyFpOpcode::mmx_psubw: lane_width = 16U; break;
        case X86LegacyFpOpcode::mmx_paddd:
        case X86LegacyFpOpcode::mmx_psubd: lane_width = 32U; break;
        default: break;
        }
        auto byte_type = intern_bits(module_, lane_width);
        if (!byte_type) return std::unexpected(byte_type.error());
        const std::uint32_t lane_count = 64U / lane_width;
        auto vector_type = intern_vector(module_, *byte_type, lane_count);
        auto bits64 = intern_bits(module_, 64U);
        if (!vector_type || !bits64)
            return std::unexpected(!vector_type ? vector_type.error() : bits64.error());
        auto left_bits = read_mmx(destination.index);
        auto right_bits = read_mmx(source.index);
        if (!left_bits || !right_bits)
            return std::unexpected(!left_bits ? left_bits.error() : right_bits.error());
        auto left = append_bitcast(module_, *left_bits, *vector_type, provenance_, operations_, "mmx.left.lanes");
        auto right = append_bitcast(module_, *right_bits, *vector_type, provenance_, operations_, "mmx.right.lanes");
        if (!left || !right)
            return std::unexpected(!left ? left.error() : right.error());
        const std::array operands{*left, *right};
        const std::string name = "x86.mmx." + std::string(to_string(instruction_.opcode));
        IRVectorOperationAttributes attributes;
        attributes.intrinsic_name = name;
        attributes.lane_width_bits = lane_width;
        attributes.lane_count = lane_count;
        auto packed = append_intrinsic(
            module_, name, operands, *vector_type, IREffect::none,
            IRSemanticStatus::exact, attributes, provenance_, operations_);
        if (!packed) return std::unexpected(packed.error());
        auto raw = append_bitcast(module_, *packed, *bits64, provenance_, operations_, "mmx.result.bits");
        if (!raw) return std::unexpected(raw.error());
        auto written = write_mmx(destination.index, *raw);
        if (!written) return written;
        result_value_ = *raw;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_mmx_logical()
    {
        if (instruction_.operands.size() != 2U ||
            !is_register(instruction_.operands[0], X86FpRegisterClass::mmx) ||
            !is_register(instruction_.operands[1], X86FpRegisterClass::mmx))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "MMX logical operation requires two MMX register operands."));
        }
        const auto destination = *get_register(
            instruction_.operands[0], X86FpRegisterClass::mmx);
        const auto source = *get_register(
            instruction_.operands[1], X86FpRegisterClass::mmx);
        auto destination_valid = validate_mmx_register(destination);
        auto source_valid = validate_mmx_register(source);
        if (!destination_valid || !source_valid)
            return std::unexpected(!destination_valid ? destination_valid.error() : source_valid.error());
        auto left = read_mmx(destination.index);
        auto right = read_mmx(source.index);
        if (!left || !right) return std::unexpected(!left ? left.error() : right.error());
        auto bits64 = intern_bits(module_, 64U);
        if (!bits64) return std::unexpected(bits64.error());
        IROpcode opcode = IROpcode::bit_and;
        if (instruction_.opcode == X86LegacyFpOpcode::mmx_pandn)
            opcode = IROpcode::bit_and_not;
        else if (instruction_.opcode == X86LegacyFpOpcode::mmx_por)
            opcode = IROpcode::bit_or;
        else if (instruction_.opcode == X86LegacyFpOpcode::mmx_pxor)
            opcode = IROpcode::bit_xor;
        IROperationSpec spec;
        spec.opcode = opcode;
        spec.operands = {*left, *right};
        spec.result_type = *bits64;
        spec.provenance = provenance_;
        spec.result_debug_name = "mmx.logical.result";
        auto result = append_result_operation(module_, std::move(spec), operations_);
        if (!result) return std::unexpected(result.error());
        auto written = write_mmx(destination.index, *result);
        if (!written) return written;
        result_value_ = *result;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_mmx()
    {
        if (instruction_.opcode == X86LegacyFpOpcode::mmx_emms)
        {
            if (!instruction_.operands.empty())
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "EMMS does not take explicit operands."));
            }
            if (!context_.features.mmx)
            {
                return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                    "EMMS requires the MMX target feature."));
            }
            auto emms = append_emms_state(module_, provenance_);
            if (!emms) return std::unexpected(emms.error());
            operations_.push_back(*emms);
            return {};
        }
        auto entered = enter_mmx();
        if (!entered) return entered;
        if (instruction_.opcode == X86LegacyFpOpcode::mmx_movq)
            return lift_mmx_move();
        if (instruction_.opcode == X86LegacyFpOpcode::mmx_paddb ||
            instruction_.opcode == X86LegacyFpOpcode::mmx_paddw ||
            instruction_.opcode == X86LegacyFpOpcode::mmx_paddd ||
            instruction_.opcode == X86LegacyFpOpcode::mmx_psubb ||
            instruction_.opcode == X86LegacyFpOpcode::mmx_psubw ||
            instruction_.opcode == X86LegacyFpOpcode::mmx_psubd)
            return lift_mmx_packed_binary();
        return lift_mmx_logical();
    }

    [[nodiscard]] IRResult<void> lift_sse_move()
    {
        if (instruction_.operands.size() != 2U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Legacy 128-bit vector move requires exactly two operands."));
        }
        const auto destination_reg = get_register(
            instruction_.operands[0], X86FpRegisterClass::xmm);
        const auto source_reg = get_register(
            instruction_.operands[1], X86FpRegisterClass::xmm);
        const auto destination_memory = get_memory(instruction_.operands[0]);
        const auto source_memory = get_memory(instruction_.operands[1]);
        if ((!destination_reg && !destination_memory) ||
            (!source_reg && !source_memory) ||
            (destination_memory && source_memory))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Legacy vector move requires one XMM register and one register or memory operand."));
        }
        const std::uint32_t required_alignment = is_sse_aligned_move(instruction_.opcode)
            ? 16U : 1U;
        if (destination_reg)
        {
            X86VectorView destination_view;
            IRValueId value;
            if (source_reg)
            {
                X86VectorView source_view;
                auto source_value = read_xmm(source_reg->index, source_view);
                if (!source_value) return std::unexpected(source_value.error());
                value = *source_value;
            }
            else
            {
                auto bits128 = intern_bits(module_, 128U);
                if (!bits128) return std::unexpected(bits128.error());
                auto loaded = append_memory_load(
                    module_, *source_memory, *bits128, required_alignment,
                    memory_state_, provenance_, operations_);
                if (!loaded) return std::unexpected(loaded.error());
                value = *loaded;
            }
            auto view = vector_view(destination_reg->index);
            if (!view) return std::unexpected(view.error());
            destination_view = *view;
            auto written = write_xmm(destination_view, value);
            if (!written) return written;
            result_value_ = value;
        }
        else
        {
            X86VectorView source_view;
            auto source_value = read_xmm(source_reg->index, source_view);
            if (!source_value) return std::unexpected(source_value.error());
            auto stored = append_memory_store(
                module_, *destination_memory, *source_value, required_alignment,
                memory_state_, provenance_, operations_);
            if (!stored) return std::unexpected(stored.error());
            memory_state_ = *stored;
        }
        return {};
    }

    [[nodiscard]] IRResult<void> lift_sse_arithmetic()
    {
        if (instruction_.operands.size() != 2U ||
            !is_register(instruction_.operands[0], X86FpRegisterClass::xmm) ||
            !is_register(instruction_.operands[1], X86FpRegisterClass::xmm))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M6 packed/scalar SSE arithmetic requires two XMM register operands."));
        }
        const auto destination = *get_register(
            instruction_.operands[0], X86FpRegisterClass::xmm);
        const auto source = *get_register(
            instruction_.operands[1], X86FpRegisterClass::xmm);
        X86VectorView destination_view;
        X86VectorView source_view;
        auto left_raw = read_xmm(destination.index, destination_view);
        auto right_raw = read_xmm(source.index, source_view);
        if (!left_raw || !right_raw)
            return std::unexpected(!left_raw ? left_raw.error() : right_raw.error());

        const std::uint32_t lane_width = sse_lane_width(instruction_.opcode);
        const std::uint32_t lane_count = 128U / lane_width;
        const auto element_format = lane_width == 32U
            ? FloatingPointFormat::ieee_binary32
            : FloatingPointFormat::ieee_binary64;
        auto element_type = intern_float(module_, element_format);
        if (!element_type) return std::unexpected(element_type.error());
        auto vector_type = intern_vector(module_, *element_type, lane_count);
        if (!vector_type) return std::unexpected(vector_type.error());
        auto left = append_bitcast(
            module_, *left_raw, *vector_type, provenance_, operations_, "sse.left.lanes");
        auto right = append_bitcast(
            module_, *right_raw, *vector_type, provenance_, operations_, "sse.right.lanes");
        if (!left || !right) return std::unexpected(!left ? left.error() : right.error());

        auto mxcsr = append_read_state(
            module_, describe_mxcsr(), provenance_, "mxcsr.before_sse_fp");
        if (!mxcsr) return std::unexpected(mxcsr.error());
        operations_.push_back(mxcsr->operation);
        auto bits32 = intern_bits(module_, 32U);
        if (!bits32) return std::unexpected(bits32.error());
        const std::array operands{*left, *right, mxcsr->value};
        IRVectorOperationAttributes attributes;
        attributes.intrinsic_name = std::string(sse_operation_name(instruction_.opcode));
        attributes.lane_width_bits = lane_width;
        attributes.lane_count = lane_count;
        attributes.scalar_lane_only = is_scalar_sse(instruction_.opcode);
        attributes.preserves_inactive_lanes = is_scalar_sse(instruction_.opcode);
        attributes.reads_mxcsr = true;
        attributes.updates_mxcsr_status = true;
        const std::array extra_types{*bits32};
        IROperationSpec operation;
        operation.opcode = IROpcode::intrinsic;
        operation.operands.assign(operands.begin(), operands.end());
        operation.result_type = *vector_type;
        operation.additional_result_types.assign(extra_types.begin(), extra_types.end());
        operation.effects = IREffect::read_architectural_state |
            IREffect::write_architectural_state | IREffect::may_trap;
        operation.semantic_status = IRSemanticStatus::environment_dependent;
        operation.attributes = attributes;
        operation.provenance = provenance_;
        operation.result_debug_name = attributes.intrinsic_name;
        auto built = module_.append_operation(std::move(operation));
        if (!built) return std::unexpected(built.error());
        operations_.push_back(built->operation);
        if (!built->result || built->additional_results.size() != 1U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "SSE arithmetic did not produce vector result plus updated MXCSR."));
        }
        auto mxcsr_write = append_write_state(
            module_, describe_mxcsr(), built->additional_results.front(), provenance_);
        if (!mxcsr_write) return std::unexpected(mxcsr_write.error());
        operations_.push_back(*mxcsr_write);
        auto vector_write = write_xmm(destination_view, *built->result);
        if (!vector_write) return vector_write;
        result_value_ = *built->result;
        semantic_status_ = IRSemanticStatus::environment_dependent;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_sse_logical()
    {
        if (instruction_.operands.size() != 2U ||
            !is_register(instruction_.operands[0], X86FpRegisterClass::xmm) ||
            !is_register(instruction_.operands[1], X86FpRegisterClass::xmm))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Legacy SSE logical operations require two XMM register operands."));
        }
        const auto destination = *get_register(
            instruction_.operands[0], X86FpRegisterClass::xmm);
        const auto source = *get_register(
            instruction_.operands[1], X86FpRegisterClass::xmm);
        X86VectorView destination_view;
        X86VectorView source_view;
        auto left = read_xmm(destination.index, destination_view);
        auto right = read_xmm(source.index, source_view);
        if (!left || !right) return std::unexpected(!left ? left.error() : right.error());
        auto bits128 = intern_bits(module_, 128U);
        if (!bits128) return std::unexpected(bits128.error());
        IROpcode opcode = IROpcode::bit_and;
        switch (instruction_.opcode)
        {
        case X86LegacyFpOpcode::sse_andnps:
        case X86LegacyFpOpcode::sse_andnpd: opcode = IROpcode::bit_and_not; break;
        case X86LegacyFpOpcode::sse_orps:
        case X86LegacyFpOpcode::sse_orpd: opcode = IROpcode::bit_or; break;
        case X86LegacyFpOpcode::sse_xorps:
        case X86LegacyFpOpcode::sse_xorpd: opcode = IROpcode::bit_xor; break;
        default: break;
        }
        IROperationSpec operation;
        operation.opcode = opcode;
        operation.operands = {*left, *right};
        operation.result_type = *bits128;
        operation.provenance = provenance_;
        operation.result_debug_name = "sse.logical.result";
        auto result = append_result_operation(module_, std::move(operation), operations_);
        if (!result) return std::unexpected(result.error());
        auto written = write_xmm(destination_view, *result);
        if (!written) return written;
        result_value_ = *result;
        return {};
    }

    IRModule& module_;
    const X86LegacyFpInstruction& instruction_;
    X86LegacyFpLiftContext& context_;
    IRProvenance provenance_;
    std::vector<IROperationId> operations_;
    IRValueId memory_state_ = context_.memory_state;
    std::optional<IRValueId> result_value_;
    IRSemanticStatus semantic_status_ = IRSemanticStatus::exact;
};

} // namespace

IRResult<X86LegacyFpLiftResult> X86LegacyFpInstructionLifter::lift(
    IRModule& module,
    const X86LegacyFpInstruction& instruction,
    X86LegacyFpLiftContext& context) const
{
    const auto checkpoint = module.checkpoint();
    const IRValueId original_memory_state = context.memory_state;
    auto result = LegacyFpLifterImpl(module, instruction, context).run();
    if (!result)
    {
        auto rolled_back = module.rollback(checkpoint);
        context.memory_state = original_memory_state;
        if (!rolled_back)
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_operation,
                "Legacy FP lift failed and the module checkpoint could not be rolled back."));
        }
        return std::unexpected(result.error());
    }
    return *result;
}

std::string_view to_string(X86LegacyFpOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86LegacyFpOpcode::x87_fld: return "fld";
    case X86LegacyFpOpcode::x87_fst: return "fst";
    case X86LegacyFpOpcode::x87_fstp: return "fstp";
    case X86LegacyFpOpcode::x87_fxch: return "fxch";
    case X86LegacyFpOpcode::x87_fld1: return "fld1";
    case X86LegacyFpOpcode::x87_fldz: return "fldz";
    case X86LegacyFpOpcode::x87_fadd: return "fadd";
    case X86LegacyFpOpcode::x87_fsub: return "fsub";
    case X86LegacyFpOpcode::x87_fsubr: return "fsubr";
    case X86LegacyFpOpcode::x87_fmul: return "fmul";
    case X86LegacyFpOpcode::x87_fdiv: return "fdiv";
    case X86LegacyFpOpcode::x87_fdivr: return "fdivr";
    case X86LegacyFpOpcode::x87_faddp: return "faddp";
    case X86LegacyFpOpcode::x87_fsubp: return "fsubp";
    case X86LegacyFpOpcode::x87_fsubrp: return "fsubrp";
    case X86LegacyFpOpcode::x87_fmulp: return "fmulp";
    case X86LegacyFpOpcode::x87_fdivp: return "fdivp";
    case X86LegacyFpOpcode::x87_fdivrp: return "fdivrp";
    case X86LegacyFpOpcode::mmx_movq: return "movq";
    case X86LegacyFpOpcode::mmx_paddb: return "paddb";
    case X86LegacyFpOpcode::mmx_paddw: return "paddw";
    case X86LegacyFpOpcode::mmx_paddd: return "paddd";
    case X86LegacyFpOpcode::mmx_psubb: return "psubb";
    case X86LegacyFpOpcode::mmx_psubw: return "psubw";
    case X86LegacyFpOpcode::mmx_psubd: return "psubd";
    case X86LegacyFpOpcode::mmx_pand: return "pand";
    case X86LegacyFpOpcode::mmx_pandn: return "pandn";
    case X86LegacyFpOpcode::mmx_por: return "por";
    case X86LegacyFpOpcode::mmx_pxor: return "pxor";
    case X86LegacyFpOpcode::mmx_emms: return "emms";
    case X86LegacyFpOpcode::sse_movaps: return "movaps";
    case X86LegacyFpOpcode::sse_movups: return "movups";
    case X86LegacyFpOpcode::sse_movapd: return "movapd";
    case X86LegacyFpOpcode::sse_movupd: return "movupd";
    case X86LegacyFpOpcode::sse_movdqa: return "movdqa";
    case X86LegacyFpOpcode::sse_movdqu: return "movdqu";
    case X86LegacyFpOpcode::sse_addps: return "addps";
    case X86LegacyFpOpcode::sse_subps: return "subps";
    case X86LegacyFpOpcode::sse_mulps: return "mulps";
    case X86LegacyFpOpcode::sse_divps: return "divps";
    case X86LegacyFpOpcode::sse_addpd: return "addpd";
    case X86LegacyFpOpcode::sse_subpd: return "subpd";
    case X86LegacyFpOpcode::sse_mulpd: return "mulpd";
    case X86LegacyFpOpcode::sse_divpd: return "divpd";
    case X86LegacyFpOpcode::sse_addss: return "addss";
    case X86LegacyFpOpcode::sse_subss: return "subss";
    case X86LegacyFpOpcode::sse_mulss: return "mulss";
    case X86LegacyFpOpcode::sse_divss: return "divss";
    case X86LegacyFpOpcode::sse_addsd: return "addsd";
    case X86LegacyFpOpcode::sse_subsd: return "subsd";
    case X86LegacyFpOpcode::sse_mulsd: return "mulsd";
    case X86LegacyFpOpcode::sse_divsd: return "divsd";
    case X86LegacyFpOpcode::sse_andps: return "andps";
    case X86LegacyFpOpcode::sse_andnps: return "andnps";
    case X86LegacyFpOpcode::sse_orps: return "orps";
    case X86LegacyFpOpcode::sse_xorps: return "xorps";
    case X86LegacyFpOpcode::sse_andpd: return "andpd";
    case X86LegacyFpOpcode::sse_andnpd: return "andnpd";
    case X86LegacyFpOpcode::sse_orpd: return "orpd";
    case X86LegacyFpOpcode::sse_xorpd: return "xorpd";
    }
    return "invalid_legacy_fp_opcode";
}

} // namespace e3fc::ir::x86_64
