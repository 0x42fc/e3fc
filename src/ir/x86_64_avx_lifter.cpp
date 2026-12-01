#include "e3fc/ir/x86_64_avx_lifter.hpp"

#include <array>
#include <limits>
#include <string>
#include <utility>

#include "e3fc/ir/ir_verifier.hpp"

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

[[nodiscard]] IRResult<IRTypeId> intern_vector(
    IRModule& module,
    IRTypeId element_type,
    std::uint32_t element_count)
{
    return module.intern_type(IRTypeSpec::vector(element_type, element_count));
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
            "AVX result-producing operation did not create its primary result."));
    }
    return *built->result;
}

[[nodiscard]] IRResult<IRValueId> append_bitcast(
    IRModule& module,
    IRValueId value,
    IRTypeId result_type,
    const IRProvenance& provenance,
    std::vector<IROperationId>& operations,
    std::string debug_name)
{
    IROperationSpec spec;
    spec.opcode = IROpcode::bitcast;
    spec.operands = {value};
    spec.result_type = result_type;
    spec.provenance = provenance;
    spec.result_debug_name = std::move(debug_name);
    return append_result_operation(module, std::move(spec), operations);
}

[[nodiscard]] bool is_float_opcode(X86AVXVectorOpcode opcode) noexcept
{
    return opcode >= X86AVXVectorOpcode::add_ps &&
        opcode <= X86AVXVectorOpcode::divide_pd;
}

[[nodiscard]] bool is_integer_arithmetic(X86AVXVectorOpcode opcode) noexcept
{
    return opcode >= X86AVXVectorOpcode::add_i8 &&
        opcode <= X86AVXVectorOpcode::subtract_i64;
}

[[nodiscard]] bool is_integer_logical(X86AVXVectorOpcode opcode) noexcept
{
    return opcode >= X86AVXVectorOpcode::bit_and &&
        opcode <= X86AVXVectorOpcode::bit_xor;
}

[[nodiscard]] std::uint32_t lane_width(X86AVXVectorOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86AVXVectorOpcode::add_pd:
    case X86AVXVectorOpcode::subtract_pd:
    case X86AVXVectorOpcode::multiply_pd:
    case X86AVXVectorOpcode::divide_pd:
    case X86AVXVectorOpcode::add_i64:
    case X86AVXVectorOpcode::subtract_i64:
        return 64U;
    case X86AVXVectorOpcode::add_i16:
    case X86AVXVectorOpcode::subtract_i16:
        return 16U;
    case X86AVXVectorOpcode::add_i8:
    case X86AVXVectorOpcode::subtract_i8:
        return 8U;
    default:
        return 32U;
    }
}

[[nodiscard]] std::string_view operation_name(X86AVXVectorOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86AVXVectorOpcode::add_ps: return "vaddps";
    case X86AVXVectorOpcode::add_pd: return "vaddpd";
    case X86AVXVectorOpcode::subtract_ps: return "vsubps";
    case X86AVXVectorOpcode::subtract_pd: return "vsubpd";
    case X86AVXVectorOpcode::multiply_ps: return "vmulps";
    case X86AVXVectorOpcode::multiply_pd: return "vmulpd";
    case X86AVXVectorOpcode::divide_ps: return "vdivps";
    case X86AVXVectorOpcode::divide_pd: return "vdivpd";
    case X86AVXVectorOpcode::add_i8: return "vpaddb";
    case X86AVXVectorOpcode::add_i16: return "vpaddw";
    case X86AVXVectorOpcode::add_i32: return "vpaddd";
    case X86AVXVectorOpcode::add_i64: return "vpaddq";
    case X86AVXVectorOpcode::subtract_i8: return "vpsubb";
    case X86AVXVectorOpcode::subtract_i16: return "vpsubw";
    case X86AVXVectorOpcode::subtract_i32: return "vpsubd";
    case X86AVXVectorOpcode::subtract_i64: return "vpsubq";
    case X86AVXVectorOpcode::bit_and: return "vpand";
    case X86AVXVectorOpcode::bit_and_not: return "vpandn";
    case X86AVXVectorOpcode::bit_or: return "vpor";
    case X86AVXVectorOpcode::bit_xor: return "vpxor";
    }
    return "invalid-avx-opcode";
}

[[nodiscard]] IRResult<void> validate_feature(
    X86AVXVectorOpcode opcode,
    const X86AVXVectorInstruction& instruction,
    const X86TargetFeatures& features,
    const X86AVXExecutionState& execution_state)
{
    if (operation_name(opcode) == "invalid-avx-opcode")
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "Unknown or unsupported M7 vector opcode."));
    }
    if (instruction.encoding != X86VectorEncoding::vex &&
        instruction.encoding != X86VectorEncoding::evex)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "M7 accepts VEX or EVEX encodings only."));
    }

    if (instruction.vector_width_bits != instruction.encoded_vector_width_bits ||
        (instruction.vector_width_bits != 128U &&
         instruction.vector_width_bits != 256U &&
         instruction.vector_width_bits != 512U))
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "Decoded vector width is inconsistent or unsupported."));
    }

    const bool avx_os_state_enabled = execution_state.xsave_supported &&
        execution_state.osxsave_enabled && execution_state.xmm_state_enabled &&
        execution_state.ymm_state_enabled;
    const bool avx512_os_state_enabled = avx_os_state_enabled &&
        execution_state.opmask_state_enabled && execution_state.zmm_hi256_state_enabled &&
        execution_state.hi16_zmm_state_enabled;
    if (!avx_os_state_enabled)
    {
        return std::unexpected(make_error(
            IRErrorCode::unsupported_operation,
            "AVX execution requires XSAVE support, CR4.OSXSAVE, and XCR0 XMM/YMM state enablement."));
    }

    if (instruction.encoding == X86VectorEncoding::vex)
    {
        if (instruction.vector_width_bits == 512U || !features.avx)
        {
            return std::unexpected(make_error(
                IRErrorCode::unsupported_operation,
                "VEX vector operations require AVX and support 128/256-bit widths only."));
        }
        if (instruction.opmask_register.has_value() || instruction.zeroing_mask ||
            instruction.embedded_broadcast || instruction.embedded_rounding ||
            instruction.suppress_all_exceptions)
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "VEX encoding cannot carry EVEX mask, broadcast, rounding, or SAE fields."));
        }
    }
    else
    {
        if (!avx512_os_state_enabled)
        {
            return std::unexpected(make_error(
                IRErrorCode::unsupported_operation,
                "AVX-512 execution additionally requires XCR0 opmask, ZMM_Hi256, and Hi16_ZMM state."));
        }
        if (!features.avx || !features.avx512f ||
            (instruction.vector_width_bits < 512U && !features.avx512vl))
        {
            return std::unexpected(make_error(
                IRErrorCode::unsupported_operation,
                "EVEX requires AVX-512F and AVX-512VL for 128/256-bit forms."));
        }
        if (instruction.zeroing_mask && !instruction.opmask_register.has_value())
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "EVEX zeroing requires an explicit non-k0 opmask register."));
        }
        if (instruction.opmask_register.has_value() &&
            (*instruction.opmask_register == 0U || *instruction.opmask_register > 7U))
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "EVEX predicate masking requires K1-K7; K0 means no predicate."));
        }
        if (instruction.embedded_broadcast && instruction.embedded_rounding)
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "EVEX.b cannot mean memory broadcast and embedded rounding simultaneously."));
        }
    }

    if (instruction.embedded_rounding &&
        (!is_float_opcode(opcode) || instruction.encoding != X86VectorEncoding::evex ||
         instruction.vector_width_bits != 512U || instruction.suppress_all_exceptions == false ||
         instruction.rounding_mode > 3U))
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "Embedded rounding is supported only for EVEX.512 floating-point register forms with SAE."));
    }
    if (instruction.suppress_all_exceptions && !instruction.embedded_rounding)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "SAE in this M7 subset is tied to EVEX embedded rounding."));
    }
    if (instruction.embedded_broadcast &&
        (instruction.encoding != X86VectorEncoding::evex || lane_width(opcode) < 32U))
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "This M7 subset permits EVEX memory broadcast only for 32/64-bit elements."));
    }

    if (is_float_opcode(opcode))
    {
        if (!execution_state.osxmmexcpt_enabled)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "Vector floating-point lifting requires OS SIMD floating-exception support."));
        }
        if (instruction.encoding == X86VectorEncoding::vex && !features.avx)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "Floating-point VEX arithmetic requires AVX."));
        }
    }
    else if (is_integer_arithmetic(opcode))
    {
        if (instruction.encoding == X86VectorEncoding::vex && !features.avx2)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "VEX packed integer arithmetic requires AVX2."));
        }
        if (instruction.encoding == X86VectorEncoding::evex)
        {
            const auto width = lane_width(opcode);
            if ((width <= 16U && !features.avx512bw) ||
                (width >= 32U && !features.avx512f))
            {
                return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                    "Selected EVEX packed integer operation requires AVX-512BW or AVX-512F."));
            }
        }
    }
    else if (is_integer_logical(opcode))
    {
        if (instruction.encoding == X86VectorEncoding::vex && !features.avx2)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "VEX integer logical operations require AVX2."));
        }
    }
    return {};
}

class AVXLifterImpl
{
public:
    AVXLifterImpl(
        IRModule& module,
        const X86AVXVectorInstruction& instruction,
        X86AVXLiftContext& context)
        : module_(module), instruction_(instruction), context_(context),
          memory_state_(context.memory_state)
    {
        provenance_.source_instructions.push_back(instruction.source_instruction);
    }

    [[nodiscard]] IRResult<X86AVXLiftResult> run()
    {
        auto valid = validate_instruction();
        if (!valid) return std::unexpected(valid.error());
        auto lifted = lift_vector_operation();
        if (!lifted) return std::unexpected(lifted.error());
        context_.memory_state = memory_state_;
        return X86AVXLiftResult{
            std::move(operations_), result_value_, memory_state_, semantic_status_};
    }

private:
    [[nodiscard]] IRResult<void> validate_instruction()
    {
        const auto* source = module_.find_source_instruction(instruction_.source_instruction);
        if (source == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_provenance,
                "AVX instruction must reference a source record in the same IR module."));
        }
        if (source->virtual_address != instruction_.address || source->bytes.empty() ||
            source->bytes.size() > 15U ||
            source->virtual_address > std::numeric_limits<std::uint64_t>::max() - source->bytes.size() ||
            instruction_.next_instruction_address != source->virtual_address + source->bytes.size())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_provenance,
                "AVX source address, byte length, and next address are inconsistent."));
        }
        const auto* memory_value = module_.find_value(context_.memory_state);
        const auto* memory_type = memory_value != nullptr
            ? module_.find_type(memory_value->type) : nullptr;
        if (memory_type == nullptr || memory_type->kind != IRTypeKind::memory_state)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_value,
                "AVX lifter requires a valid memory-state token."));
        }
        if (instruction_.lock_prefix)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "LOCK is not valid for the supported AVX vector instruction forms."));
        }
        auto feature = validate_feature(
            instruction_.opcode, instruction_, context_.features, context_.execution_state);
        if (!feature) return feature;
        if (instruction_.operands.size() != 3U ||
            !std::holds_alternative<X86AVXVectorRegisterOperand>(instruction_.operands[0]) ||
            !std::holds_alternative<X86AVXVectorRegisterOperand>(instruction_.operands[1]) ||
            (!std::holds_alternative<X86AVXVectorRegisterOperand>(instruction_.operands[2]) &&
             !std::holds_alternative<X86AVXVectorMemoryOperand>(instruction_.operands[2])))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Supported AVX arithmetic/logical instructions require destination, register source, and register/memory source."));
        }
        const auto* destination = std::get_if<X86AVXVectorRegisterOperand>(&instruction_.operands[0]);
        const auto* source1 = std::get_if<X86AVXVectorRegisterOperand>(&instruction_.operands[1]);
        const auto* source2 = std::get_if<X86AVXVectorRegisterOperand>(&instruction_.operands[2]);
        const auto* memory2 = std::get_if<X86AVXVectorMemoryOperand>(&instruction_.operands[2]);
        const auto register_limit = instruction_.encoding == X86VectorEncoding::vex ? 16U : 32U;
        if (destination->index >= register_limit || source1->index >= register_limit ||
            (source2 != nullptr && source2->index >= register_limit))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Vector register index is not encodable by the selected prefix."));
        }
        if (memory2 != nullptr)
        {
            const std::uint32_t expected_width = instruction_.embedded_broadcast
                ? lane_width(instruction_.opcode) : instruction_.vector_width_bits;
            if (memory2->width_bits != expected_width ||
                (memory2->alignment != 0U &&
                 (memory2->alignment & (memory2->alignment - 1U)) != 0U))
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "Vector memory source width or alignment metadata is invalid."));
            }
            const auto* address_value = module_.find_value(memory2->address);
            const auto* address_type = address_value != nullptr
                ? module_.find_type(address_value->type) : nullptr;
            if (address_type == nullptr || address_type->kind != IRTypeKind::pointer)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_type,
                    "Vector memory source must reference a pointer-typed IR value."));
            }
        }
        if (instruction_.embedded_broadcast && memory2 == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "EVEX embedded broadcast requires a memory source operand."));
        }
        if (instruction_.embedded_rounding && source2 == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "EVEX embedded rounding is supported only for register-register forms."));
        }
        if (instruction_.zeroing_mask && !instruction_.opmask_register.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Zeroing mask requires an opmask register."));
        }
        return {};
    }

    [[nodiscard]] IRResult<IRTypeId> vector_type() const
    {
        const std::uint32_t width = lane_width(instruction_.opcode);
        IRResult<IRTypeId> element = is_float_opcode(instruction_.opcode)
            ? module_.intern_type(IRTypeSpec::floating(
                width == 32U ? FloatingPointFormat::ieee_binary32 :
                               FloatingPointFormat::ieee_binary64))
            : intern_bits(module_, width);
        if (!element) return std::unexpected(element.error());
        return intern_vector(module_, *element, instruction_.vector_width_bits / width);
    }

    [[nodiscard]] IRResult<IRValueId> read_vector_register(
        std::uint8_t index,
        IRTypeId typed_vector)
    {
        auto view = describe_vector_register(index, instruction_.vector_width_bits, context_.features);
        if (!view) return std::unexpected(view.error());
        auto encoding = validate_vector_encoding(*view, instruction_.encoding, context_.features);
        if (!encoding) return std::unexpected(encoding.error());
        auto read = append_read_vector(module_, *view, provenance_,
            "vector." + std::to_string(instruction_.vector_width_bits) + "." + std::to_string(index));
        if (!read) return std::unexpected(read.error());
        operations_.push_back(read->operation);
        return append_bitcast(module_, read->value, typed_vector, provenance_, operations_, "avx.vector.input");
    }

    [[nodiscard]] IRResult<IRValueId> read_memory_source(
        const X86AVXVectorMemoryOperand& memory,
        IRTypeId typed_vector)
    {
        const auto* pointer_value = module_.find_value(memory.address);
        const auto* pointer_type = pointer_value != nullptr
            ? module_.find_type(pointer_value->type) : nullptr;
        if (pointer_type == nullptr || pointer_type->kind != IRTypeKind::pointer)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "AVX memory load requires a pointer-valued address."));
        }
        IRTypeId load_type = typed_vector;
        if (instruction_.embedded_broadcast)
        {
            auto bits = intern_bits(module_, memory.width_bits);
            if (!bits) return std::unexpected(bits.error());
            load_type = *bits;
        }
        IRMemoryAccessAttributes attributes;
        attributes.access_width_bits = memory.width_bits;
        attributes.alignment = memory.alignment;
        attributes.address_space = pointer_type->address_space;
        attributes.is_volatile = memory.is_volatile;
        IROperationSpec load;
        load.opcode = IROpcode::load;
        load.operands = {memory_state_, memory.address};
        load.result_type = load_type;
        load.effects = IREffect::read_memory | IREffect::may_trap;
        if (memory.is_volatile) load.effects |= IREffect::volatile_access;
        load.attributes = attributes;
        load.provenance = provenance_;
        load.result_debug_name = instruction_.embedded_broadcast
            ? "avx.broadcast.scalar.load" : "avx.vector.memory.load";
        auto loaded = append_result_operation(module_, std::move(load), operations_);
        if (!loaded) return std::unexpected(loaded.error());
        if (!instruction_.embedded_broadcast) return loaded;

        IROperationSpec broadcast;
        broadcast.opcode = IROpcode::intrinsic;
        broadcast.operands = {*loaded};
        broadcast.result_type = typed_vector;
        broadcast.semantic_status = IRSemanticStatus::exact;
        broadcast.attributes = IRIntrinsicAttributes{"x86.avx.broadcast_memory_element"};
        broadcast.provenance = provenance_;
        broadcast.result_debug_name = "avx.broadcast.vector";
        return append_result_operation(module_, std::move(broadcast), operations_);
    }

    [[nodiscard]] IRResult<IRValueId> read_mask(std::uint32_t lane_count)
    {
        if (!instruction_.opmask_register.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "A predicate mask was requested but the instruction has no K-register."));
        }
        const auto active_width = static_cast<std::uint8_t>(lane_count < 8U ? 8U : lane_count);
        auto view = describe_opmask_register(
            *instruction_.opmask_register, active_width, context_.features);
        if (!view) return std::unexpected(view.error());
        auto read = append_read_state(module_, view->storage, provenance_, "avx.opmask");
        if (!read) return std::unexpected(read.error());
        operations_.push_back(read->operation);
        return read->value;
    }

    [[nodiscard]] IRResult<void> lift_vector_operation()
    {
        auto typed_vector = vector_type();
        if (!typed_vector) return std::unexpected(typed_vector.error());
        const auto destination = std::get<X86AVXVectorRegisterOperand>(instruction_.operands[0]);
        const auto source1 = std::get<X86AVXVectorRegisterOperand>(instruction_.operands[1]);

        auto source1_value = read_vector_register(source1.index, *typed_vector);
        if (!source1_value) return std::unexpected(source1_value.error());
        IRResult<IRValueId> source2_value = [&]() -> IRResult<IRValueId>
        {
            if (const auto* reg = std::get_if<X86AVXVectorRegisterOperand>(&instruction_.operands[2]))
                return read_vector_register(reg->index, *typed_vector);
            return read_memory_source(std::get<X86AVXVectorMemoryOperand>(instruction_.operands[2]), *typed_vector);
        }();
        if (!source2_value) return std::unexpected(source2_value.error());

        const std::uint32_t count = instruction_.vector_width_bits / lane_width(instruction_.opcode);
        const bool floating = is_float_opcode(instruction_.opcode);
        IRAVXVectorOperationAttributes attributes;
        attributes.intrinsic_name = std::string("x86.avx.") + std::string(operation_name(instruction_.opcode));
        attributes.vector_width_bits = instruction_.vector_width_bits;
        attributes.lane_width_bits = lane_width(instruction_.opcode);
        attributes.lane_count = count;
        attributes.encoding = instruction_.encoding == X86VectorEncoding::vex
            ? IRAVXEncoding::vex : IRAVXEncoding::evex;
        attributes.floating_point = floating;
        attributes.broadcasted_memory_source = instruction_.embedded_broadcast;
        attributes.broadcast_element_width_bits = instruction_.embedded_broadcast
            ? lane_width(instruction_.opcode) : 0U;
        attributes.embedded_rounding = instruction_.embedded_rounding;
        attributes.rounding_mode = instruction_.rounding_mode;
        attributes.suppress_all_exceptions = instruction_.suppress_all_exceptions;

        std::vector<IRValueId> operands;
        if (instruction_.opmask_register.has_value())
        {
            if (!instruction_.zeroing_mask)
            {
                auto old_destination = read_vector_register(destination.index, *typed_vector);
                if (!old_destination) return std::unexpected(old_destination.error());
                attributes.mask_mode = IRVectorMaskMode::merge;
                attributes.merge_source_operand_index = static_cast<std::uint8_t>(operands.size());
                operands.push_back(*old_destination);
            }
            else
            {
                attributes.mask_mode = IRVectorMaskMode::zero;
            }
        }

        attributes.source1_operand_index = static_cast<std::uint8_t>(operands.size());
        operands.push_back(*source1_value);
        attributes.source2_operand_index = static_cast<std::uint8_t>(operands.size());
        operands.push_back(*source2_value);

        if (instruction_.opmask_register.has_value())
        {
            auto mask = read_mask(count);
            if (!mask) return std::unexpected(mask.error());
            attributes.opmask_register = *instruction_.opmask_register;
            attributes.mask_operand_index = static_cast<std::uint8_t>(operands.size());
            operands.push_back(*mask);
        }

        std::vector<IRTypeId> additional_types;
        IREffectSet effects;
        if (floating && !instruction_.embedded_rounding)
        {
            auto mxcsr = append_read_state(module_, describe_mxcsr(), provenance_, "mxcsr.before_avx_fp");
            if (!mxcsr) return std::unexpected(mxcsr.error());
            operations_.push_back(mxcsr->operation);
            attributes.mxcsr_operand_index = static_cast<std::uint8_t>(operands.size());
            operands.push_back(mxcsr->value);
            auto bits32 = intern_bits(module_, 32U);
            if (!bits32) return std::unexpected(bits32.error());
            additional_types.push_back(*bits32);
            attributes.updates_mxcsr_status = true;
            effects |= IREffect::read_architectural_state;
            effects |= IREffect::write_architectural_state;
            effects |= IREffect::may_trap;
        }

        IROperationSpec operation;
        operation.opcode = IROpcode::intrinsic;
        operation.operands = std::move(operands);
        operation.result_type = *typed_vector;
        operation.additional_result_types = std::move(additional_types);
        operation.effects = effects;
        operation.semantic_status = floating
            ? IRSemanticStatus::environment_dependent : IRSemanticStatus::exact;
        operation.attributes = attributes;
        operation.provenance = provenance_;
        operation.result_debug_name = attributes.intrinsic_name;
        auto built = module_.append_operation(std::move(operation));
        if (!built) return std::unexpected(built.error());
        operations_.push_back(built->operation);
        if (!built->result)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "AVX vector intrinsic did not produce its vector result."));
        }
        if (floating && !instruction_.embedded_rounding)
        {
            if (built->additional_results.size() != 1U)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_operation,
                    "AVX floating operation did not produce updated MXCSR."));
            }
            auto mxcsr_write = append_write_state(
                module_, describe_mxcsr(), built->additional_results.front(), provenance_);
            if (!mxcsr_write) return std::unexpected(mxcsr_write.error());
            operations_.push_back(*mxcsr_write);
            semantic_status_ = IRSemanticStatus::environment_dependent;
        }

        auto destination_view = describe_vector_register(
            destination.index, instruction_.vector_width_bits, context_.features);
        if (!destination_view) return std::unexpected(destination_view.error());
        auto writes = append_write_vector(
            module_, *destination_view, *built->result, instruction_.encoding,
            context_.features, provenance_);
        if (!writes) return std::unexpected(writes.error());
        operations_.insert(operations_.end(), writes->begin(), writes->end());
        result_value_ = *built->result;
        if (floating) semantic_status_ = IRSemanticStatus::environment_dependent;
        return {};
    }

    IRModule& module_;
    const X86AVXVectorInstruction& instruction_;
    X86AVXLiftContext& context_;
    IRProvenance provenance_;
    std::vector<IROperationId> operations_;
    IRValueId memory_state_;
    std::optional<IRValueId> result_value_;
    IRSemanticStatus semantic_status_ = IRSemanticStatus::exact;
};

} // namespace

IRResult<X86AVXLiftResult> X86AVXInstructionLifter::lift(
    IRModule& module,
    const X86AVXVectorInstruction& instruction,
    X86AVXLiftContext& context) const
{
    const auto checkpoint = module.checkpoint();
    const auto original_memory_state = context.memory_state;
    auto result = AVXLifterImpl(module, instruction, context).run();
    if (!result)
    {
        auto rollback = module.rollback(checkpoint);
        context.memory_state = original_memory_state;
        if (!rollback)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "AVX lift failed and its IR checkpoint could not be rolled back."));
        }
        return std::unexpected(result.error());
    }
    return *result;
}

std::string_view to_string(X86AVXVectorOpcode opcode) noexcept
{
    return operation_name(opcode);
}

} // namespace e3fc::ir::x86_64
