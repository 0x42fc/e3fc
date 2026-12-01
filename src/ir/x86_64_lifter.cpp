#include "e3fc/ir/x86_64_lifter.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace e3fc::ir::x86_64
{

namespace
{

[[nodiscard]] IRError make_error(IRErrorCode code, std::string message)
{
    return IRError{code, std::move(message)};
}

[[nodiscard]] bool is_scalar_width(std::uint32_t width) noexcept
{
    return width == 8U || width == 16U || width == 32U || width == 64U;
}

[[nodiscard]] bool is_valid_scale(std::uint8_t scale) noexcept
{
    return scale == 1U || scale == 2U || scale == 4U || scale == 8U;
}

[[nodiscard]] bool is_valid_alignment(std::uint32_t alignment) noexcept
{
    return alignment == 0U || (alignment & (alignment - 1U)) == 0U;
}

[[nodiscard]] bool is_stack_pointer(X86Gpr reg) noexcept
{
    return reg == X86Gpr::rsp || reg == X86Gpr::esp || reg == X86Gpr::sp || reg == X86Gpr::spl;
}

[[nodiscard]] bool is_instruction_pointer(X86Gpr reg) noexcept
{
    return reg == X86Gpr::rip || reg == X86Gpr::eip || reg == X86Gpr::ip;
}

[[nodiscard]] bool is_lockable_memory_operation(X86ScalarOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86ScalarOpcode::add:
    case X86ScalarOpcode::adc:
    case X86ScalarOpcode::sub:
    case X86ScalarOpcode::sbb:
    case X86ScalarOpcode::bit_and:
    case X86ScalarOpcode::bit_or:
    case X86ScalarOpcode::bit_xor:
    case X86ScalarOpcode::increment:
    case X86ScalarOpcode::decrement:
    case X86ScalarOpcode::negate:
    case X86ScalarOpcode::bit_not:
    case X86ScalarOpcode::exchange:
    case X86ScalarOpcode::bit_test_set:
    case X86ScalarOpcode::bit_test_reset:
    case X86ScalarOpcode::bit_test_complement:
    case X86ScalarOpcode::xadd:
    case X86ScalarOpcode::compare_exchange:
        return true;
    default:
        return false;
    }
}

class LiftBuilder
{
public:
    LiftBuilder(
        IRModule& module,
        const X86ScalarInstruction& instruction,
        X86ScalarLiftContext& context)
        : module_(module), instruction_(instruction), context_(context)
    {
    }

    [[nodiscard]] IRResult<X86ScalarLiftResult> run()
    {
        auto validation = validate_instruction();
        if (!validation)
        {
            return std::unexpected(validation.error());
        }

        if (instruction_.lock_prefix &&
            (!is_lockable_memory_operation(instruction_.opcode) || instruction_.operands.empty() ||
             !std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[0])))
        {
            return std::unexpected(make_error(
                IRErrorCode::invalid_argument,
                "LOCK is valid only for a supported read-modify-write instruction with a memory destination."));
        }

        auto lift_result = lift_opcode();
        if (!lift_result)
        {
            return std::unexpected(lift_result.error());
        }

        return X86ScalarLiftResult{
            std::move(operations_),
            result_value_,
            context_.memory_state,
            semantic_status_};
    }

private:
    [[nodiscard]] IRProvenance provenance(std::span<const IRValueId> values = {}) const
    {
        IRProvenance result;
        result.source_instructions.push_back(instruction_.source_instruction);
        for (const auto value_id : values)
        {
            const auto* value = module_.find_value(value_id);
            if (value != nullptr && value->defining_operation.has_value())
            {
                const auto parent = *value->defining_operation;
                if (std::find(result.parent_operations.begin(), result.parent_operations.end(), parent) ==
                    result.parent_operations.end())
                {
                    result.parent_operations.push_back(parent);
                }
            }
        }
        return result;
    }

    [[nodiscard]] IRResult<IRTypeId> bits_type(std::uint32_t width)
    {
        if (width == 0U || width > 128U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "M5 scalar lifter supports intermediate bit widths from 1 through 128."));
        }
        return module_.intern_type(IRTypeSpec::bits(width));
    }

    [[nodiscard]] IRResult<IRTypeId> pointer_type()
    {
        return module_.intern_type(IRTypeSpec::pointer(64));
    }

    [[nodiscard]] IRResult<IRTypeId> memory_type()
    {
        return module_.intern_type(IRTypeSpec::memory_state());
    }

    [[nodiscard]] IRResult<IRValueId> constant(std::uint32_t width, std::uint64_t value)
    {
        auto type = bits_type(width);
        if (!type)
        {
            return std::unexpected(type.error());
        }
        auto literal = BitVectorLiteral::from_u64(width, value);
        if (!literal)
        {
            return std::unexpected(literal.error());
        }
        auto created = module_.add_constant_value(*type, std::move(*literal), {}, provenance());
        if (!created)
        {
            return std::unexpected(created.error());
        }
        return *created;
    }

    [[nodiscard]] IRResult<IRValueId> pointer_constant(std::uint64_t value)
    {
        auto type = pointer_type();
        if (!type)
        {
            return std::unexpected(type.error());
        }
        auto literal = BitVectorLiteral::from_u64(64, value);
        if (!literal)
        {
            return std::unexpected(literal.error());
        }
        auto created = module_.add_constant_value(*type, std::move(*literal), {}, provenance());
        if (!created)
        {
            return std::unexpected(created.error());
        }
        return *created;
    }

    [[nodiscard]] IRResult<IRValueId> append_value_operation(
        IROpcode opcode,
        std::span<const IRValueId> operands,
        std::uint32_t result_width,
        IROperationAttributes attributes = {},
        IREffectSet effects = {},
        IRSemanticStatus status = IRSemanticStatus::exact)
    {
        auto result_type = bits_type(result_width);
        if (!result_type)
        {
            return std::unexpected(result_type.error());
        }
        IROperationSpec spec;
        spec.opcode = opcode;
        spec.operands.assign(operands.begin(), operands.end());
        spec.result_type = *result_type;
        spec.effects = effects;
        spec.semantic_status = status;
        spec.attributes = std::move(attributes);
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        if (!built->result.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Value-producing operation did not create a result value."));
        }
        return *built->result;
    }

    [[nodiscard]] IRResult<IRValueId> append_binary(
        IROpcode opcode,
        IRValueId left,
        IRValueId right)
    {
        const auto* value = module_.find_value(left);
        const auto* type = value != nullptr ? module_.find_type(value->type) : nullptr;
        if (type == nullptr || type->bit_width == 0U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Binary operation requires a valid fixed-width left operand."));
        }
        const std::array operands{left, right};
        return append_value_operation(opcode, operands, type->bit_width);
    }

    [[nodiscard]] IRResult<IRValueId> append_unary(
        IROpcode opcode,
        IRValueId operand,
        std::uint32_t result_width,
        IROperationAttributes attributes = {})
    {
        const std::array operands{operand};
        return append_value_operation(opcode, operands, result_width, std::move(attributes));
    }

    [[nodiscard]] IRResult<IRValueId> append_compare(
        IROpcode opcode,
        IRValueId left,
        IRValueId right)
    {
        const std::array operands{left, right};
        return append_value_operation(opcode, operands, 1U);
    }

    [[nodiscard]] IRResult<IRValueId> extend_or_truncate(
        IRValueId value,
        std::uint32_t target_width,
        X86ImmediateExtension extension)
    {
        const auto* source_value = module_.find_value(value);
        const auto* source_type = source_value != nullptr ? module_.find_type(source_value->type) : nullptr;
        if (source_type == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_value,
                "Width conversion references an unknown source value."));
        }
        if (source_type->bit_width == target_width)
        {
            return value;
        }
        if (source_type->bit_width < target_width)
        {
            const auto opcode = extension == X86ImmediateExtension::sign_extend
                ? IROpcode::sign_extend : IROpcode::zero_extend;
            return append_unary(opcode, value, target_width);
        }
        return append_unary(IROpcode::truncate, value, target_width);
    }

    [[nodiscard]] IRResult<IRValueId> extract_bit(IRValueId value, std::uint32_t offset)
    {
        return append_unary(IROpcode::extract_bits, value, 1U, IRBitSliceAttributes{offset});
    }

    [[nodiscard]] IRResult<void> append_no_result(
        IROpcode opcode,
        std::span<const IRValueId> operands,
        IROperationAttributes attributes,
        IREffectSet effects,
        IRSemanticStatus status = IRSemanticStatus::exact)
    {
        IROperationSpec spec;
        spec.opcode = opcode;
        spec.operands.assign(operands.begin(), operands.end());
        spec.effects = effects;
        spec.semantic_status = status;
        spec.attributes = std::move(attributes);
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        return {};
    }

    [[nodiscard]] IRResult<void> validate_instruction() const
    {
        if (!instruction_.source_instruction.valid())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_provenance,
                "Scalar instruction must reference an existing source-instruction record."));
        }
        const auto* source = module_.find_source_instruction(instruction_.source_instruction);
        if (source == nullptr || source->virtual_address != instruction_.address ||
            source->bytes.empty() || source->bytes.size() > 15U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_provenance,
                "Scalar instruction identity, address or source-byte length is inconsistent."));
        }
        if (instruction_.address > std::numeric_limits<std::uint64_t>::max() - source->bytes.size() ||
            instruction_.next_instruction_address != instruction_.address + source->bytes.size())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Next instruction address must equal the non-wrapping end of the source instruction."));
        }
        const auto* memory_value = module_.find_value(context_.memory_state);
        const auto* memory_value_type = memory_value != nullptr ? module_.find_type(memory_value->type) : nullptr;
        if (memory_value_type == nullptr || memory_value_type->kind != IRTypeKind::memory_state)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_value,
                "Lifter context must contain a valid memory-state token."));
        }
        if (instruction_.address_size_bits != 32U && instruction_.address_size_bits != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M4 supports 32-bit or 64-bit effective-address calculation."));
        }
        if ((instruction_.rex_w && !instruction_.rex_prefix_present) ||
            ((instruction_.vex_l || instruction_.vex_w) && !instruction_.vex_encoded) ||
            (instruction_.vex_encoded && instruction_.rex_prefix_present))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Instruction adapter contains inconsistent REX/VEX prefix metadata."));
        }
        const X86RegisterEncodingContext encoding_context{
            instruction_.rex_prefix_present, instruction_.vex_encoded};
        for (const auto& operand : instruction_.operands)
        {
            const auto validate_register = [&](X86Gpr reg) -> IRResult<void>
            {
                auto valid = validate_register_encoding(reg, encoding_context);
                if (!valid)
                {
                    return std::unexpected(make_error(IRErrorCode::invalid_argument, valid.error().message));
                }
                return {};
            };
            if (const auto* reg = std::get_if<X86ScalarRegisterOperand>(&operand))
            {
                if (is_instruction_pointer(reg->reg))
                {
                    return std::unexpected(make_error(IRErrorCode::invalid_argument,
                        "RIP/EIP/IP cannot be encoded as an explicit scalar GPR operand."));
                }
                auto valid = validate_register(reg->reg);
                if (!valid) return valid;
            }
            else if (const auto* memory = std::get_if<X86ScalarMemoryOperand>(&operand))
            {
                if (memory->base.has_value())
                {
                    auto valid = validate_register(*memory->base);
                    if (!valid) return valid;
                }
                if (memory->index.has_value())
                {
                    auto valid = validate_register(*memory->index);
                    if (!valid) return valid;
                }
            }
        }
        return {};
    }

    [[nodiscard]] IRResult<std::uint32_t> operand_width(const X86ScalarOperand& operand) const
    {
        return std::visit([&](const auto& item) -> IRResult<std::uint32_t>
        {
            using T = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<T, X86ScalarRegisterOperand>)
            {
                auto view = describe_gpr(item.reg);
                if (!view)
                {
                    return std::unexpected(view.error());
                }
                return view->storage.bit_width;
            }
            else if constexpr (std::is_same_v<T, X86ScalarMemoryOperand>)
            {
                return static_cast<std::uint32_t>(item.width_bits);
            }
            else if constexpr (std::is_same_v<T, X86ScalarImmediateOperand>)
            {
                return static_cast<std::uint32_t>(instruction_.operand_width_bits);
            }
            else
            {
                return std::uint32_t{64};
            }
        }, operand);
    }

    [[nodiscard]] IRResult<IRValueId> read_register(X86Gpr reg)
    {
        auto read = append_read_gpr(module_, reg, provenance());
        if (!read)
        {
            return std::unexpected(read.error());
        }
        operations_.push_back(read->operation);
        return read->value;
    }

    [[nodiscard]] IRResult<void> write_register(X86Gpr reg, IRValueId value)
    {
        auto writes = append_write_gpr(module_, reg, value, provenance(std::span<const IRValueId>(&value, 1)));
        if (!writes)
        {
            return std::unexpected(writes.error());
        }
        operations_.insert(operations_.end(), writes->begin(), writes->end());
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> read_immediate(
        const X86ScalarImmediateOperand& immediate,
        std::uint32_t destination_width)
    {
        switch (immediate.extension)
        {
        case X86ImmediateExtension::none:
        case X86ImmediateExtension::zero_extend:
        case X86ImmediateExtension::sign_extend:
            break;
        default:
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Immediate extension policy has an invalid enum value."));
        }
        if (immediate.encoded_width_bits != 8U && immediate.encoded_width_bits != 16U &&
            immediate.encoded_width_bits != 32U && immediate.encoded_width_bits != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Immediate encoded width must be 8, 16, 32 or 64 bits."));
        }
        if (immediate.extension == X86ImmediateExtension::none &&
            immediate.encoded_width_bits != destination_width)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "An unextended immediate must have the destination operand width."));
        }
        if (immediate.encoded_width_bits > destination_width &&
            immediate.extension != X86ImmediateExtension::none)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "An immediate extension policy cannot be applied to a wider encoded value."));
        }
        auto type = bits_type(immediate.encoded_width_bits);
        if (!type)
        {
            return std::unexpected(type.error());
        }
        auto literal = BitVectorLiteral::from_u64(immediate.encoded_width_bits, immediate.raw_value);
        if (!literal)
        {
            return std::unexpected(literal.error());
        }
        auto value = module_.add_constant_value(*type, std::move(*literal), {}, provenance());
        if (!value)
        {
            return std::unexpected(value.error());
        }
        return extend_or_truncate(*value, destination_width, immediate.extension);
    }

    [[nodiscard]] IRResult<IRValueId> append_address_add(
        IRValueId left,
        IRValueId right,
        std::uint32_t width)
    {
        const auto* left_value = module_.find_value(left);
        const auto* left_type = left_value != nullptr ? module_.find_type(left_value->type) : nullptr;
        const auto* right_value = module_.find_value(right);
        const auto* right_type = right_value != nullptr ? module_.find_type(right_value->type) : nullptr;
        if (left_type == nullptr || right_type == nullptr || left_type->bit_width != width ||
            right_type->bit_width != width)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Address arithmetic operands must have the selected address width."));
        }
        return append_binary(IROpcode::add, left, right);
    }

    [[nodiscard]] IRResult<IRValueId> convert_address_register(
        X86Gpr reg,
        std::uint8_t address_width)
    {
        if (is_instruction_pointer(reg))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Use instruction_pointer_relative with an explicit next-IP value for RIP/EIP-relative operands."));
        }
        auto value = read_register(reg);
        if (!value)
        {
            return std::unexpected(value.error());
        }
        const auto* ir_value = module_.find_value(*value);
        const auto* type = ir_value != nullptr ? module_.find_type(ir_value->type) : nullptr;
        if (type == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type, "Address register has no IR type."));
        }
        if (type->bit_width != address_width)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Address-register view width must exactly match the instruction address size."));
        }
        return *value;
    }

    [[nodiscard]] IRResult<IRValueId> append_pointer_cast(IRValueId value)
    {
        auto result_type = pointer_type();
        if (!result_type)
        {
            return std::unexpected(result_type.error());
        }
        const std::array operands{value};
        IROperationSpec spec;
        spec.opcode = IROpcode::bitcast;
        spec.operands.assign(operands.begin(), operands.end());
        spec.result_type = *result_type;
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        if (!built->result.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Pointer bitcast did not produce a result value."));
        }
        return *built->result;
    }

    [[nodiscard]] IRResult<IRValueId> append_integer_cast(IRValueId value, std::uint32_t width)
    {
        auto result_type = bits_type(width);
        if (!result_type)
        {
            return std::unexpected(result_type.error());
        }
        const std::array operands{value};
        IROperationSpec spec;
        spec.opcode = IROpcode::bitcast;
        spec.operands.assign(operands.begin(), operands.end());
        spec.result_type = *result_type;
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        if (!built->result.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Integer bitcast did not produce a result value."));
        }
        return *built->result;
    }

    [[nodiscard]] IRResult<IRValueId> build_effective_address(
        const X86ScalarMemoryOperand& memory,
        bool apply_segment_base = true,
        bool require_memory_width = true)
    {
        const bool valid_segment = memory.segment == X86Segment::es ||
            memory.segment == X86Segment::cs || memory.segment == X86Segment::ss ||
            memory.segment == X86Segment::ds || memory.segment == X86Segment::fs ||
            memory.segment == X86Segment::gs;
        if ((require_memory_width && !is_scalar_width(memory.width_bits)) ||
            (memory.address_size_bits != 32U && memory.address_size_bits != 64U) ||
            !is_valid_scale(memory.scale) || !is_valid_alignment(memory.alignment) || !valid_segment)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Malformed scalar memory operand: width, address size or scale is invalid."));
        }
        if (memory.address_size_bits != instruction_.address_size_bits)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Memory operand address size differs from the instruction's address-size context."));
        }
        const auto width = static_cast<std::uint32_t>(memory.address_size_bits);
        IRValueId offset;

        if (memory.instruction_pointer_relative)
        {
            if (memory.base.has_value() || memory.index.has_value() || memory.scale != 1U ||
                memory.next_instruction_pointer != instruction_.next_instruction_address)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "RIP/EIP-relative memory operand must use next-IP and cannot carry explicit base/index fields."));
            }
            auto next_ip = constant(width, memory.next_instruction_pointer);
            auto displacement = constant(width, static_cast<std::uint64_t>(memory.displacement));
            if (!next_ip || !displacement)
            {
                return std::unexpected(!next_ip ? next_ip.error() : displacement.error());
            }
            auto sum = append_address_add(*next_ip, *displacement, width);
            if (!sum)
            {
                return std::unexpected(sum.error());
            }
            offset = *sum;
        }
        else
        {
            auto base_value = constant(width, 0);
            if (!base_value)
            {
                return std::unexpected(base_value.error());
            }
            offset = *base_value;
            if (memory.base.has_value())
            {
                auto base = convert_address_register(*memory.base, memory.address_size_bits);
                if (!base)
                {
                    return std::unexpected(base.error());
                }
                auto sum = append_address_add(offset, *base, width);
                if (!sum)
                {
                    return std::unexpected(sum.error());
                }
                offset = *sum;
            }
            if (memory.index.has_value())
            {
                if (is_stack_pointer(*memory.index))
                {
                    return std::unexpected(make_error(IRErrorCode::invalid_argument,
                        "RSP/ESP cannot be used as an x86 SIB index register."));
                }
                auto index = convert_address_register(*memory.index, memory.address_size_bits);
                if (!index)
                {
                    return std::unexpected(index.error());
                }
                IRValueId scaled_index = *index;
                if (memory.scale != 1U)
                {
                    const auto shift = static_cast<std::uint64_t>(std::countr_zero(
                        static_cast<unsigned int>(memory.scale)));
                    auto shift_value = constant(width, shift);
                    if (!shift_value)
                    {
                        return std::unexpected(shift_value.error());
                    }
                    auto shifted = append_binary(IROpcode::shift_left, scaled_index, *shift_value);
                    if (!shifted)
                    {
                        return std::unexpected(shifted.error());
                    }
                    scaled_index = *shifted;
                }
                auto sum = append_address_add(offset, scaled_index, width);
                if (!sum)
                {
                    return std::unexpected(sum.error());
                }
                offset = *sum;
            }
            if (memory.displacement != 0)
            {
                auto displacement = constant(width, static_cast<std::uint64_t>(memory.displacement));
                if (!displacement)
                {
                    return std::unexpected(displacement.error());
                }
                auto sum = append_address_add(offset, *displacement, width);
                if (!sum)
                {
                    return std::unexpected(sum.error());
                }
                offset = *sum;
            }
        }

        if (memory.address_size_bits == 32U)
        {
            auto widened = extend_or_truncate(offset, 64U, X86ImmediateExtension::zero_extend);
            if (!widened)
            {
                return std::unexpected(widened.error());
            }
            offset = *widened;
        }

        if (apply_segment_base && (memory.segment == X86Segment::fs || memory.segment == X86Segment::gs))
        {
            const auto segment_slice = describe_segment_base(memory.segment);
            auto segment_base = append_read_state(module_, segment_slice, provenance(),
                std::string(to_string(memory.segment)) + ".base");
            if (!segment_base)
            {
                return std::unexpected(segment_base.error());
            }
            operations_.push_back(segment_base->operation);
            auto sum = append_address_add(offset, segment_base->value, 64U);
            if (!sum)
            {
                return std::unexpected(sum.error());
            }
            offset = *sum;
        }

        const auto* address_value = module_.find_value(offset);
        const auto* address_type = address_value != nullptr ? module_.find_type(address_value->type) : nullptr;
        if (address_type == nullptr || address_type->kind != IRTypeKind::bit_vector ||
            address_type->bit_width != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Effective address must be a 64-bit integer before pointer conversion."));
        }
        return append_pointer_cast(offset);
    }

    [[nodiscard]] IRResult<IRValueId> load_memory_at_address(
        const X86ScalarMemoryOperand& memory,
        IRValueId address)
    {
        auto result_type = bits_type(memory.width_bits);
        if (!result_type) return std::unexpected(result_type.error());
        IRMemoryAccessAttributes attributes;
        attributes.access_width_bits = memory.width_bits;
        attributes.alignment = memory.alignment;
        attributes.is_volatile = memory.is_volatile;
        IREffectSet effects = IREffect::read_memory | IREffect::may_trap;
        if (memory.is_volatile) effects |= IREffect::volatile_access;
        const std::array operands{context_.memory_state, address};
        IROperationSpec spec;
        spec.opcode = IROpcode::load;
        spec.operands.assign(operands.begin(), operands.end());
        spec.result_type = *result_type;
        spec.effects = effects;
        spec.attributes = attributes;
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built) return std::unexpected(built.error());
        operations_.push_back(built->operation);
        if (!built->result) return std::unexpected(make_error(
            IRErrorCode::invalid_operation, "Address-based memory load produced no result."));
        return *built->result;
    }

    [[nodiscard]] IRResult<void> store_memory_at_address(
        const X86ScalarMemoryOperand& memory,
        IRValueId address,
        IRValueId value)
    {
        const auto* value_record = module_.find_value(value);
        const auto* value_type = value_record != nullptr ? module_.find_type(value_record->type) : nullptr;
        if (value_type == nullptr || value_type->bit_width != memory.width_bits)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Address-based store value width must match its memory operand."));
        }
        auto memory_type_result = memory_type();
        if (!memory_type_result) return std::unexpected(memory_type_result.error());
        IRMemoryAccessAttributes attributes;
        attributes.access_width_bits = memory.width_bits;
        attributes.alignment = memory.alignment;
        attributes.is_volatile = memory.is_volatile;
        IREffectSet effects = IREffect::write_memory | IREffect::may_trap;
        if (memory.is_volatile) effects |= IREffect::volatile_access;
        const std::array operands{context_.memory_state, address, value};
        IROperationSpec spec;
        spec.opcode = IROpcode::store;
        spec.operands.assign(operands.begin(), operands.end());
        spec.result_type = *memory_type_result;
        spec.effects = effects;
        spec.attributes = attributes;
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built) return std::unexpected(built.error());
        operations_.push_back(built->operation);
        if (!built->result) return std::unexpected(make_error(
            IRErrorCode::invalid_operation, "Address-based memory store produced no state token."));
        context_.memory_state = *built->result;
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> load_memory(const X86ScalarMemoryOperand& memory)
    {
        auto address = build_effective_address(memory);
        if (!address)
        {
            return std::unexpected(address.error());
        }
        auto result_type = bits_type(memory.width_bits);
        if (!result_type)
        {
            return std::unexpected(result_type.error());
        }
        IRMemoryAccessAttributes attributes;
        attributes.access_width_bits = memory.width_bits;
        attributes.alignment = memory.alignment;
        attributes.address_space = 0;
        attributes.is_volatile = memory.is_volatile;
        IREffectSet effects = IREffect::read_memory | IREffect::may_trap;
        if (memory.is_volatile)
        {
            effects |= IREffect::volatile_access;
        }
        const std::array operands{context_.memory_state, *address};
        IROperationSpec spec;
        spec.opcode = IROpcode::load;
        spec.operands.assign(operands.begin(), operands.end());
        spec.result_type = *result_type;
        spec.effects = effects;
        spec.attributes = attributes;
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        if (!built->result.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Memory load did not produce a value."));
        }
        return *built->result;
    }

    [[nodiscard]] IRResult<void> store_memory(
        const X86ScalarMemoryOperand& memory,
        IRValueId value,
        bool atomic = false)
    {
        const auto* value_record = module_.find_value(value);
        const auto* value_type = value_record != nullptr ? module_.find_type(value_record->type) : nullptr;
        if (value_type == nullptr || value_type->bit_width != memory.width_bits)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Memory store value width must exactly match the memory operand width."));
        }
        auto address = build_effective_address(memory);
        if (!address)
        {
            return std::unexpected(address.error());
        }
        auto result_type = memory_type();
        if (!result_type)
        {
            return std::unexpected(result_type.error());
        }
        IRMemoryAccessAttributes attributes;
        attributes.access_width_bits = memory.width_bits;
        attributes.alignment = memory.alignment;
        attributes.address_space = 0;
        attributes.is_volatile = memory.is_volatile;
        if (atomic)
        {
            attributes.ordering = IRMemoryOrdering::sequentially_consistent;
        }
        IREffectSet effects = IREffect::write_memory | IREffect::may_trap;
        if (memory.is_volatile)
        {
            effects |= IREffect::volatile_access;
        }
        if (atomic)
        {
            effects |= IREffect::atomic;
        }
        const std::array operands{context_.memory_state, *address, value};
        IROperationSpec spec;
        spec.opcode = IROpcode::store;
        spec.operands.assign(operands.begin(), operands.end());
        spec.result_type = *result_type;
        spec.effects = effects;
        spec.attributes = attributes;
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        if (!built->result.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Memory store did not produce the next memory-state token."));
        }
        context_.memory_state = *built->result;
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> read_operand(
        const X86ScalarOperand& operand,
        std::uint32_t expected_width)
    {
        return std::visit([&](const auto& item) -> IRResult<IRValueId>
        {
            using T = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<T, X86ScalarRegisterOperand>)
            {
                auto value = read_register(item.reg);
                if (!value)
                {
                    return std::unexpected(value.error());
                }
                const auto* record = module_.find_value(*value);
                const auto* type = record != nullptr ? module_.find_type(record->type) : nullptr;
                if (type == nullptr || type->bit_width != expected_width)
                {
                    return std::unexpected(make_error(IRErrorCode::invalid_type,
                        "Register operand width does not match the requested instruction width."));
                }
                return *value;
            }
            else if constexpr (std::is_same_v<T, X86ScalarImmediateOperand>)
            {
                return read_immediate(item, expected_width);
            }
            else if constexpr (std::is_same_v<T, X86ScalarMemoryOperand>)
            {
                if (item.width_bits != expected_width)
                {
                    return std::unexpected(make_error(IRErrorCode::invalid_type,
                        "Memory operand width does not match the requested instruction width."));
                }
                return load_memory(item);
            }
            else
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "Relative operands are valid only as direct control-flow targets."));
            }
        }, operand);
    }

    [[nodiscard]] IRResult<void> write_operand(
        const X86ScalarOperand& operand,
        IRValueId value)
    {
        return std::visit([&](const auto& item) -> IRResult<void>
        {
            using T = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<T, X86ScalarRegisterOperand>)
            {
                return write_register(item.reg, value);
            }
            else if constexpr (std::is_same_v<T, X86ScalarMemoryOperand>)
            {
                return store_memory(item, value);
            }
            else
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "An immediate or relative operand cannot be an instruction destination."));
            }
        }, operand);
    }

    [[nodiscard]] IRResult<void> require_operand_count(std::size_t expected) const
    {
        if (instruction_.operands.size() != expected)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Instruction operand count does not match the M4 lifter contract."));
        }
        return {};
    }

    [[nodiscard]] IRResult<void> write_flag(X86Flag flag, IRValueId value)
    {
        auto written = append_write_flag(module_, flag, value, provenance(std::span<const IRValueId>(&value, 1)));
        if (!written)
        {
            return std::unexpected(written.error());
        }
        operations_.push_back(*written);
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> read_flag(X86Flag flag)
    {
        auto read = append_read_flag(module_, flag, provenance());
        if (!read)
        {
            return std::unexpected(read.error());
        }
        operations_.push_back(read->operation);
        return read->value;
    }

    [[nodiscard]] IRResult<void> write_undefined_flag(X86Flag flag, std::string reason)
    {
        auto type = bits_type(1U);
        if (!type)
        {
            return std::unexpected(type.error());
        }
        auto unknown = module_.add_unknown_value(*type, std::move(reason), {}, provenance());
        if (!unknown)
        {
            return std::unexpected(unknown.error());
        }
        const auto slice = describe_flag(flag);
        IROperationSpec spec;
        spec.opcode = IROpcode::write_state;
        spec.operands = {*unknown};
        spec.effects = IREffect::write_architectural_state;
        spec.semantic_status = IRSemanticStatus::architecturally_undefined;
        spec.attributes = IRStateAccessAttributes{
            std::string(to_string(slice.bank)), slice.bit_offset, slice.bit_width};
        spec.provenance = provenance(std::span<const IRValueId>(&*unknown, 1));
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        semantic_status_ = IRSemanticStatus::conservative;
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> boolean_not(IRValueId value)
    {
        return append_unary(IROpcode::bit_not, value, 1U);
    }

    [[nodiscard]] IRResult<IRValueId> boolean_and(IRValueId left, IRValueId right)
    {
        return append_binary(IROpcode::bit_and, left, right);
    }

    [[nodiscard]] IRResult<IRValueId> boolean_or(IRValueId left, IRValueId right)
    {
        return append_binary(IROpcode::bit_or, left, right);
    }

    [[nodiscard]] IRResult<IRValueId> boolean_xor(IRValueId left, IRValueId right)
    {
        return append_binary(IROpcode::bit_xor, left, right);
    }

    [[nodiscard]] IRResult<IRValueId> zero_flag(IRValueId result, std::uint32_t width)
    {
        auto zero = constant(width, 0);
        if (!zero)
        {
            return std::unexpected(zero.error());
        }
        return append_compare(IROpcode::equal, result, *zero);
    }

    [[nodiscard]] IRResult<IRValueId> sign_flag(IRValueId result, std::uint32_t width)
    {
        return extract_bit(result, width - 1U);
    }

    [[nodiscard]] IRResult<IRValueId> parity_flag(IRValueId result)
    {
        auto parity = extract_bit(result, 0U);
        if (!parity)
        {
            return std::unexpected(parity.error());
        }
        for (std::uint32_t bit = 1U; bit < 8U; ++bit)
        {
            auto bit_value = extract_bit(result, bit);
            if (!bit_value)
            {
                return std::unexpected(bit_value.error());
            }
            auto combined = boolean_xor(*parity, *bit_value);
            if (!combined)
            {
                return std::unexpected(combined.error());
            }
            parity = *combined;
        }
        return boolean_not(*parity);
    }

    [[nodiscard]] IRResult<void> write_szp_flags(IRValueId result, std::uint32_t width)
    {
        auto zf = zero_flag(result, width);
        auto sf = sign_flag(result, width);
        auto pf = parity_flag(result);
        if (!zf || !sf || !pf)
        {
            return std::unexpected(!zf ? zf.error() : (!sf ? sf.error() : pf.error()));
        }
        auto write_zf = write_flag(X86Flag::zf, *zf);
        auto write_sf = write_flag(X86Flag::sf, *sf);
        auto write_pf = write_flag(X86Flag::pf, *pf);
        if (!write_zf || !write_sf || !write_pf)
        {
            return std::unexpected(!write_zf ? write_zf.error() : (!write_sf ? write_sf.error() : write_pf.error()));
        }
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> widened_arithmetic_result(
        IRValueId left,
        IRValueId right,
        IRValueId carry_in,
        std::uint32_t width,
        bool subtract)
    {
        const auto wide_width = width + 1U;
        auto left_wide = append_unary(IROpcode::zero_extend, left, wide_width);
        auto right_wide = append_unary(IROpcode::zero_extend, right, wide_width);
        auto carry_wide = append_unary(IROpcode::zero_extend, carry_in, wide_width);
        if (!left_wide || !right_wide || !carry_wide)
        {
            return std::unexpected(!left_wide ? left_wide.error() :
                (!right_wide ? right_wide.error() : carry_wide.error()));
        }
        auto first = append_binary(subtract ? IROpcode::subtract : IROpcode::add,
                                   *left_wide, *right_wide);
        if (!first)
        {
            return std::unexpected(first.error());
        }
        return append_binary(subtract ? IROpcode::subtract : IROpcode::add,
                             *first, *carry_wide);
    }

    [[nodiscard]] IRResult<void> write_add_sub_flags(
        IRValueId left,
        IRValueId right,
        IRValueId result,
        std::uint32_t width,
        bool subtract,
        bool preserve_carry,
        std::optional<IRValueId> carry_in = std::nullopt)
    {
        auto zero = constant(1U, 0U);
        if (!zero)
        {
            return std::unexpected(zero.error());
        }
        const auto carry = carry_in.value_or(*zero);
        auto wide = widened_arithmetic_result(left, right, carry, width, subtract);
        if (!wide)
        {
            return std::unexpected(wide.error());
        }
        auto cf = extract_bit(*wide, width);
        auto left_sign = sign_flag(left, width);
        auto right_sign = sign_flag(right, width);
        auto result_sign = sign_flag(result, width);
        if (!cf || !left_sign || !right_sign || !result_sign)
        {
            return std::unexpected(!cf ? cf.error() : (!left_sign ? left_sign.error() :
                (!right_sign ? right_sign.error() : result_sign.error())));
        }
        auto signs_differ = boolean_xor(*left_sign, *right_sign);
        auto result_differs_left = boolean_xor(*left_sign, *result_sign);
        if (!signs_differ || !result_differs_left)
        {
            return std::unexpected(!signs_differ ? signs_differ.error() : result_differs_left.error());
        }
        IRResult<IRValueId> overflow = std::unexpected(make_error(
            IRErrorCode::invalid_operation, "Overflow flag expression was not constructed."));
        if (!subtract)
        {
            // Addition: OF = !(signA xor signB) && (signA xor signR).
            auto same_sign = boolean_not(*signs_differ);
            if (!same_sign)
            {
                return std::unexpected(same_sign.error());
            }
            overflow = boolean_and(*same_sign, *result_differs_left);
        }
        else
        {
            // Subtraction: OF = (signA xor signB) && (signA xor signR).
            overflow = boolean_and(*signs_differ, *result_differs_left);
        }
        if (!overflow)
        {
            return std::unexpected(overflow.error());
        }
        auto xor_ab = boolean_xor(left, right);
        if (!xor_ab)
        {
            return std::unexpected(xor_ab.error());
        }
        auto xor_ab_result = boolean_xor(*xor_ab, result);
        if (!xor_ab_result)
        {
            return std::unexpected(xor_ab_result.error());
        }
        auto af = extract_bit(*xor_ab_result, 4U);
        if (!af)
        {
            return std::unexpected(af.error());
        }
        auto szp = write_szp_flags(result, width);
        if (!szp)
        {
            return std::unexpected(szp.error());
        }
        if (!preserve_carry)
        {
            auto write_cf = write_flag(X86Flag::cf, *cf);
            if (!write_cf)
            {
                return std::unexpected(write_cf.error());
            }
        }
        auto write_af = write_flag(X86Flag::af, *af);
        auto write_of = write_flag(X86Flag::of, *overflow);
        if (!write_af || !write_of)
        {
            return std::unexpected(!write_af ? write_af.error() : write_of.error());
        }
        return {};
    }

    [[nodiscard]] IRResult<void> write_logic_flags(IRValueId result, std::uint32_t width)
    {
        auto zero = constant(1U, 0U);
        if (!zero)
        {
            return std::unexpected(zero.error());
        }
        auto szp = write_szp_flags(result, width);
        if (!szp)
        {
            return std::unexpected(szp.error());
        }
        auto write_cf = write_flag(X86Flag::cf, *zero);
        auto write_of = write_flag(X86Flag::of, *zero);
        if (!write_cf || !write_of)
        {
            return std::unexpected(!write_cf ? write_cf.error() : write_of.error());
        }
        return write_undefined_flag(X86Flag::af,
            "AF is architecturally undefined after this logical operation.");
    }

    [[nodiscard]] IRResult<IRValueId> evaluate_condition(X86ConditionCode condition)
    {
        const auto read = [&](X86Flag flag) { return read_flag(flag); };
        IRResult<IRValueId> cf = std::unexpected(make_error(IRErrorCode::invalid_operation, "CF not read."));
        IRResult<IRValueId> zf = std::unexpected(make_error(IRErrorCode::invalid_operation, "ZF not read."));
        IRResult<IRValueId> sf = std::unexpected(make_error(IRErrorCode::invalid_operation, "SF not read."));
        IRResult<IRValueId> of = std::unexpected(make_error(IRErrorCode::invalid_operation, "OF not read."));
        IRResult<IRValueId> pf = std::unexpected(make_error(IRErrorCode::invalid_operation, "PF not read."));
        switch (condition)
        {
        case X86ConditionCode::overflow: return read(X86Flag::of);
        case X86ConditionCode::not_overflow:
            of = read(X86Flag::of); if (!of) return std::unexpected(of.error()); return boolean_not(*of);
        case X86ConditionCode::below: return read(X86Flag::cf);
        case X86ConditionCode::above_or_equal:
            cf = read(X86Flag::cf); if (!cf) return std::unexpected(cf.error()); return boolean_not(*cf);
        case X86ConditionCode::equal: return read(X86Flag::zf);
        case X86ConditionCode::not_equal:
            zf = read(X86Flag::zf); if (!zf) return std::unexpected(zf.error()); return boolean_not(*zf);
        case X86ConditionCode::below_or_equal:
            cf = read(X86Flag::cf); zf = read(X86Flag::zf);
            if (!cf || !zf) return std::unexpected(!cf ? cf.error() : zf.error());
            return boolean_or(*cf, *zf);
        case X86ConditionCode::above:
            cf = read(X86Flag::cf); zf = read(X86Flag::zf);
            if (!cf || !zf) return std::unexpected(!cf ? cf.error() : zf.error());
            { auto either = boolean_or(*cf, *zf); if (!either) return std::unexpected(either.error()); return boolean_not(*either); }
        case X86ConditionCode::sign: return read(X86Flag::sf);
        case X86ConditionCode::not_sign:
            sf = read(X86Flag::sf); if (!sf) return std::unexpected(sf.error()); return boolean_not(*sf);
        case X86ConditionCode::parity: return read(X86Flag::pf);
        case X86ConditionCode::not_parity:
            pf = read(X86Flag::pf); if (!pf) return std::unexpected(pf.error()); return boolean_not(*pf);
        case X86ConditionCode::less:
        case X86ConditionCode::greater_or_equal:
            sf = read(X86Flag::sf); of = read(X86Flag::of);
            if (!sf || !of) return std::unexpected(!sf ? sf.error() : of.error());
            {
                auto different = boolean_xor(*sf, *of);
                if (!different) return std::unexpected(different.error());
                if (condition == X86ConditionCode::less) return *different;
                return boolean_not(*different);
            }
        case X86ConditionCode::less_or_equal:
        case X86ConditionCode::greater:
            zf = read(X86Flag::zf); sf = read(X86Flag::sf); of = read(X86Flag::of);
            if (!zf || !sf || !of) return std::unexpected(!zf ? zf.error() : (!sf ? sf.error() : of.error()));
            { auto different = boolean_xor(*sf, *of); if (!different) return std::unexpected(different.error());
              auto less_equal = boolean_or(*zf, *different); if (!less_equal) return std::unexpected(less_equal.error());
              if (condition == X86ConditionCode::less_or_equal) return *less_equal;
              return boolean_not(*less_equal); }
        }
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Unknown x86 condition code."));
    }

    [[nodiscard]] IRResult<IRValueId> make_direct_target(const X86ScalarOperand& operand)
    {
        const auto* relative = std::get_if<X86ScalarRelativeOperand>(&operand);
        if (relative == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Direct control transfer requires a relative target operand."));
        }
        return pointer_constant(relative->target_address);
    }

    [[nodiscard]] IRResult<void> append_memory_clobber(std::string name)
    {
        auto result_type = memory_type();
        if (!result_type)
        {
            return std::unexpected(result_type.error());
        }
        const std::array operands{context_.memory_state};
        IROperationSpec spec;
        spec.opcode = IROpcode::intrinsic;
        spec.operands.assign(operands.begin(), operands.end());
        spec.result_type = *result_type;
        spec.effects = IREffect::read_memory | IREffect::write_memory | IREffect::unknown;
        spec.semantic_status = IRSemanticStatus::conservative;
        spec.attributes = IRIntrinsicAttributes{std::move(name)};
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        if (!built->result.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Memory clobber did not produce a new memory-state token."));
        }
        context_.memory_state = *built->result;
        if (semantic_status_ == IRSemanticStatus::exact)
        {
            semantic_status_ = IRSemanticStatus::conservative;
        }
        return {};
    }

    [[nodiscard]] IRResult<void> append_push(IRValueId value, std::uint32_t width)
    {
        if (width != 16U && width != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "M4 supports 16-bit and 64-bit PUSH stack widths."));
        }
        auto rsp = read_register(X86Gpr::rsp);
        if (!rsp)
        {
            return std::unexpected(rsp.error());
        }
        const auto byte_count = static_cast<std::uint64_t>(width / 8U);
        auto adjustment = constant(64U, byte_count);
        if (!adjustment)
        {
            return std::unexpected(adjustment.error());
        }
        auto new_rsp = append_binary(IROpcode::subtract, *rsp, *adjustment);
        if (!new_rsp)
        {
            return std::unexpected(new_rsp.error());
        }
        auto pointer = pointer_type();
        if (!pointer)
        {
            return std::unexpected(pointer.error());
        }
        auto stack_pointer = append_pointer_cast(*new_rsp);
        if (!stack_pointer)
        {
            return std::unexpected(stack_pointer.error());
        }
        // The address is the decremented RSP, not the state value read by the
        // generic memory operand path. Store directly at the computed pointer.
        auto memory_result_type = memory_type();
        if (!memory_result_type)
        {
            return std::unexpected(memory_result_type.error());
        }
        IRMemoryAccessAttributes attributes;
        attributes.access_width_bits = width;
        attributes.address_space = 0;
        const std::array store_operands{context_.memory_state, *stack_pointer, value};
        IROperationSpec store_spec;
        store_spec.opcode = IROpcode::store;
        store_spec.operands.assign(store_operands.begin(), store_operands.end());
        store_spec.result_type = *memory_result_type;
        store_spec.effects = IREffect::write_memory | IREffect::may_trap;
        store_spec.attributes = attributes;
        store_spec.provenance = provenance(store_operands);
        auto stored = module_.append_operation(std::move(store_spec));
        if (!stored)
        {
            return std::unexpected(stored.error());
        }
        operations_.push_back(stored->operation);
        if (!stored->result.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "PUSH store did not produce memory state."));
        }
        context_.memory_state = *stored->result;
        return write_register(X86Gpr::rsp, *new_rsp);
    }

    [[nodiscard]] IRResult<IRValueId> append_pop_value(std::uint32_t width)
    {
        if (width != 16U && width != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "M4 supports 16-bit and 64-bit POP stack widths."));
        }
        auto rsp = read_register(X86Gpr::rsp);
        if (!rsp)
        {
            return std::unexpected(rsp.error());
        }
        auto pointer = pointer_type();
        if (!pointer)
        {
            return std::unexpected(pointer.error());
        }
        auto stack_pointer = append_pointer_cast(*rsp);
        if (!stack_pointer)
        {
            return std::unexpected(stack_pointer.error());
        }
        auto value_type = bits_type(width);
        if (!value_type)
        {
            return std::unexpected(value_type.error());
        }
        IRMemoryAccessAttributes attributes;
        attributes.access_width_bits = width;
        attributes.address_space = 0;
        const std::array load_operands{context_.memory_state, *stack_pointer};
        IROperationSpec load_spec;
        load_spec.opcode = IROpcode::load;
        load_spec.operands.assign(load_operands.begin(), load_operands.end());
        load_spec.result_type = *value_type;
        load_spec.effects = IREffect::read_memory | IREffect::may_trap;
        load_spec.attributes = attributes;
        load_spec.provenance = provenance(load_operands);
        auto loaded = module_.append_operation(std::move(load_spec));
        if (!loaded)
        {
            return std::unexpected(loaded.error());
        }
        operations_.push_back(loaded->operation);
        if (!loaded->result.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "POP load did not produce a value."));
        }
        return *loaded->result;
    }

    [[nodiscard]] IRResult<void> append_call_operation(IRValueId target)
    {
        IROperationSpec call;
        call.opcode = IROpcode::call;
        call.operands = {target};
        call.effects = IREffect::read_memory | IREffect::write_memory |
            IREffect::read_architectural_state | IREffect::write_architectural_state |
            IREffect::control_flow | IREffect::may_trap;
        call.semantic_status = IRSemanticStatus::conservative;
        call.attributes = IRCallAttributes{"unknown", true};
        call.provenance = provenance(std::span<const IRValueId>(&target, 1));
        auto built = module_.append_operation(std::move(call));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        semantic_status_ = IRSemanticStatus::conservative;
        return append_memory_clobber("x86.call.memory_clobber");
    }

    [[nodiscard]] IRResult<void> lift_unknown()
    {
        IROperationSpec unknown;
        unknown.opcode = IROpcode::unknown_effect;
        unknown.operands = {context_.memory_state};
        unknown.effects = IREffect::read_memory | IREffect::write_memory |
            IREffect::read_architectural_state | IREffect::write_architectural_state |
            IREffect::control_flow | IREffect::may_trap | IREffect::unknown;
        unknown.semantic_status = IRSemanticStatus::unknown;
        unknown.attributes = IRUnknownEffectAttributes{
            "Instruction semantics are not implemented by the M4 scalar lifter.",
            true, true, true, true, true, true};
        unknown.provenance = provenance(std::span<const IRValueId>(&context_.memory_state, 1));
        auto built = module_.append_operation(std::move(unknown));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        semantic_status_ = IRSemanticStatus::unknown;
        return append_memory_clobber("x86.unknown_effect.memory_clobber");
    }

    struct AtomicRmwValue
    {
        IRValueId old_value;
        std::optional<IRValueId> success;
    };

    [[nodiscard]] IRResult<IRValueId> append_extract_bits(
        IRValueId input,
        std::uint32_t bit_offset,
        std::uint32_t result_width)
    {
        const std::array operands{input};
        return append_value_operation(
            IROpcode::extract_bits, operands, result_width, IRBitSliceAttributes{bit_offset});
    }

    [[nodiscard]] IRResult<IRValueId> append_intrinsic_value(
        std::string name,
        std::span<const IRValueId> operands,
        std::uint32_t result_width,
        IRSemanticStatus status = IRSemanticStatus::exact,
        IREffectSet effects = {})
    {
        return append_value_operation(
            IROpcode::intrinsic, operands, result_width,
            IRIntrinsicAttributes{std::move(name)}, effects, status);
    }

    [[nodiscard]] IRResult<IRValueId> append_cpu_feature_test(
        std::string feature_name,
        std::string assumption_description)
    {
        auto result_type = bits_type(1U);
        if (!result_type) return std::unexpected(result_type.error());

        IROperationSpec spec;
        spec.opcode = IROpcode::intrinsic;
        spec.result_type = *result_type;
        spec.semantic_status = IRSemanticStatus::environment_dependent;
        spec.attributes = IRIntrinsicAttributes{"x86.cpu_feature." + feature_name};
        spec.provenance = provenance();
        spec.provenance.assumptions.push_back(IRAssumption{
            IRAssumptionKind::cpu_feature, std::move(assumption_description)});

        auto built = module_.append_operation(std::move(spec));
        if (!built) return std::unexpected(built.error());
        operations_.push_back(built->operation);
        if (!built->result.has_value())
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "CPU-feature query did not produce a predicate value."));
        return *built->result;
    }

    [[nodiscard]] IRResult<void> append_cpu_feature_guard(
        std::string feature_name,
        IRValueId feature_available,
        std::string assumption_description)
    {
        const std::array operands{feature_available};
        IROperationSpec spec;
        spec.opcode = IROpcode::intrinsic;
        spec.operands.assign(operands.begin(), operands.end());
        spec.effects = IREffect::may_trap;
        spec.semantic_status = IRSemanticStatus::environment_dependent;
        spec.attributes = IRIntrinsicAttributes{"x86.require_cpu_feature." + feature_name};
        spec.provenance = provenance(operands);
        spec.provenance.assumptions.push_back(IRAssumption{
            IRAssumptionKind::cpu_feature, std::move(assumption_description)});
        auto built = module_.append_operation(std::move(spec));
        if (!built) return std::unexpected(built.error());
        operations_.push_back(built->operation);
        semantic_status_ = IRSemanticStatus::environment_dependent;
        return {};
    }

    [[nodiscard]] IRResult<AtomicRmwValue> append_atomic_rmw(
        const X86ScalarMemoryOperand& memory,
        IRAtomicRmwKind kind,
        std::span<const IRValueId> data_operands,
        bool is_locked,
        bool is_implicitly_atomic,
        std::optional<IRValueId> address_override = std::nullopt)
    {
        if (memory.width_bits == 0U || !is_scalar_width(memory.width_bits) ||
            !is_valid_alignment(memory.alignment))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Atomic RMW requires an 8/16/32/64-bit memory operand."));
        }
        const bool compare_exchange = kind == IRAtomicRmwKind::compare_exchange;
        const bool carry_operation = kind == IRAtomicRmwKind::add_with_carry ||
                                     kind == IRAtomicRmwKind::subtract_with_borrow;
        const bool no_data_operand = kind == IRAtomicRmwKind::bit_not ||
            kind == IRAtomicRmwKind::negate || kind == IRAtomicRmwKind::increment ||
            kind == IRAtomicRmwKind::decrement;
        const std::size_t expected_data_operands = no_data_operand ? 0U :
            ((compare_exchange || carry_operation) ? 2U : 1U);
        if (data_operands.size() != expected_data_operands)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Atomic RMW data operand count does not match its operation kind."));
        }
        IRResult<IRValueId> address = address_override.has_value()
            ? IRResult<IRValueId>(*address_override)
            : build_effective_address(memory);
        auto result_type = bits_type(memory.width_bits);
        auto memory_state_type = memory_type();
        auto boolean_type = bits_type(1U);
        if (!address || !result_type || !memory_state_type || !boolean_type)
        {
            return std::unexpected(!address ? address.error() :
                (!result_type ? result_type.error() :
                 (!memory_state_type ? memory_state_type.error() : boolean_type.error())));
        }
        IROperationSpec spec;
        spec.opcode = IROpcode::atomic_rmw;
        spec.operands.reserve(2U + data_operands.size());
        spec.operands.push_back(context_.memory_state);
        spec.operands.push_back(*address);
        spec.operands.insert(spec.operands.end(), data_operands.begin(), data_operands.end());
        spec.result_type = *result_type;
        if (compare_exchange)
        {
            spec.additional_result_types = {*boolean_type, *memory_state_type};
        }
        else
        {
            spec.additional_result_types = {*memory_state_type};
        }
        spec.effects = IREffect::atomic | IREffect::read_memory |
                       IREffect::write_memory | IREffect::may_trap;
        if (memory.is_volatile)
        {
            spec.effects |= IREffect::volatile_access;
        }
        const auto* address_record = module_.find_value(*address);
        const auto* address_type = address_record != nullptr ? module_.find_type(address_record->type) : nullptr;
        if (address_type == nullptr || address_type->kind != IRTypeKind::pointer)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Atomic RMW effective address must have pointer type."));
        }
        spec.attributes = IRAtomicRmwAttributes{
            kind,
            memory.width_bits,
            IRMemoryOrdering::sequentially_consistent,
            memory.alignment,
            address_type->address_space,
            is_locked,
            is_implicitly_atomic,
            memory.is_volatile};
        spec.provenance = provenance(spec.operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        if (!built->result.has_value() || built->additional_results.empty())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Atomic RMW did not produce its old-value and memory-state results."));
        }
        AtomicRmwValue result{*built->result, std::nullopt};
        if (compare_exchange)
        {
            if (built->additional_results.size() != 2U)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_operation,
                    "Atomic compare-exchange must return success and memory-state results."));
            }
            result.success = built->additional_results[0];
        }
        context_.memory_state = built->additional_results.back();
        return result;
    }

    [[nodiscard]] IRResult<void> append_conditional_store(
        const X86ScalarMemoryOperand& memory,
        IRValueId address,
        IRValueId value,
        IRValueId condition)
    {
        auto memory_state_type = memory_type();
        if (!memory_state_type)
        {
            return std::unexpected(memory_state_type.error());
        }
        const auto* value_record = module_.find_value(value);
        const auto* value_type = value_record != nullptr ? module_.find_type(value_record->type) : nullptr;
        const auto* condition_record = module_.find_value(condition);
        const auto* condition_type = condition_record != nullptr ? module_.find_type(condition_record->type) : nullptr;
        if (value_type == nullptr || value_type->bit_width != memory.width_bits ||
            condition_type == nullptr || condition_type->kind != IRTypeKind::bit_vector ||
            condition_type->bit_width != 1U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Conditional memory store requires matching data width and an i1 predicate."));
        }
        IRMemoryAccessAttributes attributes;
        attributes.access_width_bits = memory.width_bits;
        attributes.alignment = memory.alignment;
        attributes.is_volatile = memory.is_volatile;
        IREffectSet effects = IREffect::write_memory | IREffect::may_trap;
        if (memory.is_volatile)
        {
            effects |= IREffect::volatile_access;
        }
        const std::array operands{context_.memory_state, address, value, condition};
        IROperationSpec spec;
        spec.opcode = IROpcode::conditional_store;
        spec.operands.assign(operands.begin(), operands.end());
        spec.result_type = *memory_state_type;
        spec.effects = effects;
        spec.attributes = attributes;
        spec.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built)
        {
            return std::unexpected(built.error());
        }
        operations_.push_back(built->operation);
        if (!built->result.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Conditional store did not produce a new memory-state token."));
        }
        context_.memory_state = *built->result;
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> select_value(
        IRValueId condition,
        IRValueId when_true,
        IRValueId when_false)
    {
        const auto* value = module_.find_value(when_true);
        const auto* type = value != nullptr ? module_.find_type(value->type) : nullptr;
        if (type == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_value,
                "Select true value has no valid type."));
        }
        const std::array operands{condition, when_true, when_false};
        return append_value_operation(IROpcode::select, operands, type->bit_width);
    }

    [[nodiscard]] IRResult<IRValueId> is_zero(IRValueId value, std::uint32_t width)
    {
        return zero_flag(value, width);
    }

    [[nodiscard]] IRResult<void> mark_arithmetic_flags_undefined(std::string reason)
    {
        for (const auto flag : {X86Flag::cf, X86Flag::pf, X86Flag::af,
                                 X86Flag::zf, X86Flag::sf, X86Flag::of})
        {
            auto result = write_undefined_flag(flag, reason);
            if (!result)
            {
                return result;
            }
        }
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> make_unknown_value(
        std::uint32_t width,
        std::string reason)
    {
        auto type = bits_type(width);
        if (!type) return std::unexpected(type.error());
        return module_.add_unknown_value(*type, std::move(reason), {}, provenance());
    }

    [[nodiscard]] IRResult<IRValueId> append_flag_intrinsic(
        std::string name,
        std::span<const IRValueId> operands,
        IRSemanticStatus status = IRSemanticStatus::conservative)
    {
        return append_intrinsic_value(std::move(name), operands, 1U, status);
    }

    [[nodiscard]] IRResult<void> write_flag_when(
        X86Flag flag,
        IRValueId condition,
        IRValueId value_when_true)
    {
        auto old_value = read_flag(flag);
        if (!old_value) return std::unexpected(old_value.error());
        auto selected = select_value(condition, value_when_true, *old_value);
        if (!selected) return std::unexpected(selected.error());
        return write_flag(flag, *selected);
    }

    [[nodiscard]] IRResult<void> write_undefined_flag_when(
        X86Flag flag,
        IRValueId condition,
        std::string reason)
    {
        auto unknown = make_unknown_value(1U, std::move(reason));
        if (!unknown) return std::unexpected(unknown.error());
        return write_flag_when(flag, condition, *unknown);
    }

    [[nodiscard]] IRResult<void> lift_multiply()
    {
        const std::size_t count = instruction_.operands.size();
        const bool signed_operation = instruction_.opcode == X86ScalarOpcode::multiply_signed;
        const std::uint32_t width = instruction_.operand_width_bits;
        if (!is_scalar_width(width))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "MUL/IMUL requires an 8/16/32/64-bit operand width."));
        }
        if ((!signed_operation && count != 1U) || (signed_operation && count != 1U && count != 2U && count != 3U))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "MUL requires one operand; IMUL requires one, two or three operands."));
        }

        if (count == 1U)
        {
            if (!std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]) &&
                !std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[0]))
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "One-operand MUL/IMUL requires an r/m source, not an immediate."));
            const X86Gpr accumulator = width == 8U ? X86Gpr::al :
                (width == 16U ? X86Gpr::ax : (width == 32U ? X86Gpr::eax : X86Gpr::rax));
            auto left = read_register(accumulator);
            auto right = read_operand(instruction_.operands[0], width);
            if (!left || !right) return std::unexpected(!left ? left.error() : right.error());
            auto left_wide = extend_or_truncate(*left, width * 2U,
                signed_operation ? X86ImmediateExtension::sign_extend : X86ImmediateExtension::zero_extend);
            auto right_wide = extend_or_truncate(*right, width * 2U,
                signed_operation ? X86ImmediateExtension::sign_extend : X86ImmediateExtension::zero_extend);
            if (!left_wide || !right_wide)
                return std::unexpected(!left_wide ? left_wide.error() : right_wide.error());
            auto product = append_binary(IROpcode::multiply, *left_wide, *right_wide);
            if (!product) return std::unexpected(product.error());
            auto low = append_extract_bits(*product, 0U, width);
            auto high = append_extract_bits(*product, width, width);
            if (!low || !high) return std::unexpected(!low ? low.error() : high.error());
            if (width == 8U)
            {
                // The 8-bit implicit form writes the full 16-bit AX product.
                auto product16 = append_integer_cast(*product, 16U);
                if (!product16) return std::unexpected(product16.error());
                auto written = write_register(X86Gpr::ax, *product16);
                if (!written) return written;
                result_value_ = *product16;
            }
            else
            {
                const X86Gpr low_reg = width == 16U ? X86Gpr::ax :
                    (width == 32U ? X86Gpr::eax : X86Gpr::rax);
                const X86Gpr high_reg = width == 16U ? X86Gpr::dx :
                    (width == 32U ? X86Gpr::edx : X86Gpr::rdx);
                auto low_written = write_register(low_reg, *low);
                auto high_written = write_register(high_reg, *high);
                if (!low_written || !high_written)
                    return std::unexpected(!low_written ? low_written.error() : high_written.error());
                // The implicit 16/32/64-bit forms produce a high:low register
                // pair, not one scalar value at the lifter API boundary.
                result_value_.reset();
            }
            auto zero = constant(width, 0U);
            if (!zero) return std::unexpected(zero.error());
            IRValueId overflow;
            if (signed_operation)
            {
                auto sign_extended_low = extend_or_truncate(*low, width * 2U,
                    X86ImmediateExtension::sign_extend);
                if (!sign_extended_low) return std::unexpected(sign_extended_low.error());
                auto expected_high = append_extract_bits(*sign_extended_low, width, width);
                if (!expected_high) return std::unexpected(expected_high.error());
                auto equal = append_compare(IROpcode::equal, *high, *expected_high);
                if (!equal) return std::unexpected(equal.error());
                auto not_equal = boolean_not(*equal);
                if (!not_equal) return std::unexpected(not_equal.error());
                overflow = *not_equal;
            }
            else
            {
                auto equal = append_compare(IROpcode::equal, *high, *zero);
                if (!equal) return std::unexpected(equal.error());
                auto not_equal = boolean_not(*equal);
                if (!not_equal) return std::unexpected(not_equal.error());
                overflow = *not_equal;
            }
            auto cf = write_flag(X86Flag::cf, overflow);
            auto of = write_flag(X86Flag::of, overflow);
            if (!cf || !of) return std::unexpected(!cf ? cf.error() : of.error());
            for (const auto flag : {X86Flag::pf, X86Flag::af, X86Flag::zf, X86Flag::sf})
            {
                auto undefined = write_undefined_flag(flag,
                    "PF/AF/ZF/SF are architecturally undefined after MUL/IMUL." );
                if (!undefined) return undefined;
            }
            // The 8-bit implicit form is a single 16-bit AX result. Wider
            // implicit forms already leave value empty for their high:low pair.
            return {};
        }

        if (width == 8U || !signed_operation ||
            !std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Two/three-operand IMUL requires a GPR destination."));
        }
        const auto destination_width = operand_width(instruction_.operands[0]);
        if (!destination_width || *destination_width != width)
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "IMUL destination width must match operand_width_bits."));
        const std::size_t first_source = count == 2U ? 0U : 1U;
        const std::size_t second_source = count == 2U ? 1U : 2U;
        if (count == 3U && !std::holds_alternative<X86ScalarImmediateOperand>(instruction_.operands[2]))
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Three-operand IMUL requires an immediate third operand."));
        if (count == 2U && std::holds_alternative<X86ScalarImmediateOperand>(instruction_.operands[1]))
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Two-operand IMUL source must be register or memory; immediate form requires three operands."));
        const auto first_width = operand_width(instruction_.operands[first_source]);
        const auto second_width = operand_width(instruction_.operands[second_source]);
        if (!first_width || !second_width || *first_width != width || *second_width != width)
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "IMUL source widths must match the destination width."));
        auto first = read_operand(instruction_.operands[first_source], width);
        auto second = read_operand(instruction_.operands[second_source], width);
        if (!first || !second) return std::unexpected(!first ? first.error() : second.error());
        auto first_wide = extend_or_truncate(*first, width * 2U, X86ImmediateExtension::sign_extend);
        auto second_wide = extend_or_truncate(*second, width * 2U, X86ImmediateExtension::sign_extend);
        if (!first_wide || !second_wide)
            return std::unexpected(!first_wide ? first_wide.error() : second_wide.error());
        auto product = append_binary(IROpcode::multiply, *first_wide, *second_wide);
        if (!product) return std::unexpected(product.error());
        auto low = append_extract_bits(*product, 0U, width);
        auto high = append_extract_bits(*product, width, width);
        if (!low || !high) return std::unexpected(!low ? low.error() : high.error());
        auto sign_extended_low = extend_or_truncate(*low, width * 2U, X86ImmediateExtension::sign_extend);
        if (!sign_extended_low) return std::unexpected(sign_extended_low.error());
        auto expected_high = append_extract_bits(*sign_extended_low, width, width);
        if (!expected_high) return std::unexpected(expected_high.error());
        auto equal = append_compare(IROpcode::equal, *high, *expected_high);
        if (!equal) return std::unexpected(equal.error());
        auto overflow = boolean_not(*equal);
        if (!overflow) return std::unexpected(overflow.error());
        auto cf = write_flag(X86Flag::cf, *overflow);
        auto of = write_flag(X86Flag::of, *overflow);
        if (!cf || !of) return std::unexpected(!cf ? cf.error() : of.error());
        for (const auto flag : {X86Flag::pf, X86Flag::af, X86Flag::zf, X86Flag::sf})
        {
            auto undefined = write_undefined_flag(flag,
                "PF/AF/ZF/SF are architecturally undefined after IMUL.");
            if (!undefined) return undefined;
        }
        auto written = write_operand(instruction_.operands[0], *low);
        if (!written) return written;
        result_value_ = *low;
        return {};
    }

    [[nodiscard]] IRResult<void> append_division_guard(
        IRValueId dividend,
        IRValueId divisor,
        std::uint32_t width,
        bool signed_operation)
    {
        const std::array operands{dividend, divisor};
        IROperationSpec guard;
        guard.opcode = IROpcode::intrinsic;
        guard.operands.assign(operands.begin(), operands.end());
        guard.effects = IREffect::may_trap;
        guard.semantic_status = IRSemanticStatus::exact;
        guard.attributes = IRIntrinsicAttributes{
            std::string("x86.divide_error_guard.") +
            (signed_operation ? "signed.i" : "unsigned.i") + std::to_string(width)};
        guard.provenance = provenance(operands);
        auto built = module_.append_operation(std::move(guard));
        if (!built) return std::unexpected(built.error());
        operations_.push_back(built->operation);
        return {};
    }

    [[nodiscard]] IRResult<void> lift_divide()
    {
        auto count = require_operand_count(1U);
        if (!count) return count;
        const std::uint32_t width = instruction_.operand_width_bits;
        const bool signed_operation = instruction_.opcode == X86ScalarOpcode::divide_signed;
        if (!is_scalar_width(width) ||
            (!std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]) &&
             !std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[0])))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "DIV/IDIV requires an 8/16/32/64-bit register or memory divisor."));
        }
        const auto divisor_width = operand_width(instruction_.operands[0]);
        if (!divisor_width || *divisor_width != width)
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "DIV/IDIV divisor width must match the instruction width."));

        IRValueId dividend;
        if (width == 8U)
        {
            auto ax = read_register(X86Gpr::ax);
            if (!ax) return std::unexpected(ax.error());
            dividend = *ax;
        }
        else
        {
            const X86Gpr low_reg = width == 16U ? X86Gpr::ax :
                (width == 32U ? X86Gpr::eax : X86Gpr::rax);
            const X86Gpr high_reg = width == 16U ? X86Gpr::dx :
                (width == 32U ? X86Gpr::edx : X86Gpr::rdx);
            auto low = read_register(low_reg);
            auto high = read_register(high_reg);
            if (!low || !high) return std::unexpected(!low ? low.error() : high.error());
            auto combined = append_value_operation(IROpcode::concat,
                std::array<IRValueId, 2>{*low, *high}, width * 2U);
            if (!combined) return std::unexpected(combined.error());
            dividend = *combined;
        }
        auto divisor = read_operand(instruction_.operands[0], width);
        if (!divisor) return std::unexpected(divisor.error());
        auto divisor_wide = extend_or_truncate(*divisor, width * 2U,
            signed_operation ? X86ImmediateExtension::sign_extend : X86ImmediateExtension::zero_extend);
        if (!divisor_wide) return std::unexpected(divisor_wide.error());
        auto guard = append_division_guard(dividend, *divisor_wide, width, signed_operation);
        if (!guard) return guard;

        auto quotient = append_binary(signed_operation ? IROpcode::signed_divide : IROpcode::unsigned_divide,
            dividend, *divisor_wide);
        auto remainder = append_binary(signed_operation ? IROpcode::signed_remainder : IROpcode::unsigned_remainder,
            dividend, *divisor_wide);
        if (!quotient || !remainder)
            return std::unexpected(!quotient ? quotient.error() : remainder.error());
        auto quotient_low = append_extract_bits(*quotient, 0U, width);
        auto remainder_low = append_extract_bits(*remainder, 0U, width);
        if (!quotient_low || !remainder_low)
            return std::unexpected(!quotient_low ? quotient_low.error() : remainder_low.error());
        if (width == 8U)
        {
            auto q = write_register(X86Gpr::al, *quotient_low);
            auto r = write_register(X86Gpr::ah, *remainder_low);
            if (!q || !r) return std::unexpected(!q ? q.error() : r.error());
        }
        else
        {
            const X86Gpr low_reg = width == 16U ? X86Gpr::ax :
                (width == 32U ? X86Gpr::eax : X86Gpr::rax);
            const X86Gpr high_reg = width == 16U ? X86Gpr::dx :
                (width == 32U ? X86Gpr::edx : X86Gpr::rdx);
            auto q = write_register(low_reg, *quotient_low);
            auto r = write_register(high_reg, *remainder_low);
            if (!q || !r) return std::unexpected(!q ? q.error() : r.error());
        }
        auto undefined = mark_arithmetic_flags_undefined("Arithmetic status flags are undefined after DIV/IDIV.");
        if (!undefined) return undefined;
        // DIV/IDIV architecturally produce quotient and remainder in
        // separate destination registers; do not expose only the quotient as
        // though it were the instruction's single scalar result.
        result_value_.reset();
        return {};
    }

    [[nodiscard]] IRResult<IRValueId> read_shift_count(const X86ScalarOperand& operand)
    {
        if (const auto* reg = std::get_if<X86ScalarRegisterOperand>(&operand))
        {
            if (reg->reg != X86Gpr::cl)
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "Variable shift/rotate count must use CL."));
            return read_register(X86Gpr::cl);
        }
        if (const auto* immediate = std::get_if<X86ScalarImmediateOperand>(&operand))
        {
            if (immediate->encoded_width_bits != 8U)
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "Immediate shift/rotate count must be encoded as imm8."));
            return read_operand(operand, 8U);
        }
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "Shift/rotate count must be imm8 or CL."));
    }

    [[nodiscard]] IRResult<IRValueId> masked_shift_count(IRValueId count, std::uint32_t width)
    {
        auto mask = constant(8U, width == 64U ? 0x3fU : 0x1fU);
        if (!mask) return std::unexpected(mask.error());
        return append_binary(IROpcode::bit_and, count, *mask);
    }

    [[nodiscard]] IRResult<void> update_shift_flags(
        IRValueId old_value,
        IRValueId result,
        IRValueId operation_count,
        IRValueId flag_count,
        std::uint32_t width,
        std::string_view operation_kind,
        bool rotate,
        std::optional<IRValueId> source_value = std::nullopt,
        std::optional<IRValueId> rotate_carry_out = std::nullopt,
        std::optional<std::uint32_t> known_masked_count = std::nullopt)
    {
        auto zero_count = constant(8U, 0U);
        auto one_count = constant(8U, 1U);
        if (!zero_count || !one_count)
            return std::unexpected(!zero_count ? zero_count.error() : one_count.error());
        const bool carry_rotate = operation_kind == "rcl" || operation_kind == "rcr";
        // ROL/ROR use the modulo-width count for the data result but the
        // masked count for flag effects. RCL/RCR leave all flags alone when
        // their modulo-(width+1) ring count is zero.
        const IRValueId zero_test_count = rotate && carry_rotate ? operation_count : flag_count;
        auto is_zero_count = append_compare(IROpcode::equal, zero_test_count, *zero_count);
        auto is_one_count = append_compare(IROpcode::equal, flag_count, *one_count);
        if (!is_zero_count || !is_one_count)
            return std::unexpected(!is_zero_count ? is_zero_count.error() : is_one_count.error());
        auto nonzero_count = boolean_not(*is_zero_count);
        if (!nonzero_count) return std::unexpected(nonzero_count.error());

        if (rotate)
        {
            IRValueId carry;
            if (carry_rotate)
            {
                if (!rotate_carry_out.has_value())
                    return std::unexpected(make_error(IRErrorCode::invalid_operation,
                        "RCL/RCR flag update requires the rotate operation's carry-out result."));
                carry = *rotate_carry_out;
            }
            else
            {
                auto bit = extract_bit(result, operation_kind == "rol" ? 0U : width - 1U);
                if (!bit) return std::unexpected(bit.error());
                carry = *bit;
            }
            auto write_cf = write_flag_when(X86Flag::cf, *nonzero_count, carry);
            if (!write_cf) return write_cf;
            auto of_value = make_unknown_value(1U,
                "OF is architecturally undefined for masked rotate counts other than one.");
            if (!of_value) return std::unexpected(of_value.error());
            IRResult<IRValueId> defined_of = *of_value;
            if (operation_kind == "rol" || operation_kind == "rcl")
            {
                auto most = extract_bit(result, width - 1U);
                if (!most) return std::unexpected(most.error());
                defined_of = boolean_xor(*most, carry);
            }
            else if (operation_kind == "ror" || operation_kind == "rcr")
            {
                auto most = extract_bit(result, width - 1U);
                auto next = extract_bit(result, width - 2U);
                if (!most || !next) return std::unexpected(!most ? most.error() : next.error());
                defined_of = boolean_xor(*most, *next);
            }
            if (!defined_of) return std::unexpected(defined_of.error());
            auto of_for_one = select_value(*is_one_count, *defined_of, *of_value);
            if (!of_for_one) return std::unexpected(of_for_one.error());
            auto of_written = write_flag_when(X86Flag::of, *nonzero_count, *of_for_one);
            if (!of_written) return of_written;
            return {};
        }

        const bool double_shift = operation_kind == "shld" || operation_kind == "shrd";
        std::vector<IRValueId> flag_operands{old_value, result, operation_count};
        if (source_value.has_value()) flag_operands.push_back(*source_value);
        auto carry = append_flag_intrinsic(
            std::string("x86.shift.carry_out.i") + std::to_string(width) + "." + std::string(operation_kind),
            flag_operands);
        auto overflow = append_flag_intrinsic(
            std::string("x86.shift.overflow.i") + std::to_string(width) + "." + std::string(operation_kind),
            flag_operands);
        if (!carry || !overflow) return std::unexpected(!carry ? carry.error() : overflow.error());

        // SHLD/SHRD have undefined results and flags only when count > width.
        // For ordinary shifts, the result remains the bit-vector shift result.
        // SAL/SHL and SHR have undefined CF when count >= width; SAR keeps
        // the sign-fill result and the last shifted-out sign bit.
        auto over_width = constant(8U, width);
        if (!over_width) return std::unexpected(over_width.error());
        auto too_large = append_compare(IROpcode::unsigned_less_than, *over_width, operation_count);
        if (!too_large) return std::unexpected(too_large.error());
        IRValueId cf_undefined_condition = *too_large;
        if (!double_shift && (operation_kind == "shl" || operation_kind == "shr"))
        {
            auto at_or_over_width = append_compare(
                IROpcode::unsigned_less_equal, *over_width, operation_count);
            if (!at_or_over_width) return std::unexpected(at_or_over_width.error());
            cf_undefined_condition = *at_or_over_width;
        }
        IRValueId cf_for_nonzero = *carry;
        const bool known_cf_undefined = known_masked_count.has_value() &&
            ((double_shift && *known_masked_count > width) ||
             ((operation_kind == "shl" || operation_kind == "shr") &&
              *known_masked_count >= width));
        const bool cf_may_be_undefined =
            double_shift || operation_kind == "shl" || operation_kind == "shr";
        if (cf_may_be_undefined &&
            (known_cf_undefined || !known_masked_count.has_value()))
        {
            auto unknown_cf = make_unknown_value(1U,
                "CF is architecturally undefined for this shift count and operand width.");
            if (!unknown_cf) return std::unexpected(unknown_cf.error());
            if (known_masked_count.has_value())
            {
                cf_for_nonzero = *unknown_cf;
            }
            else
            {
                auto selected = select_value(cf_undefined_condition, *unknown_cf, *carry);
                if (!selected) return std::unexpected(selected.error());
                cf_for_nonzero = *selected;
            }
        }
        auto cf_written = write_flag_when(X86Flag::cf, *nonzero_count, cf_for_nonzero);
        if (!cf_written) return cf_written;

        auto unknown_of = make_unknown_value(1U,
            "OF is architecturally undefined for shift counts other than one.");
        if (!unknown_of) return std::unexpected(unknown_of.error());
        auto of_for_nonzero = select_value(*is_one_count, *overflow, *unknown_of);
        if (!of_for_nonzero) return std::unexpected(of_for_nonzero.error());
        auto of_written = write_flag_when(X86Flag::of, *nonzero_count, *of_for_nonzero);
        if (!of_written) return of_written;

        auto zf = zero_flag(result, width);
        auto sf = sign_flag(result, width);
        auto pf = parity_flag(result);
        if (!zf || !sf || !pf)
            return std::unexpected(!zf ? zf.error() : (!sf ? sf.error() : pf.error()));
        for (const auto& [flag, value] : {std::pair{X86Flag::zf, *zf},
                                        std::pair{X86Flag::sf, *sf},
                                        std::pair{X86Flag::pf, *pf}})
        {
            IRValueId defined_or_unknown = value;
            if (double_shift &&
                (!known_masked_count.has_value() || *known_masked_count > width))
            {
                auto unknown = make_unknown_value(1U,
                    "The flag is architecturally undefined when SHLD/SHRD count exceeds the operand width.");
                if (!unknown) return std::unexpected(unknown.error());
                if (known_masked_count.has_value())
                {
                    defined_or_unknown = *unknown;
                }
                else
                {
                    auto selected = select_value(*too_large, *unknown, value);
                    if (!selected) return std::unexpected(selected.error());
                    defined_or_unknown = *selected;
                }
            }
            auto written = write_flag_when(flag, *nonzero_count, defined_or_unknown);
            if (!written) return written;
        }
        auto unknown_af = make_unknown_value(1U,
            "AF is architecturally undefined after a nonzero shift count.");
        if (!unknown_af) return std::unexpected(unknown_af.error());
        auto af_written = write_flag_when(X86Flag::af, *nonzero_count, *unknown_af);
        if (!af_written) return af_written;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_shift_rotate()
    {
        const bool double_shift = instruction_.opcode == X86ScalarOpcode::double_shift_left ||
                                  instruction_.opcode == X86ScalarOpcode::double_shift_right;
        const std::size_t expected_count = double_shift ? 3U : 2U;
        auto count_check = require_operand_count(expected_count);
        if (!count_check) return count_check;
        const std::uint32_t width = instruction_.operand_width_bits;
        if (!is_scalar_width(width) ||
            (double_shift && width == 8U))
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Shift/rotate width must be valid; SHLD/SHRD support only 16/32/64-bit operands."));
        const auto dest_width = operand_width(instruction_.operands[0]);
        if (!dest_width || *dest_width != width)
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Shift/rotate destination width must match instruction width."));
        const bool is_rotate = instruction_.opcode == X86ScalarOpcode::rotate_left ||
            instruction_.opcode == X86ScalarOpcode::rotate_right ||
            instruction_.opcode == X86ScalarOpcode::rotate_carry_left ||
            instruction_.opcode == X86ScalarOpcode::rotate_carry_right;
        if (is_rotate && double_shift)
            return std::unexpected(make_error(IRErrorCode::invalid_operation, "Invalid rotate classification."));

        auto old_value = read_operand(instruction_.operands[0], width);
        if (!old_value) return std::unexpected(old_value.error());
        std::optional<IRValueId> source_value;
        if (double_shift)
        {
            const auto source_width = operand_width(instruction_.operands[1]);
            if (!source_width || *source_width != width ||
                !std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]))
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "SHLD/SHRD source must be a same-width GPR register."));
            auto source = read_operand(instruction_.operands[1], width);
            if (!source) return std::unexpected(source.error());
            source_value = *source;
        }
        auto raw_count = read_shift_count(instruction_.operands[double_shift ? 2U : 1U]);
        if (!raw_count) return std::unexpected(raw_count.error());
        auto count = masked_shift_count(*raw_count, width);
        if (!count) return std::unexpected(count.error());
        const IRValueId masked_count = *count;

        IROpcode opcode = IROpcode::shift_left;
        std::string flag_kind = "shl";
        switch (instruction_.opcode)
        {
        case X86ScalarOpcode::shift_left: opcode = IROpcode::shift_left; flag_kind = "shl"; break;
        case X86ScalarOpcode::shift_right_logical: opcode = IROpcode::logical_shift_right; flag_kind = "shr"; break;
        case X86ScalarOpcode::shift_right_arithmetic: opcode = IROpcode::arithmetic_shift_right; flag_kind = "sar"; break;
        case X86ScalarOpcode::rotate_left: opcode = IROpcode::rotate_left; flag_kind = "rol"; break;
        case X86ScalarOpcode::rotate_right: opcode = IROpcode::rotate_right; flag_kind = "ror"; break;
        case X86ScalarOpcode::rotate_carry_left: flag_kind = "rcl"; break;
        case X86ScalarOpcode::rotate_carry_right: flag_kind = "rcr"; break;
        case X86ScalarOpcode::double_shift_left: flag_kind = "shld"; break;
        case X86ScalarOpcode::double_shift_right: flag_kind = "shrd"; break;
        default: return std::unexpected(make_error(IRErrorCode::unsupported_operation, "Not a shift/rotate opcode."));
        }

        const auto* immediate_count = std::get_if<X86ScalarImmediateOperand>(
            &instruction_.operands[double_shift ? 2U : 1U]);
        std::optional<std::uint32_t> known_masked_count;
        std::optional<std::uint32_t> known_effective_count;
        if (immediate_count != nullptr)
        {
            const std::uint64_t count_mask = width == 64U ? 0x3fU : 0x1fU;
            const std::uint32_t masked = static_cast<std::uint32_t>(immediate_count->raw_value & count_mask);
            std::uint32_t effective = masked;
            if (is_rotate)
            {
                const std::uint32_t ring_width = width +
                    ((instruction_.opcode == X86ScalarOpcode::rotate_carry_left ||
                      instruction_.opcode == X86ScalarOpcode::rotate_carry_right) ? 1U : 0U);
                effective %= ring_width;
            }
            known_masked_count = masked;
            known_effective_count = effective;
        }
        // Shifts leave AF undefined after any nonzero masked count. ROL/ROR
        // use the masked count (not the modulo-width count) for CF/OF updates.
        // RCL/RCR do nothing when their modulo-(width+1) ring count is zero;
        // otherwise OF is undefined unless the masked count itself is one.
        const bool carry_rotate = instruction_.opcode == X86ScalarOpcode::rotate_carry_left ||
                                  instruction_.opcode == X86ScalarOpcode::rotate_carry_right;
        const bool may_have_undefined_flags = !known_masked_count.has_value()
            ? true
            : (is_rotate
                ? (carry_rotate
                    ? (*known_effective_count != 0U && *known_masked_count != 1U)
                    : (*known_masked_count != 0U && *known_masked_count != 1U))
                : *known_masked_count != 0U);
        if (may_have_undefined_flags)
            semantic_status_ = IRSemanticStatus::conservative;

        if (is_rotate)
        {
            auto modulus = constant(8U, width +
                ((instruction_.opcode == X86ScalarOpcode::rotate_carry_left ||
                  instruction_.opcode == X86ScalarOpcode::rotate_carry_right) ? 1U : 0U));
            if (!modulus) return std::unexpected(modulus.error());
            auto reduced = append_binary(IROpcode::unsigned_remainder, *count, *modulus);
            if (!reduced) return std::unexpected(reduced.error());
            count = *reduced;
            if (instruction_.opcode == X86ScalarOpcode::rotate_carry_left ||
                instruction_.opcode == X86ScalarOpcode::rotate_carry_right)
            {
                auto carry_in = read_flag(X86Flag::cf);
                if (!carry_in) return std::unexpected(carry_in.error());
                auto result_type = bits_type(width);
                auto carry_type = bits_type(1U);
                if (!result_type || !carry_type)
                    return std::unexpected(!result_type ? result_type.error() : carry_type.error());
                IROperationSpec spec;
                spec.opcode = instruction_.opcode == X86ScalarOpcode::rotate_carry_left
                    ? IROpcode::rotate_carry_left : IROpcode::rotate_carry_right;
                spec.operands = {*old_value, *count, *carry_in};
                spec.result_type = *result_type;
                spec.additional_result_types = {*carry_type};
                spec.provenance = provenance(spec.operands);
                auto built = module_.append_operation(std::move(spec));
                if (!built) return std::unexpected(built.error());
                operations_.push_back(built->operation);
                if (!built->result || built->additional_results.size() != 1U)
                    return std::unexpected(make_error(IRErrorCode::invalid_operation,
                        "RCL/RCR did not produce data and carry results."));
                const bool zero_ring_rotation = immediate_count != nullptr &&
                    known_effective_count.has_value() && *known_effective_count == 0U;
                if (!zero_ring_rotation)
                {
                    auto flags = update_shift_flags(
                        *old_value, *built->result, *count, masked_count, width, flag_kind, true,
                        std::nullopt, built->additional_results[0]);
                    if (!flags) return flags;
                }
                auto written = write_operand(instruction_.operands[0], *built->result);
                if (!written) return written;
                result_value_ = *built->result;
                return {};
            }
        }

        IRValueId operation_result;
        if (double_shift)
        {
            // concat operands are {low, high}. SHLD consumes DEST:SOURCE,
            // while SHRD consumes SOURCE:DEST; the low half is therefore
            // different for the two operations.
            const std::array<IRValueId, 2> pair_operands =
                instruction_.opcode == X86ScalarOpcode::double_shift_left
                    ? std::array<IRValueId, 2>{*source_value, *old_value}
                    : std::array<IRValueId, 2>{*old_value, *source_value};
            auto pair = append_value_operation(IROpcode::concat, pair_operands, width * 2U);
            if (!pair) return std::unexpected(pair.error());
            auto wide_shift_count = extend_or_truncate(*count, width * 2U, X86ImmediateExtension::zero_extend);
            if (!wide_shift_count) return std::unexpected(wide_shift_count.error());
            auto shifted = append_binary(
                instruction_.opcode == X86ScalarOpcode::double_shift_left
                    ? IROpcode::shift_left : IROpcode::logical_shift_right,
                *pair, *wide_shift_count);
            if (!shifted) return std::unexpected(shifted.error());
            auto extracted = append_extract_bits(*shifted,
                instruction_.opcode == X86ScalarOpcode::double_shift_left ? width : 0U, width);
            if (!extracted) return std::unexpected(extracted.error());
            operation_result = *extracted;
        }
        else
        {
            auto shifted = append_binary(opcode, *old_value, *count);
            if (!shifted) return std::unexpected(shifted.error());
            operation_result = *shifted;
        }

        auto zero_count = constant(8U, 0U);
        auto is_zero_count = zero_count ? append_compare(IROpcode::equal, *count, *zero_count)
                                        : IRResult<IRValueId>(std::unexpected(zero_count.error()));
        if (!is_zero_count) return std::unexpected(is_zero_count.error());
        auto over_width = constant(8U, width);
        if (!over_width) return std::unexpected(over_width.error());
        auto too_large = append_compare(IROpcode::unsigned_less_than, *over_width, *count);
        if (!too_large) return std::unexpected(too_large.error());
        IRValueId defined_or_unknown = operation_result;
        if (double_shift &&
            (!known_masked_count.has_value() || *known_masked_count > width))
        {
            auto unknown_result = make_unknown_value(width,
                "SHLD/SHRD result is architecturally undefined when the masked count exceeds the operand width.");
            if (!unknown_result) return std::unexpected(unknown_result.error());
            if (known_masked_count.has_value())
            {
                defined_or_unknown = *unknown_result;
            }
            else
            {
                auto selected = select_value(*too_large, *unknown_result, operation_result);
                if (!selected) return std::unexpected(selected.error());
                defined_or_unknown = *selected;
            }
        }
        auto final_result = select_value(*is_zero_count, *old_value, defined_or_unknown);
        if (!final_result) return std::unexpected(final_result.error());
        const bool known_zero_count_preserves_flags =
            (known_masked_count.has_value() && *known_masked_count == 0U) ||
            (carry_rotate && known_effective_count.has_value() &&
             *known_effective_count == 0U);
        if (!known_zero_count_preserves_flags)
        {
            auto flags = update_shift_flags(
                *old_value, *final_result, *count, masked_count, width, flag_kind, is_rotate,
                source_value, std::nullopt, known_masked_count);
            if (!flags) return flags;
        }
        auto written = write_operand(instruction_.operands[0], *final_result);
        if (!written) return written;
        result_value_ = *final_result;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_bit_count()
    {
        auto count = require_operand_count(2U);
        if (!count) return count;
        const std::uint32_t width = instruction_.operand_width_bits;
        if ((width != 16U && width != 32U && width != 64U) ||
            !std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]))
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Bit-count/scan instructions require a 16/32/64-bit GPR destination and scalar source."));
        const auto destination_width = operand_width(instruction_.operands[0]);
        const auto source_width = operand_width(instruction_.operands[1]);
        if (!destination_width || !source_width || *destination_width != width || *source_width != width)
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Bit-count source and destination widths must match."));
        auto source = read_operand(instruction_.operands[1], width);
        if (!source) return std::unexpected(source.error());

        const bool is_bsf = instruction_.opcode == X86ScalarOpcode::bit_scan_forward;
        const bool is_bsr = instruction_.opcode == X86ScalarOpcode::bit_scan_reverse;
        const bool is_tzcnt = instruction_.opcode == X86ScalarOpcode::count_trailing_zeros;
        const bool is_lzcnt = instruction_.opcode == X86ScalarOpcode::count_leading_zeros;
        const bool is_popcnt = instruction_.opcode == X86ScalarOpcode::population_count;
        if (!is_bsf && !is_bsr && !is_tzcnt && !is_lzcnt && !is_popcnt)
            return std::unexpected(make_error(IRErrorCode::unsupported_operation, "Not a bit-count opcode."));

        const IROpcode operation = (is_bsf || is_tzcnt) ? IROpcode::count_trailing_zeros :
            ((is_bsr || is_lzcnt) ? IROpcode::count_leading_zeros : IROpcode::population_count);
        auto result = append_unary(operation, *source, width);
        if (!result) return std::unexpected(result.error());

        // BSR returns the index of the highest set bit, not the number of
        // leading zeroes. The same CLZ primitive supplies both forms.
        if (is_bsr)
        {
            auto top_index = constant(width, width - 1U);
            if (!top_index) return std::unexpected(top_index.error());
            auto index_value = append_binary(IROpcode::subtract, *top_index, *result);
            if (!index_value) return std::unexpected(index_value.error());
            result = *index_value;
        }

        auto source_zero = is_zero(*source, width);
        if (!source_zero) return std::unexpected(source_zero.error());
        IRValueId destination_value = *result;

        if (is_bsf || is_bsr)
        {
            auto unknown = make_unknown_value(width,
                "BSF/BSR destination is architecturally undefined when the source is zero.");
            if (!unknown) return std::unexpected(unknown.error());
            auto selected = select_value(*source_zero, *unknown, destination_value);
            if (!selected) return std::unexpected(selected.error());
            destination_value = *selected;
            auto zf_written = write_flag(X86Flag::zf, *source_zero);
            if (!zf_written) return zf_written;
            for (const auto flag : {X86Flag::cf, X86Flag::pf, X86Flag::af, X86Flag::sf, X86Flag::of})
            {
                auto undefined = write_undefined_flag(flag, "Status flag is architecturally undefined after BSF/BSR.");
                if (!undefined) return undefined;
            }
        }
        else if (is_tzcnt || is_lzcnt)
        {
            // F3 0F BC is TZCNT only when BMI1 is available; otherwise the
            // legacy-compatible operation is REP BSF. F3 0F BD similarly
            // selects LZCNT or BSR according to the LZCNT feature.
            const std::string feature = is_tzcnt ? "bmi1" : "lzcnt";
            const std::string description = is_tzcnt
                ? "The TZCNT encoding uses TZCNT semantics when BMI1 is available; otherwise it executes as BSF."
                : "The LZCNT encoding uses LZCNT semantics when the LZCNT feature is available; otherwise it executes as BSR.";
            auto feature_available = append_cpu_feature_test(feature, description);
            if (!feature_available) return std::unexpected(feature_available.error());

            IRValueId fallback_value = destination_value;
            if (is_lzcnt)
            {
                auto top_index = constant(width, width - 1U);
                if (!top_index) return std::unexpected(top_index.error());
                auto bsr_index = append_binary(IROpcode::subtract, *top_index, destination_value);
                if (!bsr_index) return std::unexpected(bsr_index.error());
                fallback_value = *bsr_index;
            }
            auto unknown_destination = make_unknown_value(width,
                "Fallback BSF/BSR destination is architecturally undefined when the source is zero.");
            if (!unknown_destination) return std::unexpected(unknown_destination.error());
            auto fallback_on_zero = select_value(*source_zero, *unknown_destination, fallback_value);
            if (!fallback_on_zero) return std::unexpected(fallback_on_zero.error());
            auto selected = select_value(*feature_available, destination_value, *fallback_on_zero);
            if (!selected) return std::unexpected(selected.error());
            destination_value = *selected;

            auto feature_zero = is_zero(*result, width);
            if (!feature_zero) return std::unexpected(feature_zero.error());
            auto selected_zf = select_value(*feature_available, *feature_zero, *source_zero);
            if (!selected_zf) return std::unexpected(selected_zf.error());
            auto zf_written = write_flag(X86Flag::zf, *selected_zf);
            if (!zf_written) return zf_written;

            auto unknown_cf = make_unknown_value(1U,
                "CF is architecturally undefined in the BSF/BSR fallback form.");
            if (!unknown_cf) return std::unexpected(unknown_cf.error());
            auto feature_cf = *source_zero;
            auto selected_cf = select_value(*feature_available, feature_cf, *unknown_cf);
            if (!selected_cf) return std::unexpected(selected_cf.error());
            auto cf_written = write_flag(X86Flag::cf, *selected_cf);
            if (!cf_written) return cf_written;
            for (const auto flag : {X86Flag::pf, X86Flag::af, X86Flag::sf, X86Flag::of})
            {
                auto undefined = write_undefined_flag(flag,
                    "PF/AF/SF/OF are architecturally undefined after TZCNT/LZCNT and their BSF/BSR fallback forms.");
                if (!undefined) return undefined;
            }
            semantic_status_ = IRSemanticStatus::environment_dependent;
        }
        else
        {
            auto feature_available = append_cpu_feature_test(
                "popcnt", "POPCNT requires CPUID.01H:ECX.POPCNT; unsupported processors raise #UD.");
            if (!feature_available) return std::unexpected(feature_available.error());
            auto feature_guard = append_cpu_feature_guard(
                "popcnt", *feature_available,
                "The POPCNT instruction is only defined when the processor advertises the POPCNT feature.");
            if (!feature_guard) return feature_guard;
            auto zero = constant(1U, 0U);
            if (!zero) return std::unexpected(zero.error());
            auto zf = is_zero(destination_value, width);
            if (!zf) return std::unexpected(zf.error());
            auto cf_written = write_flag(X86Flag::cf, *zero);
            auto zf_written = write_flag(X86Flag::zf, *zf);
            if (!cf_written || !zf_written)
                return std::unexpected(!cf_written ? cf_written.error() : zf_written.error());
            for (const auto flag : {X86Flag::pf, X86Flag::af, X86Flag::sf, X86Flag::of})
            {
                auto written = write_flag(flag, *zero);
                if (!written) return written;
            }
        }
        auto written = write_operand(instruction_.operands[0], destination_value);
        if (!written) return written;
        result_value_ = destination_value;
        return {};
    }

    [[nodiscard]] IRResult<void> require_cpu_feature(
        std::string feature_name,
        std::string assumption_description)
    {
        auto available = append_cpu_feature_test(feature_name, assumption_description);
        if (!available) return std::unexpected(available.error());
        return append_cpu_feature_guard(
            std::move(feature_name), *available, std::move(assumption_description));
    }

    [[nodiscard]] IRResult<void> validate_bmi_form(
        std::uint32_t width,
        std::size_t destination_index,
        std::size_t expected_operands,
        std::string_view mnemonic) const
    {
        if (width != 32U && width != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                std::string(mnemonic) + " requires a 32-bit or 64-bit operand width."));
        }
        if (instruction_.lock_prefix)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                std::string(mnemonic) + " does not permit a LOCK prefix."));
        }
        if (!instruction_.vex_encoded || instruction_.vex_l || instruction_.rex_prefix_present ||
            instruction_.vex_w != (width == 64U))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                std::string(mnemonic) +
                " requires its VEX-encoded GPR form, VEX.L=0, VEX.W matching operand width, and no REX prefix."));
        }
        if (instruction_.operands.size() != expected_operands ||
            destination_index >= instruction_.operands.size() ||
            !std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[destination_index]))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                std::string(mnemonic) + " requires a GPR destination and the documented operand count."));
        }
        auto destination_width = operand_width(instruction_.operands[destination_index]);
        if (!destination_width || *destination_width != width)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                std::string(mnemonic) + " destination width does not match the VEX.W-selected operation width."));
        }
        return {};
    }

    [[nodiscard]] IRResult<void> validate_bmi_source(
        std::size_t operand_index,
        std::uint32_t width,
        std::string_view mnemonic,
        bool register_only = false) const
    {
        if (operand_index >= instruction_.operands.size())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                std::string(mnemonic) + " is missing a source operand."));
        }
        const auto& operand = instruction_.operands[operand_index];
        if (!std::holds_alternative<X86ScalarRegisterOperand>(operand) &&
            (!std::holds_alternative<X86ScalarMemoryOperand>(operand) || register_only))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                std::string(mnemonic) + " source must be a GPR or an allowed memory operand."));
        }
        auto source_width = operand_width(operand);
        if (!source_width || *source_width != width)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                std::string(mnemonic) + " source width must match the operation width."));
        }
        return {};
    }

    [[nodiscard]] IRResult<void> write_bmi_sz_flags(
        IRValueId result,
        std::uint32_t width,
        bool write_sign,
        bool write_zero)
    {
        if (write_sign)
        {
            auto sign = sign_flag(result, width);
            if (!sign) return std::unexpected(sign.error());
            auto written = write_flag(X86Flag::sf, *sign);
            if (!written) return written;
        }
        if (write_zero)
        {
            auto zero = zero_flag(result, width);
            if (!zero) return std::unexpected(zero.error());
            auto written = write_flag(X86Flag::zf, *zero);
            if (!written) return written;
        }
        return {};
    }

    [[nodiscard]] IRResult<void> write_bmi_cleared_overflow()
    {
        auto zero = constant(1U, 0U);
        if (!zero) return std::unexpected(zero.error());
        return write_flag(X86Flag::of, *zero);
    }

    [[nodiscard]] IRResult<void> write_bmi_undefined_af_pf(std::string_view mnemonic)
    {
        auto af = write_undefined_flag(X86Flag::af,
            std::string("AF is architecturally undefined after ") + std::string(mnemonic) + ".");
        if (!af) return af;
        return write_undefined_flag(X86Flag::pf,
            std::string("PF is architecturally undefined after ") + std::string(mnemonic) + ".");
    }

    [[nodiscard]] IRResult<void> lift_byte_swap()
    {
        if (instruction_.operand_width_bits != 32U && instruction_.operand_width_bits != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "BSWAP is defined for 32-bit and 64-bit general-purpose registers."));
        }
        auto count = require_operand_count(1U);
        if (!count) return count;
        if (instruction_.lock_prefix || instruction_.vex_encoded ||
            instruction_.mandatory_prefix != X86MandatoryPrefix::none ||
            instruction_.rex_w != (instruction_.operand_width_bits == 64U))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "BSWAP requires a 32-bit form without REX.W or a 64-bit form with REX.W; LOCK/VEX are invalid."));
        }
        const auto* destination = std::get_if<X86ScalarRegisterOperand>(&instruction_.operands[0]);
        if (destination == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "BSWAP destination must be a 32-bit or 64-bit GPR."));
        }
        auto destination_width = operand_width(instruction_.operands[0]);
        if (!destination_width || *destination_width != instruction_.operand_width_bits)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "BSWAP destination width must match the selected operand size."));
        }
        auto source = read_operand(instruction_.operands[0], instruction_.operand_width_bits);
        if (!source) return std::unexpected(source.error());
        const std::array operands{*source};
        auto swapped = append_value_operation(
            IROpcode::byte_swap, operands, instruction_.operand_width_bits);
        if (!swapped) return std::unexpected(swapped.error());
        auto written = write_operand(instruction_.operands[0], *swapped);
        if (!written) return written;
        result_value_ = *swapped;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_adx()
    {
        const std::uint32_t width = instruction_.operand_width_bits;
        if (width != 32U && width != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "ADCX and ADOX require 32-bit or 64-bit operands."));
        }
        auto count = require_operand_count(2U);
        if (!count) return count;
        if (instruction_.lock_prefix || instruction_.vex_encoded || instruction_.vex_l ||
            instruction_.vex_w || instruction_.rex_w != (width == 64U))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "ADCX and ADOX reject LOCK/VEX and require REX.W exactly for 64-bit operands."));
        }
        const X86MandatoryPrefix expected_prefix =
            instruction_.opcode == X86ScalarOpcode::add_with_carry_flag
                ? X86MandatoryPrefix::operand_size_66
                : X86MandatoryPrefix::rep_f3;
        if (instruction_.mandatory_prefix != expected_prefix)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                instruction_.opcode == X86ScalarOpcode::add_with_carry_flag
                    ? "ADCX requires the 66 mandatory prefix."
                    : "ADOX requires the F3 mandatory prefix."));
        }
        if (!std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "ADCX/ADOX destination must be a GPR; the source may be a GPR or memory."));
        }
        auto destination_width = operand_width(instruction_.operands[0]);
        const auto source_width = operand_width(instruction_.operands[1]);
        if (!destination_width || !source_width || *destination_width != width || *source_width != width ||
            (!std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]) &&
             !std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[1])))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "ADCX/ADOX source and destination must match the 32-bit or 64-bit operation width."));
        }
        auto feature = require_cpu_feature(
            "adx", "ADCX and ADOX require CPUID.07H.00H:EBX.ADX[19].");
        if (!feature) return feature;

        const X86Flag chain_flag = instruction_.opcode == X86ScalarOpcode::add_with_carry_flag
            ? X86Flag::cf : X86Flag::of;
        auto destination = read_operand(instruction_.operands[0], width);
        auto source = read_operand(instruction_.operands[1], width);
        auto carry_in = read_flag(chain_flag);
        if (!destination || !source || !carry_in)
        {
            return std::unexpected(!destination ? destination.error() :
                (!source ? source.error() : carry_in.error()));
        }

        const std::uint32_t extended_width = width + 1U;
        auto destination_extended = extend_or_truncate(
            *destination, extended_width, X86ImmediateExtension::zero_extend);
        auto source_extended = extend_or_truncate(
            *source, extended_width, X86ImmediateExtension::zero_extend);
        auto carry_extended = extend_or_truncate(
            *carry_in, extended_width, X86ImmediateExtension::zero_extend);
        if (!destination_extended || !source_extended || !carry_extended)
        {
            return std::unexpected(!destination_extended ? destination_extended.error() :
                (!source_extended ? source_extended.error() : carry_extended.error()));
        }
        auto partial_sum = append_binary(
            IROpcode::add, *destination_extended, *source_extended);
        if (!partial_sum) return std::unexpected(partial_sum.error());
        auto full_sum = append_binary(IROpcode::add, *partial_sum, *carry_extended);
        if (!full_sum) return std::unexpected(full_sum.error());
        auto result = append_extract_bits(*full_sum, 0U, width);
        auto carry_out = append_extract_bits(*full_sum, width, 1U);
        if (!result || !carry_out)
            return std::unexpected(!result ? result.error() : carry_out.error());

        auto written = write_operand(instruction_.operands[0], *result);
        if (!written) return written;
        auto flag_written = write_flag(chain_flag, *carry_out);
        if (!flag_written) return flag_written;
        result_value_ = *result;
        semantic_status_ = IRSemanticStatus::environment_dependent;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_bmi1()
    {
        const std::uint32_t width = instruction_.operand_width_bits;
        const auto opcode = instruction_.opcode;
        const bool is_andn = opcode == X86ScalarOpcode::bit_and_not;
        const bool is_bextr = opcode == X86ScalarOpcode::bit_field_extract;
        const bool is_blsi = opcode == X86ScalarOpcode::bit_low_set_isolate;
        const bool is_blsmsk = opcode == X86ScalarOpcode::bit_low_set_mask;
        const bool is_blsr = opcode == X86ScalarOpcode::bit_low_set_reset;
        if (!is_andn && !is_bextr && !is_blsi && !is_blsmsk && !is_blsr)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "Opcode is not part of the supported BMI1 subset."));
        }

        const std::size_t expected_operands = (is_andn || is_bextr) ? 3U : 2U;
        auto form = validate_bmi_form(width, 0U, expected_operands,
            to_string(opcode));
        if (!form) return form;
        auto feature = require_cpu_feature(
            "bmi1", "This VEX-encoded instruction requires CPUID.07H.00H:EBX.BMI1[3].");
        if (!feature) return feature;

        IRValueId result;
        if (is_andn)
        {
            auto src1_valid = validate_bmi_source(1U, width, "ANDN", true);
            auto src2_valid = validate_bmi_source(2U, width, "ANDN");
            if (!src1_valid || !src2_valid)
                return std::unexpected(!src1_valid ? src1_valid.error() : src2_valid.error());
            auto src1 = read_operand(instruction_.operands[1], width);
            auto src2 = read_operand(instruction_.operands[2], width);
            if (!src1 || !src2) return std::unexpected(!src1 ? src1.error() : src2.error());
            const std::array operands{*src1, *src2};
            auto built = append_value_operation(IROpcode::bit_and_not, operands, width);
            if (!built) return std::unexpected(built.error());
            result = *built;

            auto sz = write_bmi_sz_flags(result, width, true, true);
            if (!sz) return sz;
            auto zero = constant(1U, 0U);
            if (!zero) return std::unexpected(zero.error());
            auto cf = write_flag(X86Flag::cf, *zero);
            auto of = write_flag(X86Flag::of, *zero);
            if (!cf || !of) return std::unexpected(!cf ? cf.error() : of.error());
            auto undefined = write_bmi_undefined_af_pf("ANDN");
            if (!undefined) return undefined;
        }
        else if (is_bextr)
        {
            auto source_valid = validate_bmi_source(1U, width, "BEXTR");
            auto control_valid = validate_bmi_source(2U, width, "BEXTR", true);
            if (!source_valid || !control_valid)
                return std::unexpected(!source_valid ? source_valid.error() : control_valid.error());
            auto source = read_operand(instruction_.operands[1], width);
            auto control = read_operand(instruction_.operands[2], width);
            if (!source || !control) return std::unexpected(!source ? source.error() : control.error());
            const std::array operands{*source, *control};
            auto built = append_value_operation(IROpcode::bit_field_extract, operands, width);
            if (!built) return std::unexpected(built.error());
            result = *built;

            auto zero_flag_value = zero_flag(result, width);
            if (!zero_flag_value) return std::unexpected(zero_flag_value.error());
            auto zf = write_flag(X86Flag::zf, *zero_flag_value);
            if (!zf) return zf;
            auto zero = constant(1U, 0U);
            if (!zero) return std::unexpected(zero.error());
            auto cf = write_flag(X86Flag::cf, *zero);
            auto of = write_flag(X86Flag::of, *zero);
            if (!cf || !of) return std::unexpected(!cf ? cf.error() : of.error());
            for (const auto flag : {X86Flag::sf, X86Flag::af, X86Flag::pf})
            {
                auto undefined = write_undefined_flag(flag, "Flag is architecturally undefined after BEXTR.");
                if (!undefined) return undefined;
            }
        }
        else
        {
            auto source_valid = validate_bmi_source(1U, width, to_string(opcode));
            if (!source_valid) return source_valid;
            auto source = read_operand(instruction_.operands[1], width);
            if (!source) return std::unexpected(source.error());
            auto one = constant(width, 1U);
            if (!one) return std::unexpected(one.error());

            if (is_blsi)
            {
                auto negative = append_unary(IROpcode::negate, *source, width);
                if (!negative) return std::unexpected(negative.error());
                auto isolated = append_binary(IROpcode::bit_and, *source, *negative);
                if (!isolated) return std::unexpected(isolated.error());
                result = *isolated;
                auto source_zero = zero_flag(*source, width);
                if (!source_zero) return std::unexpected(source_zero.error());
                auto cf_value = boolean_not(*source_zero);
                if (!cf_value) return std::unexpected(cf_value.error());
                auto cf = write_flag(X86Flag::cf, *cf_value);
                if (!cf) return cf;
                auto sz = write_bmi_sz_flags(result, width, true, true);
                if (!sz) return sz;
            }
            else
            {
                auto source_minus_one = append_binary(IROpcode::subtract, *source, *one);
                if (!source_minus_one) return std::unexpected(source_minus_one.error());
                if (is_blsmsk)
                {
                    auto mask = append_binary(IROpcode::bit_xor, *source, *source_minus_one);
                    if (!mask) return std::unexpected(mask.error());
                    result = *mask;
                    auto source_zero = zero_flag(*source, width);
                    if (!source_zero) return std::unexpected(source_zero.error());
                    auto cf = write_flag(X86Flag::cf, *source_zero);
                    if (!cf) return cf;
                    auto zero = constant(1U, 0U);
                    if (!zero) return std::unexpected(zero.error());
                    auto zf = write_flag(X86Flag::zf, *zero);
                    if (!zf) return zf;
                    auto sign = sign_flag(result, width);
                    if (!sign) return std::unexpected(sign.error());
                    auto sf = write_flag(X86Flag::sf, *sign);
                    if (!sf) return sf;
                }
                else
                {
                    auto cleared = append_binary(IROpcode::bit_and, *source, *source_minus_one);
                    if (!cleared) return std::unexpected(cleared.error());
                    result = *cleared;
                    auto source_zero = zero_flag(*source, width);
                    if (!source_zero) return std::unexpected(source_zero.error());
                    auto cf = write_flag(X86Flag::cf, *source_zero);
                    if (!cf) return cf;
                    auto sz = write_bmi_sz_flags(result, width, true, true);
                    if (!sz) return sz;
                }
            }
            auto of = write_bmi_cleared_overflow();
            if (!of) return of;
            auto undefined = write_bmi_undefined_af_pf(to_string(opcode));
            if (!undefined) return undefined;
        }

        auto written = write_operand(instruction_.operands[0], result);
        if (!written) return written;
        result_value_ = result;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_bmi2()
    {
        const std::uint32_t width = instruction_.operand_width_bits;
        const auto opcode = instruction_.opcode;
        const bool is_bzhi = opcode == X86ScalarOpcode::bit_zero_high;
        const bool is_pdep = opcode == X86ScalarOpcode::parallel_bit_deposit;
        const bool is_pext = opcode == X86ScalarOpcode::parallel_bit_extract;
        const bool is_mulx = opcode == X86ScalarOpcode::multiply_unsigned_double;
        const bool is_rorx = opcode == X86ScalarOpcode::rotate_right_no_flags;
        const bool is_shlx = opcode == X86ScalarOpcode::shift_left_no_flags;
        const bool is_shrx = opcode == X86ScalarOpcode::shift_right_logical_no_flags;
        const bool is_sarx = opcode == X86ScalarOpcode::shift_right_arithmetic_no_flags;
        if (!is_bzhi && !is_pdep && !is_pext && !is_mulx && !is_rorx && !is_shlx && !is_shrx && !is_sarx)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "Opcode is not part of the supported BMI2 subset."));
        }
        constexpr std::size_t expected_operands = 3U;
        auto form = validate_bmi_form(width, 0U, expected_operands, to_string(opcode));
        if (!form) return form;
        auto feature = require_cpu_feature(
            "bmi2", "This VEX-encoded instruction requires CPUID.07H.00H:EBX.BMI2[8].");
        if (!feature) return feature;

        IRValueId result;
        if (is_mulx)
        {
            auto high_valid = validate_bmi_form(width, 0U, 3U, "MULX");
            if (!high_valid) return high_valid;
            if (!std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]))
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "MULX low-half destination must be a GPR."));
            }
            const auto high_width = operand_width(instruction_.operands[0]);
            const auto low_width = operand_width(instruction_.operands[1]);
            if (!high_width || !low_width || *high_width != width || *low_width != width)
                return std::unexpected(make_error(IRErrorCode::invalid_type,
                    "Both MULX destination widths must match the operation width."));
            auto source_valid = validate_bmi_source(2U, width, "MULX");
            if (!source_valid) return source_valid;

            const X86Gpr implicit_multiplicand = width == 32U ? X86Gpr::edx : X86Gpr::rdx;
            auto left = read_register(implicit_multiplicand);
            auto right = read_operand(instruction_.operands[2], width);
            if (!left || !right) return std::unexpected(!left ? left.error() : right.error());
            auto left_wide = extend_or_truncate(*left, width * 2U, X86ImmediateExtension::zero_extend);
            auto right_wide = extend_or_truncate(*right, width * 2U, X86ImmediateExtension::zero_extend);
            if (!left_wide || !right_wide)
                return std::unexpected(!left_wide ? left_wide.error() : right_wide.error());
            auto product = append_binary(IROpcode::multiply, *left_wide, *right_wide);
            if (!product) return std::unexpected(product.error());
            auto low = append_extract_bits(*product, 0U, width);
            auto high = append_extract_bits(*product, width, width);
            if (!low || !high) return std::unexpected(!low ? low.error() : high.error());
            // Intel specifies the high-half destination as the final value
            // when both explicit destinations name the same physical GPR.
            // Write the low-half destination first, then the high-half one.
            auto low_written = write_operand(instruction_.operands[1], *low);
            if (!low_written) return low_written;
            auto high_written = write_operand(instruction_.operands[0], *high);
            if (!high_written) return high_written;
            // MULX has two architectural register destinations and no single
            // scalar result value at the instruction-lift API boundary.
            result_value_.reset();
            return {};
        }

        auto source_valid = validate_bmi_source(1U, width, to_string(opcode), is_pdep || is_pext);
        if (!source_valid) return source_valid;
        auto source = read_operand(instruction_.operands[1], width);
        if (!source) return std::unexpected(source.error());

        if (is_bzhi)
        {
            auto index_valid = validate_bmi_source(2U, width, "BZHI", true);
            if (!index_valid) return index_valid;
            auto index = read_operand(instruction_.operands[2], width);
            if (!index) return std::unexpected(index.error());
            const std::array operands{*source, *index};
            auto built = append_value_operation(IROpcode::zero_high_bits, operands, width);
            if (!built) return std::unexpected(built.error());
            result = *built;

            auto index_low = append_extract_bits(*index, 0U, 8U);
            if (!index_low) return std::unexpected(index_low.error());
            auto width_value = constant(8U, width);
            if (!width_value) return std::unexpected(width_value.error());
            auto out_of_range = append_compare(IROpcode::unsigned_less_equal, *width_value, *index_low);
            if (!out_of_range) return std::unexpected(out_of_range.error());
            auto cf = write_flag(X86Flag::cf, *out_of_range);
            if (!cf) return cf;
            auto sz = write_bmi_sz_flags(result, width, true, true);
            if (!sz) return sz;
            auto of = write_bmi_cleared_overflow();
            if (!of) return of;
            auto undefined = write_bmi_undefined_af_pf("BZHI");
            if (!undefined) return undefined;
        }
        else if (is_pdep || is_pext)
        {
            auto mask_valid = validate_bmi_source(2U, width, to_string(opcode));
            if (!mask_valid) return mask_valid;
            auto mask = read_operand(instruction_.operands[2], width);
            if (!mask) return std::unexpected(mask.error());
            const std::array operands{*source, *mask};
            auto built = append_value_operation(
                is_pdep ? IROpcode::parallel_bit_deposit : IROpcode::parallel_bit_extract,
                operands, width);
            if (!built) return std::unexpected(built.error());
            result = *built;
        }
        else if (is_rorx)
        {
            const auto* immediate = std::get_if<X86ScalarImmediateOperand>(&instruction_.operands[2]);
            if (immediate == nullptr || immediate->encoded_width_bits != 8U)
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "RORX requires an imm8 rotate count."));
            const std::uint64_t count_mask = width == 32U ? 0x1FU : 0x3FU;
            auto count = constant(width, immediate->raw_value & count_mask);
            if (!count) return std::unexpected(count.error());
            auto rotated = append_binary(IROpcode::rotate_right, *source, *count);
            if (!rotated) return std::unexpected(rotated.error());
            result = *rotated;
        }
        else
        {
            auto count_valid = validate_bmi_source(2U, width, to_string(opcode), true);
            if (!count_valid) return count_valid;
            auto count_source = read_operand(instruction_.operands[2], width);
            if (!count_source) return std::unexpected(count_source.error());
            const std::uint64_t count_mask = width == 32U ? 0x1FU : 0x3FU;
            auto mask = constant(width, count_mask);
            if (!mask) return std::unexpected(mask.error());
            auto count = append_binary(IROpcode::bit_and, *count_source, *mask);
            if (!count) return std::unexpected(count.error());
            const IROpcode shift_opcode = is_shlx ? IROpcode::shift_left :
                (is_shrx ? IROpcode::logical_shift_right : IROpcode::arithmetic_shift_right);
            auto shifted = append_binary(shift_opcode, *source, *count);
            if (!shifted) return std::unexpected(shifted.error());
            result = *shifted;
        }

        auto written = write_operand(instruction_.operands[0], result);
        if (!written) return written;
        result_value_ = result;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_bit_test()
    {
        auto count = require_operand_count(2U);
        if (!count) return count;
        const std::uint32_t width = instruction_.operand_width_bits;
        if (width != 16U && width != 32U && width != 64U)
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "BT/BTS/BTR/BTC requires a 16/32/64-bit data width."));
        const bool modifies = instruction_.opcode != X86ScalarOpcode::bit_test;
        const auto destination_width = operand_width(instruction_.operands[0]);
        if (!destination_width || *destination_width != width)
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "BT-family destination width must match instruction width."));
        const bool immediate_index = std::holds_alternative<X86ScalarImmediateOperand>(instruction_.operands[1]);
        IRValueId index;
        std::uint32_t index_width = 0U;
        if (immediate_index)
        {
            const auto* immediate = std::get_if<X86ScalarImmediateOperand>(&instruction_.operands[1]);
            if (immediate == nullptr || immediate->encoded_width_bits != 8U)
                return std::unexpected(make_error(IRErrorCode::invalid_argument, "BT-family immediate index must be imm8."));
            auto value = read_operand(instruction_.operands[1], 8U);
            if (!value) return std::unexpected(value.error());
            index = *value;
            index_width = 8U;
        }
        else
        {
            const auto index_width_result = operand_width(instruction_.operands[1]);
            if (!index_width_result || *index_width_result != width ||
                !std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]))
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "BT-family register bit index must be a same-width GPR."));
            auto value = read_operand(instruction_.operands[1], width);
            if (!value) return std::unexpected(value.error());
            index = *value;
            index_width = width;
        }
        auto index_for_mask = extend_or_truncate(index, width,
            immediate_index ? X86ImmediateExtension::zero_extend : X86ImmediateExtension::none);
        if (!index_for_mask) return std::unexpected(index_for_mask.error());
        auto bit_mask_value = constant(width, width - 1U);
        if (!bit_mask_value) return std::unexpected(bit_mask_value.error());
        auto bit_position = append_binary(IROpcode::bit_and, *index_for_mask, *bit_mask_value);
        if (!bit_position) return std::unexpected(bit_position.error());
        auto one = constant(width, 1U);
        if (!one) return std::unexpected(one.error());
        auto mask = append_binary(IROpcode::shift_left, *one, *bit_position);
        if (!mask) return std::unexpected(mask.error());

        IRValueId old_value;
        std::optional<X86ScalarMemoryOperand> memory_operand;
        std::optional<IRValueId> adjusted_address;
        if (const auto* memory = std::get_if<X86ScalarMemoryOperand>(&instruction_.operands[0]))
        {
            memory_operand = *memory;
            // The bit-string word offset participates in effective-address
            // calculation. Apply it before 32-bit address-size truncation and
            // before adding the FS/GS segment base.
            auto address = build_effective_address(*memory, false);
            if (!address) return std::unexpected(address.error());
            auto index64 = extend_or_truncate(index, 64U,
                immediate_index ? X86ImmediateExtension::zero_extend : X86ImmediateExtension::sign_extend);
            if (!index64) return std::unexpected(index64.error());
            auto word_shift = constant(64U, static_cast<std::uint64_t>(std::countr_zero(width)));
            if (!word_shift) return std::unexpected(word_shift.error());
            IRResult<IRValueId> word_index = std::unexpected(make_error(
                IRErrorCode::invalid_operation, "Bit-string word offset was not constructed."));
            if (immediate_index)
            {
                // The imm8 form selects within the encoded r/m operand. It
                // does not form a signed bit-string word displacement.
                word_index = constant(64U, 0U);
            }
            else
            {
                word_index = append_binary(IROpcode::arithmetic_shift_right,
                    *index64, *word_shift);
            }
            if (!word_index) return std::unexpected(word_index.error());
            auto byte_shift = constant(64U, static_cast<std::uint64_t>(std::countr_zero(width / 8U)));
            if (!byte_shift) return std::unexpected(byte_shift.error());
            auto byte_offset = append_binary(IROpcode::shift_left, *word_index, *byte_shift);
            if (!byte_offset) return std::unexpected(byte_offset.error());
            auto base_integer = append_integer_cast(*address, memory->address_size_bits);
            auto byte_offset_sized = extend_or_truncate(*byte_offset, memory->address_size_bits,
                X86ImmediateExtension::none);
            if (!base_integer || !byte_offset_sized)
                return std::unexpected(!base_integer ? base_integer.error() : byte_offset_sized.error());
            auto adjusted_sized = append_binary(IROpcode::add, *base_integer, *byte_offset_sized);
            if (!adjusted_sized) return std::unexpected(adjusted_sized.error());
            auto adjusted_linear = extend_or_truncate(*adjusted_sized, 64U,
                X86ImmediateExtension::zero_extend);
            if (!adjusted_linear) return std::unexpected(adjusted_linear.error());
            if (memory->segment == X86Segment::fs || memory->segment == X86Segment::gs)
            {
                const auto segment_slice = describe_segment_base(memory->segment);
                auto segment_base = append_read_state(module_, segment_slice, provenance(),
                    std::string(to_string(memory->segment)) + ".base");
                if (!segment_base) return std::unexpected(segment_base.error());
                operations_.push_back(segment_base->operation);
                auto with_segment = append_address_add(*adjusted_linear, segment_base->value, 64U);
                if (!with_segment) return std::unexpected(with_segment.error());
                adjusted_linear = *with_segment;
            }
            auto pointer = append_pointer_cast(*adjusted_linear);
            if (!pointer) return std::unexpected(pointer.error());
            adjusted_address = *pointer;
            if (instruction_.lock_prefix)
            {
                IRAtomicRmwKind kind = instruction_.opcode == X86ScalarOpcode::bit_test_set
                    ? IRAtomicRmwKind::bit_set : (instruction_.opcode == X86ScalarOpcode::bit_test_reset
                        ? IRAtomicRmwKind::bit_reset : IRAtomicRmwKind::bit_complement);
                const std::array data{*mask};
                auto atomic = append_atomic_rmw(*memory, kind, data, true, false, *adjusted_address);
                if (!atomic) return std::unexpected(atomic.error());
                old_value = atomic->old_value;
            }
            else
            {
                auto loaded = load_memory_at_address(*memory, *adjusted_address);
                if (!loaded) return std::unexpected(loaded.error());
                old_value = *loaded;
            }
        }
        else
        {
            if (!std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]))
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "BT-family destination must be register or memory."));
            auto loaded = read_operand(instruction_.operands[0], width);
            if (!loaded) return std::unexpected(loaded.error());
            old_value = *loaded;
        }

        auto selected_bits = append_binary(IROpcode::bit_and, old_value, *mask);
        if (!selected_bits) return std::unexpected(selected_bits.error());
        auto bit_is_zero = is_zero(*selected_bits, width);
        if (!bit_is_zero) return std::unexpected(bit_is_zero.error());
        auto carry = boolean_not(*bit_is_zero);
        if (!carry) return std::unexpected(carry.error());
        auto cf_written = write_flag(X86Flag::cf, *carry);
        if (!cf_written) return cf_written;
        // Intel defines CF from the selected bit, leaves ZF unchanged, and
        // leaves OF/SF/AF/PF undefined. Do not write ZF: even an unknown-value
        // write would incorrectly destroy the caller's previous ZF state.
        for (const auto flag : {X86Flag::pf, X86Flag::af, X86Flag::sf, X86Flag::of})
        {
            auto undefined = write_undefined_flag(flag,
                "PF/AF/SF/OF are architecturally undefined after BT-family instructions.");
            if (!undefined) return undefined;
        }

        if (modifies)
        {
            IRValueId new_value;
            if (instruction_.opcode == X86ScalarOpcode::bit_test_set)
            {
                auto value = append_binary(IROpcode::bit_or, old_value, *mask);
                if (!value) return std::unexpected(value.error());
                new_value = *value;
            }
            else if (instruction_.opcode == X86ScalarOpcode::bit_test_reset)
            {
                auto inverse = append_unary(IROpcode::bit_not, *mask, width);
                if (!inverse) return std::unexpected(inverse.error());
                auto value = append_binary(IROpcode::bit_and, old_value, *inverse);
                if (!value) return std::unexpected(value.error());
                new_value = *value;
            }
            else
            {
                auto value = append_binary(IROpcode::bit_xor, old_value, *mask);
                if (!value) return std::unexpected(value.error());
                new_value = *value;
            }
            if (memory_operand.has_value())
            {
                if (!instruction_.lock_prefix)
                {
                    auto stored = store_memory_at_address(*memory_operand, *adjusted_address, new_value);
                    if (!stored) return stored;
                }
            }
            else
            {
                auto stored = write_operand(instruction_.operands[0], new_value);
                if (!stored) return stored;
            }
            result_value_ = new_value;
        }
        else
        {
            result_value_ = old_value;
        }
        (void)index_width;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_opcode()
    {
        switch (instruction_.opcode)
        {
        case X86ScalarOpcode::nop:
            if (auto count = require_operand_count(0); !count) return count;
            return append_no_result(IROpcode::nop, {}, {}, {});

        case X86ScalarOpcode::mov:
        case X86ScalarOpcode::movzx:
        case X86ScalarOpcode::movsx:
        case X86ScalarOpcode::movsxd:
            return lift_move();

        case X86ScalarOpcode::lea:
            return lift_lea();

        case X86ScalarOpcode::add:
        case X86ScalarOpcode::adc:
        case X86ScalarOpcode::sub:
        case X86ScalarOpcode::sbb:
        case X86ScalarOpcode::cmp:
        case X86ScalarOpcode::test:
        case X86ScalarOpcode::bit_and:
        case X86ScalarOpcode::bit_or:
        case X86ScalarOpcode::bit_xor:
            return lift_binary_alu();

        case X86ScalarOpcode::increment:
        case X86ScalarOpcode::decrement:
        case X86ScalarOpcode::negate:
        case X86ScalarOpcode::bit_not:
            return lift_unary_alu();

        case X86ScalarOpcode::exchange:
            return lift_exchange();

        case X86ScalarOpcode::multiply_unsigned:
        case X86ScalarOpcode::multiply_signed:
            return lift_multiply();

        case X86ScalarOpcode::divide_unsigned:
        case X86ScalarOpcode::divide_signed:
            return lift_divide();

        case X86ScalarOpcode::shift_left:
        case X86ScalarOpcode::shift_right_logical:
        case X86ScalarOpcode::shift_right_arithmetic:
        case X86ScalarOpcode::rotate_left:
        case X86ScalarOpcode::rotate_right:
        case X86ScalarOpcode::rotate_carry_left:
        case X86ScalarOpcode::rotate_carry_right:
        case X86ScalarOpcode::double_shift_left:
        case X86ScalarOpcode::double_shift_right:
            return lift_shift_rotate();

        case X86ScalarOpcode::bit_test:
        case X86ScalarOpcode::bit_test_set:
        case X86ScalarOpcode::bit_test_reset:
        case X86ScalarOpcode::bit_test_complement:
            return lift_bit_test();

        case X86ScalarOpcode::bit_scan_forward:
        case X86ScalarOpcode::bit_scan_reverse:
        case X86ScalarOpcode::count_leading_zeros:
        case X86ScalarOpcode::count_trailing_zeros:
        case X86ScalarOpcode::population_count:
            return lift_bit_count();

        case X86ScalarOpcode::byte_swap:
            return lift_byte_swap();

        case X86ScalarOpcode::add_with_carry_flag:
        case X86ScalarOpcode::add_with_overflow_flag:
            return lift_adx();

        case X86ScalarOpcode::bit_and_not:
        case X86ScalarOpcode::bit_field_extract:
        case X86ScalarOpcode::bit_low_set_isolate:
        case X86ScalarOpcode::bit_low_set_mask:
        case X86ScalarOpcode::bit_low_set_reset:
            return lift_bmi1();

        case X86ScalarOpcode::bit_zero_high:
        case X86ScalarOpcode::parallel_bit_deposit:
        case X86ScalarOpcode::parallel_bit_extract:
        case X86ScalarOpcode::multiply_unsigned_double:
        case X86ScalarOpcode::rotate_right_no_flags:
        case X86ScalarOpcode::shift_left_no_flags:
        case X86ScalarOpcode::shift_right_logical_no_flags:
        case X86ScalarOpcode::shift_right_arithmetic_no_flags:
            return lift_bmi2();

        case X86ScalarOpcode::xadd:
            return lift_xadd();
        case X86ScalarOpcode::compare_exchange:
            return lift_compare_exchange();

        case X86ScalarOpcode::conditional_move:
        case X86ScalarOpcode::set_condition:
        case X86ScalarOpcode::conditional_jump:
            return lift_condition_instruction();

        case X86ScalarOpcode::push:
            return lift_push();
        case X86ScalarOpcode::pop:
            return lift_pop();
        case X86ScalarOpcode::call:
            return lift_call();
        case X86ScalarOpcode::jump:
            return lift_jump();
        case X86ScalarOpcode::ret:
            return lift_return();
        case X86ScalarOpcode::unknown:
            return lift_unknown();
        }
        return std::unexpected(make_error(IRErrorCode::unsupported_operation,
            "Unknown M4 scalar opcode value."));
    }

    [[nodiscard]] IRResult<void> lift_move()
    {
        auto count = require_operand_count(2U);
        if (!count) return count;
        const auto destination_width = operand_width(instruction_.operands[0]);
        const auto source_width = operand_width(instruction_.operands[1]);
        if (!destination_width || !source_width)
        {
            return std::unexpected(!destination_width ? destination_width.error() : source_width.error());
        }
        if (!is_scalar_width(*destination_width) || !is_scalar_width(*source_width))
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "M4 MOV-family lifting currently supports 8/16/32/64-bit scalar operands."));
        }
        if (instruction_.operand_width_bits != *destination_width)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "MOV-family instruction width must match its destination width."));
        }

        IRValueId source_value;
        if (instruction_.opcode == X86ScalarOpcode::mov)
        {
            if (*destination_width != *source_width)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_type,
                    "MOV operands must have matching widths."));
            }
            auto source = read_operand(instruction_.operands[1], *source_width);
            if (!source) return std::unexpected(source.error());
            source_value = *source;
        }
        else
        {
            if (!std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]))
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "MOVZX/MOVSX/MOVSXD destination must be a GPR register."));
            }
            if (!std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]) &&
                !std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[1]))
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "MOVZX/MOVSX/MOVSXD source must be a register or memory operand."));
            }
            const bool movsxd_same_width = instruction_.opcode == X86ScalarOpcode::movsxd &&
                *source_width == *destination_width &&
                (*destination_width == 16U || *destination_width == 32U);
            const bool movsxd_widening = instruction_.opcode == X86ScalarOpcode::movsxd &&
                *source_width == 32U && *destination_width == 64U;
            if (instruction_.opcode == X86ScalarOpcode::movsxd &&
                !movsxd_same_width && !movsxd_widening)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_type,
                    "MOVSXD requires 16-to-16, 32-to-32, or 32-to-64 operand widths."));
            }
            if (*source_width >= *destination_width && !movsxd_same_width)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_type,
                    "MOVZX/MOVSX source must be narrower than destination."));
            }
            auto source = read_operand(instruction_.operands[1], *source_width);
            if (!source) return std::unexpected(source.error());
            if (movsxd_same_width)
            {
                source_value = *source;
            }
            else
            {
                const auto extension = instruction_.opcode == X86ScalarOpcode::movzx
                    ? X86ImmediateExtension::zero_extend : X86ImmediateExtension::sign_extend;
                auto extended = extend_or_truncate(*source, *destination_width, extension);
                if (!extended) return std::unexpected(extended.error());
                source_value = *extended;
            }
        }
        auto written = write_operand(instruction_.operands[0], source_value);
        if (!written) return written;
        result_value_ = source_value;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_lea()
    {
        auto count = require_operand_count(2U);
        if (!count) return count;
        const auto* memory = std::get_if<X86ScalarMemoryOperand>(&instruction_.operands[1]);
        const auto* destination = std::get_if<X86ScalarRegisterOperand>(&instruction_.operands[0]);
        if (memory == nullptr || destination == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "LEA requires a GPR destination and a memory-form source description."));
        }
        auto address = build_effective_address(*memory, false, false);
        if (!address) return std::unexpected(address.error());
        auto address_value = *address;
        const auto destination_width = operand_width(instruction_.operands[0]);
        if (!destination_width || (*destination_width != 32U && *destination_width != 64U) ||
            instruction_.operand_width_bits != *destination_width)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "LEA destination must be EAX-family or RAX-family width."));
        }
        const auto* pointer_value = module_.find_value(address_value);
        const auto* pointer_ir_type = pointer_value != nullptr ? module_.find_type(pointer_value->type) : nullptr;
        if (pointer_ir_type == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type, "LEA address has no type."));
        }
        auto integer_address = append_integer_cast(address_value, 64U);
        if (!integer_address) return std::unexpected(integer_address.error());
        IRResult<IRValueId> value = *integer_address;
        if (*destination_width == 32U)
        {
            value = append_unary(IROpcode::truncate, *integer_address, 32U);
        }
        if (!value) return std::unexpected(value.error());
        auto written = write_register(destination->reg, *value);
        if (!written) return written;
        result_value_ = *value;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_binary_alu()
    {
        auto count = require_operand_count(2U);
        if (!count) return count;

        const bool destination_is_register =
            std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]);
        const bool destination_is_memory =
            std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[0]);
        const bool source_is_register =
            std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]);
        const bool source_is_memory =
            std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[1]);
        const bool source_is_immediate =
            std::holds_alternative<X86ScalarImmediateOperand>(instruction_.operands[1]);

        if (!destination_is_register && !destination_is_memory)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Scalar ALU destination must be a GPR register or memory operand."));
        }
        if (destination_is_memory && source_is_memory)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Scalar ALU instructions cannot have two memory operands."));
        }
        if (!source_is_register && !source_is_memory && !source_is_immediate)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Scalar ALU source must be a GPR register, memory operand, or immediate."));
        }

        const auto width_result = operand_width(instruction_.operands[0]);
        if (!width_result || !is_scalar_width(*width_result) || instruction_.operand_width_bits != *width_result)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Scalar ALU destination width must match instruction operand_width_bits."));
        }
        const auto width = *width_result;
        const auto* destination_memory = std::get_if<X86ScalarMemoryOperand>(&instruction_.operands[0]);
        const bool locked_memory = instruction_.lock_prefix && destination_memory != nullptr;
        auto right = read_operand(instruction_.operands[1], width);
        if (!right) return std::unexpected(right.error());

        std::optional<IRValueId> carry_in;
        if (instruction_.opcode == X86ScalarOpcode::adc || instruction_.opcode == X86ScalarOpcode::sbb)
        {
            auto carry = read_flag(X86Flag::cf);
            if (!carry) return std::unexpected(carry.error());
            carry_in = *carry;
        }

        IRValueId left_value;
        if (locked_memory)
        {
            IRAtomicRmwKind kind = IRAtomicRmwKind::add;
            switch (instruction_.opcode)
            {
            case X86ScalarOpcode::add: kind = IRAtomicRmwKind::add; break;
            case X86ScalarOpcode::adc: kind = IRAtomicRmwKind::add_with_carry; break;
            case X86ScalarOpcode::sub: kind = IRAtomicRmwKind::subtract; break;
            case X86ScalarOpcode::sbb: kind = IRAtomicRmwKind::subtract_with_borrow; break;
            case X86ScalarOpcode::bit_and: kind = IRAtomicRmwKind::bit_and; break;
            case X86ScalarOpcode::bit_or: kind = IRAtomicRmwKind::bit_or; break;
            case X86ScalarOpcode::bit_xor: kind = IRAtomicRmwKind::bit_xor; break;
            default:
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "LOCK is not supported for this binary ALU instruction."));
            }
            std::array<IRValueId, 2> data{*right, carry_in.value_or(IRValueId{})};
            const std::span<const IRValueId> data_span = carry_in.has_value()
                ? std::span<const IRValueId>(data)
                : std::span<const IRValueId>(data.data(), 1U);
            auto atomic = append_atomic_rmw(*destination_memory, kind, data_span, true, false);
            if (!atomic) return std::unexpected(atomic.error());
            left_value = atomic->old_value;
        }
        else
        {
            auto left = read_operand(instruction_.operands[0], width);
            if (!left) return std::unexpected(left.error());
            left_value = *left;
        }

        IROpcode operation = IROpcode::add;
        switch (instruction_.opcode)
        {
        case X86ScalarOpcode::add:
        case X86ScalarOpcode::adc: operation = IROpcode::add; break;
        case X86ScalarOpcode::sub:
        case X86ScalarOpcode::sbb:
        case X86ScalarOpcode::cmp: operation = IROpcode::subtract; break;
        case X86ScalarOpcode::test:
        case X86ScalarOpcode::bit_and: operation = IROpcode::bit_and; break;
        case X86ScalarOpcode::bit_or: operation = IROpcode::bit_or; break;
        case X86ScalarOpcode::bit_xor: operation = IROpcode::bit_xor; break;
        default: break;
        }
        auto value = append_binary(operation, left_value, *right);
        if (!value) return std::unexpected(value.error());
        if (carry_in.has_value())
        {
            const auto carry_opcode = instruction_.opcode == X86ScalarOpcode::sbb
                ? IROpcode::subtract : IROpcode::add;
            auto extended_carry = extend_or_truncate(
                *carry_in, width, X86ImmediateExtension::zero_extend);
            if (!extended_carry) return std::unexpected(extended_carry.error());
            auto with_carry = append_binary(carry_opcode, *value, *extended_carry);
            if (!with_carry) return std::unexpected(with_carry.error());
            value = *with_carry;
        }

        const bool compare_only = instruction_.opcode == X86ScalarOpcode::cmp ||
                                  instruction_.opcode == X86ScalarOpcode::test;
        if (!compare_only && !locked_memory)
        {
            auto written = write_operand(instruction_.operands[0], *value);
            if (!written) return written;
        }

        if (instruction_.opcode == X86ScalarOpcode::add || instruction_.opcode == X86ScalarOpcode::adc ||
            instruction_.opcode == X86ScalarOpcode::sub || instruction_.opcode == X86ScalarOpcode::sbb ||
            instruction_.opcode == X86ScalarOpcode::cmp)
        {
            auto flags = write_add_sub_flags(left_value, *right, *value, width,
                instruction_.opcode == X86ScalarOpcode::sub || instruction_.opcode == X86ScalarOpcode::sbb ||
                instruction_.opcode == X86ScalarOpcode::cmp,
                false,
                carry_in);
            if (!flags) return flags;
        }
        else
        {
            auto flags = write_logic_flags(*value, width);
            if (!flags) return flags;
        }
        result_value_ = *value;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_unary_alu()
    {
        auto count = require_operand_count(1U);
        if (!count) return count;
        const auto width_result = operand_width(instruction_.operands[0]);
        if (!width_result || !is_scalar_width(*width_result))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "Unary scalar operation requires an 8/16/32/64-bit operand."));
        }
        const auto width = *width_result;
        const auto* memory = std::get_if<X86ScalarMemoryOperand>(&instruction_.operands[0]);
        const bool locked_memory = instruction_.lock_prefix && memory != nullptr;
        IRValueId input;
        if (locked_memory)
        {
            IRAtomicRmwKind kind = IRAtomicRmwKind::bit_not;
            switch (instruction_.opcode)
            {
            case X86ScalarOpcode::bit_not: kind = IRAtomicRmwKind::bit_not; break;
            case X86ScalarOpcode::negate: kind = IRAtomicRmwKind::negate; break;
            case X86ScalarOpcode::increment: kind = IRAtomicRmwKind::increment; break;
            case X86ScalarOpcode::decrement: kind = IRAtomicRmwKind::decrement; break;
            default: return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "LOCK is not supported for this unary instruction."));
            }
            auto atomic = append_atomic_rmw(*memory, kind, {}, true, false);
            if (!atomic) return std::unexpected(atomic.error());
            input = atomic->old_value;
        }
        else
        {
            auto value = read_operand(instruction_.operands[0], width);
            if (!value) return std::unexpected(value.error());
            input = *value;
        }

        IRValueId result = input;
        if (instruction_.opcode == X86ScalarOpcode::bit_not)
        {
            auto value = append_unary(IROpcode::bit_not, input, width);
            if (!value) return std::unexpected(value.error());
            result = *value;
        }
        else if (instruction_.opcode == X86ScalarOpcode::negate)
        {
            auto value = append_unary(IROpcode::negate, input, width);
            if (!value) return std::unexpected(value.error());
            result = *value;
            auto zero = constant(width, 0U);
            if (!zero) return std::unexpected(zero.error());
            auto flags = write_add_sub_flags(*zero, input, result, width, true, false);
            if (!flags) return flags;
        }
        else if (instruction_.opcode == X86ScalarOpcode::increment ||
                 instruction_.opcode == X86ScalarOpcode::decrement)
        {
            auto one = constant(width, 1U);
            if (!one) return std::unexpected(one.error());
            const bool decrement = instruction_.opcode == X86ScalarOpcode::decrement;
            auto value = append_binary(decrement ? IROpcode::subtract : IROpcode::add, input, *one);
            if (!value) return std::unexpected(value.error());
            result = *value;
            auto sign_before = sign_flag(input, width);
            auto sign_after = sign_flag(result, width);
            auto xor_ab = boolean_xor(input, *one);
            if (!sign_before || !sign_after || !xor_ab)
                return std::unexpected(!sign_before ? sign_before.error() : (!sign_after ? sign_after.error() : xor_ab.error()));
            auto xor_result = boolean_xor(*xor_ab, result);
            if (!xor_result) return std::unexpected(xor_result.error());
            auto af = extract_bit(*xor_result, 4U);
            IRResult<IRValueId> of = std::unexpected(make_error(
                IRErrorCode::invalid_operation, "INC/DEC overflow expression was not constructed."));
            if (decrement)
            {
                auto not_after = boolean_not(*sign_after);
                if (!not_after) return std::unexpected(not_after.error());
                of = boolean_and(*sign_before, *not_after);
            }
            else
            {
                auto not_before = boolean_not(*sign_before);
                if (!not_before) return std::unexpected(not_before.error());
                of = boolean_and(*not_before, *sign_after);
            }
            if (!af || !of) return std::unexpected(!af ? af.error() : of.error());
            auto szp = write_szp_flags(result, width);
            if (!szp) return szp;
            auto write_af = write_flag(X86Flag::af, *af);
            auto write_of = write_flag(X86Flag::of, *of);
            if (!write_af || !write_of) return std::unexpected(!write_af ? write_af.error() : write_of.error());
            // INC/DEC deliberately preserve CF.
        }
        else
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation, "Unsupported unary opcode."));
        }

        if (!locked_memory)
        {
            auto written = write_operand(instruction_.operands[0], result);
            if (!written) return written;
        }
        result_value_ = result;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_exchange()
    {
        auto count = require_operand_count(2U);
        if (!count) return count;
        const auto width0 = operand_width(instruction_.operands[0]);
        const auto width1 = operand_width(instruction_.operands[1]);
        if (!width0 || !width1 || *width0 != *width1 || !is_scalar_width(*width0) ||
            instruction_.operand_width_bits != *width0)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "XCHG operands must have matching scalar widths."));
        }
        const auto* memory = std::get_if<X86ScalarMemoryOperand>(&instruction_.operands[0]);
        if (memory != nullptr)
        {
            if (!std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]))
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "Memory XCHG requires a GPR register source."));
            }
            auto source = read_operand(instruction_.operands[1], *width1);
            if (!source) return std::unexpected(source.error());
            const std::array data{*source};
            auto atomic = append_atomic_rmw(*memory, IRAtomicRmwKind::exchange,
                data, instruction_.lock_prefix, true);
            if (!atomic) return std::unexpected(atomic.error());
            auto source_written = write_operand(instruction_.operands[1], atomic->old_value);
            if (!source_written) return source_written;
            result_value_ = atomic->old_value;
            return {};
        }
        if (std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[1]))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "XCHG memory operand must be the r/m destination (operand zero)."));
        }
        auto left = read_operand(instruction_.operands[0], *width0);
        auto right = read_operand(instruction_.operands[1], *width1);
        if (!left || !right) return std::unexpected(!left ? left.error() : right.error());
        auto write_left = write_operand(instruction_.operands[0], *right);
        auto write_right = write_operand(instruction_.operands[1], *left);
        if (!write_left || !write_right) return std::unexpected(!write_left ? write_left.error() : write_right.error());
        result_value_ = *right;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_xadd()
    {
        auto count = require_operand_count(2U);
        if (!count) return count;
        const std::uint32_t width = instruction_.operand_width_bits;
        if (!is_scalar_width(width) ||
            !std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "XADD requires a scalar r/m destination and GPR register source."));
        }
        const auto destination_width = operand_width(instruction_.operands[0]);
        const auto source_width = operand_width(instruction_.operands[1]);
        if (!destination_width || !source_width || *destination_width != width || *source_width != width)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "XADD operand widths must match the instruction width."));
        }
        auto source = read_operand(instruction_.operands[1], width);
        if (!source) return std::unexpected(source.error());
        IRValueId old_destination;
        if (const auto* memory = std::get_if<X86ScalarMemoryOperand>(&instruction_.operands[0]);
            memory != nullptr && instruction_.lock_prefix)
        {
            const std::array data{*source};
            auto atomic = append_atomic_rmw(*memory, IRAtomicRmwKind::add, data, true, false);
            if (!atomic) return std::unexpected(atomic.error());
            old_destination = atomic->old_value;
        }
        else
        {
            auto old = read_operand(instruction_.operands[0], width);
            if (!old) return std::unexpected(old.error());
            old_destination = *old;
        }
        auto sum = append_binary(IROpcode::add, old_destination, *source);
        if (!sum) return std::unexpected(sum.error());
        if (const auto* memory = std::get_if<X86ScalarMemoryOperand>(&instruction_.operands[0]);
            memory != nullptr && instruction_.lock_prefix)
        {
            // The atomic operation already committed the same sum to memory.
        }
        else
        {
            auto destination_written = write_operand(instruction_.operands[0], *sum);
            if (!destination_written) return destination_written;
        }
        const auto* destination_register = std::get_if<X86ScalarRegisterOperand>(&instruction_.operands[0]);
        const auto* source_register = std::get_if<X86ScalarRegisterOperand>(&instruction_.operands[1]);
        if (destination_register == nullptr || destination_register->reg != source_register->reg)
        {
            auto source_written = write_operand(instruction_.operands[1], old_destination);
            if (!source_written) return source_written;
        }
        auto flags = write_add_sub_flags(old_destination, *source, *sum, width, false, false);
        if (!flags) return flags;
        result_value_ = *sum;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_compare_exchange()
    {
        auto count = require_operand_count(2U);
        if (!count) return count;
        const std::uint32_t width = instruction_.operand_width_bits;
        if (!is_scalar_width(width) ||
            !std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "CMPXCHG requires a scalar r/m destination and GPR source."));
        }
        const auto destination_width = operand_width(instruction_.operands[0]);
        const auto source_width = operand_width(instruction_.operands[1]);
        if (!destination_width || !source_width || *destination_width != width || *source_width != width)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "CMPXCHG operands must match the instruction width."));
        }
        const X86Gpr accumulator = width == 8U ? X86Gpr::al :
            (width == 16U ? X86Gpr::ax : (width == 32U ? X86Gpr::eax : X86Gpr::rax));
        auto accumulator_value = read_register(accumulator);
        auto source = read_operand(instruction_.operands[1], width);
        if (!accumulator_value || !source)
        {
            return std::unexpected(!accumulator_value ? accumulator_value.error() : source.error());
        }

        IRValueId old_destination;
        std::optional<IRValueId> atomic_success;
        std::optional<IRValueId> memory_address;
        const auto* memory = std::get_if<X86ScalarMemoryOperand>(&instruction_.operands[0]);
        if (memory != nullptr && instruction_.lock_prefix)
        {
            const std::array data{*accumulator_value, *source};
            auto atomic = append_atomic_rmw(*memory, IRAtomicRmwKind::compare_exchange,
                data, true, false);
            if (!atomic) return std::unexpected(atomic.error());
            old_destination = atomic->old_value;
            atomic_success = atomic->success;
        }
        else if (memory != nullptr)
        {
            auto address = build_effective_address(*memory);
            if (!address) return std::unexpected(address.error());
            memory_address = *address;
            auto old = load_memory_at_address(*memory, *address);
            if (!old) return std::unexpected(old.error());
            old_destination = *old;
        }
        else
        {
            auto old = read_operand(instruction_.operands[0], width);
            if (!old) return std::unexpected(old.error());
            old_destination = *old;
        }

        auto difference = append_binary(IROpcode::subtract, *accumulator_value, old_destination);
        if (!difference) return std::unexpected(difference.error());
        IRValueId success;
        if (atomic_success.has_value())
        {
            success = *atomic_success;
        }
        else
        {
            auto zero = constant(width, 0U);
            if (!zero) return std::unexpected(zero.error());
            auto equal = append_compare(IROpcode::equal, *difference, *zero);
            if (!equal) return std::unexpected(equal.error());
            success = *equal;
        }

        if (memory != nullptr)
        {
            if (!instruction_.lock_prefix)
            {
                auto conditional = append_conditional_store(*memory, *memory_address, *source, success);
                if (!conditional) return conditional;
            }
        }
        else
        {
            auto new_destination = select_value(success, *source, old_destination);
            if (!new_destination) return std::unexpected(new_destination.error());
            auto destination_written = write_operand(instruction_.operands[0], *new_destination);
            if (!destination_written) return destination_written;
        }

        const auto* destination_register = std::get_if<X86ScalarRegisterOperand>(&instruction_.operands[0]);
        const bool destination_is_accumulator = destination_register != nullptr &&
                                                destination_register->reg == accumulator;
        if (!destination_is_accumulator)
        {
            auto new_accumulator = select_value(success, *accumulator_value, old_destination);
            if (!new_accumulator) return std::unexpected(new_accumulator.error());
            auto accumulator_written = write_register(accumulator, *new_accumulator);
            if (!accumulator_written) return accumulator_written;
        }
        auto flags = write_add_sub_flags(*accumulator_value, old_destination,
            *difference, width, true, false);
        if (!flags) return flags;
        result_value_ = old_destination;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_condition_instruction()
    {
        auto count = require_operand_count(instruction_.opcode == X86ScalarOpcode::set_condition ? 1U :
            (instruction_.opcode == X86ScalarOpcode::conditional_jump ? 1U : 2U));
        if (!count) return count;
        auto condition = evaluate_condition(instruction_.condition);
        if (!condition) return std::unexpected(condition.error());

        if (instruction_.opcode == X86ScalarOpcode::conditional_jump)
        {
            const auto* target = std::get_if<X86ScalarRelativeOperand>(&instruction_.operands[0]);
            if (target == nullptr)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "Conditional direct branch requires a relative target."));
            }
            IROperationSpec spec;
            spec.opcode = IROpcode::conditional_branch;
            spec.operands = {*condition};
            spec.effects = IREffect::control_flow;
            spec.attributes = IRControlFlowAttributes{target->target_address, false, 0};
            spec.provenance = provenance(std::span<const IRValueId>(&*condition, 1));
            auto built = module_.append_operation(std::move(spec));
            if (!built) return std::unexpected(built.error());
            operations_.push_back(built->operation);
            return {};
        }

        if (instruction_.opcode == X86ScalarOpcode::set_condition)
        {
            const bool destination_is_register =
                std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]);
            const bool destination_is_memory =
                std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[0]);
            if (!destination_is_register && !destination_is_memory)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "SETcc destination must be a byte GPR register or memory operand."));
            }
            const auto width = operand_width(instruction_.operands[0]);
            if (!width || *width != 8U || instruction_.operand_width_bits != 8U)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_type,
                    "SETcc destination must be an 8-bit register or memory operand."));
            }
            auto byte_value = append_unary(IROpcode::zero_extend, *condition, 8U);
            if (!byte_value) return std::unexpected(byte_value.error());
            auto written = write_operand(instruction_.operands[0], *byte_value);
            if (!written) return written;
            result_value_ = *byte_value;
            return {};
        }

        const bool source_is_register =
            std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[1]);
        const bool source_is_memory =
            std::holds_alternative<X86ScalarMemoryOperand>(instruction_.operands[1]);
        if (!source_is_register && !source_is_memory)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "CMOVcc source must be a GPR register or memory operand."));
        }

        const auto destination_width = operand_width(instruction_.operands[0]);
        const auto source_width = operand_width(instruction_.operands[1]);
        if (!destination_width || !source_width || *destination_width != *source_width ||
            !is_scalar_width(*destination_width) ||
            instruction_.operand_width_bits != *destination_width ||
            !std::holds_alternative<X86ScalarRegisterOperand>(instruction_.operands[0]))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_type,
                "CMOVcc requires a GPR destination and same-width scalar source."));
        }
        // The source is read regardless of condition; this preserves faulting
        // behavior for a memory source when the condition is false.
        auto source = read_operand(instruction_.operands[1], *source_width);
        auto old_destination = read_operand(instruction_.operands[0], *destination_width);
        if (!source || !old_destination) return std::unexpected(!source ? source.error() : old_destination.error());
        const std::array select_operands{*condition, *source, *old_destination};
        auto selected = append_value_operation(IROpcode::select, select_operands, *destination_width);
        if (!selected) return std::unexpected(selected.error());
        auto written = write_operand(instruction_.operands[0], *selected);
        if (!written) return written;
        result_value_ = *selected;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_push()
    {
        auto count = require_operand_count(1U);
        if (!count) return count;
        const auto width = instruction_.operand_width_bits;
        if (width != 16U && width != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "PUSH supports 16-bit or 64-bit stack operand widths in M4."));
        }
        auto value = read_operand(instruction_.operands[0], width);
        if (!value) return std::unexpected(value.error());
        return append_push(*value, width);
    }

    [[nodiscard]] IRResult<void> lift_pop()
    {
        auto count = require_operand_count(1U);
        if (!count) return count;
        const auto width = instruction_.operand_width_bits;
        if (width != 16U && width != 64U)
        {
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "POP supports 16-bit or 64-bit stack operand widths in M4."));
        }
        auto value = append_pop_value(width);
        if (!value) return std::unexpected(value.error());
        const auto* destination_register = std::get_if<X86ScalarRegisterOperand>(&instruction_.operands[0]);
        if (destination_register != nullptr && destination_register->reg == X86Gpr::rsp && width == 64U)
        {
            auto written = write_register(X86Gpr::rsp, *value);
            if (!written) return written;
        }
        else
        {
            auto rsp = read_register(X86Gpr::rsp);
            if (!rsp) return std::unexpected(rsp.error());
            const auto amount = static_cast<std::uint64_t>(width / 8U);
            auto increment = constant(64U, amount);
            if (!increment) return std::unexpected(increment.error());
            auto new_rsp = append_binary(IROpcode::add, *rsp, *increment);
            if (!new_rsp) return std::unexpected(new_rsp.error());
            auto stack_written = write_register(X86Gpr::rsp, *new_rsp);
            if (!stack_written) return stack_written;
            auto destination_written = write_operand(instruction_.operands[0], *value);
            if (!destination_written) return destination_written;
        }
        result_value_ = *value;
        return {};
    }

    [[nodiscard]] IRResult<void> lift_call()
    {
        auto count = require_operand_count(1U);
        if (!count) return count;
        IRValueId target;
        if (const auto* relative = std::get_if<X86ScalarRelativeOperand>(&instruction_.operands[0]))
        {
            auto value = pointer_constant(relative->target_address);
            if (!value) return std::unexpected(value.error());
            target = *value;
        }
        else
        {
            auto value = read_operand(instruction_.operands[0], 64U);
            if (!value) return std::unexpected(value.error());
            const auto* record = module_.find_value(*value);
            const auto* type = record != nullptr ? module_.find_type(record->type) : nullptr;
            if (type == nullptr || type->bit_width != 64U)
                return std::unexpected(make_error(IRErrorCode::invalid_type, "Indirect CALL target must be 64 bits."));
            auto pointer = pointer_type();
            if (!pointer) return std::unexpected(pointer.error());
            auto cast = append_pointer_cast(*value);
            if (!cast) return std::unexpected(cast.error());
            target = *cast;
        }
        // Near CALL in 64-bit mode pushes the next instruction address before
        // transferring control. The source address was already range-checked.
        auto return_address = pointer_constant(instruction_.next_instruction_address);
        if (!return_address) return std::unexpected(return_address.error());
        auto push = append_push(*return_address, 64U);
        if (!push) return push;
        return append_call_operation(target);
    }

    [[nodiscard]] IRResult<void> lift_jump()
    {
        auto count = require_operand_count(1U);
        if (!count) return count;
        IROperationSpec spec;
        spec.opcode = IROpcode::jump;
        spec.effects = IREffect::control_flow;
        if (const auto* relative = std::get_if<X86ScalarRelativeOperand>(&instruction_.operands[0]))
        {
            spec.attributes = IRControlFlowAttributes{relative->target_address, false, 0};
        }
        else
        {
            auto target = read_operand(instruction_.operands[0], 64U);
            if (!target) return std::unexpected(target.error());
            const auto* value = module_.find_value(*target);
            const auto* type = value != nullptr ? module_.find_type(value->type) : nullptr;
            if (type == nullptr || type->bit_width != 64U)
                return std::unexpected(make_error(IRErrorCode::invalid_type, "Indirect JMP target must be 64 bits."));
            auto pointer = pointer_type();
            if (!pointer) return std::unexpected(pointer.error());
            auto cast = append_pointer_cast(*target);
            if (!cast) return std::unexpected(cast.error());
            spec.operands = {*cast};
            spec.attributes = IRControlFlowAttributes{std::nullopt, true, 0};
        }
        spec.provenance = provenance(spec.operands);
        auto built = module_.append_operation(std::move(spec));
        if (!built) return std::unexpected(built.error());
        operations_.push_back(built->operation);
        return {};
    }

    [[nodiscard]] IRResult<void> lift_return()
    {
        auto count = require_operand_count(0U);
        if (!count) return count;
        if (!instruction_.operands.empty())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "RET stack adjustment is carried in stack_adjustment_bytes, not an explicit operand."));
        }
        auto target = append_pop_value(64U);
        if (!target) return std::unexpected(target.error());
        auto rsp = read_register(X86Gpr::rsp);
        if (!rsp) return std::unexpected(rsp.error());
        const auto adjustment = std::uint64_t{8} + instruction_.stack_adjustment_bytes;
        auto amount = constant(64U, adjustment);
        if (!amount) return std::unexpected(amount.error());
        auto new_rsp = append_binary(IROpcode::add, *rsp, *amount);
        if (!new_rsp) return std::unexpected(new_rsp.error());
        auto stack_written = write_register(X86Gpr::rsp, *new_rsp);
        if (!stack_written) return stack_written;
        auto pointer = pointer_type();
        if (!pointer) return std::unexpected(pointer.error());
        auto cast = append_pointer_cast(*target);
        if (!cast) return std::unexpected(cast.error());
        IROperationSpec ret;
        ret.opcode = IROpcode::return_from_function;
        ret.operands = {*cast};
        ret.effects = IREffect::control_flow;
        ret.attributes = IRControlFlowAttributes{std::nullopt, false, instruction_.stack_adjustment_bytes};
        ret.provenance = provenance(std::span<const IRValueId>(&*cast, 1));
        auto built = module_.append_operation(std::move(ret));
        if (!built) return std::unexpected(built.error());
        operations_.push_back(built->operation);
        result_value_ = *cast;
        return {};
    }

    IRModule& module_;
    const X86ScalarInstruction& instruction_;
    X86ScalarLiftContext& context_;
    std::vector<IROperationId> operations_;
    std::optional<IRValueId> result_value_;
    IRSemanticStatus semantic_status_ = IRSemanticStatus::exact;
};

} // namespace

IRResult<IRValueId> create_memory_state_input(IRModule& module, std::string debug_name)
{
    auto type = module.intern_type(IRTypeSpec::memory_state());
    if (!type)
    {
        return std::unexpected(type.error());
    }
    return module.add_input_value(*type, std::move(debug_name));
}

IRResult<X86ScalarLiftResult> X86ScalarInstructionLifter::lift(
    IRModule& module,
    const X86ScalarInstruction& instruction,
    X86ScalarLiftContext& context) const
{
    const auto checkpoint = module.checkpoint();
    const auto original_memory_state = context.memory_state;
    LiftBuilder builder(module, instruction, context);
    auto result = builder.run();
    if (!result)
    {
        auto rollback = module.rollback(checkpoint);
        context.memory_state = original_memory_state;
        if (!rollback)
        {
            return std::unexpected(rollback.error());
        }
        return std::unexpected(result.error());
    }
    return result;
}

std::string_view to_string(X86ScalarOpcode opcode) noexcept
{
    switch (opcode)
    {
    case X86ScalarOpcode::nop: return "nop";
    case X86ScalarOpcode::mov: return "mov";
    case X86ScalarOpcode::movzx: return "movzx";
    case X86ScalarOpcode::movsx: return "movsx";
    case X86ScalarOpcode::movsxd: return "movsxd";
    case X86ScalarOpcode::lea: return "lea";
    case X86ScalarOpcode::add: return "add";
    case X86ScalarOpcode::adc: return "adc";
    case X86ScalarOpcode::sub: return "sub";
    case X86ScalarOpcode::sbb: return "sbb";
    case X86ScalarOpcode::cmp: return "cmp";
    case X86ScalarOpcode::test: return "test";
    case X86ScalarOpcode::bit_and: return "and";
    case X86ScalarOpcode::bit_or: return "or";
    case X86ScalarOpcode::bit_xor: return "xor";
    case X86ScalarOpcode::increment: return "inc";
    case X86ScalarOpcode::decrement: return "dec";
    case X86ScalarOpcode::negate: return "neg";
    case X86ScalarOpcode::bit_not: return "not";
    case X86ScalarOpcode::exchange: return "xchg";
    case X86ScalarOpcode::multiply_unsigned: return "mul";
    case X86ScalarOpcode::multiply_signed: return "imul";
    case X86ScalarOpcode::divide_unsigned: return "div";
    case X86ScalarOpcode::divide_signed: return "idiv";
    case X86ScalarOpcode::shift_left: return "shl";
    case X86ScalarOpcode::shift_right_logical: return "shr";
    case X86ScalarOpcode::shift_right_arithmetic: return "sar";
    case X86ScalarOpcode::rotate_left: return "rol";
    case X86ScalarOpcode::rotate_right: return "ror";
    case X86ScalarOpcode::rotate_carry_left: return "rcl";
    case X86ScalarOpcode::rotate_carry_right: return "rcr";
    case X86ScalarOpcode::double_shift_left: return "shld";
    case X86ScalarOpcode::double_shift_right: return "shrd";
    case X86ScalarOpcode::bit_test: return "bt";
    case X86ScalarOpcode::bit_test_set: return "bts";
    case X86ScalarOpcode::bit_test_reset: return "btr";
    case X86ScalarOpcode::bit_test_complement: return "btc";
    case X86ScalarOpcode::bit_scan_forward: return "bsf";
    case X86ScalarOpcode::bit_scan_reverse: return "bsr";
    case X86ScalarOpcode::count_leading_zeros: return "lzcnt";
    case X86ScalarOpcode::count_trailing_zeros: return "tzcnt";
    case X86ScalarOpcode::population_count: return "popcnt";
    case X86ScalarOpcode::byte_swap: return "bswap";
    case X86ScalarOpcode::add_with_carry_flag: return "adcx";
    case X86ScalarOpcode::add_with_overflow_flag: return "adox";
    case X86ScalarOpcode::bit_and_not: return "andn";
    case X86ScalarOpcode::bit_field_extract: return "bextr";
    case X86ScalarOpcode::bit_low_set_isolate: return "blsi";
    case X86ScalarOpcode::bit_low_set_mask: return "blsmsk";
    case X86ScalarOpcode::bit_low_set_reset: return "blsr";
    case X86ScalarOpcode::bit_zero_high: return "bzhi";
    case X86ScalarOpcode::parallel_bit_deposit: return "pdep";
    case X86ScalarOpcode::parallel_bit_extract: return "pext";
    case X86ScalarOpcode::multiply_unsigned_double: return "mulx";
    case X86ScalarOpcode::rotate_right_no_flags: return "rorx";
    case X86ScalarOpcode::shift_left_no_flags: return "shlx";
    case X86ScalarOpcode::shift_right_logical_no_flags: return "shrx";
    case X86ScalarOpcode::shift_right_arithmetic_no_flags: return "sarx";
    case X86ScalarOpcode::xadd: return "xadd";
    case X86ScalarOpcode::compare_exchange: return "cmpxchg";
    case X86ScalarOpcode::conditional_move: return "cmovcc";
    case X86ScalarOpcode::set_condition: return "setcc";
    case X86ScalarOpcode::push: return "push";
    case X86ScalarOpcode::pop: return "pop";
    case X86ScalarOpcode::call: return "call";
    case X86ScalarOpcode::jump: return "jmp";
    case X86ScalarOpcode::conditional_jump: return "jcc";
    case X86ScalarOpcode::ret: return "ret";
    case X86ScalarOpcode::unknown: return "unknown";
    }
    return "invalid_scalar_opcode";
}

std::string_view to_string(X86ConditionCode condition) noexcept
{
    switch (condition)
    {
    case X86ConditionCode::overflow: return "o";
    case X86ConditionCode::not_overflow: return "no";
    case X86ConditionCode::below: return "b";
    case X86ConditionCode::above_or_equal: return "ae";
    case X86ConditionCode::equal: return "e";
    case X86ConditionCode::not_equal: return "ne";
    case X86ConditionCode::below_or_equal: return "be";
    case X86ConditionCode::above: return "a";
    case X86ConditionCode::sign: return "s";
    case X86ConditionCode::not_sign: return "ns";
    case X86ConditionCode::parity: return "p";
    case X86ConditionCode::not_parity: return "np";
    case X86ConditionCode::less: return "l";
    case X86ConditionCode::greater_or_equal: return "ge";
    case X86ConditionCode::less_or_equal: return "le";
    case X86ConditionCode::greater: return "g";
    }
    return "invalid_condition";
}

} // namespace e3fc::ir::x86_64
