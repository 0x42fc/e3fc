#include "e3fc/ir/ir.hpp"
#include "e3fc/ir/ir_opcode_schema.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace e3fc::ir
{

namespace
{

[[nodiscard]] std::uint32_t floating_format_width(FloatingPointFormat format) noexcept
{
    switch (format)
    {
    case FloatingPointFormat::ieee_binary16:
    case FloatingPointFormat::bfloat16:
        return 16;
    case FloatingPointFormat::ieee_binary32:
        return 32;
    case FloatingPointFormat::ieee_binary64:
        return 64;
    case FloatingPointFormat::x87_extended80:
        return 80;
    case FloatingPointFormat::ieee_binary128:
        return 128;
    case FloatingPointFormat::none:
    case FloatingPointFormat::custom:
        return 0;
    }
    return 0;
}

[[nodiscard]] IRError error(IRErrorCode code, std::string message)
{
    return IRError{code, std::move(message)};
}

[[nodiscard]] bool is_valid_signedness(IntegerSignedness value) noexcept
{
    switch (value)
    {
    case IntegerSignedness::signless:
    case IntegerSignedness::signed_integer:
    case IntegerSignedness::unsigned_integer:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_floating_format(FloatingPointFormat value) noexcept
{
    switch (value)
    {
    case FloatingPointFormat::none:
    case FloatingPointFormat::ieee_binary16:
    case FloatingPointFormat::bfloat16:
    case FloatingPointFormat::ieee_binary32:
    case FloatingPointFormat::ieee_binary64:
    case FloatingPointFormat::x87_extended80:
    case FloatingPointFormat::ieee_binary128:
    case FloatingPointFormat::custom:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_opcode(IROpcode opcode) noexcept
{
    switch (opcode)
    {
    case IROpcode::nop:
    case IROpcode::copy:
    case IROpcode::add:
    case IROpcode::subtract:
    case IROpcode::multiply:
    case IROpcode::unsigned_divide:
    case IROpcode::signed_divide:
    case IROpcode::unsigned_remainder:
    case IROpcode::signed_remainder:
    case IROpcode::bit_and:
    case IROpcode::bit_or:
    case IROpcode::bit_xor:
    case IROpcode::bit_not:
    case IROpcode::negate:
    case IROpcode::shift_left:
    case IROpcode::logical_shift_right:
    case IROpcode::arithmetic_shift_right:
    case IROpcode::rotate_left:
    case IROpcode::rotate_right:
    case IROpcode::rotate_carry_left:
    case IROpcode::rotate_carry_right:
    case IROpcode::population_count:
    case IROpcode::count_leading_zeros:
    case IROpcode::count_trailing_zeros:
    case IROpcode::bit_and_not:
    case IROpcode::bit_field_extract:
    case IROpcode::zero_high_bits:
    case IROpcode::parallel_bit_deposit:
    case IROpcode::parallel_bit_extract:
    case IROpcode::byte_swap:
    case IROpcode::concat:
    case IROpcode::equal:
    case IROpcode::not_equal:
    case IROpcode::unsigned_less_than:
    case IROpcode::unsigned_less_equal:
    case IROpcode::signed_less_than:
    case IROpcode::signed_less_equal:
    case IROpcode::floating_add:
    case IROpcode::floating_subtract:
    case IROpcode::floating_multiply:
    case IROpcode::floating_divide:
    case IROpcode::zero_extend:
    case IROpcode::sign_extend:
    case IROpcode::truncate:
    case IROpcode::bitcast:
    case IROpcode::select:
    case IROpcode::extract_bits:
    case IROpcode::insert_bits:
    case IROpcode::load:
    case IROpcode::store:
    case IROpcode::conditional_store:
    case IROpcode::atomic_rmw:
    case IROpcode::read_state:
    case IROpcode::write_state:
    case IROpcode::call:
    case IROpcode::jump:
    case IROpcode::conditional_branch:
    case IROpcode::return_from_function:
    case IROpcode::phi:
    case IROpcode::intrinsic:
    case IROpcode::unknown_effect:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_semantic_status(IRSemanticStatus status) noexcept
{
    switch (status)
    {
    case IRSemanticStatus::exact:
    case IRSemanticStatus::conservative:
    case IRSemanticStatus::unknown:
    case IRSemanticStatus::architecturally_undefined:
    case IRSemanticStatus::environment_dependent:
        return true;
    }
    return false;
}




} // namespace

IRResult<BitVectorLiteral> BitVectorLiteral::from_u64(
    std::uint32_t width,
    std::uint64_t value)
{
    if (width == 0 || width > maximum_ir_bit_width)
    {
        return std::unexpected(error(
            IRErrorCode::invalid_constant,
            "Bit-vector literal width is outside the supported range."));
    }

    const auto word_count = (static_cast<std::size_t>(width) + 63U) / 64U;
    BitVectorLiteral literal;
    literal.bit_width = width;
    literal.words.assign(word_count, 0);
    literal.words.front() = value;

    if (width < 64)
    {
        const auto mask = (std::uint64_t{1} << width) - 1U;
        literal.words.front() &= mask;
    }

    return literal;
}

bool BitVectorLiteral::has_canonical_storage() const noexcept
{
    if (bit_width == 0 || bit_width > maximum_ir_bit_width)
    {
        return false;
    }

    const auto expected_words = (static_cast<std::size_t>(bit_width) + 63U) / 64U;
    if (words.size() != expected_words)
    {
        return false;
    }

    const auto used_bits_in_last_word = bit_width % 64U;
    if (used_bits_in_last_word == 0)
    {
        return true;
    }

    const auto allowed_mask = (std::uint64_t{1} << used_bits_in_last_word) - 1U;
    return (words.back() & ~allowed_mask) == 0;
}

std::string_view to_string(IRTypeKind kind) noexcept
{
    switch (kind)
    {
    case IRTypeKind::void_type:       return "void";
    case IRTypeKind::bit_vector:      return "bit_vector";
    case IRTypeKind::floating_point:  return "floating_point";
    case IRTypeKind::pointer:         return "pointer";
    case IRTypeKind::vector:          return "vector";
    case IRTypeKind::mask:            return "mask";
    case IRTypeKind::memory_state:    return "memory_state";
    }
    return "invalid_type_kind";
}

std::string_view to_string(IRErrorCode code) noexcept
{
    switch (code)
    {
    case IRErrorCode::invalid_argument:        return "invalid_argument";
    case IRErrorCode::invalid_type:            return "invalid_type";
    case IRErrorCode::invalid_value:           return "invalid_value";
    case IRErrorCode::invalid_operation:       return "invalid_operation";
    case IRErrorCode::invalid_provenance:      return "invalid_provenance";
    case IRErrorCode::invalid_constant:        return "invalid_constant";
    case IRErrorCode::id_space_exhausted:       return "id_space_exhausted";
    case IRErrorCode::duplicate_definition:    return "duplicate_definition";
    case IRErrorCode::unsupported_operation:   return "unsupported_operation";
    }
    return "unknown_error";
}

IRModule::IRModule(IRModuleMetadata metadata) : metadata_(std::move(metadata)) {}

IRModuleCheckpoint IRModule::checkpoint() const noexcept
{
    return IRModuleCheckpoint{
        this, types_.size(), source_instructions_.size(), values_.size(), operations_.size()};
}

IRResult<void> IRModule::rollback(const IRModuleCheckpoint& checkpoint_value)
{
    if (checkpoint_value.owner != this ||
        checkpoint_value.type_count > types_.size() ||
        checkpoint_value.source_instruction_count > source_instructions_.size() ||
        checkpoint_value.value_count > values_.size() ||
        checkpoint_value.operation_count > operations_.size())
    {
        return std::unexpected(error(
            IRErrorCode::invalid_argument,
            "IR rollback checkpoint is not a retained prefix of this module."));
    }

    operations_.resize(checkpoint_value.operation_count);
    values_.resize(checkpoint_value.value_count);
    source_instructions_.resize(checkpoint_value.source_instruction_count);
    types_.resize(checkpoint_value.type_count);
    return {};
}

const IRModuleMetadata& IRModule::metadata() const noexcept { return metadata_; }
const std::vector<IRType>& IRModule::types() const noexcept { return types_; }
const std::vector<IRSourceInstruction>& IRModule::source_instructions() const noexcept
{
    return source_instructions_;
}
const std::vector<IRValue>& IRModule::values() const noexcept { return values_; }
const std::vector<IROperation>& IRModule::operations() const noexcept { return operations_; }

const IRType* IRModule::find_type(IRTypeId id) const noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > types_.size())
    {
        return nullptr;
    }
    return &types_[static_cast<std::size_t>(id.value() - 1U)];
}

const IRSourceInstruction* IRModule::find_source_instruction(
    IRSourceInstructionId id) const noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > source_instructions_.size())
    {
        return nullptr;
    }
    return &source_instructions_[static_cast<std::size_t>(id.value() - 1U)];
}

const IRValue* IRModule::find_value(IRValueId id) const noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > values_.size())
    {
        return nullptr;
    }
    return &values_[static_cast<std::size_t>(id.value() - 1U)];
}

const IROperation* IRModule::find_operation(IROperationId id) const noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > operations_.size())
    {
        return nullptr;
    }
    return &operations_[static_cast<std::size_t>(id.value() - 1U)];
}

IRResult<IRTypeId> IRModule::intern_type(const IRTypeSpec& spec)
{
    if (!is_valid_signedness(spec.signedness) || !is_valid_floating_format(spec.floating_format))
    {
        return std::unexpected(error(IRErrorCode::invalid_type, "Type specification contains an invalid enum value."));
    }

    IRType type;
    type.kind = spec.kind;
    type.signedness = spec.signedness;
    type.floating_format = spec.floating_format;
    type.element_type = spec.element_type;
    type.element_count = spec.element_count;
    type.address_space = spec.address_space;

    switch (spec.kind)
    {
    case IRTypeKind::void_type:
    case IRTypeKind::memory_state:
        if (spec.bit_width != 0 || spec.signedness != IntegerSignedness::signless ||
            spec.floating_format != FloatingPointFormat::none ||
            spec.element_type.valid() || spec.element_count != 0 || spec.address_space != 0)
        {
            return std::unexpected(error(
                IRErrorCode::invalid_type,
                "Void and memory-state types cannot carry width or element metadata."));
        }
        break;

    case IRTypeKind::bit_vector:
    case IRTypeKind::mask:
    case IRTypeKind::pointer:
        if (spec.bit_width == 0 || spec.bit_width > maximum_ir_bit_width ||
            spec.floating_format != FloatingPointFormat::none ||
            spec.element_type.valid() || spec.element_count != 0 ||
            (spec.kind != IRTypeKind::pointer && spec.address_space != 0))
        {
            return std::unexpected(error(
                IRErrorCode::invalid_type,
                "Scalar type has an invalid width or incompatible metadata."));
        }
        if (spec.kind != IRTypeKind::bit_vector &&
            spec.signedness != IntegerSignedness::signless)
        {
            return std::unexpected(error(
                IRErrorCode::invalid_type,
                "Only bit-vector types may carry integer signedness."));
        }
        type.bit_width = spec.bit_width;
        break;

    case IRTypeKind::floating_point:
    {
        if (spec.signedness != IntegerSignedness::signless ||
            spec.element_type.valid() || spec.element_count != 0 || spec.address_space != 0)
        {
            return std::unexpected(error(
                IRErrorCode::invalid_type,
                "Floating-point types cannot carry integer, vector, or address-space metadata."));
        }
        const auto format_width = floating_format_width(spec.floating_format);
        if (spec.floating_format == FloatingPointFormat::none ||
            (spec.floating_format == FloatingPointFormat::custom
                 ? (spec.bit_width == 0 || spec.bit_width > maximum_ir_bit_width)
                 : (spec.bit_width != 0 && spec.bit_width != format_width)))
        {
            return std::unexpected(error(
                IRErrorCode::invalid_type,
                "Floating-point format and width are inconsistent."));
        }
        type.bit_width = spec.floating_format == FloatingPointFormat::custom
            ? spec.bit_width
            : format_width;
        break;
    }

    case IRTypeKind::vector:
    {
        if (spec.bit_width != 0 || spec.signedness != IntegerSignedness::signless ||
            spec.floating_format != FloatingPointFormat::none || spec.address_space != 0 ||
            !spec.element_type.valid() || spec.element_count == 0)
        {
            return std::unexpected(error(
                IRErrorCode::invalid_type,
                "Vector type requires an element type and non-zero element count only."));
        }
        const auto* element = find_type(spec.element_type);
        if (element == nullptr || element->kind == IRTypeKind::void_type ||
            element->kind == IRTypeKind::memory_state || element->bit_width == 0)
        {
            return std::unexpected(error(
                IRErrorCode::invalid_type,
                "Vector element type must be an existing fixed-width value type."));
        }
        const auto total_width = static_cast<std::uint64_t>(element->bit_width) *
                                 static_cast<std::uint64_t>(spec.element_count);
        if (total_width > maximum_ir_bit_width)
        {
            return std::unexpected(error(
                IRErrorCode::invalid_type,
                "Vector total width exceeds the configured IR type limit."));
        }
        type.bit_width = static_cast<std::uint32_t>(total_width);
        break;
    }
    default:
        return std::unexpected(error(IRErrorCode::invalid_type, "Unknown IR type kind."));
    }

    for (const auto& existing : types_)
    {
        if (existing.kind == type.kind && existing.bit_width == type.bit_width &&
            existing.signedness == type.signedness &&
            existing.floating_format == type.floating_format &&
            existing.element_type == type.element_type &&
            existing.element_count == type.element_count &&
            existing.address_space == type.address_space)
        {
            return existing.id;
        }
    }

    if (types_.size() >= std::numeric_limits<std::uint32_t>::max())
    {
        return std::unexpected(error(IRErrorCode::id_space_exhausted, "IR type ID space exhausted."));
    }

    type.id = IRTypeId(static_cast<std::uint32_t>(types_.size() + 1U));
    types_.push_back(type);
    return type.id;
}

IRResult<IRSourceInstructionId> IRModule::add_source_instruction(
    std::uint64_t virtual_address,
    std::span<const std::uint8_t> bytes,
    std::optional<std::uint64_t> decoder_instruction_id,
    std::string section_name)
{
    // This milestone targets x86-64. An empty or >15-byte source record cannot
    // identify a valid x86 instruction and should not enter the provenance table.
    if (bytes.empty() || bytes.size() > 15U)
    {
        return std::unexpected(error(
            IRErrorCode::invalid_argument,
            "An x86-64 source instruction must contain between 1 and 15 bytes."));
    }
    auto id_result = allocate_source_instruction_id();
    if (!id_result)
    {
        return std::unexpected(id_result.error());
    }

    IRSourceInstruction instruction;
    instruction.id = *id_result;
    instruction.virtual_address = virtual_address;
    instruction.bytes.assign(bytes.begin(), bytes.end());
    instruction.decoder_instruction_id = decoder_instruction_id;
    instruction.section_name = std::move(section_name);
    source_instructions_.push_back(std::move(instruction));
    return *id_result;
}

IRResult<IRValueId> IRModule::add_input_value(
    IRTypeId type,
    std::string debug_name,
    IRProvenance provenance)
{
    const auto* value_type = find_type(type);
    if (value_type == nullptr || value_type->kind == IRTypeKind::void_type)
    {
        return std::unexpected(error(IRErrorCode::invalid_type, "Input value references an invalid type."));
    }
    auto provenance_result = validate_provenance(provenance);
    if (!provenance_result)
    {
        return std::unexpected(provenance_result.error());
    }
    auto id_result = allocate_value_id();
    if (!id_result)
    {
        return std::unexpected(id_result.error());
    }

    IRValue value;
    value.id = *id_result;
    value.type = type;
    value.kind = IRValueKind::input;
    value.debug_name = std::move(debug_name);
    value.provenance = std::move(provenance);
    values_.push_back(std::move(value));
    return *id_result;
}

IRResult<IRValueId> IRModule::add_constant_value(
    IRTypeId type,
    BitVectorLiteral literal,
    std::string debug_name,
    IRProvenance provenance)
{
    const auto* ir_type = find_type(type);
    if (ir_type == nullptr || ir_type->bit_width == 0 || ir_type->kind == IRTypeKind::memory_state ||
        ir_type->kind == IRTypeKind::void_type)
    {
        return std::unexpected(error(
            IRErrorCode::invalid_type,
            "A bit-pattern constant requires a fixed-width value type."));
    }
    if (!literal.has_canonical_storage() || literal.bit_width != ir_type->bit_width)
    {
        return std::unexpected(error(
            IRErrorCode::invalid_constant,
            "Constant storage must be canonical and exactly match its IR type width."));
    }
    auto provenance_result = validate_provenance(provenance);
    if (!provenance_result)
    {
        return std::unexpected(provenance_result.error());
    }
    auto id_result = allocate_value_id();
    if (!id_result)
    {
        return std::unexpected(id_result.error());
    }

    IRValue value;
    value.id = *id_result;
    value.type = type;
    value.kind = IRValueKind::constant;
    value.constant = std::move(literal);
    value.debug_name = std::move(debug_name);
    value.provenance = std::move(provenance);
    values_.push_back(std::move(value));
    return *id_result;
}

IRResult<IRValueId> IRModule::add_unknown_value(
    IRTypeId type,
    std::string reason,
    std::string debug_name,
    IRProvenance provenance)
{
    const auto* value_type = find_type(type);
    if (value_type == nullptr || value_type->kind == IRTypeKind::void_type)
    {
        return std::unexpected(error(IRErrorCode::invalid_type, "Unknown value references an invalid type."));
    }
    if (reason.empty())
    {
        return std::unexpected(error(IRErrorCode::invalid_argument, "Unknown value requires an explicit reason."));
    }
    auto provenance_result = validate_provenance(provenance);
    if (!provenance_result)
    {
        return std::unexpected(provenance_result.error());
    }
    auto id_result = allocate_value_id();
    if (!id_result)
    {
        return std::unexpected(id_result.error());
    }

    IRValue value;
    value.id = *id_result;
    value.type = type;
    value.kind = IRValueKind::unknown;
    value.debug_name = std::move(debug_name);
    value.unknown_reason = std::move(reason);
    value.provenance = std::move(provenance);
    values_.push_back(std::move(value));
    return *id_result;
}

IRResult<IROperationBuildResult> IRModule::append_operation(IROperationSpec spec)
{
    if (!is_valid_opcode(spec.opcode) || !is_valid_semantic_status(spec.semantic_status))
    {
        return std::unexpected(error(IRErrorCode::invalid_operation, "Operation contains an invalid opcode or semantic status."));
    }
    constexpr std::uint16_t known_effect_mask = 0x01FFU;
    if ((spec.effects.bits() & static_cast<std::uint16_t>(~known_effect_mask)) != 0)
    {
        return std::unexpected(error(IRErrorCode::invalid_operation, "Operation contains unknown effect bits."));
    }
    const auto shape = ir_opcode_schema(spec.opcode);
    if (spec.operands.size() < shape.minimum_operands ||
        spec.operands.size() > shape.maximum_operands)
    {
        return std::unexpected(error(
            IRErrorCode::invalid_operation,
            "Operation operand count does not match its opcode shape."));
    }

    const bool has_result_type = spec.result_type.has_value();
    if (!shape.additional_results_allowed && !spec.additional_result_types.empty())
    {
        return std::unexpected(error(
            IRErrorCode::invalid_operation,
            "This opcode does not permit additional operation results."));
    }
    if ((shape.result_policy == IROperationResultPolicy::required && !has_result_type) ||
        (shape.result_policy == IROperationResultPolicy::forbidden && has_result_type))
    {
        return std::unexpected(error(
            IRErrorCode::invalid_operation,
            "Operation result presence does not match its opcode shape."));
    }
    if (has_result_type)
    {
        const auto* result_type = find_type(*spec.result_type);
        if (result_type == nullptr || result_type->kind == IRTypeKind::void_type)
        {
            return std::unexpected(error(IRErrorCode::invalid_type, "Operation result references an invalid type."));
        }
    }
    for (const auto result_type_id : spec.additional_result_types)
    {
        const auto* result_type = find_type(result_type_id);
        if (result_type == nullptr || result_type->kind == IRTypeKind::void_type)
        {
            return std::unexpected(error(IRErrorCode::invalid_type,
                "Additional operation result references an invalid type."));
        }
    }
    for (const auto operand : spec.operands)
    {
        if (find_value(operand) == nullptr)
        {
            return std::unexpected(error(IRErrorCode::invalid_value, "Operation references an unknown operand value."));
        }
    }
    auto provenance_result = validate_provenance(spec.provenance);
    if (!provenance_result)
    {
        return std::unexpected(provenance_result.error());
    }

    auto operation_id_result = allocate_operation_id();
    if (!operation_id_result)
    {
        return std::unexpected(operation_id_result.error());
    }

    // Reserve both vectors before mutating either one. This keeps the module
    // structurally consistent if an allocation fails during append.
    const std::size_t result_count = (has_result_type ? 1U : 0U) + spec.additional_result_types.size();
    if (result_count > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - values_.size())
    {
        return std::unexpected(error(IRErrorCode::id_space_exhausted,
            "IR value ID space exhausted by multi-result operation."));
    }
    operations_.reserve(operations_.size() + 1U);
    values_.reserve(values_.size() + result_count);

    std::optional<IRValueId> result_id;
    std::vector<IRValueId> additional_result_ids;
    additional_result_ids.reserve(spec.additional_result_types.size());
    const auto append_result_value = [&](IRTypeId type_id, std::string debug_name) -> IRValueId
    {
        const auto next_id = IRValueId(static_cast<std::uint32_t>(values_.size() + 1U));
        IRValue result_value;
        result_value.id = next_id;
        result_value.type = type_id;
        result_value.kind = IRValueKind::operation_result;
        result_value.defining_operation = *operation_id_result;
        result_value.debug_name = std::move(debug_name);
        result_value.provenance = spec.provenance;
        values_.push_back(std::move(result_value));
        return next_id;
    };
    if (has_result_type)
    {
        result_id = append_result_value(*spec.result_type, std::move(spec.result_debug_name));
    }
    for (const auto type_id : spec.additional_result_types)
    {
        additional_result_ids.push_back(append_result_value(type_id, {}));
    }

    IROperation operation;
    operation.id = *operation_id_result;
    operation.opcode = spec.opcode;
    operation.operands = std::move(spec.operands);
    operation.result = result_id;
    operation.additional_results = additional_result_ids;
    operation.effects = spec.effects;
    operation.semantic_status = spec.semantic_status;
    operation.attributes = std::move(spec.attributes);
    operation.provenance = std::move(spec.provenance);
    operations_.push_back(std::move(operation));

    return IROperationBuildResult{*operation_id_result, result_id, std::move(additional_result_ids)};
}

IRResult<void> IRModule::set_phi_inputs(
    IROperationId phi_operation,
    std::span<const IRValueId> incoming_values)
{
    if (!phi_operation.valid() || static_cast<std::size_t>(phi_operation.value()) > operations_.size())
    {
        return std::unexpected(error(IRErrorCode::invalid_operation,
                                     "Phi input binding references an unknown operation."));
    }
    auto& operation = operations_[static_cast<std::size_t>(phi_operation.value() - 1U)];
    if (operation.opcode != IROpcode::phi)
    {
        return std::unexpected(error(IRErrorCode::invalid_operation,
                                     "Phi input binding requires an existing phi operation."));
    }
    for (const auto value_id : incoming_values)
    {
        if (find_value(value_id) == nullptr)
        {
            return std::unexpected(error(IRErrorCode::invalid_value,
                                         "Phi input references an unknown value."));
        }
    }
    if (incoming_values.empty())
    {
        return std::unexpected(error(IRErrorCode::invalid_operation,
                                     "A completed phi operation must have at least one incoming value."));
    }
    if (const auto* attributes = std::get_if<IRPhiAttributes>(&operation.attributes))
    {
        if (attributes->predecessor_block_ids.size() != incoming_values.size())
        {
            return std::unexpected(error(IRErrorCode::invalid_operation,
                "Phi predecessor metadata must have one entry per incoming value."));
        }
    }
    std::vector<IRValueId> replacement(incoming_values.begin(), incoming_values.end());
    operation.operands.swap(replacement);
    return {};
}

IRResult<void> IRModule::replace_operation_operand(
    IROperationId operation_id,
    std::size_t operand_index,
    IRValueId replacement)
{
    auto* operation = operation_id.valid() &&
        static_cast<std::size_t>(operation_id.value()) <= operations_.size()
        ? &operations_[static_cast<std::size_t>(operation_id.value() - 1U)] : nullptr;
    if (operation == nullptr || operand_index >= operation->operands.size())
    {
        return std::unexpected(error(IRErrorCode::invalid_operation,
            "Operand replacement references an unknown operation or operand index."));
    }
    const auto* old_value = find_value(operation->operands[operand_index]);
    const auto* new_value = find_value(replacement);
    if (old_value == nullptr || new_value == nullptr || old_value->type != new_value->type)
    {
        return std::unexpected(error(IRErrorCode::invalid_type,
            "Replacement operand must have the exact original IR type."));
    }
    operation->operands[operand_index] = replacement;
    return {};
}

IRResult<void> IRModule::rewrite_state_read_as_copy(
    IROperationId read_operation,
    IRValueId reaching_definition)
{
    auto* operation = read_operation.valid() &&
        static_cast<std::size_t>(read_operation.value()) <= operations_.size()
        ? &operations_[static_cast<std::size_t>(read_operation.value() - 1U)] : nullptr;
    if (operation == nullptr || operation->opcode != IROpcode::read_state ||
        !operation->result.has_value())
    {
        return std::unexpected(error(IRErrorCode::invalid_operation,
            "SSA state-read rewrite requires a result-producing read_state operation."));
    }
    const auto* result_value = find_value(*operation->result);
    const auto* source_value = find_value(reaching_definition);
    if (result_value == nullptr || source_value == nullptr || result_value->type != source_value->type)
    {
        return std::unexpected(error(IRErrorCode::invalid_type,
            "SSA state-read replacement must match the original result type."));
    }
    operation->opcode = IROpcode::copy;
    operation->operands = {reaching_definition};
    operation->effects = IREffectSet{};
    operation->semantic_status = IRSemanticStatus::exact;
    operation->attributes = std::monostate{};
    operation->provenance.transformation = IRTransformationOrigin{
        "ssa-construction", "1", "rewrite-state-read", IRVerificationStatus::verified_by_rule};
    return {};
}

IRResult<void> IRModule::validate_provenance(const IRProvenance& provenance) const
{
    for (const auto source_id : provenance.source_instructions)
    {
        if (find_source_instruction(source_id) == nullptr)
        {
            return std::unexpected(error(
                IRErrorCode::invalid_provenance,
                "Provenance references an unknown source instruction."));
        }
    }
    for (const auto parent_id : provenance.parent_operations)
    {
        if (find_operation(parent_id) == nullptr)
        {
            return std::unexpected(error(
                IRErrorCode::invalid_provenance,
                "Provenance references an unknown parent operation."));
        }
    }
    return {};
}

IRResult<IRValueId> IRModule::allocate_value_id() const
{
    if (values_.size() >= std::numeric_limits<std::uint32_t>::max())
    {
        return std::unexpected(error(IRErrorCode::id_space_exhausted, "IR value ID space exhausted."));
    }
    return IRValueId(static_cast<std::uint32_t>(values_.size() + 1U));
}

IRResult<IROperationId> IRModule::allocate_operation_id() const
{
    if (operations_.size() >= std::numeric_limits<std::uint32_t>::max())
    {
        return std::unexpected(error(IRErrorCode::id_space_exhausted, "IR operation ID space exhausted."));
    }
    return IROperationId(static_cast<std::uint32_t>(operations_.size() + 1U));
}

IRResult<IRSourceInstructionId> IRModule::allocate_source_instruction_id() const
{
    if (source_instructions_.size() >= std::numeric_limits<std::uint32_t>::max())
    {
        return std::unexpected(error(
            IRErrorCode::id_space_exhausted,
            "IR source-instruction ID space exhausted."));
    }
    return IRSourceInstructionId(static_cast<std::uint32_t>(source_instructions_.size() + 1U));
}

std::string_view to_string(IROpcode opcode) noexcept
{
    switch (opcode)
    {
    case IROpcode::nop: return "nop";
    case IROpcode::copy: return "copy";
    case IROpcode::add: return "add";
    case IROpcode::subtract: return "subtract";
    case IROpcode::multiply: return "multiply";
    case IROpcode::unsigned_divide: return "unsigned_divide";
    case IROpcode::signed_divide: return "signed_divide";
    case IROpcode::unsigned_remainder: return "unsigned_remainder";
    case IROpcode::signed_remainder: return "signed_remainder";
    case IROpcode::bit_and: return "bit_and";
    case IROpcode::bit_or: return "bit_or";
    case IROpcode::bit_xor: return "bit_xor";
    case IROpcode::bit_not: return "bit_not";
    case IROpcode::negate: return "negate";
    case IROpcode::shift_left: return "shift_left";
    case IROpcode::logical_shift_right: return "logical_shift_right";
    case IROpcode::arithmetic_shift_right: return "arithmetic_shift_right";
    case IROpcode::rotate_left: return "rotate_left";
    case IROpcode::rotate_right: return "rotate_right";
    case IROpcode::rotate_carry_left: return "rotate_carry_left";
    case IROpcode::rotate_carry_right: return "rotate_carry_right";
    case IROpcode::population_count: return "population_count";
    case IROpcode::count_leading_zeros: return "count_leading_zeros";
    case IROpcode::count_trailing_zeros: return "count_trailing_zeros";
    case IROpcode::bit_and_not: return "bit_and_not";
    case IROpcode::bit_field_extract: return "bit_field_extract";
    case IROpcode::zero_high_bits: return "zero_high_bits";
    case IROpcode::parallel_bit_deposit: return "parallel_bit_deposit";
    case IROpcode::parallel_bit_extract: return "parallel_bit_extract";
    case IROpcode::byte_swap: return "byte_swap";
    case IROpcode::concat: return "concat";
    case IROpcode::equal: return "equal";
    case IROpcode::not_equal: return "not_equal";
    case IROpcode::unsigned_less_than: return "unsigned_less_than";
    case IROpcode::unsigned_less_equal: return "unsigned_less_equal";
    case IROpcode::signed_less_than: return "signed_less_than";
    case IROpcode::signed_less_equal: return "signed_less_equal";
    case IROpcode::floating_add: return "floating_add";
    case IROpcode::floating_subtract: return "floating_subtract";
    case IROpcode::floating_multiply: return "floating_multiply";
    case IROpcode::floating_divide: return "floating_divide";
    case IROpcode::zero_extend: return "zero_extend";
    case IROpcode::sign_extend: return "sign_extend";
    case IROpcode::truncate: return "truncate";
    case IROpcode::bitcast: return "bitcast";
    case IROpcode::select: return "select";
    case IROpcode::extract_bits: return "extract_bits";
    case IROpcode::insert_bits: return "insert_bits";
    case IROpcode::load: return "load";
    case IROpcode::store: return "store";
    case IROpcode::conditional_store: return "conditional_store";
    case IROpcode::atomic_rmw: return "atomic_rmw";
    case IROpcode::read_state: return "read_state";
    case IROpcode::write_state: return "write_state";
    case IROpcode::call: return "call";
    case IROpcode::jump: return "jump";
    case IROpcode::conditional_branch: return "conditional_branch";
    case IROpcode::return_from_function: return "return";
    case IROpcode::phi: return "phi";
    case IROpcode::intrinsic: return "intrinsic";
    case IROpcode::unknown_effect: return "unknown_effect";
    }
    return "invalid_opcode";
}

std::string_view to_string(IRSemanticStatus status) noexcept
{
    switch (status)
    {
    case IRSemanticStatus::exact: return "exact";
    case IRSemanticStatus::conservative: return "conservative";
    case IRSemanticStatus::unknown: return "unknown";
    case IRSemanticStatus::architecturally_undefined: return "architecturally_undefined";
    case IRSemanticStatus::environment_dependent: return "environment_dependent";
    }
    return "invalid_semantic_status";
}

} // namespace e3fc::ir
