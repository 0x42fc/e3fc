#include "e3fc/ir/ir_verifier.hpp"
#include "e3fc/ir/ir_opcode_schema.hpp"

#include <algorithm>
#include <limits>
#include <string_view>

namespace e3fc::ir
{

namespace
{

[[nodiscard]] bool is_scalar_integer(const IRType& type) noexcept
{
    return type.kind == IRTypeKind::bit_vector || type.kind == IRTypeKind::mask;
}

[[nodiscard]] bool is_bit_vector_like(const IRType& type) noexcept
{
    return type.kind == IRTypeKind::bit_vector || type.kind == IRTypeKind::mask ||
           type.kind == IRTypeKind::pointer;
}

[[nodiscard]] bool same_bit_width(const IRType& left, const IRType& right) noexcept
{
    return left.bit_width == right.bit_width;
}

[[nodiscard]] bool is_power_of_two(std::uint32_t value) noexcept
{
    return value != 0 && (value & (value - 1U)) == 0;
}

[[nodiscard]] bool is_valid_memory_ordering(IRMemoryOrdering ordering) noexcept
{
    switch (ordering)
    {
    case IRMemoryOrdering::not_applicable:
    case IRMemoryOrdering::relaxed:
    case IRMemoryOrdering::acquire:
    case IRMemoryOrdering::release:
    case IRMemoryOrdering::acquire_release:
    case IRMemoryOrdering::sequentially_consistent:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_atomic_rmw_kind(IRAtomicRmwKind kind) noexcept
{
    switch (kind)
    {
    case IRAtomicRmwKind::exchange:
    case IRAtomicRmwKind::add:
    case IRAtomicRmwKind::add_with_carry:
    case IRAtomicRmwKind::subtract:
    case IRAtomicRmwKind::subtract_with_borrow:
    case IRAtomicRmwKind::bit_and:
    case IRAtomicRmwKind::bit_or:
    case IRAtomicRmwKind::bit_xor:
    case IRAtomicRmwKind::bit_not:
    case IRAtomicRmwKind::negate:
    case IRAtomicRmwKind::increment:
    case IRAtomicRmwKind::decrement:
    case IRAtomicRmwKind::compare_exchange:
    case IRAtomicRmwKind::bit_set:
    case IRAtomicRmwKind::bit_reset:
    case IRAtomicRmwKind::bit_complement:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_assumption_kind(IRAssumptionKind kind) noexcept
{
    switch (kind)
    {
    case IRAssumptionKind::abi:
    case IRAssumptionKind::cpu_feature:
    case IRAssumptionKind::operating_system:
    case IRAssumptionKind::environment:
    case IRAssumptionKind::user_supplied:
    case IRAssumptionKind::analysis:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_verification_status(IRVerificationStatus status) noexcept
{
    switch (status)
    {
    case IRVerificationStatus::not_checked:
    case IRVerificationStatus::verified_by_rule:
    case IRVerificationStatus::solver_proved:
    case IRVerificationStatus::solver_unknown:
    case IRVerificationStatus::verification_failed:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_byte_order(ByteOrder byte_order) noexcept
{
    switch (byte_order)
    {
    case ByteOrder::little_endian:
    case ByteOrder::big_endian:
        return true;
    }
    return false;
}

void add_error(
    IRVerificationReport& report,
    IRDiagnosticCode code,
    std::string message,
    std::optional<IRValueId> value = std::nullopt,
    std::optional<IROperationId> operation = std::nullopt)
{
    report.diagnostics.push_back(IRDiagnostic{
        IRDiagnosticSeverity::error,
        code,
        std::move(message),
        value,
        operation});
}


} // namespace

bool IRVerificationReport::has_errors() const noexcept
{
    return std::any_of(diagnostics.begin(), diagnostics.end(), [](const IRDiagnostic& diagnostic)
    {
        return diagnostic.severity == IRDiagnosticSeverity::error;
    });
}

bool IRVerificationReport::succeeded() const noexcept
{
    return !has_errors();
}

std::size_t IRVerificationReport::error_count() const noexcept
{
    return static_cast<std::size_t>(std::count_if(
        diagnostics.begin(), diagnostics.end(), [](const IRDiagnostic& diagnostic)
        {
            return diagnostic.severity == IRDiagnosticSeverity::error;
        }));
}

std::size_t IRVerificationReport::warning_count() const noexcept
{
    return static_cast<std::size_t>(std::count_if(
        diagnostics.begin(), diagnostics.end(), [](const IRDiagnostic& diagnostic)
        {
            return diagnostic.severity == IRDiagnosticSeverity::warning;
        }));
}

std::string_view to_string(IRDiagnosticCode code) noexcept
{
    switch (code)
    {
    case IRDiagnosticCode::invalid_id: return "invalid_id";
    case IRDiagnosticCode::invalid_type_reference: return "invalid_type_reference";
    case IRDiagnosticCode::malformed_type: return "malformed_type";
    case IRDiagnosticCode::malformed_constant: return "malformed_constant";
    case IRDiagnosticCode::malformed_value: return "malformed_value";
    case IRDiagnosticCode::malformed_operation: return "malformed_operation";
    case IRDiagnosticCode::operand_count_mismatch: return "operand_count_mismatch";
    case IRDiagnosticCode::operand_type_mismatch: return "operand_type_mismatch";
    case IRDiagnosticCode::result_type_mismatch: return "result_type_mismatch";
    case IRDiagnosticCode::invalid_effects: return "invalid_effects";
    case IRDiagnosticCode::invalid_semantic_status: return "invalid_semantic_status";
    case IRDiagnosticCode::invalid_provenance: return "invalid_provenance";
    case IRDiagnosticCode::invalid_attribute: return "invalid_attribute";
    }
    return "unknown_diagnostic";
}

IRVerificationReport IRVerifier::verify(const IRModule& module) const
{
    IRVerificationReport report;

    const auto& types = module.types();
    const auto& sources = module.source_instructions();
    const auto& values = module.values();
    const auto& operations = module.operations();

    if (!is_valid_byte_order(module.metadata().byte_order))
    {
        add_error(report, IRDiagnosticCode::invalid_provenance, "Module has an invalid byte-order enum.");
    }

    if (module.metadata().binary.has_value())
    {
        const auto& binary = *module.metadata().binary;
        const bool any_hash_field = !binary.hash_algorithm.empty() || !binary.digest_hex.empty();
        const bool complete_hash = !binary.hash_algorithm.empty() && !binary.digest_hex.empty();
        if (any_hash_field && !complete_hash)
        {
            add_error(
                report,
                IRDiagnosticCode::invalid_provenance,
                "Binary identity must provide both hash algorithm and digest, or neither.");
        }
    }

    // Type table IDs are dense, one-based and never recycled within a module.
    for (std::size_t index = 0; index < types.size(); ++index)
    {
        const auto& type = types[index];
        const auto expected_id = static_cast<std::uint64_t>(index) + 1U;
        if (type.id.value() != expected_id)
        {
            add_error(report, IRDiagnosticCode::invalid_id, "Type IDs are not dense and sequential.");
        }
        if (type.bit_width > maximum_ir_bit_width)
        {
            add_error(report, IRDiagnosticCode::malformed_type, "Type width exceeds the configured limit.");
        }
        if (type.kind == IRTypeKind::vector)
        {
            const auto* element = module.find_type(type.element_type);
            if (element == nullptr || type.element_count == 0 || element->bit_width == 0 ||
                static_cast<std::uint64_t>(element->bit_width) * type.element_count != type.bit_width)
            {
                add_error(report, IRDiagnosticCode::malformed_type, "Vector element metadata is inconsistent.");
            }
        }
        if ((type.kind == IRTypeKind::void_type || type.kind == IRTypeKind::memory_state) &&
            type.bit_width != 0)
        {
            add_error(report, IRDiagnosticCode::malformed_type, "Token and void types must have zero bit width.");
        }
        if (type.kind != IRTypeKind::vector && type.element_type.valid())
        {
            add_error(report, IRDiagnosticCode::malformed_type, "Non-vector type unexpectedly references an element type.");
        }
    }

    // Source instruction records are immutable provenance anchors.
    for (std::size_t index = 0; index < sources.size(); ++index)
    {
        const auto& source = sources[index];
        const auto expected_id = static_cast<std::uint64_t>(index) + 1U;
        if (source.id.value() != expected_id)
        {
            add_error(report, IRDiagnosticCode::invalid_id, "Source-instruction IDs are not dense and sequential.");
        }
        if (source.bytes.empty() || source.bytes.size() > 15U)
        {
            add_error(report, IRDiagnosticCode::invalid_provenance, "Source instruction has an invalid x86-64 byte length.");
        }
    }

    const auto verify_provenance = [&](const IRProvenance& provenance,
                                       std::optional<IRValueId> value_id,
                                       std::optional<IROperationId> operation_id)
    {
        for (const auto source_id : provenance.source_instructions)
        {
            if (module.find_source_instruction(source_id) == nullptr)
            {
                add_error(report, IRDiagnosticCode::invalid_provenance,
                          "Provenance references a missing source instruction.", value_id, operation_id);
            }
        }
        for (const auto parent_id : provenance.parent_operations)
        {
            if (module.find_operation(parent_id) == nullptr ||
                (operation_id.has_value() && parent_id.value() >= operation_id->value()))
            {
                add_error(report, IRDiagnosticCode::invalid_provenance,
                          "Provenance parent must reference an existing earlier operation.", value_id, operation_id);
            }
        }
        if (provenance.transformation.has_value())
        {
            const auto& transform = *provenance.transformation;
            if (transform.pass_name.empty() || transform.rule_name.empty() ||
                !is_valid_verification_status(transform.verification))
            {
                add_error(report, IRDiagnosticCode::invalid_provenance,
                          "Transformation provenance requires valid pass, rule and verification metadata.",
                          value_id, operation_id);
            }
            if (transform.verification == IRVerificationStatus::verification_failed)
            {
                add_error(report, IRDiagnosticCode::invalid_provenance,
                          "A transformation with failed verification cannot be accepted into valid IR.",
                          value_id, operation_id);
            }
        }
        for (const auto& assumption : provenance.assumptions)
        {
            if (!is_valid_assumption_kind(assumption.kind) || assumption.description.empty())
            {
                add_error(report, IRDiagnosticCode::invalid_provenance,
                          "Provenance assumptions require a valid kind and non-empty description.", value_id, operation_id);
            }
        }
    };

    // Values are uniquely identified and constants always have canonical bits.
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        const auto& value = values[index];
        const auto expected_id = static_cast<std::uint64_t>(index) + 1U;
        if (value.id.value() != expected_id)
        {
            add_error(report, IRDiagnosticCode::invalid_id, "Value IDs are not dense and sequential.", value.id);
        }
        const auto* value_type = module.find_type(value.type);
        if (value_type == nullptr)
        {
            add_error(report, IRDiagnosticCode::invalid_type_reference, "Value references a missing type.", value.id);
        }
        else if (value_type->kind == IRTypeKind::void_type)
        {
            add_error(report, IRDiagnosticCode::malformed_value, "A value cannot have void type.", value.id);
        }

        switch (value.kind)
        {
        case IRValueKind::constant:
            if (!value.constant.has_value() || value.defining_operation.has_value() ||
                !value.unknown_reason.empty())
            {
                add_error(report, IRDiagnosticCode::malformed_constant,
                          "Constant must have literal bits, no defining operation and no unknown reason.", value.id);
            }
            else if (!value.constant->has_canonical_storage())
            {
                add_error(report, IRDiagnosticCode::malformed_constant,
                          "Constant bit storage is not canonical.", value.id);
            }
            else if (const auto* type = module.find_type(value.type);
                     type != nullptr && type->bit_width != value.constant->bit_width)
            {
                add_error(report, IRDiagnosticCode::malformed_constant,
                          "Constant bit width differs from its declared type.", value.id);
            }
            break;

        case IRValueKind::input:
            if (value.constant.has_value() || value.defining_operation.has_value() ||
                !value.unknown_reason.empty())
            {
                add_error(report, IRDiagnosticCode::malformed_value,
                          "Input values cannot carry literal bits, a definition, or an unknown reason.", value.id);
            }
            break;

        case IRValueKind::unknown:
            if (value.constant.has_value() || value.defining_operation.has_value() ||
                value.unknown_reason.empty())
            {
                add_error(report, IRDiagnosticCode::malformed_value,
                          "Unknown values require a reason and cannot carry literal bits or a definition.", value.id);
            }
            break;

        case IRValueKind::operation_result:
            if (value.constant.has_value() || !value.defining_operation.has_value() ||
                !value.unknown_reason.empty())
            {
                add_error(report, IRDiagnosticCode::malformed_value,
                          "Operation result must have a defining operation and no literal/unknown payload.", value.id);
            }
            else
            {
                const auto* definition = module.find_operation(*value.defining_operation);
                const bool is_primary_result = definition != nullptr && definition->result == value.id;
                const bool is_additional_result = definition != nullptr &&
                    std::find(definition->additional_results.begin(),
                              definition->additional_results.end(), value.id) !=
                        definition->additional_results.end();
                if (definition == nullptr || (!is_primary_result && !is_additional_result))
                {
                    add_error(report, IRDiagnosticCode::malformed_value,
                              "Operation-result definition does not point back to its value.", value.id);
                }
            }
            break;

        default:
            add_error(report, IRDiagnosticCode::malformed_value,
                      "Value has an invalid value-kind enum.", value.id);
            break;
        }

        verify_provenance(value.provenance, value.id, std::nullopt);
    }

    // Operation checks: references, result linkage, opcode shape, and local typing.
    for (std::size_t index = 0; index < operations.size(); ++index)
    {
        const auto& operation = operations[index];
        const auto expected_id = static_cast<std::uint64_t>(index) + 1U;
        if (operation.id.value() != expected_id)
        {
            add_error(report, IRDiagnosticCode::invalid_id, "Operation IDs are not dense and sequential.",
                      std::nullopt, operation.id);
        }

        const auto shape = ir_opcode_schema(operation.opcode);
        constexpr std::uint16_t known_effect_mask = 0x01FFU;
        if ((operation.effects.bits() & static_cast<std::uint16_t>(~known_effect_mask)) != 0)
        {
            add_error(report, IRDiagnosticCode::invalid_effects,
                      "Operation contains undefined effect bits.", std::nullopt, operation.id);
        }
        switch (operation.semantic_status)
        {
        case IRSemanticStatus::exact:
        case IRSemanticStatus::conservative:
        case IRSemanticStatus::unknown:
        case IRSemanticStatus::architecturally_undefined:
        case IRSemanticStatus::environment_dependent:
            break;
        default:
            add_error(report, IRDiagnosticCode::invalid_semantic_status,
                      "Operation has an invalid semantic-status enum.", std::nullopt, operation.id);
            break;
        }
        if (operation.operands.size() < shape.minimum_operands ||
            operation.operands.size() > shape.maximum_operands)
        {
            add_error(report, IRDiagnosticCode::operand_count_mismatch,
                      "Operation operand count does not match its opcode shape.", std::nullopt, operation.id);
        }

        if ((shape.result_policy == IROperationResultPolicy::required && !operation.result.has_value()) ||
            (shape.result_policy == IROperationResultPolicy::forbidden && operation.result.has_value()))
        {
            add_error(report, IRDiagnosticCode::malformed_operation,
                      "Operation result presence does not match its opcode shape.", std::nullopt, operation.id);
        }

        const IRValue* result_value = nullptr;
        const IRType* result_type = nullptr;
        if (operation.result.has_value())
        {
            result_value = module.find_value(*operation.result);
            if (result_value == nullptr || result_value->kind != IRValueKind::operation_result ||
                result_value->defining_operation != operation.id)
            {
                add_error(report, IRDiagnosticCode::malformed_operation,
                          "Operation result does not point to a value defined by this operation.",
                          operation.result, operation.id);
            }
            else
            {
                result_type = module.find_type(result_value->type);
            }
        }

        if (!shape.additional_results_allowed && !operation.additional_results.empty())
        {
            add_error(report, IRDiagnosticCode::malformed_operation,
                      "Opcode does not permit additional operation results.", std::nullopt, operation.id);
        }
        std::vector<const IRType*> additional_result_types;
        additional_result_types.reserve(operation.additional_results.size());
        for (const auto additional_id : operation.additional_results)
        {
            const auto* additional_value = module.find_value(additional_id);
            if (additional_value == nullptr || additional_value->kind != IRValueKind::operation_result ||
                additional_value->defining_operation != operation.id)
            {
                add_error(report, IRDiagnosticCode::malformed_operation,
                          "Additional operation result does not link back to its defining operation.",
                          additional_id, operation.id);
                additional_result_types.push_back(nullptr);
                continue;
            }
            additional_result_types.push_back(module.find_type(additional_value->type));
        }

        std::vector<const IRType*> operand_types;
        operand_types.reserve(operation.operands.size());
        for (const auto operand_id : operation.operands)
        {
            const auto* operand = module.find_value(operand_id);
            if (operand == nullptr)
            {
                add_error(report, IRDiagnosticCode::invalid_type_reference,
                          "Operation references a missing operand value.", std::nullopt, operation.id);
                operand_types.push_back(nullptr);
                continue;
            }
            const auto* operand_type = module.find_type(operand->type);
            if (operand_type == nullptr)
            {
                add_error(report, IRDiagnosticCode::invalid_type_reference,
                          "Operation operand references a missing type.", operand_id, operation.id);
            }
            operand_types.push_back(operand_type);
        }

        const auto same_operands = [&]() -> bool
        {
            if (operand_types.empty() || operand_types.front() == nullptr)
            {
                return false;
            }
            return std::all_of(operand_types.begin(), operand_types.end(), [&](const IRType* type)
            {
                return type != nullptr && type->id == operand_types.front()->id;
            });
        };
        const auto result_matches_operand0 = [&]() -> bool
        {
            return result_type != nullptr && !operand_types.empty() && operand_types.front() != nullptr &&
                   result_type->id == operand_types.front()->id;
        };
        const auto require_binary_bitvectors = [&]()
        {
            if (operand_types.size() != 2U || !same_operands() || operand_types[0] == nullptr ||
                !is_scalar_integer(*operand_types[0]) || !result_matches_operand0())
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Binary bit-vector operation requires equal scalar bit-vector operands and result.",
                          std::nullopt, operation.id);
            }
        };

        switch (operation.opcode)
        {
        case IROpcode::nop:
            break;

        case IROpcode::copy:
        case IROpcode::bit_not:
        case IROpcode::negate:
            if (operand_types.size() == 1U && operand_types[0] != nullptr &&
                !result_matches_operand0())
            {
                add_error(report, IRDiagnosticCode::result_type_mismatch,
                          "Unary copy/bit operation must preserve its operand type.", std::nullopt, operation.id);
            }
            if (operation.opcode != IROpcode::copy && operand_types.size() == 1U &&
                operand_types[0] != nullptr && !is_scalar_integer(*operand_types[0]))
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Integer unary operation requires a scalar bit-vector operand.", std::nullopt, operation.id);
            }
            break;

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
        case IROpcode::bit_and_not:
        case IROpcode::bit_field_extract:
        case IROpcode::zero_high_bits:
        case IROpcode::parallel_bit_deposit:
        case IROpcode::parallel_bit_extract:
            require_binary_bitvectors();
            break;

        case IROpcode::shift_left:
        case IROpcode::logical_shift_right:
        case IROpcode::arithmetic_shift_right:
            if (operand_types.size() != 2U || operand_types[0] == nullptr || operand_types[1] == nullptr ||
                !is_scalar_integer(*operand_types[0]) || !is_scalar_integer(*operand_types[1]) ||
                !result_matches_operand0())
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Shift requires scalar integer value/count operands and preserves the value type.",
                          std::nullopt, operation.id);
            }
            break;

        case IROpcode::rotate_left:
        case IROpcode::rotate_right:
            if (operand_types.size() != 2U || operand_types[0] == nullptr || operand_types[1] == nullptr ||
                !is_scalar_integer(*operand_types[0]) || !is_scalar_integer(*operand_types[1]) ||
                !result_matches_operand0())
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Rotate requires a scalar value and scalar count, preserving the value type.",
                          std::nullopt, operation.id);
            }
            break;

        case IROpcode::rotate_carry_left:
        case IROpcode::rotate_carry_right:
            if (operand_types.size() != 3U || operand_types[0] == nullptr || operand_types[1] == nullptr ||
                operand_types[2] == nullptr || !is_scalar_integer(*operand_types[0]) ||
                !is_scalar_integer(*operand_types[1]) || operand_types[2]->kind != IRTypeKind::bit_vector ||
                operand_types[2]->bit_width != 1U || !result_matches_operand0() ||
                additional_result_types.size() != 1U || additional_result_types[0] == nullptr ||
                additional_result_types[0]->kind != IRTypeKind::bit_vector ||
                additional_result_types[0]->bit_width != 1U)
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Rotate-through-carry requires value, count, i1 carry-in and an i1 carry-out result.",
                          std::nullopt, operation.id);
            }
            break;

        case IROpcode::population_count:
        case IROpcode::count_leading_zeros:
        case IROpcode::count_trailing_zeros:
        case IROpcode::byte_swap:
            if (operand_types.size() != 1U || operand_types[0] == nullptr ||
                !is_scalar_integer(*operand_types[0]) || !result_matches_operand0())
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          operation.opcode == IROpcode::byte_swap
                              ? "Byte-swap requires a scalar bit-vector and same-width result."
                              : "Bit-count operation requires a scalar bit-vector and same-width result.",
                          std::nullopt, operation.id);
            }
            break;

        case IROpcode::concat:
            if (operand_types.size() != 2U || operand_types[0] == nullptr || operand_types[1] == nullptr ||
                result_type == nullptr || !is_scalar_integer(*operand_types[0]) ||
                !is_scalar_integer(*operand_types[1]) || result_type->kind != IRTypeKind::bit_vector ||
                static_cast<std::uint64_t>(operand_types[0]->bit_width) + operand_types[1]->bit_width !=
                    result_type->bit_width)
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Concat requires two scalar bit-vectors and a result whose width is their sum.",
                          std::nullopt, operation.id);
            }
            break;

        case IROpcode::equal:
        case IROpcode::not_equal:
        case IROpcode::unsigned_less_than:
        case IROpcode::unsigned_less_equal:
        case IROpcode::signed_less_than:
        case IROpcode::signed_less_equal:
            if (operand_types.size() != 2U || !same_operands() || operand_types[0] == nullptr ||
                result_type == nullptr || !is_bit_vector_like(*operand_types[0]) ||
                result_type->kind != IRTypeKind::bit_vector || result_type->bit_width != 1U)
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Comparison requires matching value types and an i1 result.",
                          std::nullopt, operation.id);
            }
            break;

        case IROpcode::floating_add:
        case IROpcode::floating_subtract:
        case IROpcode::floating_multiply:
        case IROpcode::floating_divide:
        {
            if (operand_types.size() != 2U || !same_operands() || operand_types[0] == nullptr ||
                operand_types[0]->kind != IRTypeKind::floating_point || !result_matches_operand0())
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Floating-point binary operation requires matching floating-point operands and result.",
                          std::nullopt, operation.id);
            }
            if (const auto* attributes =
                    std::get_if<IRFloatingPointAttributes>(&operation.attributes))
            {
                switch (attributes->rounding_mode_source)
                {
                case IRFPRoundingModeSource::unspecified:
                case IRFPRoundingModeSource::x87_control_word:
                case IRFPRoundingModeSource::mxcsr:
                    break;
                default:
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "Floating-point operation has an invalid rounding-mode source.",
                              std::nullopt, operation.id);
                    break;
                }
                if (attributes->uses_precision_control &&
                    attributes->rounding_mode_source != IRFPRoundingModeSource::x87_control_word)
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "Floating-point precision control must name the x87 control word.",
                              std::nullopt, operation.id);
                }
                if (attributes->rounding_mode_source != IRFPRoundingModeSource::unspecified &&
                    (!operation.effects.contains(IREffect::read_architectural_state) ||
                     operation.semantic_status == IRSemanticStatus::exact))
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "Dynamic floating-point rounding requires an architectural-state read and non-exact semantic status.",
                              std::nullopt, operation.id);
                }
                if (attributes->updates_exception_status &&
                    !operation.effects.contains(IREffect::write_architectural_state))
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "Floating-point exception updates require an architectural-state write effect.",
                              std::nullopt, operation.id);
                }
                if (attributes->may_trap_if_unmasked &&
                    !operation.effects.contains(IREffect::may_trap))
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "Unmasked floating-point exceptions require a may-trap effect.",
                              std::nullopt, operation.id);
                }
            }
            break;
        }

        case IROpcode::zero_extend:
        case IROpcode::sign_extend:
            if (operand_types.size() != 1U || operand_types[0] == nullptr || result_type == nullptr ||
                operand_types[0]->kind != IRTypeKind::bit_vector || result_type->kind != IRTypeKind::bit_vector ||
                result_type->bit_width <= operand_types[0]->bit_width)
            {
                add_error(report, IRDiagnosticCode::result_type_mismatch,
                          "Extension requires a wider bit-vector result.", std::nullopt, operation.id);
            }
            break;

        case IROpcode::truncate:
            if (operand_types.size() != 1U || operand_types[0] == nullptr || result_type == nullptr ||
                operand_types[0]->kind != IRTypeKind::bit_vector || result_type->kind != IRTypeKind::bit_vector ||
                result_type->bit_width >= operand_types[0]->bit_width)
            {
                add_error(report, IRDiagnosticCode::result_type_mismatch,
                          "Truncation requires a narrower bit-vector result.", std::nullopt, operation.id);
            }
            break;

        case IROpcode::bitcast:
            if (operand_types.size() != 1U || operand_types[0] == nullptr || result_type == nullptr ||
                !same_bit_width(*operand_types[0], *result_type))
            {
                add_error(report, IRDiagnosticCode::result_type_mismatch,
                          "Bitcast must preserve the total bit width.", std::nullopt, operation.id);
            }
            break;

        case IROpcode::select:
            if (operand_types.size() != 3U || operand_types[0] == nullptr || operand_types[1] == nullptr ||
                operand_types[2] == nullptr || result_type == nullptr ||
                !is_scalar_integer(*operand_types[0]) || operand_types[0]->bit_width != 1U ||
                operand_types[1]->id != operand_types[2]->id || operand_types[1]->id != result_type->id)
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Select requires an i1 condition and equal true/false/result types.",
                          std::nullopt, operation.id);
            }
            break;

        case IROpcode::extract_bits:
        {
            const auto* attributes = std::get_if<IRBitSliceAttributes>(&operation.attributes);
            if (attributes == nullptr || operand_types.size() != 1U || operand_types[0] == nullptr ||
                result_type == nullptr || !is_bit_vector_like(*operand_types[0]) ||
                result_type->kind != IRTypeKind::bit_vector ||
                (attributes != nullptr &&
                 static_cast<std::uint64_t>(attributes->bit_offset) + result_type->bit_width >
                     operand_types[0]->bit_width))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Extract-bits requires a valid bit-slice offset and in-range bit-vector result.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::insert_bits:
        {
            const auto* attributes = std::get_if<IRBitSliceAttributes>(&operation.attributes);
            if (attributes == nullptr || operand_types.size() != 2U || operand_types[0] == nullptr ||
                operand_types[1] == nullptr || result_type == nullptr ||
                operand_types[0]->id != result_type->id || !is_bit_vector_like(*operand_types[0]) ||
                !is_bit_vector_like(*operand_types[1]) ||
                (attributes != nullptr &&
                 static_cast<std::uint64_t>(attributes->bit_offset) + operand_types[1]->bit_width >
                     operand_types[0]->bit_width))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Insert-bits requires a valid in-range slice and a result matching the base type.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::load:
        {
            const auto* attributes = std::get_if<IRMemoryAccessAttributes>(&operation.attributes);
            if (attributes != nullptr && !is_valid_memory_ordering(attributes->ordering))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Load has an invalid memory-ordering enum.", std::nullopt, operation.id);
            }
            if (operand_types.size() != 2U || operand_types[0] == nullptr || operand_types[1] == nullptr ||
                operand_types[0]->kind != IRTypeKind::memory_state ||
                operand_types[1]->kind != IRTypeKind::pointer || result_type == nullptr ||
                result_type->bit_width == 0 || result_type->kind == IRTypeKind::void_type ||
                result_type->kind == IRTypeKind::memory_state || attributes == nullptr ||
                (attributes != nullptr && attributes->alignment != 0 && !is_power_of_two(attributes->alignment)) ||
                (attributes != nullptr && attributes->required_alignment != 0 &&
                 !is_power_of_two(attributes->required_alignment)) ||
                (attributes != nullptr && attributes->address_space != operand_types[1]->address_space) ||
                (attributes != nullptr && attributes->access_width_bits != 0 &&
                 attributes->access_width_bits != result_type->bit_width))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Load requires a pointer operand, fixed-width result, and valid memory attributes.",
                          std::nullopt, operation.id);
            }
            if (!operation.effects.contains(IREffect::read_memory))
            {
                add_error(report, IRDiagnosticCode::invalid_effects,
                          "Load must declare a memory-read effect.", std::nullopt, operation.id);
            }
            if (attributes != nullptr && attributes->is_volatile &&
                !operation.effects.contains(IREffect::volatile_access))
            {
                add_error(report, IRDiagnosticCode::invalid_effects,
                          "Volatile load must declare a volatile effect.", std::nullopt, operation.id);
            }
            if (attributes != nullptr && attributes->ordering != IRMemoryOrdering::not_applicable &&
                !operation.effects.contains(IREffect::atomic))
            {
                add_error(report, IRDiagnosticCode::invalid_effects,
                          "Ordered memory load must declare an atomic effect.", std::nullopt, operation.id);
            }
            if (attributes != nullptr &&
                (attributes->ordering == IRMemoryOrdering::release ||
                 attributes->ordering == IRMemoryOrdering::acquire_release))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "A load cannot use release-only or acquire-release ordering.", std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::conditional_store:
        {
            const auto* attributes = std::get_if<IRMemoryAccessAttributes>(&operation.attributes);
            if (operand_types.size() != 4U || operand_types[0] == nullptr || operand_types[1] == nullptr ||
                operand_types[2] == nullptr || operand_types[3] == nullptr || result_type == nullptr ||
                operand_types[0]->kind != IRTypeKind::memory_state ||
                operand_types[1]->kind != IRTypeKind::pointer ||
                operand_types[2]->bit_width == 0U || operand_types[3]->kind != IRTypeKind::bit_vector ||
                operand_types[3]->bit_width != 1U || result_type->kind != IRTypeKind::memory_state ||
                attributes == nullptr || attributes->access_width_bits != operand_types[2]->bit_width ||
                !is_valid_memory_ordering(attributes != nullptr ? attributes->ordering : IRMemoryOrdering::not_applicable))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Conditional store requires memory token, pointer, data, i1 condition and matching access metadata.",
                          std::nullopt, operation.id);
            }
            if (!operation.effects.contains(IREffect::write_memory) ||
                !operation.effects.contains(IREffect::may_trap))
            {
                add_error(report, IRDiagnosticCode::invalid_effects,
                          "Conditional store must declare memory-write and may-trap effects.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::atomic_rmw:
        {
            const auto* attributes = std::get_if<IRAtomicRmwAttributes>(&operation.attributes);
            const bool cmpxchg = attributes != nullptr && attributes->kind == IRAtomicRmwKind::compare_exchange;
            const bool carry_operation = attributes != nullptr &&
                (attributes->kind == IRAtomicRmwKind::add_with_carry ||
                 attributes->kind == IRAtomicRmwKind::subtract_with_borrow);
            const bool no_data_operand = attributes != nullptr &&
                (attributes->kind == IRAtomicRmwKind::bit_not ||
                 attributes->kind == IRAtomicRmwKind::negate ||
                 attributes->kind == IRAtomicRmwKind::increment ||
                 attributes->kind == IRAtomicRmwKind::decrement);
            const std::size_t expected_extra = cmpxchg ? 2U : 1U;
            const std::size_t expected_operands = no_data_operand ? 2U :
                ((cmpxchg || carry_operation) ? 4U : 3U);
            const bool base_operands_valid = operand_types.size() >= 2U &&
                operand_types[0] != nullptr && operand_types[1] != nullptr &&
                operand_types[0]->kind == IRTypeKind::memory_state &&
                operand_types[1]->kind == IRTypeKind::pointer;
            const bool data_operands_valid = no_data_operand ||
                (operand_types.size() >= 3U && operand_types[2] != nullptr &&
                 is_scalar_integer(*operand_types[2]) && result_type != nullptr &&
                 result_type->id == operand_types[2]->id &&
                 (!cmpxchg || (operand_types[3] != nullptr && operand_types[3]->id == operand_types[2]->id)) &&
                 (!carry_operation || (operand_types[3] != nullptr &&
                    operand_types[3]->kind == IRTypeKind::bit_vector && operand_types[3]->bit_width == 1U)));
            const bool operands_valid = operand_types.size() == expected_operands &&
                base_operands_valid && data_operands_valid && result_type != nullptr &&
                result_type->kind == IRTypeKind::bit_vector && attributes != nullptr &&
                result_type->bit_width == attributes->access_width_bits;
            const bool extras_valid = additional_result_types.size() == expected_extra &&
                additional_result_types.back() != nullptr &&
                additional_result_types.back()->kind == IRTypeKind::memory_state &&
                (!cmpxchg || (additional_result_types[0] != nullptr &&
                    additional_result_types[0]->kind == IRTypeKind::bit_vector &&
                    additional_result_types[0]->bit_width == 1U));
            const bool memory_attributes_valid = attributes != nullptr &&
                (attributes->alignment == 0U || is_power_of_two(attributes->alignment)) &&
                operand_types.size() >= 2U && operand_types[1] != nullptr &&
                operand_types[1]->address_space == attributes->address_space;
            if (attributes == nullptr || !is_valid_atomic_rmw_kind(attributes->kind) ||
                attributes->access_width_bits == 0U ||
                !is_valid_memory_ordering(attributes->ordering) ||
                (!attributes->is_locked && !attributes->is_implicitly_atomic) ||
                (result_type != nullptr && result_type->bit_width != attributes->access_width_bits) ||
                !memory_attributes_valid || !operands_valid || !extras_valid)
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Atomic RMW requires typed memory/address/data operands, old-value result, and memory-state output.",
                          std::nullopt, operation.id);
            }
            if (!operation.effects.contains(IREffect::atomic) ||
                !operation.effects.contains(IREffect::read_memory) ||
                !operation.effects.contains(IREffect::write_memory) ||
                !operation.effects.contains(IREffect::may_trap) ||
                (attributes != nullptr && attributes->is_volatile &&
                 !operation.effects.contains(IREffect::volatile_access)))
            {
                add_error(report, IRDiagnosticCode::invalid_effects,
                          "Atomic RMW must declare atomic read/write memory effects and may-trap.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::store:
        {
            const auto* attributes = std::get_if<IRMemoryAccessAttributes>(&operation.attributes);
            if (attributes != nullptr && !is_valid_memory_ordering(attributes->ordering))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Store has an invalid memory-ordering enum.", std::nullopt, operation.id);
            }
            if (operand_types.size() != 3U || operand_types[0] == nullptr || operand_types[1] == nullptr ||
                operand_types[2] == nullptr || operand_types[0]->kind != IRTypeKind::memory_state ||
                operand_types[1]->kind != IRTypeKind::pointer || operand_types[2]->bit_width == 0 ||
                operand_types[2]->kind == IRTypeKind::void_type ||
                operand_types[2]->kind == IRTypeKind::memory_state || result_type == nullptr ||
                result_type->kind != IRTypeKind::memory_state || attributes == nullptr ||
                (attributes != nullptr && attributes->alignment != 0 && !is_power_of_two(attributes->alignment)) ||
                (attributes != nullptr && attributes->required_alignment != 0 &&
                 !is_power_of_two(attributes->required_alignment)) ||
                (attributes != nullptr && attributes->address_space != operand_types[1]->address_space) ||
                (attributes != nullptr && attributes->access_width_bits != 0 &&
                 attributes->access_width_bits != operand_types[2]->bit_width))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Store requires a pointer, value and valid memory attributes.",
                          std::nullopt, operation.id);
            }
            if (!operation.effects.contains(IREffect::write_memory))
            {
                add_error(report, IRDiagnosticCode::invalid_effects,
                          "Store must declare a memory-write effect.", std::nullopt, operation.id);
            }
            if (attributes != nullptr && attributes->is_volatile &&
                !operation.effects.contains(IREffect::volatile_access))
            {
                add_error(report, IRDiagnosticCode::invalid_effects,
                          "Volatile store must declare a volatile effect.", std::nullopt, operation.id);
            }
            if (attributes != nullptr && attributes->ordering != IRMemoryOrdering::not_applicable &&
                !operation.effects.contains(IREffect::atomic))
            {
                add_error(report, IRDiagnosticCode::invalid_effects,
                          "Ordered memory store must declare an atomic effect.", std::nullopt, operation.id);
            }
            if (attributes != nullptr &&
                (attributes->ordering == IRMemoryOrdering::acquire ||
                 attributes->ordering == IRMemoryOrdering::acquire_release))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "A store cannot use acquire-only or acquire-release ordering.", std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::read_state:
        {
            const auto* attributes = std::get_if<IRStateAccessAttributes>(&operation.attributes);
            if (attributes == nullptr || attributes->state_space.empty() || attributes->bit_width == 0 ||
                result_type == nullptr || result_type->bit_width != attributes->bit_width ||
                !operation.effects.contains(IREffect::read_architectural_state))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Read-state requires a named state slice, matching result width and read effect.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::write_state:
        {
            const auto* attributes = std::get_if<IRStateAccessAttributes>(&operation.attributes);
            if (attributes == nullptr || attributes->state_space.empty() || attributes->bit_width == 0 ||
                operand_types.size() != 1U || operand_types[0] == nullptr ||
                operand_types[0]->bit_width != attributes->bit_width ||
                !operation.effects.contains(IREffect::write_architectural_state))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Write-state requires a named state slice, matching value width and write effect.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::jump:
        {
            const auto* attributes = std::get_if<IRControlFlowAttributes>(&operation.attributes);
            const bool direct_form = attributes != nullptr && !attributes->is_indirect &&
                attributes->target_address.has_value() && operation.operands.empty();
            const bool indirect_form = attributes != nullptr && attributes->is_indirect &&
                !attributes->target_address.has_value() && operation.operands.size() == 1U &&
                operand_types[0] != nullptr &&
                (operand_types[0]->kind == IRTypeKind::pointer ||
                 operand_types[0]->kind == IRTypeKind::bit_vector);
            if ((!direct_form && !indirect_form) ||
                (attributes != nullptr && attributes->stack_adjustment_bytes != 0U) ||
                !operation.effects.contains(IREffect::control_flow))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Jump requires either a direct target address or one indirect target operand, plus control-flow effect.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::conditional_branch:
        {
            const auto* attributes = std::get_if<IRControlFlowAttributes>(&operation.attributes);
            if (attributes == nullptr || attributes->is_indirect ||
                !attributes->target_address.has_value() || attributes->stack_adjustment_bytes != 0U ||
                operand_types.size() != 1U || operand_types[0] == nullptr ||
                operand_types[0]->kind != IRTypeKind::bit_vector ||
                operand_types[0]->bit_width != 1U ||
                !operation.effects.contains(IREffect::control_flow))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Conditional branch requires an i1 condition, direct target and control-flow effect.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::return_from_function:
        {
            const auto* attributes = std::get_if<IRControlFlowAttributes>(&operation.attributes);
            if (attributes == nullptr || attributes->target_address.has_value() ||
                attributes->is_indirect ||
                !operation.effects.contains(IREffect::control_flow))
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Return requires control-flow attributes without a direct or indirect target.",
                          std::nullopt, operation.id);
            }
            if (!operation.operands.empty() &&
                (operand_types[0] == nullptr ||
                 (operand_types[0]->kind != IRTypeKind::pointer &&
                  operand_types[0]->kind != IRTypeKind::bit_vector)))
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Return target, when present, must be a pointer or bit-vector.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::call:
        {
            const auto* attributes = std::get_if<IRCallAttributes>(&operation.attributes);
            const bool valid_target = !operand_types.empty() && operand_types[0] != nullptr &&
                (operand_types[0]->kind == IRTypeKind::pointer ||
                 operand_types[0]->kind == IRTypeKind::bit_vector);
            if (attributes == nullptr || attributes->calling_convention.empty() || !valid_target)
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Call requires a pointer/integer target and an explicit calling convention "
                          "(use 'unknown' if unresolved).", std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::phi:
        {
            if (operation.operands.empty() || !same_operands() || result_type == nullptr || operand_types.empty() ||
                operand_types[0] == nullptr || result_type->id != operand_types[0]->id)
            {
                add_error(report, IRDiagnosticCode::operand_type_mismatch,
                          "Phi inputs and result must all have the same type.", std::nullopt, operation.id);
            }
            if (const auto* attributes = std::get_if<IRPhiAttributes>(&operation.attributes))
            {
                bool metadata_valid = !attributes->predecessor_block_ids.empty() &&
                    attributes->predecessor_block_ids.size() == operation.operands.size();
                std::vector<std::uint32_t> predecessor_ids = attributes->predecessor_block_ids;
                std::sort(predecessor_ids.begin(), predecessor_ids.end());
                if (std::adjacent_find(predecessor_ids.begin(), predecessor_ids.end()) != predecessor_ids.end())
                    metadata_valid = false;
                if (!metadata_valid)
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "SSA phi requires unique predecessor IDs parallel to its incoming values.",
                              std::nullopt, operation.id);
                }
            }
            if (!operation.effects.empty())
            {
                add_error(report, IRDiagnosticCode::invalid_effects,
                          "Phi operations must not carry machine side effects.", std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::intrinsic:
        {
            if (const auto* attributes = std::get_if<IRIntrinsicAttributes>(&operation.attributes))
            {
                if (attributes->intrinsic_name.empty())
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "Intrinsic operation requires a non-empty intrinsic name.",
                              std::nullopt, operation.id);
                }
            }
            else if (const auto* attributes =
                         std::get_if<IRX87StackAttributes>(&operation.attributes))
            {
                const auto is_i3 = [](const IRType* type) noexcept
                {
                    return type != nullptr && type->kind == IRTypeKind::bit_vector &&
                        type->bit_width == 3U;
                };
                const auto is_ext80 = [](const IRType* type) noexcept
                {
                    return type != nullptr && type->kind == IRTypeKind::floating_point &&
                        type->floating_format == FloatingPointFormat::x87_extended80;
                };
                bool valid_shape = false;
                bool requires_state_read = false;
                bool requires_state_write = false;
                switch (attributes->action)
                {
                case IRX87StackAction::read_stack_register:
                    valid_shape = operation.operands.size() == 2U && is_i3(operand_types[0]) &&
                        is_i3(operand_types[1]) && is_ext80(result_type) &&
                        operation.additional_results.empty() && !attributes->updates_top &&
                        !attributes->updates_tag_word;
                    requires_state_read = true;
                    break;
                case IRX87StackAction::write_stack_register:
                    valid_shape = operation.operands.size() == 3U && is_i3(operand_types[0]) &&
                        is_i3(operand_types[1]) && is_ext80(operand_types[2]) &&
                        !operation.result.has_value() && operation.additional_results.empty() &&
                        !attributes->updates_top && !attributes->updates_tag_word;
                    requires_state_write = true;
                    break;
                case IRX87StackAction::push:
                    valid_shape = operation.operands.size() == 2U && is_i3(operand_types[0]) &&
                        is_ext80(operand_types[1]) && !operation.result.has_value() &&
                        operation.additional_results.empty() && attributes->updates_top &&
                        attributes->updates_tag_word;
                    requires_state_read = true;
                    requires_state_write = true;
                    break;
                case IRX87StackAction::pop:
                    valid_shape = operation.operands.size() == 1U && is_i3(operand_types[0]) &&
                        !operation.result.has_value() && operation.additional_results.empty() &&
                        attributes->updates_top && attributes->updates_tag_word;
                    requires_state_read = true;
                    requires_state_write = true;
                    break;
                default:
                    break;
                }
                if (!valid_shape || !attributes->uses_runtime_top ||
                    operation.semantic_status != IRSemanticStatus::environment_dependent ||
                    !attributes->may_raise_stack_fault ||
                    (attributes->may_raise_stack_fault && !operation.effects.contains(IREffect::may_trap)) ||
                    (requires_state_read && !operation.effects.contains(IREffect::read_architectural_state)) ||
                    (requires_state_write && !operation.effects.contains(IREffect::write_architectural_state)))
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "x87 stack intrinsic has an invalid operand/result contract or state effects.",
                              std::nullopt, operation.id);
                }
            }
            else if (const auto* attributes =
                         std::get_if<IRVectorOperationAttributes>(&operation.attributes))
            {
                const auto* vector_type = result_type;
                const auto* element_type = vector_type != nullptr &&
                    vector_type->kind == IRTypeKind::vector
                    ? module.find_type(vector_type->element_type) : nullptr;
                if (attributes->intrinsic_name.empty() || attributes->lane_width_bits == 0U ||
                    attributes->lane_count == 0U || vector_type == nullptr ||
                    vector_type->kind != IRTypeKind::vector || element_type == nullptr ||
                    element_type->bit_width != attributes->lane_width_bits ||
                    vector_type->element_count != attributes->lane_count ||
                    operand_types.size() < 2U || operand_types[0] == nullptr ||
                    operand_types[1] == nullptr || operand_types[0]->id != vector_type->id ||
                    operand_types[1]->id != vector_type->id)
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "Vector intrinsic requires matching vector operands/result and valid lane metadata.",
                              std::nullopt, operation.id);
                }
                if (attributes->scalar_lane_only &&
                    (!attributes->preserves_inactive_lanes || attributes->lane_count < 2U))
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "Scalar-lane vector operations must preserve inactive destination lanes.",
                              std::nullopt, operation.id);
                }
                if (attributes->reads_mxcsr)
                {
                    const bool valid_mxcsr_input = operand_types.size() == 3U &&
                        operand_types[2] != nullptr &&
                        operand_types[2]->kind == IRTypeKind::bit_vector &&
                        operand_types[2]->bit_width == 32U;
                    const bool valid_mxcsr_output = attributes->updates_mxcsr_status &&
                        additional_result_types.size() == 1U &&
                        additional_result_types[0] != nullptr &&
                        additional_result_types[0]->kind == IRTypeKind::bit_vector &&
                        additional_result_types[0]->bit_width == 32U;
                    if (!valid_mxcsr_input || !valid_mxcsr_output ||
                        operation.semantic_status != IRSemanticStatus::environment_dependent ||
                        !operation.effects.contains(IREffect::read_architectural_state) ||
                        !operation.effects.contains(IREffect::write_architectural_state) ||
                        !operation.effects.contains(IREffect::may_trap))
                    {
                        add_error(report, IRDiagnosticCode::invalid_attribute,
                                  "MXCSR-dependent vector arithmetic requires an i32 MXCSR input/output and may-trap effect.",
                                  std::nullopt, operation.id);
                    }
                }
                else if (attributes->updates_mxcsr_status || !operation.additional_results.empty())
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "Vector intrinsic has an MXCSR result without declaring an MXCSR input.",
                              std::nullopt, operation.id);
                }
            }
            else if (const auto* attributes =
                         std::get_if<IRAVXVectorOperationAttributes>(&operation.attributes))
            {
                const auto* vector_type = result_type;
                const auto* element_type = vector_type != nullptr &&
                    vector_type->kind == IRTypeKind::vector
                    ? module.find_type(vector_type->element_type) : nullptr;
                const auto valid_vector_operand = [&](std::uint8_t index)
                {
                    return index < operand_types.size() && operand_types[index] != nullptr &&
                        vector_type != nullptr && operand_types[index]->id == vector_type->id;
                };
                bool valid = !attributes->intrinsic_name.empty() &&
                    (attributes->vector_width_bits == 128U ||
                     attributes->vector_width_bits == 256U ||
                     attributes->vector_width_bits == 512U) &&
                    (attributes->lane_width_bits == 8U ||
                     attributes->lane_width_bits == 16U ||
                     attributes->lane_width_bits == 32U ||
                     attributes->lane_width_bits == 64U) && attributes->lane_count != 0U &&
                    attributes->vector_width_bits ==
                        attributes->lane_width_bits * attributes->lane_count &&
                    vector_type != nullptr && vector_type->kind == IRTypeKind::vector &&
                    vector_type->bit_width == attributes->vector_width_bits &&
                    element_type != nullptr &&
                    element_type->bit_width == attributes->lane_width_bits &&
                    (attributes->floating_point
                        ? element_type->kind == IRTypeKind::floating_point
                        : element_type->kind == IRTypeKind::bit_vector) &&
                    vector_type->element_count == attributes->lane_count &&
                    valid_vector_operand(attributes->source1_operand_index) &&
                    valid_vector_operand(attributes->source2_operand_index) &&
                    attributes->source1_operand_index != attributes->source2_operand_index;

                const std::size_t expected_operand_count = 2U +
                    (attributes->merge_source_operand_index.has_value() ? 1U : 0U) +
                    (attributes->mask_operand_index.has_value() ? 1U : 0U) +
                    (attributes->mxcsr_operand_index.has_value() ? 1U : 0U);
                valid = valid && operand_types.size() == expected_operand_count;
                if (attributes->merge_source_operand_index.has_value())
                {
                    valid = valid &&
                        *attributes->merge_source_operand_index != attributes->source1_operand_index &&
                        *attributes->merge_source_operand_index != attributes->source2_operand_index;
                }
                if (attributes->mask_operand_index.has_value())
                {
                    valid = valid &&
                        *attributes->mask_operand_index != attributes->source1_operand_index &&
                        *attributes->mask_operand_index != attributes->source2_operand_index &&
                        (!attributes->merge_source_operand_index.has_value() ||
                         *attributes->mask_operand_index != *attributes->merge_source_operand_index);
                }
                if (attributes->mxcsr_operand_index.has_value())
                {
                    valid = valid &&
                        *attributes->mxcsr_operand_index != attributes->source1_operand_index &&
                        *attributes->mxcsr_operand_index != attributes->source2_operand_index &&
                        (!attributes->merge_source_operand_index.has_value() ||
                         *attributes->mxcsr_operand_index != *attributes->merge_source_operand_index) &&
                        (!attributes->mask_operand_index.has_value() ||
                         *attributes->mxcsr_operand_index != *attributes->mask_operand_index);
                }

                if (attributes->mask_mode != IRVectorMaskMode::none &&
                    attributes->mask_mode != IRVectorMaskMode::merge &&
                    attributes->mask_mode != IRVectorMaskMode::zero)
                {
                    valid = false;
                }
                if (attributes->mask_mode == IRVectorMaskMode::none)
                {
                    valid = valid && attributes->opmask_register == 0U &&
                        !attributes->mask_operand_index.has_value() &&
                        !attributes->merge_source_operand_index.has_value();
                }
                else
                {
                    valid = valid && attributes->encoding == IRAVXEncoding::evex &&
                        attributes->opmask_register >= 1U &&
                        attributes->opmask_register <= 7U &&
                        attributes->mask_operand_index.has_value() &&
                        *attributes->mask_operand_index < operand_types.size() &&
                        operand_types[*attributes->mask_operand_index] != nullptr &&
                        operand_types[*attributes->mask_operand_index]->kind == IRTypeKind::bit_vector &&
                        (operand_types[*attributes->mask_operand_index]->bit_width == 8U ||
                         operand_types[*attributes->mask_operand_index]->bit_width == 16U ||
                         operand_types[*attributes->mask_operand_index]->bit_width == 32U ||
                         operand_types[*attributes->mask_operand_index]->bit_width == 64U) &&
                        operand_types[*attributes->mask_operand_index]->bit_width >= attributes->lane_count;
                    if (attributes->mask_mode == IRVectorMaskMode::merge)
                    {
                        valid = valid && attributes->merge_source_operand_index.has_value() &&
                            valid_vector_operand(*attributes->merge_source_operand_index);
                    }
                    else
                    {
                        valid = valid && !attributes->merge_source_operand_index.has_value();
                    }
                }

                if (attributes->broadcasted_memory_source)
                {
                    valid = valid && attributes->encoding == IRAVXEncoding::evex &&
                        attributes->broadcast_element_width_bits == attributes->lane_width_bits;
                }
                else
                {
                    valid = valid && attributes->broadcast_element_width_bits == 0U;
                }
                if (!attributes->embedded_rounding)
                {
                    valid = valid && attributes->rounding_mode == 0U;
                }

                if (attributes->floating_point)
                {
                    valid = valid &&
                        (attributes->lane_width_bits == 32U || attributes->lane_width_bits == 64U) &&
                        operation.semantic_status == IRSemanticStatus::environment_dependent;
                    if (attributes->embedded_rounding)
                    {
                        valid = valid && attributes->encoding == IRAVXEncoding::evex &&
                            attributes->vector_width_bits == 512U &&
                            !attributes->broadcasted_memory_source &&
                            attributes->suppress_all_exceptions &&
                            attributes->rounding_mode <= 3U &&
                            !attributes->mxcsr_operand_index.has_value() &&
                            !attributes->updates_mxcsr_status &&
                            additional_result_types.empty();
                    }
                    else
                    {
                        valid = valid && !attributes->suppress_all_exceptions &&
                            attributes->mxcsr_operand_index.has_value() &&
                            *attributes->mxcsr_operand_index < operand_types.size() &&
                            operand_types[*attributes->mxcsr_operand_index] != nullptr &&
                            operand_types[*attributes->mxcsr_operand_index]->kind == IRTypeKind::bit_vector &&
                            operand_types[*attributes->mxcsr_operand_index]->bit_width == 32U &&
                            attributes->updates_mxcsr_status &&
                            additional_result_types.size() == 1U &&
                            additional_result_types[0] != nullptr &&
                            additional_result_types[0]->kind == IRTypeKind::bit_vector &&
                            additional_result_types[0]->bit_width == 32U &&
                            operation.effects.contains(IREffect::read_architectural_state) &&
                            operation.effects.contains(IREffect::write_architectural_state) &&
                            operation.effects.contains(IREffect::may_trap);
                    }
                }
                else
                {
                    valid = valid && !attributes->embedded_rounding &&
                        !attributes->suppress_all_exceptions &&
                        !attributes->mxcsr_operand_index.has_value() &&
                        !attributes->updates_mxcsr_status && additional_result_types.empty() &&
                        operation.semantic_status == IRSemanticStatus::exact;
                }

                if (attributes->encoding != IRAVXEncoding::vex &&
                    attributes->encoding != IRAVXEncoding::evex)
                {
                    valid = false;
                }
                if (!valid)
                {
                    add_error(report, IRDiagnosticCode::invalid_attribute,
                              "AVX vector intrinsic has invalid vector shape, source indices, mask, broadcast, rounding, MXCSR, or semantic-status metadata.",
                              std::nullopt, operation.id);
                }
            }
            else
            {
                add_error(report, IRDiagnosticCode::invalid_attribute,
                          "Intrinsic operation requires intrinsic, legacy-vector, or AVX-vector attributes.",
                          std::nullopt, operation.id);
            }
            break;
        }

        case IROpcode::unknown_effect:
        {
            const auto* attributes = std::get_if<IRUnknownEffectAttributes>(&operation.attributes);
            if (attributes == nullptr || attributes->reason.empty() ||
                operation.semantic_status != IRSemanticStatus::unknown ||
                !operation.effects.contains(IREffect::unknown))
            {
                add_error(report, IRDiagnosticCode::invalid_semantic_status,
                          "Unknown-effect operation requires a reason, unknown status and unknown effect flag.",
                          std::nullopt, operation.id);
            }
            else
            {
                const bool effects_match =
                    (!attributes->may_read_memory || operation.effects.contains(IREffect::read_memory)) &&
                    (!attributes->may_write_memory || operation.effects.contains(IREffect::write_memory)) &&
                    (!attributes->may_read_architectural_state ||
                     operation.effects.contains(IREffect::read_architectural_state)) &&
                    (!attributes->may_write_architectural_state ||
                     operation.effects.contains(IREffect::write_architectural_state)) &&
                    (!attributes->may_transfer_control || operation.effects.contains(IREffect::control_flow)) &&
                    (!attributes->may_trap || operation.effects.contains(IREffect::may_trap));
                if (!effects_match)
                {
                    add_error(report, IRDiagnosticCode::invalid_effects,
                              "Unknown-effect flags under-approximate the effects recorded on the operation.",
                              std::nullopt, operation.id);
                }
            }
            break;
        }
        }

        if (operation.semantic_status == IRSemanticStatus::exact &&
            operation.effects.contains(IREffect::unknown))
        {
            add_error(report, IRDiagnosticCode::invalid_semantic_status,
                      "An exact operation cannot declare an unknown effect.", std::nullopt, operation.id);
        }
        if (operation.semantic_status == IRSemanticStatus::unknown &&
            !operation.effects.contains(IREffect::unknown))
        {
            add_error(report, IRDiagnosticCode::invalid_semantic_status,
                      "Unknown semantics must be accompanied by an explicit unknown effect.",
                      std::nullopt, operation.id);
        }
        if (operation.effects.contains(IREffect::volatile_access) &&
            !operation.effects.contains(IREffect::read_memory) &&
            !operation.effects.contains(IREffect::write_memory))
        {
            add_error(report, IRDiagnosticCode::invalid_effects,
                      "Volatile effect requires a memory read or write effect.", std::nullopt, operation.id);
        }

        verify_provenance(operation.provenance, std::nullopt, operation.id);
    }

    return report;
}

} // namespace e3fc::ir
