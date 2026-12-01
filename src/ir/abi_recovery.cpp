#include "e3fc/ir/abi_recovery.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <limits>
#include <iterator>
#include <initializer_list>
#include <map>
#include <set>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "e3fc/ir/ir_verifier.hpp"

namespace e3fc::ir
{
namespace
{

[[nodiscard]] IRError make_error(IRErrorCode code, std::string message)
{
    return IRError{code, std::move(message)};
}

[[nodiscard]] std::string lowercase(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character)
    {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

[[nodiscard]] bool contains_any(
    const std::string& text,
    std::initializer_list<std::string_view> needles)
{
    return std::any_of(needles.begin(), needles.end(), [&text](std::string_view needle)
    {
        return text.find(needle) != std::string::npos;
    });
}

[[nodiscard]] IRX64ABIKind resolve_abi(
    const IRModule& module,
    const IRABIRecoveryOptions& options,
    bool& from_metadata)
{
    if (options.abi_override != IRX64ABIKind::unknown)
    {
        from_metadata = false;
        return options.abi_override;
    }

    from_metadata = true;
    const auto& metadata = module.metadata();
    const auto architecture = lowercase(metadata.architecture);
    const auto abi = lowercase(metadata.abi);
    const auto environment = lowercase(metadata.execution_environment);
    const bool architecture_is_x64 = contains_any(
        architecture, {"x86_64", "x86-64", "amd64", "x64"});
    const bool architecture_is_explicitly_other = !architecture.empty() && !architecture_is_x64;
    const bool abi_explicitly_names_x64 = contains_any(
        abi, {"amd64", "microsoft x64", "microsoft-x64", "win64", "ms-x64"});
    if (architecture_is_explicitly_other || (architecture.empty() && !abi_explicitly_names_x64))
    {
        from_metadata = false;
        return IRX64ABIKind::unknown;
    }
    if (contains_any(abi, {"microsoft", "windows", "win64", "ms-x64", "msvc"}) ||
        contains_any(environment, {"windows", "win32", "win64"}))
    {
        return IRX64ABIKind::microsoft_x64;
    }
    if (contains_any(abi, {"sysv", "system v", "systemv", "gnu", "elf"}) ||
        contains_any(environment, {"linux", "gnu", "freebsd", "unix"}))
    {
        return IRX64ABIKind::system_v_amd64;
    }
    from_metadata = false;
    return IRX64ABIKind::unknown;
}

struct RegisterDescription
{
    std::uint32_t index = 0;
    std::string name;
};

[[nodiscard]] std::vector<RegisterDescription> integer_argument_registers(IRX64ABIKind abi)
{
    if (abi == IRX64ABIKind::system_v_amd64)
    {
        return {{7U, "RDI"}, {6U, "RSI"}, {3U, "RDX"},
                {2U, "RCX"}, {8U, "R8"}, {9U, "R9"}};
    }
    if (abi == IRX64ABIKind::microsoft_x64)
    {
        return {{2U, "RCX"}, {3U, "RDX"}, {8U, "R8"}, {9U, "R9"}};
    }
    return {};
}

[[nodiscard]] std::size_t vector_argument_register_count(IRX64ABIKind abi)
{
    if (abi == IRX64ABIKind::system_v_amd64) return 8U;
    if (abi == IRX64ABIKind::microsoft_x64) return 4U;
    return 0U;
}

[[nodiscard]] std::optional<std::int64_t> first_stack_argument_offset(IRX64ABIKind abi)
{
    if (abi == IRX64ABIKind::system_v_amd64) return 8;
    if (abi == IRX64ABIKind::microsoft_x64) return 40;
    return std::nullopt;
}

[[nodiscard]] bool is_signed_operation(IROpcode opcode) noexcept
{
    return opcode == IROpcode::signed_divide || opcode == IROpcode::signed_remainder ||
        opcode == IROpcode::signed_less_than || opcode == IROpcode::signed_less_equal ||
        opcode == IROpcode::arithmetic_shift_right;
}

[[nodiscard]] bool is_unsigned_operation(IROpcode opcode) noexcept
{
    return opcode == IROpcode::unsigned_divide || opcode == IROpcode::unsigned_remainder ||
        opcode == IROpcode::unsigned_less_than || opcode == IROpcode::unsigned_less_equal ||
        opcode == IROpcode::logical_shift_right;
}

[[nodiscard]] bool is_floating_operation(IROpcode opcode) noexcept
{
    return opcode == IROpcode::floating_add || opcode == IROpcode::floating_subtract ||
        opcode == IROpcode::floating_multiply || opcode == IROpcode::floating_divide;
}

[[nodiscard]] const IROperation* find_function_operation(
    const IRModule& module,
    const std::unordered_set<std::uint32_t>& operation_ids,
    IROperationId id) noexcept
{
    if (!operation_ids.contains(id.value())) return nullptr;
    return module.find_operation(id);
}

[[nodiscard]] std::vector<IROperationId> collect_function_operations(
    const IRSSAFunctionResult& ssa)
{
    std::vector<IROperationId> operations;
    std::unordered_set<std::uint32_t> seen;
    for (const auto& block : ssa.blocks)
    {
        for (const auto operation : block.phi_operations)
        {
            if (seen.insert(operation.value()).second) operations.push_back(operation);
        }
        for (const auto operation : block.operations)
        {
            if (seen.insert(operation.value()).second) operations.push_back(operation);
        }
    }
    return operations;
}

[[nodiscard]] std::unordered_set<std::uint32_t> collect_function_operation_ids(
    const std::vector<IROperationId>& operations)
{
    std::unordered_set<std::uint32_t> ids;
    ids.reserve(operations.size());
    for (const auto operation : operations) ids.insert(operation.value());
    return ids;
}

[[nodiscard]] bool value_is_used(
    IRValueId value,
    const IRModule& module,
    const std::vector<IROperationId>& operations)
{
    for (const auto operation_id : operations)
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation != nullptr &&
            std::find(operation->operands.begin(), operation->operands.end(), value) != operation->operands.end())
        {
            return true;
        }
    }
    return false;
}

[[nodiscard]] IRRecoveredType recover_value_type(
    IRValueId value,
    const IRModule& module,
    const std::vector<IROperationId>& operations,
    const std::vector<IRMemoryReference>& memory_references,
    const IRABIRecoveryOptions& options)
{
    IRRecoveredType recovered;
    const auto* ir_value = module.find_value(value);
    const auto* value_type = ir_value != nullptr ? module.find_type(ir_value->type) : nullptr;
    if (value_type == nullptr) return recovered;

    recovered.bit_width = value_type->bit_width;
    if (value_type->kind == IRTypeKind::pointer)
    {
        recovered.kind = IRRecoveredTypeKind::pointer;
        recovered.confidence = IRTypeConfidence::high;
    }
    else if (value_type->kind == IRTypeKind::floating_point)
    {
        recovered.kind = IRRecoveredTypeKind::floating_point;
        recovered.floating_format = value_type->floating_format;
        recovered.confidence = IRTypeConfidence::high;
    }
    else if (value_type->kind == IRTypeKind::vector || value_type->kind == IRTypeKind::mask)
    {
        recovered.kind = IRRecoveredTypeKind::vector;
        recovered.element_count = value_type->element_count;
        if (value_type->element_type.valid())
        {
            const auto* element_type = module.find_type(value_type->element_type);
            if (element_type != nullptr) recovered.element_width_bits = element_type->bit_width;
        }
        recovered.confidence = IRTypeConfidence::high;
    }
    else if (value_type->kind == IRTypeKind::bit_vector)
    {
        recovered.kind = IRRecoveredTypeKind::integer;
        recovered.signedness = value_type->signedness;
        recovered.confidence = IRTypeConfidence::medium;
    }

    const auto add_evidence = [&recovered, &options](IRTypeEvidence evidence)
    {
        if (recovered.evidence.size() < options.maximum_type_evidence_per_value)
            recovered.evidence.push_back(std::move(evidence));
    };
    add_evidence(IRTypeEvidence{IRTypeEvidenceKind::observed_width, value, std::nullopt,
        "The value has an observed IR width of " + std::to_string(value_type->bit_width) + " bits."});

    // Follow only value-preserving SSA edges. This allows semantic evidence on
    // a read_state copy or phi to inform its incoming architectural value while
    // avoiding arbitrary taint propagation through computations.
    std::set<IRValueId> related_values{value};
    bool changed = true;
    for (std::size_t iteration = 0; changed && iteration < operations.size(); ++iteration)
    {
        changed = false;
        for (const auto operation_id : operations)
        {
            const auto* operation = module.find_operation(operation_id);
            if (operation == nullptr || !operation->result.has_value()) continue;
            const bool value_preserving = operation->opcode == IROpcode::copy ||
                operation->opcode == IROpcode::bitcast || operation->opcode == IROpcode::zero_extend ||
                operation->opcode == IROpcode::sign_extend || operation->opcode == IROpcode::truncate ||
                operation->opcode == IROpcode::phi || operation->opcode == IROpcode::select;
            if (!value_preserving) continue;
            const bool carries_value = std::any_of(operation->operands.begin(), operation->operands.end(),
                [&related_values](IRValueId operand)
                {
                    return related_values.contains(operand);
                });
            if (carries_value && related_values.insert(*operation->result).second) changed = true;
        }
    }

    bool saw_signed = false;
    bool saw_unsigned = false;
    bool saw_floating = false;
    bool saw_vector = false;
    bool saw_pointer_dereference = false;
    for (const auto operation_id : operations)
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation == nullptr) continue;
        const bool uses_related_value = std::any_of(
            operation->operands.begin(), operation->operands.end(),
            [&related_values](IRValueId operand) { return related_values.contains(operand); });
        if (!uses_related_value) continue;
        if (is_signed_operation(operation->opcode))
        {
            saw_signed = true;
            add_evidence(IRTypeEvidence{IRTypeEvidenceKind::signed_operation, value, operation_id,
                "An SSA copy or phi of this value reaches a signed integer operation."});
        }
        if (is_unsigned_operation(operation->opcode))
        {
            saw_unsigned = true;
            add_evidence(IRTypeEvidence{IRTypeEvidenceKind::unsigned_operation, value, operation_id,
                "An SSA copy or phi of this value reaches an unsigned integer operation."});
        }
        if (is_floating_operation(operation->opcode))
        {
            saw_floating = true;
            add_evidence(IRTypeEvidence{IRTypeEvidenceKind::floating_operation, value, operation_id,
                "An SSA copy or phi of this value reaches a floating-point operation."});
        }
        if (std::holds_alternative<IRVectorOperationAttributes>(operation->attributes) ||
            std::holds_alternative<IRAVXVectorOperationAttributes>(operation->attributes))
        {
            saw_vector = true;
            add_evidence(IRTypeEvidence{IRTypeEvidenceKind::vector_operation, value, operation_id,
                "An SSA copy or phi of this value reaches an operation with explicit vector semantics."});
        }
    }

    for (const auto& reference : memory_references)
    {
        if (related_values.contains(reference.pointer) || related_values.contains(reference.canonical_base))
        {
            saw_pointer_dereference = true;
            add_evidence(IRTypeEvidence{IRTypeEvidenceKind::pointer_dereference, value,
                reference.operation, "The value or a value-preserving SSA derivative is used as a memory address."});
        }
    }

    if (saw_pointer_dereference)
    {
        recovered.kind = IRRecoveredTypeKind::pointer;
        recovered.confidence = IRTypeConfidence::medium;
    }
    else if (saw_floating)
    {
        recovered.kind = IRRecoveredTypeKind::floating_point;
        recovered.confidence = IRTypeConfidence::medium;
    }
    else if (saw_vector)
    {
        recovered.kind = IRRecoveredTypeKind::vector;
        recovered.confidence = IRTypeConfidence::medium;
    }
    if (saw_signed != saw_unsigned && recovered.kind == IRRecoveredTypeKind::integer)
    {
        recovered.signedness = saw_signed
            ? IntegerSignedness::signed_integer
            : IntegerSignedness::unsigned_integer;
        recovered.confidence = IRTypeConfidence::medium;
    }
    else if (saw_signed && saw_unsigned && recovered.kind == IRRecoveredTypeKind::integer)
    {
        recovered.signedness = IntegerSignedness::signless;
        add_evidence(IRTypeEvidence{IRTypeEvidenceKind::observed_width, value, std::nullopt,
            "Both signed and unsigned uses exist; signedness remains unresolved."});
    }
    return recovered;
}

[[nodiscard]] std::optional<std::uint32_t> gpr_index_for_variable(
    const IRSSAVariable& variable)
{
    constexpr std::uint32_t register_width = 64U;
    if (variable.kind != IRSSAVariableKind::architectural_state_slice ||
        variable.state_space != "x86_64.gpr" || variable.bit_offset % register_width != 0U ||
        variable.bit_width == 0U || variable.bit_width > register_width)
    {
        return std::nullopt;
    }
    return variable.bit_offset / register_width;
}

[[nodiscard]] std::optional<std::uint32_t> vector_index_for_variable(
    const IRSSAVariable& variable)
{
    constexpr std::uint32_t register_width = 512U;
    if (variable.kind != IRSSAVariableKind::architectural_state_slice ||
        variable.state_space != "x86_64.vector" || variable.bit_offset % register_width != 0U ||
        variable.bit_width == 0U || variable.bit_width > register_width)
    {
        return std::nullopt;
    }
    return variable.bit_offset / register_width;
}

[[nodiscard]] IRResult<IRABIRecoveryResult> analyze_core(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRSSAFunctionResult& ssa,
    const IRDataFlowResult& dataflow,
    const IRABIRecoveryOptions& options)
{
    if (!ssa.function.valid() || ssa.function != dataflow.function ||
        discovery.find_function(ssa.function) == nullptr)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M10 requires matching, discovered SSA and data-flow function identities."));
    }
    if (options.maximum_operation_count == 0U || options.maximum_memory_reference_count == 0U ||
        options.maximum_structure_field_count == 0U || options.maximum_type_evidence_per_value == 0U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M10 analysis budgets must be non-zero."));
    }
    if (dataflow.memory_references.size() > options.maximum_memory_reference_count)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M10 memory-reference budget exceeded."));
    }

    const auto operations = collect_function_operations(ssa);
    if (operations.size() > options.maximum_operation_count)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M10 operation budget exceeded."));
    }
    const auto operation_ids = collect_function_operation_ids(operations);

    IRABIRecoveryResult result;
    result.function = ssa.function;
    result.abi = resolve_abi(module, options, result.abi_selected_from_metadata);
    result.analyzed_operations = operations.size();
    if (result.abi == IRX64ABIKind::unknown)
    {
        result.diagnostics.push_back(IRABIRecoveryDiagnostic{
            "The module does not identify SysV AMD64 or Microsoft x64. ABI-specific parameter locations are not assigned.",
            std::nullopt, std::nullopt});
    }

    std::map<std::uint32_t, std::vector<const IRSSAVariable*>> gpr_variables;
    std::map<std::uint32_t, std::vector<const IRSSAVariable*>> vector_variables;
    const IRSSAVariable* stack_pointer_variable = nullptr;
    for (const auto& variable : ssa.variables)
    {
        if (const auto index = gpr_index_for_variable(variable); index.has_value())
        {
            gpr_variables[*index].push_back(&variable);
            if (*index == 4U && variable.bit_width == 64U) stack_pointer_variable = &variable;
        }
        if (const auto index = vector_index_for_variable(variable); index.has_value())
            vector_variables[*index].push_back(&variable);
    }

    const auto find_used_entry_value = [&](const std::vector<const IRSSAVariable*>& variables)
        -> const IRSSAVariable*
    {
        const IRSSAVariable* selected = nullptr;
        for (const auto* variable : variables)
        {
            if (variable == nullptr || !value_is_used(variable->entry_value, module, operations)) continue;
            if (selected == nullptr || variable->bit_width > selected->bit_width) selected = variable;
        }
        return selected;
    };

    if (result.abi != IRX64ABIKind::unknown)
    {
        const auto gp_registers = integer_argument_registers(result.abi);
        for (std::size_t register_position = 0; register_position < gp_registers.size(); ++register_position)
        {
            const auto variables = gpr_variables.find(gp_registers[register_position].index);
            if (variables == gpr_variables.end()) continue;
            const auto* variable = find_used_entry_value(variables->second);
            if (variable == nullptr) continue;
            IRRecoveredArgument argument;
            argument.location_kind = IRABIArgumentLocationKind::general_purpose_register;
            argument.location_index = static_cast<std::uint32_t>(register_position);
            argument.location = gp_registers[register_position].name;
            argument.value = variable->entry_value;
            argument.observed_width_bits = variable->bit_width;
            argument.type = recover_value_type(variable->entry_value, module, operations,
                dataflow.memory_references, options);
            argument.type.evidence.push_back(IRTypeEvidence{IRTypeEvidenceKind::abi_location,
                variable->entry_value, std::nullopt,
                "The value is the used entry version of the ABI argument register."});
            result.arguments.push_back(std::move(argument));
            ++result.used_entry_state_values;
        }

        for (std::uint32_t register_index = 0;
             register_index < vector_argument_register_count(result.abi); ++register_index)
        {
            const auto variables = vector_variables.find(register_index);
            if (variables == vector_variables.end()) continue;
            const auto* variable = find_used_entry_value(variables->second);
            if (variable == nullptr) continue;
            IRRecoveredArgument argument;
            argument.location_kind = IRABIArgumentLocationKind::vector_register;
            argument.location_index = register_index;
            argument.location = "XMM" + std::to_string(register_index);
            argument.value = variable->entry_value;
            argument.observed_width_bits = variable->bit_width;
            argument.type = recover_value_type(variable->entry_value, module, operations,
                dataflow.memory_references, options);
            if (argument.type.kind == IRRecoveredTypeKind::integer)
            {
                // XMM placement alone cannot distinguish a scalar FP value
                // from a packed vector or an opaque 128-bit payload.
                argument.type.kind = IRRecoveredTypeKind::unknown;
                argument.type.signedness = IntegerSignedness::signless;
                argument.type.confidence = IRTypeConfidence::low;
            }
            argument.type.evidence.push_back(IRTypeEvidence{IRTypeEvidenceKind::abi_location,
                variable->entry_value, std::nullopt,
                "The value is the used entry version of an ABI XMM argument register; register placement alone does not distinguish scalar FP from vector data."});
            result.arguments.push_back(std::move(argument));
            ++result.used_entry_state_values;
        }

        const auto stack_start = first_stack_argument_offset(result.abi);
        if (stack_start.has_value() && stack_pointer_variable != nullptr)
        {
            struct StackSlotObservation
            {
                std::uint32_t width_bits = 0;
                IRValueId loaded_value;
            };
            std::map<std::int64_t, StackSlotObservation> stack_slots;
            for (const auto& reference : dataflow.memory_references)
            {
                if (reference.kind != IRMemoryReferenceKind::load ||
                    !reference.canonical_address_known ||
                    reference.canonical_base != stack_pointer_variable->entry_value ||
                    reference.canonical_offset < *stack_start || reference.access_width_bits == 0U)
                {
                    continue;
                }
                const auto* load = module.find_operation(reference.operation);
                if (load == nullptr || !load->result.has_value()) continue;
                auto [iterator, inserted] = stack_slots.emplace(reference.canonical_offset,
                    StackSlotObservation{reference.access_width_bits, *load->result});
                if (!inserted && reference.access_width_bits > iterator->second.width_bits)
                {
                    iterator->second = StackSlotObservation{reference.access_width_bits, *load->result};
                }
            }
            for (const auto& [offset, observation] : stack_slots)
            {
                if (offset > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max()))
                    continue;
                IRRecoveredArgument argument;
                argument.location_kind = IRABIArgumentLocationKind::stack_slot;
                argument.location_index = static_cast<std::uint32_t>(offset);
                argument.location = "[entry RSP + " + std::to_string(offset) + "]";
                argument.value = observation.loaded_value;
                argument.observed_width_bits = observation.width_bits;
                argument.stack_offset_bytes = offset;
                argument.type = recover_value_type(argument.value, module, operations,
                    dataflow.memory_references, options);
                argument.type.evidence.push_back(IRTypeEvidence{IRTypeEvidenceKind::abi_location,
                    argument.value, std::nullopt,
                    "The value is loaded from the ABI-defined incoming stack-argument region."});
                result.arguments.push_back(std::move(argument));
            }
        }
    }

    // Recover local return-register writes that occur in the same basic block
    // before a return. Cross-block reaching definitions are intentionally not
    // guessed in this milestone.
    for (const auto& block : ssa.blocks)
    {
        std::optional<std::pair<IRValueId, IROperationId>> rax_write;
        std::optional<std::pair<IRValueId, IROperationId>> xmm0_write;
        for (const auto operation_id : block.operations)
        {
            const auto* operation = find_function_operation(module, operation_ids, operation_id);
            if (operation == nullptr) continue;
            if (operation->opcode == IROpcode::write_state && operation->operands.size() == 1U)
            {
                const auto* state = std::get_if<IRStateAccessAttributes>(&operation->attributes);
                if (state != nullptr && state->bit_offset == 0U && state->bit_width != 0U)
                {
                    if (state->state_space == "x86_64.gpr")
                        rax_write = std::pair{operation->operands[0], operation_id};
                    else if (state->state_space == "x86_64.vector")
                        xmm0_write = std::pair{operation->operands[0], operation_id};
                }
            }
            if (operation->opcode != IROpcode::return_from_function) continue;
            if (rax_write.has_value())
            {
                auto type = recover_value_type(rax_write->first, module, operations,
                    dataflow.memory_references, options);
                type.evidence.push_back(IRTypeEvidence{IRTypeEvidenceKind::return_register,
                    rax_write->first, rax_write->second,
                    "RAX was written in this block before the return operation."});
                result.returns.push_back(IRRecoveredReturn{
                    "RAX", rax_write->first, rax_write->second, std::move(type)});
            }
            if (xmm0_write.has_value())
            {
                auto type = recover_value_type(xmm0_write->first, module, operations,
                    dataflow.memory_references, options);
                type.evidence.push_back(IRTypeEvidence{IRTypeEvidenceKind::return_register,
                    xmm0_write->first, xmm0_write->second,
                    "XMM0 was written in this block before the return operation."});
                result.returns.push_back(IRRecoveredReturn{
                    "XMM0", xmm0_write->first, xmm0_write->second, std::move(type)});
            }
            rax_write.reset();
            xmm0_write.reset();
        }
    }

    // Infer structure-like field layouts only when at least two distinct,
    // non-negative constant offsets share one incoming pointer base.
    for (const auto& argument : result.arguments)
    {
        if (argument.location_kind == IRABIArgumentLocationKind::stack_slot) continue;
        std::map<std::uint64_t, IRRecoveredStructureField> fields;
        for (const auto& reference : dataflow.memory_references)
        {
            if (!reference.canonical_address_known || reference.canonical_offset < 0 ||
                reference.access_width_bits == 0U ||
                (reference.canonical_base != argument.value && reference.pointer != argument.value))
            {
                continue;
            }
            const auto offset = static_cast<std::uint64_t>(reference.canonical_offset);
            auto [iterator, inserted] = fields.emplace(offset, IRRecoveredStructureField{
                offset, reference.access_width_bits, 0U});
            if (!inserted) iterator->second.access_width_bits = std::max(
                iterator->second.access_width_bits, reference.access_width_bits);
            ++iterator->second.access_count;
        }
        if (fields.size() < 2U) continue;
        if (fields.size() > options.maximum_structure_field_count)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M10 structure-field budget exceeded."));
        }
        IRRecoveredStructureLayout layout;
        layout.base_argument = argument.value;
        std::uint64_t minimum_size = 0U;
        for (const auto& [offset, field] : fields)
        {
            layout.fields.push_back(field);
            const auto field_bytes = (static_cast<std::uint64_t>(field.access_width_bits) + 7U) / 8U;
            if (offset <= std::numeric_limits<std::uint64_t>::max() - field_bytes)
                minimum_size = std::max(minimum_size, offset + field_bytes);
        }
        layout.minimum_observed_size_bytes = minimum_size;
        layout.confidence = IRTypeConfidence::low;
        result.structure_layouts.push_back(std::move(layout));
    }

    std::stable_sort(result.arguments.begin(), result.arguments.end(),
        [](const IRRecoveredArgument& left, const IRRecoveredArgument& right)
        {
            if (left.location_kind != right.location_kind)
                return left.location_kind < right.location_kind;
            if (left.location_kind == IRABIArgumentLocationKind::stack_slot)
                return left.stack_offset_bytes.value_or(0) < right.stack_offset_bytes.value_or(0);
            return left.location_index < right.location_index;
        });

    return result;
}

} // namespace

const IRRecoveredArgument* IRABIRecoveryResult::find_argument(IRValueId value) const noexcept
{
    const auto iterator = std::find_if(arguments.begin(), arguments.end(), [value](const auto& argument)
    {
        return argument.value == value;
    });
    return iterator != arguments.end() ? &*iterator : nullptr;
}

bool IRABIRecoveryVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRResult<IRABIRecoveryResult> IRABIRecoveryAnalyzer::analyze(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRSSAFunctionResult& ssa,
    const IRDataFlowResult& dataflow,
    const IRABIRecoveryOptions& options) const
{
    const auto ir_report = IRVerifier{}.verify(module);
    if (!ir_report.succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "M10 rejected an invalid IR module."));
    const auto cfg_report = IRCFGVerifier{}.verify(module, discovery);
    if (!cfg_report.succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "M10 rejected an invalid control-flow graph."));
    const auto ssa_report = IRSSAVerifier{}.verify(module, ssa);
    if (!ssa_report.succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "M10 rejected an invalid SSA result."));
    const auto dataflow_report = IRDataFlowVerifier{}.verify(module, discovery, ssa, dataflow);
    if (!dataflow_report.succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "M10 rejected an invalid M9 data-flow result."));
    return analyze_core(module, discovery, ssa, dataflow, options);
}

IRABIRecoveryVerificationReport IRABIRecoveryVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRSSAFunctionResult& ssa,
    const IRDataFlowResult& dataflow,
    const IRABIRecoveryResult& result) const
{
    IRABIRecoveryVerificationReport report;
    const auto add_error = [&report](std::string message,
                                     std::optional<IRValueId> value = std::nullopt,
                                     std::optional<IROperationId> operation = std::nullopt)
    {
        report.diagnostics.push_back(IRABIRecoveryDiagnostic{
            std::move(message), value, operation});
    };
    if (result.function != ssa.function || result.function != dataflow.function ||
        discovery.find_function(result.function) == nullptr)
    {
        add_error("M10 result does not identify the supplied discovered SSA function.");
        return report;
    }

    bool selected_from_metadata = false;
    IRABIRecoveryOptions options;
    const auto expected_abi = resolve_abi(module, options, selected_from_metadata);
    if ((result.abi_selected_from_metadata && result.abi != expected_abi) ||
        (result.abi == IRX64ABIKind::unknown && expected_abi != IRX64ABIKind::unknown))
    {
        add_error("The selected ABI does not match its claimed metadata provenance.");
    }
    if (result.abi_selected_from_metadata && !selected_from_metadata)
        add_error("The result claims metadata selection without a recognized metadata ABI.");

    const auto operations = collect_function_operations(ssa);
    const auto operation_ids = collect_function_operation_ids(operations);
    const auto verify_type_candidate = [&](IRValueId value, const IRRecoveredType& recovered_type)
    {
        const auto* record = module.find_value(value);
        const auto* actual_type = record != nullptr ? module.find_type(record->type) : nullptr;
        if (actual_type == nullptr || actual_type->bit_width != recovered_type.bit_width)
        {
            add_error("A recovered type width does not match its referenced IR value.", value);
            return;
        }
        bool has_signed_evidence = false;
        bool has_unsigned_evidence = false;
        bool has_floating_evidence = false;
        bool has_vector_evidence = false;
        bool has_pointer_evidence = false;
        for (const auto& evidence : recovered_type.evidence)
        {
            if (evidence.value.has_value() && module.find_value(*evidence.value) == nullptr)
                add_error("Type evidence references an invalid IR value.", *evidence.value);
            const IROperation* evidence_operation = nullptr;
            if (evidence.operation.has_value())
            {
                evidence_operation = module.find_operation(*evidence.operation);
                if (evidence_operation == nullptr || !operation_ids.contains(evidence.operation->value()))
                {
                    add_error("Type evidence references an operation outside the selected function.",
                        value, evidence.operation);
                    continue;
                }
            }
            switch (evidence.kind)
            {
            case IRTypeEvidenceKind::signed_operation:
                has_signed_evidence = evidence_operation != nullptr &&
                    is_signed_operation(evidence_operation->opcode);
                if (!has_signed_evidence)
                    add_error("Signedness evidence is not backed by a signed operation.",
                        value, evidence.operation);
                break;
            case IRTypeEvidenceKind::unsigned_operation:
                has_unsigned_evidence = evidence_operation != nullptr &&
                    is_unsigned_operation(evidence_operation->opcode);
                if (!has_unsigned_evidence)
                    add_error("Unsignedness evidence is not backed by an unsigned operation.",
                        value, evidence.operation);
                break;
            case IRTypeEvidenceKind::floating_operation:
                has_floating_evidence = evidence_operation != nullptr &&
                    is_floating_operation(evidence_operation->opcode);
                if (!has_floating_evidence)
                    add_error("Floating-point type evidence is not backed by a floating operation.",
                        value, evidence.operation);
                break;
            case IRTypeEvidenceKind::vector_operation:
                has_vector_evidence = evidence_operation != nullptr &&
                    (std::holds_alternative<IRVectorOperationAttributes>(evidence_operation->attributes) ||
                     std::holds_alternative<IRAVXVectorOperationAttributes>(evidence_operation->attributes));
                if (!has_vector_evidence)
                    add_error("Vector type evidence is not backed by vector operation attributes.",
                        value, evidence.operation);
                break;
            case IRTypeEvidenceKind::pointer_dereference:
                has_pointer_evidence = evidence.operation.has_value() &&
                    std::any_of(dataflow.memory_references.begin(), dataflow.memory_references.end(),
                        [&evidence](const IRMemoryReference& reference)
                        {
                            return reference.operation == *evidence.operation && evidence.value.has_value() &&
                                (reference.pointer == *evidence.value || reference.canonical_base == *evidence.value);
                        });
                if (!has_pointer_evidence)
                    add_error("Pointer type evidence is not backed by its referenced memory access.",
                        value, evidence.operation);
                break;
            case IRTypeEvidenceKind::observed_width:
            case IRTypeEvidenceKind::abi_location:
            case IRTypeEvidenceKind::return_register:
            case IRTypeEvidenceKind::memory_field_access:
                break;
            }
        }
        if (recovered_type.signedness == IntegerSignedness::signed_integer &&
            actual_type->signedness != IntegerSignedness::signed_integer && !has_signed_evidence)
            add_error("A signed type candidate has no signedness evidence.", value);
        if (recovered_type.signedness == IntegerSignedness::unsigned_integer &&
            actual_type->signedness != IntegerSignedness::unsigned_integer && !has_unsigned_evidence)
            add_error("An unsigned type candidate has no signedness evidence.", value);
        if (recovered_type.kind == IRRecoveredTypeKind::pointer &&
            actual_type->kind != IRTypeKind::pointer && !has_pointer_evidence)
            add_error("A pointer type candidate has neither a pointer IR type nor a memory-use proof.", value);
        if (recovered_type.kind == IRRecoveredTypeKind::floating_point &&
            actual_type->kind != IRTypeKind::floating_point && !has_floating_evidence)
            add_error("A floating-point type candidate has no floating-point evidence.", value);
        if (recovered_type.kind == IRRecoveredTypeKind::vector &&
            actual_type->kind != IRTypeKind::vector && actual_type->kind != IRTypeKind::mask && !has_vector_evidence)
            add_error("A vector type candidate has no vector evidence.", value);
        if (recovered_type.kind == IRRecoveredTypeKind::integer && actual_type->kind != IRTypeKind::bit_vector)
            add_error("An integer type candidate does not reference a bit-vector IR value.", value);
    };
    std::set<std::string> locations;
    const auto gp_registers = integer_argument_registers(result.abi);
    const auto stack_start = first_stack_argument_offset(result.abi);
    const auto stack_pointer = std::find_if(ssa.variables.begin(), ssa.variables.end(),
        [](const IRSSAVariable& variable)
        {
            return variable.kind == IRSSAVariableKind::architectural_state_slice &&
                variable.state_space == "x86_64.gpr" && variable.bit_offset == 4U * 64U &&
                variable.bit_width == 64U;
        });

    for (const auto& argument : result.arguments)
    {
        if (!argument.value.valid() || module.find_value(argument.value) == nullptr)
        {
            add_error("An argument references an invalid entry value.", argument.value);
            continue;
        }
        verify_type_candidate(argument.value, argument.type);
        if (!locations.insert(argument.location).second)
            add_error("Two recovered arguments claim the same ABI location.", argument.value);

        if (argument.location_kind == IRABIArgumentLocationKind::general_purpose_register)
        {
            if (argument.location_index >= gp_registers.size())
            {
                add_error("A general-purpose argument register index is outside the selected ABI sequence.",
                    argument.value);
                continue;
            }
            const auto register_index = gp_registers[argument.location_index].index;
            const auto variable = std::find_if(ssa.variables.begin(), ssa.variables.end(),
                [register_index, &argument](const IRSSAVariable& item)
                {
                    const auto index = gpr_index_for_variable(item);
                    return index.has_value() && *index == register_index &&
                        item.entry_value == argument.value;
                });
            if (variable == ssa.variables.end() || argument.location != gp_registers[argument.location_index].name ||
                !value_is_used(argument.value, module, operations))
            {
                add_error("A recovered general-purpose argument lacks matching used entry-state evidence.",
                    argument.value);
            }
        }
        else if (argument.location_kind == IRABIArgumentLocationKind::vector_register)
        {
            if (argument.location_index >= vector_argument_register_count(result.abi))
            {
                add_error("A vector argument register index is outside the selected ABI sequence.",
                    argument.value);
                continue;
            }
            const auto expected_location = "XMM" + std::to_string(argument.location_index);
            const auto variable = std::find_if(ssa.variables.begin(), ssa.variables.end(),
                [&argument](const IRSSAVariable& item)
                {
                    const auto index = vector_index_for_variable(item);
                    return index.has_value() && *index == argument.location_index &&
                        item.entry_value == argument.value;
                });
            if (variable == ssa.variables.end() || argument.location != expected_location ||
                !value_is_used(argument.value, module, operations))
            {
                add_error("A recovered vector argument lacks matching used entry-state evidence.",
                    argument.value);
            }
        }
        else
        {
            if (!stack_start.has_value() || !argument.stack_offset_bytes.has_value() ||
                *argument.stack_offset_bytes < *stack_start || stack_pointer == ssa.variables.end())
            {
                add_error("A recovered stack argument lacks a valid ABI stack-base/offset description.",
                    argument.value);
                continue;
            }
            const auto expected_location = "[entry RSP + " +
                std::to_string(*argument.stack_offset_bytes) + "]";
            if (argument.location != expected_location)
                add_error("A recovered stack argument location string does not match its offset.",
                    argument.value);
            const auto reference = std::find_if(dataflow.memory_references.begin(),
                dataflow.memory_references.end(), [&argument, &stack_pointer, &module](const IRMemoryReference& item)
                {
                    const auto* load = module.find_operation(item.operation);
                    return item.kind == IRMemoryReferenceKind::load && item.canonical_address_known &&
                        item.canonical_base == stack_pointer->entry_value &&
                        item.canonical_offset == *argument.stack_offset_bytes &&
                        item.access_width_bits == argument.observed_width_bits && load != nullptr &&
                        load->result == argument.value;
                });
            if (reference == dataflow.memory_references.end())
                add_error("A recovered stack argument has no matching incoming stack load result.",
                    argument.value);
        }
    }

    for (const auto& recovered_return : result.returns)
    {
        const auto* write = module.find_operation(recovered_return.write_operation);
        if (write == nullptr || !operation_ids.contains(recovered_return.write_operation.value()) ||
            write->opcode != IROpcode::write_state || write->operands.size() != 1U ||
            write->operands[0] != recovered_return.value)
        {
            add_error("A recovered return value is not backed by its state-write operation.",
                recovered_return.value, recovered_return.write_operation);
            continue;
        }
        verify_type_candidate(recovered_return.value, recovered_return.type);
        const auto* state = std::get_if<IRStateAccessAttributes>(&write->attributes);
        const bool valid_location = state != nullptr && state->bit_offset == 0U &&
            ((recovered_return.location == "RAX" && state->state_space == "x86_64.gpr") ||
             (recovered_return.location == "XMM0" && state->state_space == "x86_64.vector"));
        if (!valid_location)
            add_error("A recovered return register does not match its state-write attributes.",
                recovered_return.value, recovered_return.write_operation);

        bool followed_by_return = false;
        for (const auto& block : ssa.blocks)
        {
            const auto write_position = std::find(block.operations.begin(), block.operations.end(),
                recovered_return.write_operation);
            if (write_position == block.operations.end()) continue;
            for (auto iterator = std::next(write_position); iterator != block.operations.end(); ++iterator)
            {
                const auto* operation = module.find_operation(*iterator);
                if (operation != nullptr && operation->opcode == IROpcode::return_from_function)
                {
                    followed_by_return = true;
                    break;
                }
            }
            break;
        }
        if (!followed_by_return)
            add_error("A recovered return-register write is not followed by a return in the same block.",
                recovered_return.value, recovered_return.write_operation);
    }

    for (const auto& layout : result.structure_layouts)
    {
        if (result.find_argument(layout.base_argument) == nullptr || layout.fields.size() < 2U)
        {
            add_error("A structure-like layout has no matching pointer argument or fewer than two fields.",
                layout.base_argument);
            continue;
        }
        for (const auto& field : layout.fields)
        {
            const auto supported = std::count_if(dataflow.memory_references.begin(),
                dataflow.memory_references.end(), [&layout, &field](const IRMemoryReference& reference)
                {
                    return reference.canonical_address_known && reference.canonical_offset >= 0 &&
                        static_cast<std::uint64_t>(reference.canonical_offset) == field.offset_bytes &&
                        (reference.canonical_base == layout.base_argument || reference.pointer == layout.base_argument) &&
                        reference.access_width_bits == field.access_width_bits;
                });
            if (supported < static_cast<std::ptrdiff_t>(field.access_count))
                add_error("A structure field access count exceeds its supporting memory references.",
                    layout.base_argument);
        }
    }

    return report;
}

std::string_view to_string(IRX64ABIKind kind) noexcept
{
    switch (kind)
    {
    case IRX64ABIKind::unknown: return "unknown";
    case IRX64ABIKind::system_v_amd64: return "System V AMD64";
    case IRX64ABIKind::microsoft_x64: return "Microsoft x64";
    }
    return "invalid";
}

std::string_view to_string(IRRecoveredTypeKind kind) noexcept
{
    switch (kind)
    {
    case IRRecoveredTypeKind::unknown: return "unknown";
    case IRRecoveredTypeKind::integer: return "integer";
    case IRRecoveredTypeKind::floating_point: return "floating-point";
    case IRRecoveredTypeKind::pointer: return "pointer";
    case IRRecoveredTypeKind::vector: return "vector";
    }
    return "invalid";
}

std::string_view to_string(IRTypeConfidence confidence) noexcept
{
    switch (confidence)
    {
    case IRTypeConfidence::low: return "low";
    case IRTypeConfidence::medium: return "medium";
    case IRTypeConfidence::high: return "high";
    }
    return "invalid";
}

} // namespace e3fc::ir
