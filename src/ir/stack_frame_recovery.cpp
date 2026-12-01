#include "e3fc/ir/stack_frame_recovery.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <string>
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

[[nodiscard]] std::vector<IROperationId> collect_operations(const IRSSAFunctionResult& ssa)
{
    std::vector<IROperationId> result;
    std::unordered_set<std::uint32_t> seen;
    for (const auto& block : ssa.blocks)
    {
        for (const auto id : block.phi_operations)
            if (seen.insert(id.value()).second) result.push_back(id);
        for (const auto id : block.operations)
            if (seen.insert(id.value()).second) result.push_back(id);
    }
    return result;
}

[[nodiscard]] std::optional<std::uint32_t> gpr_index(const IRSSAVariable& variable)
{
    constexpr std::uint32_t register_width = 64U;
    if (variable.kind != IRSSAVariableKind::architectural_state_slice ||
        variable.state_space != "x86_64.gpr" ||
        variable.bit_offset % register_width != 0U ||
        variable.bit_width != register_width)
    {
        return std::nullopt;
    }
    return variable.bit_offset / register_width;
}

[[nodiscard]] std::optional<IRValueId> find_entry_rsp(const IRSSAFunctionResult& ssa)
{
    for (const auto& variable : ssa.variables)
    {
        if (gpr_index(variable) == 4U) return variable.entry_value;
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<std::int64_t> signed_literal(const BitVectorLiteral& literal) noexcept
{
    if (literal.bit_width == 0U || literal.bit_width > 64U || literal.words.empty())
        return std::nullopt;
    std::uint64_t raw = literal.words.front();
    if (literal.bit_width < 64U)
    {
        const auto mask = (std::uint64_t{1} << literal.bit_width) - 1U;
        raw &= mask;
        if (((raw >> (literal.bit_width - 1U)) & 1U) != 0U) raw |= ~mask;
    }
    return std::bit_cast<std::int64_t>(raw);
}

[[nodiscard]] std::optional<std::int64_t> constant_signed_value(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value_id)
{
    const auto* value = module.find_value(value_id);
    if (value == nullptr) return std::nullopt;
    if (value->kind == IRValueKind::constant && value->constant.has_value())
        return signed_literal(*value->constant);
    const auto* fact = dataflow.find_fact(value_id);
    if (fact != nullptr && fact->lattice == IRValueLatticeKind::constant && fact->constant.has_value())
        return signed_literal(*fact->constant);
    return std::nullopt;
}

[[nodiscard]] bool add_offset(
    std::int64_t left,
    std::int64_t right,
    std::int64_t& result) noexcept
{
    if ((right > 0 && left > std::numeric_limits<std::int64_t>::max() - right) ||
        (right < 0 && left < std::numeric_limits<std::int64_t>::min() - right))
    {
        return false;
    }
    result = left + right;
    return true;
}

struct StackCoordinate
{
    bool known = false;
    IRValueId base;
    std::int64_t offset = 0;
};

[[nodiscard]] StackCoordinate resolve_stack_coordinate(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value_id,
    IRValueId entry_rsp,
    std::size_t maximum_depth,
    std::set<IRValueId>& visited)
{
    if (!value_id.valid() || maximum_depth == 0U || !visited.insert(value_id).second)
        return {};
    if (value_id == entry_rsp) return StackCoordinate{true, entry_rsp, 0};

    const auto* value = module.find_value(value_id);
    if (value == nullptr || !value->defining_operation.has_value()) return {};
    const auto* operation = module.find_operation(*value->defining_operation);
    if (operation == nullptr) return {};

    if ((operation->opcode == IROpcode::copy || operation->opcode == IROpcode::bitcast) &&
        operation->operands.size() == 1U)
    {
        return resolve_stack_coordinate(module, dataflow, operation->operands.front(),
            entry_rsp, maximum_depth - 1U, visited);
    }

    if ((operation->opcode == IROpcode::add || operation->opcode == IROpcode::subtract) &&
        operation->operands.size() == 2U)
    {
        std::optional<std::int64_t> offset = constant_signed_value(
            module, dataflow, operation->operands[1]);
        IRValueId base_value = operation->operands[0];
        if (!offset.has_value() && operation->opcode == IROpcode::add)
        {
            offset = constant_signed_value(module, dataflow, operation->operands[0]);
            base_value = operation->operands[1];
        }
        if (!offset.has_value()) return {};
        if (operation->opcode == IROpcode::subtract)
        {
            if (operation->operands[0] != base_value ||
                *offset == std::numeric_limits<std::int64_t>::min()) return {};
            *offset = -*offset;
        }
        auto nested = resolve_stack_coordinate(module, dataflow, base_value,
            entry_rsp, maximum_depth - 1U, visited);
        if (!nested.known) return {};
        std::int64_t combined = 0;
        if (!add_offset(nested.offset, *offset, combined)) return {};
        nested.offset = combined;
        return nested;
    }

    if (operation->opcode == IROpcode::phi && !operation->operands.empty())
    {
        std::optional<StackCoordinate> common;
        for (const auto operand : operation->operands)
        {
            auto branch_visited = visited;
            const auto candidate = resolve_stack_coordinate(module, dataflow, operand,
                entry_rsp, maximum_depth - 1U, branch_visited);
            if (!candidate.known) return {};
            if (!common.has_value()) common = candidate;
            else if (common->base != candidate.base || common->offset != candidate.offset) return {};
        }
        return common.value_or(StackCoordinate{});
    }

    return {};
}

[[nodiscard]] std::uint64_t magnitude(std::int64_t value) noexcept
{
    if (value >= 0) return static_cast<std::uint64_t>(value);
    return static_cast<std::uint64_t>(-(value + 1)) + 1U;
}

[[nodiscard]] std::optional<std::uint64_t> access_size_bytes(std::uint32_t width_bits) noexcept
{
    if (width_bits == 0U) return std::nullopt;
    return (static_cast<std::uint64_t>(width_bits) + 7U) / 8U;
}

[[nodiscard]] IRStackSlotRegion classify_region(
    std::int64_t offset,
    std::uint64_t size_bytes,
    IRX64ABIKind abi,
    bool has_nonzero_stack_adjustment,
    bool has_dynamic_stack_adjustment,
    bool has_call_operations) noexcept
{
    std::int64_t end = 0;
    if (size_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
        !add_offset(offset, static_cast<std::int64_t>(size_bytes), end))
    {
        return IRStackSlotRegion::abi_boundary_overlap;
    }
    if (offset >= 0 && offset < 8)
    {
        return end <= 8
            ? IRStackSlotRegion::return_address
            : IRStackSlotRegion::abi_boundary_overlap;
    }
    if (offset < 0)
    {
        if (end > 0) return IRStackSlotRegion::abi_boundary_overlap;
        if (abi == IRX64ABIKind::system_v_amd64 && !has_nonzero_stack_adjustment &&
            !has_dynamic_stack_adjustment && offset >= -128 && end <= 0)
        {
            return has_call_operations
                ? IRStackSlotRegion::negative_stack_access_candidate
                : IRStackSlotRegion::sysv_red_zone_candidate;
        }
        return IRStackSlotRegion::local_frame_candidate;
    }

    if (abi == IRX64ABIKind::microsoft_x64)
    {
        if (offset >= 8 && end <= 40) return IRStackSlotRegion::microsoft_home_space;
        if (offset < 40 && end > 8)
            return IRStackSlotRegion::abi_boundary_overlap;
        if (offset >= 40) return IRStackSlotRegion::incoming_stack_argument_area;
    }
    else if (abi == IRX64ABIKind::system_v_amd64)
    {
        if (offset >= 8) return IRStackSlotRegion::incoming_stack_argument_area;
        return IRStackSlotRegion::abi_boundary_overlap;
    }
    return IRStackSlotRegion::positive_stack_access_candidate;
}

struct ReconstructedFacts
{
    std::optional<IRValueId> entry_rsp;
    std::vector<IRStackPointerAdjustment> adjustments;
    std::map<std::int64_t, IRStackSlotCandidate> slots;
    std::vector<IROperationId> unresolved_stack_memory_operations;
    std::optional<std::int64_t> minimum_rsp_offset;
    std::optional<std::int64_t> maximum_rsp_offset;
    std::uint64_t observed_extent = 0;
    bool has_dynamic_adjustment = false;
    bool has_nonzero_adjustment = false;
    bool has_call_operations = false;
    std::size_t dynamic_adjustment_count = 0;
    std::size_t stack_pointer_write_count = 0;
    std::size_t stack_reference_count = 0;
};

[[nodiscard]] ReconstructedFacts reconstruct_stack_facts(
    const IRModule& module,
    const IRSSAFunctionResult& ssa,
    const IRDataFlowResult& dataflow,
    IRX64ABIKind abi,
    std::size_t pointer_depth)
{
    ReconstructedFacts result;
    result.entry_rsp = find_entry_rsp(ssa);
    for (const auto operation_id : collect_operations(ssa))
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation != nullptr && operation->opcode == IROpcode::call)
            result.has_call_operations = true;
    }
    if (!result.entry_rsp.has_value()) return result;

    std::set<std::size_t> stack_pointer_variables;
    std::set<std::size_t> frame_pointer_variables;
    std::unordered_set<std::uint32_t> stack_base_values;
    for (std::size_t index = 0; index < ssa.variables.size(); ++index)
    {
        const auto register_index = gpr_index(ssa.variables[index]);
        if (!register_index.has_value()) continue;
        if (*register_index == 4U || *register_index == 5U)
        {
            stack_base_values.insert(ssa.variables[index].entry_value.value());
            if (*register_index == 4U) stack_pointer_variables.insert(index);
            else frame_pointer_variables.insert(index);
        }
    }

    for (const auto& definition : ssa.state_definitions)
    {
        if (stack_pointer_variables.contains(definition.variable_index))
        {
            ++result.stack_pointer_write_count;
            stack_base_values.insert(definition.version_value.value());
            const auto* write_operation = module.find_operation(definition.write_operation);
            if (write_operation != nullptr && !write_operation->operands.empty())
                stack_base_values.insert(write_operation->operands.front().value());
            std::set<IRValueId> visited;
            const auto coordinate = resolve_stack_coordinate(module, dataflow,
                definition.version_value, *result.entry_rsp, pointer_depth, visited);
            std::optional<std::int64_t> offset;
            if (coordinate.known && coordinate.base == *result.entry_rsp)
            {
                offset = coordinate.offset;
                result.minimum_rsp_offset = result.minimum_rsp_offset.has_value()
                    ? std::min(*result.minimum_rsp_offset, coordinate.offset) : coordinate.offset;
                result.maximum_rsp_offset = result.maximum_rsp_offset.has_value()
                    ? std::max(*result.maximum_rsp_offset, coordinate.offset) : coordinate.offset;
                if (coordinate.offset != 0) result.has_nonzero_adjustment = true;
                if (coordinate.offset < 0)
                    result.observed_extent = std::max(result.observed_extent, magnitude(coordinate.offset));
            }
            else
            {
                result.has_dynamic_adjustment = true;
                ++result.dynamic_adjustment_count;
            }
            result.adjustments.push_back(IRStackPointerAdjustment{
                definition.write_operation, definition.version_value, offset});
        }
        if (frame_pointer_variables.contains(definition.variable_index))
        {
            stack_base_values.insert(definition.version_value.value());
            const auto* write_operation = module.find_operation(definition.write_operation);
            if (write_operation != nullptr && !write_operation->operands.empty())
                stack_base_values.insert(write_operation->operands.front().value());
        }
    }

    for (const auto& clobber : ssa.state_clobbers)
    {
        if (stack_pointer_variables.contains(clobber.variable_index) ||
            frame_pointer_variables.contains(clobber.variable_index))
            stack_base_values.insert(clobber.unknown_value.value());
        if (stack_pointer_variables.contains(clobber.variable_index))
        {
            result.has_dynamic_adjustment = true;
            ++result.dynamic_adjustment_count;
        }
    }

    for (const auto& phi : ssa.phis)
    {
        if (stack_pointer_variables.contains(phi.variable_index) ||
            frame_pointer_variables.contains(phi.variable_index))
            stack_base_values.insert(phi.result.value());
    }

    for (const auto& reference : dataflow.memory_references)
    {
        if (reference.canonical_address_known && !reference.absolute_address_known &&
            reference.canonical_base == *result.entry_rsp)
        {
            const auto size = access_size_bytes(reference.access_width_bits);
            if (!size.has_value()) continue;
            auto [position, inserted] = result.slots.try_emplace(reference.canonical_offset);
            auto& slot = position->second;
            if (inserted) slot.offset_from_entry_rsp = reference.canonical_offset;
            slot.maximum_observed_access_size_bytes =
                std::max(slot.maximum_observed_access_size_bytes, *size);
            if (std::find(slot.access_widths_bits.begin(), slot.access_widths_bits.end(),
                          reference.access_width_bits) == slot.access_widths_bits.end())
                slot.access_widths_bits.push_back(reference.access_width_bits);
            if (std::find(slot.operations.begin(), slot.operations.end(), reference.operation) == slot.operations.end())
                slot.operations.push_back(reference.operation);
            switch (reference.kind)
            {
            case IRMemoryReferenceKind::load: ++slot.load_count; break;
            case IRMemoryReferenceKind::store:
            case IRMemoryReferenceKind::conditional_store: ++slot.store_count; break;
            case IRMemoryReferenceKind::atomic_read_modify_write: ++slot.atomic_count; break;
            }
            ++result.stack_reference_count;
            if (reference.canonical_offset < 0)
            {
                const auto depth = magnitude(reference.canonical_offset);
                result.observed_extent = std::max(result.observed_extent, depth);
            }
        }
        else if (stack_base_values.contains(reference.canonical_base.value()))
        {
            result.unresolved_stack_memory_operations.push_back(reference.operation);
        }
    }

    for (auto& [offset, slot] : result.slots)
    {
        std::sort(slot.access_widths_bits.begin(), slot.access_widths_bits.end());
        std::sort(slot.operations.begin(), slot.operations.end());
        slot.region = classify_region(offset, slot.maximum_observed_access_size_bytes, abi,
            result.has_nonzero_adjustment, result.has_dynamic_adjustment, result.has_call_operations);
    }
    std::sort(result.unresolved_stack_memory_operations.begin(),
              result.unresolved_stack_memory_operations.end());
    result.unresolved_stack_memory_operations.erase(
        std::unique(result.unresolved_stack_memory_operations.begin(),
                    result.unresolved_stack_memory_operations.end()),
        result.unresolved_stack_memory_operations.end());
    return result;
}

[[nodiscard]] IRStackFrameDiagnostic diagnostic(
    std::string message,
    std::optional<IROperationId> operation = std::nullopt,
    std::optional<IRValueId> value = std::nullopt)
{
    return IRStackFrameDiagnostic{std::move(message), operation, value};
}

[[nodiscard]] IRStackFrameResult create_result(
    const IRSSAFunctionResult& ssa,
    const IRDataFlowResult& dataflow,
    const IRABIRecoveryResult& abi_recovery,
    const ReconstructedFacts& facts,
    std::size_t pointer_expression_depth)
{
    IRStackFrameResult result;
    result.function = ssa.function;
    result.abi = abi_recovery.abi;
    result.entry_rsp_value = facts.entry_rsp;
    result.stack_pointer_adjustments = facts.adjustments;
    result.unresolved_stack_memory_operations = facts.unresolved_stack_memory_operations;
    result.minimum_rsp_offset_from_entry = facts.minimum_rsp_offset;
    result.maximum_rsp_offset_from_entry = facts.maximum_rsp_offset;
    result.observed_stack_extent_lower_bound_bytes = facts.observed_extent;
    result.has_dynamic_stack_pointer_adjustment = facts.has_dynamic_adjustment;
    result.has_call_operations = facts.has_call_operations;
    result.pointer_expression_depth = pointer_expression_depth;
    result.statistics.analyzed_operations = collect_operations(ssa).size();
    result.statistics.memory_references = dataflow.memory_references.size();
    result.statistics.entry_rsp_relative_references = facts.stack_reference_count;
    result.statistics.unresolved_stack_references = facts.unresolved_stack_memory_operations.size();
    result.statistics.stack_pointer_writes = facts.stack_pointer_write_count;
    result.statistics.dynamic_stack_pointer_writes = facts.dynamic_adjustment_count;
    result.statistics.stack_slots = facts.slots.size();
    result.slots.reserve(facts.slots.size());
    for (const auto& [offset, slot] : facts.slots)
    {
        (void)offset;
        result.slots.push_back(slot);
    }
    if (!facts.entry_rsp.has_value())
        result.diagnostics.push_back(diagnostic(
            "No full-width entry RSP SSA value was found; stack-relative recovery is unavailable."));
    if (facts.has_dynamic_adjustment)
        result.diagnostics.push_back(diagnostic(
            "At least one RSP definition could not be expressed as a constant offset from entry RSP."));
    if (!facts.unresolved_stack_memory_operations.empty())
        result.diagnostics.push_back(diagnostic(
            "Some accesses use a known RSP/RBP-derived base but could not be normalized to entry RSP."));
    if (facts.observed_extent != 0U)
        result.diagnostics.push_back(diagnostic(
            "Observed stack extent is a lower bound; unreferenced reserved space and alignment padding are not inferred."));
    return result;
}

[[nodiscard]] bool same_slot(
    const IRStackSlotCandidate& left,
    const IRStackSlotCandidate& right) noexcept
{
    return left.offset_from_entry_rsp == right.offset_from_entry_rsp &&
        left.maximum_observed_access_size_bytes == right.maximum_observed_access_size_bytes &&
        left.region == right.region && left.load_count == right.load_count &&
        left.store_count == right.store_count && left.atomic_count == right.atomic_count &&
        left.access_widths_bits == right.access_widths_bits && left.operations == right.operations;
}

} // namespace

IRResult<IRStackFrameResult> IRStackFrameAnalyzer::analyze(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRSSAFunctionResult& ssa,
    const IRDataFlowResult& dataflow,
    const IRABIRecoveryResult& abi_recovery,
    const IRStackFrameOptions& options) const
{
    if (!ssa.function.valid() || ssa.function != dataflow.function ||
        ssa.function != abi_recovery.function || discovery.find_function(ssa.function) == nullptr)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M11 requires matching, discovered SSA, data-flow, and ABI-recovery function identities."));
    }
    if (options.maximum_operation_count == 0U || options.maximum_memory_reference_count == 0U ||
        options.maximum_stack_slot_count == 0U || options.maximum_pointer_expression_depth == 0U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M11 analysis budgets must be non-zero."));
    }

    const auto operations = collect_operations(ssa);
    if (operations.size() > options.maximum_operation_count)
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M11 operation budget exceeded."));
    if (dataflow.memory_references.size() > options.maximum_memory_reference_count)
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M11 memory-reference budget exceeded."));

    if (!IRVerifier{}.verify(module).succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "M11 input module failed IR verification."));
    if (!IRCFGVerifier{}.verify(module, discovery).succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M11 input function-discovery graph failed CFG verification."));
    if (!IRSSAVerifier{}.verify(module, ssa).succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M11 input SSA result failed verification."));
    if (!IRDataFlowVerifier{}.verify(module, discovery, ssa, dataflow).succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M11 input data-flow result failed verification."));
    if (!IRABIRecoveryVerifier{}.verify(module, discovery, ssa, dataflow, abi_recovery).succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M11 input ABI recovery result failed verification."));

    const auto facts = reconstruct_stack_facts(module, ssa, dataflow, abi_recovery.abi,
        options.maximum_pointer_expression_depth);
    if (facts.slots.size() > options.maximum_stack_slot_count)
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M11 stack-slot budget exceeded."));
    return create_result(ssa, dataflow, abi_recovery, facts,
        options.maximum_pointer_expression_depth);
}

IRStackFrameVerificationReport IRStackFrameVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRSSAFunctionResult& ssa,
    const IRDataFlowResult& dataflow,
    const IRABIRecoveryResult& abi_recovery,
    const IRStackFrameResult& result) const
{
    IRStackFrameVerificationReport report;
    const auto add_error = [&report](std::string message,
                                     std::optional<IROperationId> operation = std::nullopt,
                                     std::optional<IRValueId> value = std::nullopt)
    {
        report.diagnostics.push_back(diagnostic(std::move(message), operation, value));
    };

    if (!ssa.function.valid() || result.function != ssa.function ||
        result.function != dataflow.function || result.function != abi_recovery.function ||
        discovery.find_function(result.function) == nullptr)
    {
        add_error("M11 result function identity does not match its analysis inputs.");
        return report;
    }
    if (!IRVerifier{}.verify(module).succeeded() ||
        !IRCFGVerifier{}.verify(module, discovery).succeeded() ||
        !IRSSAVerifier{}.verify(module, ssa).succeeded() ||
        !IRDataFlowVerifier{}.verify(module, discovery, ssa, dataflow).succeeded() ||
        !IRABIRecoveryVerifier{}.verify(module, discovery, ssa, dataflow, abi_recovery).succeeded())
    {
        add_error("M11 verifier received an invalid upstream analysis result.");
        return report;
    }
    if (result.abi != abi_recovery.abi)
        add_error("M11 ABI profile differs from the verified M10 result.");

    // Reconstruct all expected stack facts from the immutable upstream data.
    if (result.pointer_expression_depth == 0U)
    {
        add_error("M11 pointer-expression depth must be non-zero.");
        return report;
    }
    const auto facts = reconstruct_stack_facts(module, ssa, dataflow, abi_recovery.abi,
        result.pointer_expression_depth);
    if (result.entry_rsp_value != facts.entry_rsp)
        add_error("M11 entry-RSP identity does not match the SSA entry state value.");
    if (result.stack_pointer_adjustments.size() != facts.adjustments.size())
        add_error("M11 stack-pointer adjustment count is incomplete or fabricated.");
    else
    {
        for (std::size_t index = 0; index < facts.adjustments.size(); ++index)
        {
            const auto& actual = result.stack_pointer_adjustments[index];
            const auto& expected = facts.adjustments[index];
            if (actual.write_operation != expected.write_operation ||
                actual.version_value != expected.version_value ||
                actual.offset_from_entry_rsp != expected.offset_from_entry_rsp)
            {
                add_error("M11 stack-pointer adjustment lacks matching SSA state-write evidence.",
                    actual.write_operation, actual.version_value);
            }
        }
    }

    if (result.slots.size() != facts.slots.size())
        add_error("M11 stack-slot set is incomplete or contains fabricated slots.");
    else
    {
        std::size_t index = 0U;
        for (const auto& [offset, expected] : facts.slots)
        {
            (void)offset;
            if (!same_slot(result.slots[index], expected))
                add_error("M11 stack-slot properties do not match normalized memory references.");
            ++index;
        }
    }

    if (result.unresolved_stack_memory_operations != facts.unresolved_stack_memory_operations)
        add_error("M11 unresolved stack-access list does not match known RSP/RBP-derived references.");
    if (result.minimum_rsp_offset_from_entry != facts.minimum_rsp_offset ||
        result.maximum_rsp_offset_from_entry != facts.maximum_rsp_offset ||
        result.observed_stack_extent_lower_bound_bytes != facts.observed_extent ||
        result.has_dynamic_stack_pointer_adjustment != facts.has_dynamic_adjustment ||
        result.has_call_operations != facts.has_call_operations)
    {
        add_error("M11 frame extent or dynamic-stack summary is inconsistent with SSA and memory evidence.");
    }

    const auto expected_statistics = IRStackFrameStatistics{
        collect_operations(ssa).size(), dataflow.memory_references.size(),
        facts.stack_reference_count, facts.unresolved_stack_memory_operations.size(),
        facts.stack_pointer_write_count, facts.dynamic_adjustment_count, facts.slots.size()};
    const auto& actual = result.statistics;
    if (actual.analyzed_operations != expected_statistics.analyzed_operations ||
        actual.memory_references != expected_statistics.memory_references ||
        actual.entry_rsp_relative_references != expected_statistics.entry_rsp_relative_references ||
        actual.unresolved_stack_references != expected_statistics.unresolved_stack_references ||
        actual.stack_pointer_writes != expected_statistics.stack_pointer_writes ||
        actual.dynamic_stack_pointer_writes != expected_statistics.dynamic_stack_pointer_writes ||
        actual.stack_slots != expected_statistics.stack_slots)
    {
        add_error("M11 statistics do not match the independently reconstructed result.");
    }
    return report;
}

bool IRStackFrameVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

std::string_view to_string(IRStackSlotRegion region) noexcept
{
    switch (region)
    {
    case IRStackSlotRegion::return_address: return "return_address";
    case IRStackSlotRegion::sysv_red_zone_candidate: return "sysv_red_zone_candidate";
    case IRStackSlotRegion::local_frame_candidate: return "local_frame_candidate";
    case IRStackSlotRegion::negative_stack_access_candidate: return "negative_stack_access_candidate";
    case IRStackSlotRegion::microsoft_home_space: return "microsoft_home_space";
    case IRStackSlotRegion::incoming_stack_argument_area: return "incoming_stack_argument_area";
    case IRStackSlotRegion::positive_stack_access_candidate: return "positive_stack_access_candidate";
    case IRStackSlotRegion::abi_boundary_overlap: return "abi_boundary_overlap";
    }
    return "invalid";
}

} // namespace e3fc::ir
