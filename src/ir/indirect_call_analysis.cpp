#include "e3fc/ir/indirect_call_analysis.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "e3fc/ir/ir_verifier.hpp"

namespace e3fc::ir
{
namespace
{

[[nodiscard]] IRError make_error(IRErrorCode code, std::string message)
{
    return IRError{code, std::move(message)};
}

struct FunctionInputView
{
    const IRSSAFunctionResult* ssa = nullptr;
    const IRDataFlowResult* dataflow = nullptr;
};

using InputMap = std::unordered_map<std::uint32_t, FunctionInputView>;

struct ConstantAddress
{
    std::uint64_t value = 0;
    bool from_module = false;
};

struct TraceWorkItem
{
    IRValueId value;
    std::vector<IRIndirectCallEvidenceStep> path;
    std::size_t depth = 0;
};

[[nodiscard]] std::vector<IROperationId> collect_operations(const IRSSAFunctionResult& ssa)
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

[[nodiscard]] std::optional<std::uint64_t> literal_u64(
    const BitVectorLiteral& literal) noexcept
{
    if (literal.bit_width == 0U || literal.bit_width > 64U ||
        !literal.has_canonical_storage() || literal.words.empty())
        return std::nullopt;
    return literal.words.front();
}

[[nodiscard]] std::optional<ConstantAddress> constant_address(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value) noexcept
{
    const auto* record = module.find_value(value);
    if (record == nullptr) return std::nullopt;
    if (record->constant.has_value())
    {
        const auto address = literal_u64(*record->constant);
        if (address.has_value()) return ConstantAddress{*address, true};
    }
    const auto* fact = dataflow.find_fact(value);
    if (fact == nullptr || fact->lattice != IRValueLatticeKind::constant ||
        !fact->constant.has_value())
        return std::nullopt;
    const auto address = literal_u64(*fact->constant);
    if (!address.has_value()) return std::nullopt;
    return ConstantAddress{*address, false};
}

[[nodiscard]] bool is_zero_constant(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value) noexcept
{
    const auto constant = constant_address(module, dataflow, value);
    return constant.has_value() && constant->value == 0U;
}

[[nodiscard]] std::optional<IROperationId> find_call_operation(
    const IRModule& module,
    const IRSSAFunctionResult& ssa,
    IRSourceInstructionId source,
    bool& ambiguous)
{
    std::optional<IROperationId> selected;
    ambiguous = false;
    for (const auto& block : ssa.blocks)
    {
        for (const auto operation_id : block.operations)
        {
            const auto* operation = module.find_operation(operation_id);
            if (operation == nullptr || operation->opcode != IROpcode::call ||
                std::find(operation->provenance.source_instructions.begin(),
                    operation->provenance.source_instructions.end(), source) ==
                    operation->provenance.source_instructions.end())
                continue;
            if (selected.has_value())
            {
                ambiguous = true;
                return std::nullopt;
            }
            selected = operation_id;
        }
    }
    return selected;
}

void add_incomplete_reason(IRIndirectCallSiteResult& site, std::string reason)
{
    if (std::find(site.incomplete_reasons.begin(), site.incomplete_reasons.end(), reason) ==
        site.incomplete_reasons.end())
        site.incomplete_reasons.push_back(std::move(reason));
}

[[nodiscard]] IRIndirectCallResolution classify_resolution(
    const IRIndirectCallSiteResult& site) noexcept
{
    if (site.candidates.size() > 1U) return IRIndirectCallResolution::ambiguous_targets;
    if (!site.candidate_set_complete) return IRIndirectCallResolution::incomplete;
    if (site.candidates.size() == 1U) return IRIndirectCallResolution::unique_target;
    return IRIndirectCallResolution::no_function_candidate;
}

[[nodiscard]] IRResult<void> validate_inputs(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRIndirectCallFunctionInput> functions,
    const IRIndirectCallOptions& options,
    InputMap& input_map,
    std::size_t& total_operations)
{
    if (options.maximum_function_count == 0U || options.maximum_call_edge_count == 0U ||
        options.maximum_operation_count == 0U || options.maximum_value_visits_per_site == 0U ||
        options.maximum_total_value_visits == 0U ||
        options.maximum_candidate_functions_per_site == 0U || options.maximum_trace_depth == 0U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M13 analysis budgets must be non-zero."));
    }
    if (discovery.functions.size() > options.maximum_function_count ||
        discovery.call_graph_edges.size() > options.maximum_call_edge_count)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M13 function or call-edge budget exceeded."));
    }
    const IRCFGVerifier cfg_verifier;
    if (!cfg_verifier.verify(module, discovery).succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M13 requires a verified function-discovery/call-graph result."));

    for (const auto& input : functions)
    {
        if (input.ssa == nullptr || input.dataflow == nullptr)
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Each M13 function input requires SSA and data-flow results."));
        const auto function = input.ssa->function;
        if (!function.valid() || input.dataflow->function != function ||
            discovery.find_function(function) == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M13 per-function analyses must identify the same discovered function."));
        }
        if (input_map.contains(function.value()))
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M13 received duplicate per-function analysis inputs."));

        const IRSSAVerifier ssa_verifier;
        if (!ssa_verifier.verify(module, *input.ssa).succeeded())
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M13 requires verified SSA input for every supplied function."));
        const IRDataFlowVerifier dataflow_verifier;
        if (!dataflow_verifier.verify(module, discovery, *input.ssa, *input.dataflow).succeeded())
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M13 requires verified M9 data-flow input for every supplied function."));

        const auto operations = collect_operations(*input.ssa);
        if (operations.size() > options.maximum_operation_count -
            std::min(total_operations, options.maximum_operation_count))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M13 aggregate operation budget exceeded."));
        }
        total_operations += operations.size();
        input_map.emplace(function.value(), FunctionInputView{input.ssa, input.dataflow});
    }
    return {};
}

[[nodiscard]] IRResult<IRIndirectCallSiteResult> analyze_site(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const std::unordered_map<std::uint64_t, std::vector<IRFunctionId>>& functions_by_address,
    const InputMap& input_map,
    const IRCallGraphEdge& edge,
    const IRIndirectCallOptions& options,
    std::size_t& total_value_visits)
{
    IRIndirectCallSiteResult site;
    site.call_edge = edge.id;
    site.caller = edge.source_function;

    const auto caller_input = input_map.find(edge.source_function.value());
    if (caller_input == input_map.end())
    {
        add_incomplete_reason(site, "No verified SSA/data-flow input was supplied for the caller.");
        site.resolution = classify_resolution(site);
        return site;
    }

    bool ambiguous_operation = false;
    site.call_operation = find_call_operation(module, *caller_input->second.ssa,
        edge.call_instruction, ambiguous_operation);
    if (ambiguous_operation)
    {
        add_incomplete_reason(site,
            "More than one lifted call operation has the edge's source-instruction provenance.");
        site.resolution = classify_resolution(site);
        return site;
    }
    if (!site.call_operation.has_value())
    {
        add_incomplete_reason(site,
            "The indirect call has no matching lifted IROpcode::call operation.");
        site.resolution = classify_resolution(site);
        return site;
    }

    const auto* call_operation = module.find_operation(*site.call_operation);
    if (call_operation == nullptr || call_operation->operands.empty())
    {
        add_incomplete_reason(site, "The lifted call operation has no target operand.");
        site.resolution = classify_resolution(site);
        return site;
    }
    site.target_value = call_operation->operands.front();

    const auto* target_value = module.find_value(*site.target_value);
    const auto* target_type = target_value != nullptr ? module.find_type(target_value->type) : nullptr;
    if (target_type == nullptr ||
        (target_type->kind != IRTypeKind::pointer && target_type->kind != IRTypeKind::bit_vector))
    {
        add_incomplete_reason(site, "The indirect-call target does not have a pointer/integer IR type.");
        site.resolution = classify_resolution(site);
        return site;
    }

    std::vector<TraceWorkItem> pending;
    pending.push_back(TraceWorkItem{*site.target_value, {}, 0U});
    std::size_t scheduled_values = 1U;
    bool visit_budget_exceeded = false;
    std::unordered_set<std::uint32_t> visited;
    std::map<std::uint32_t, IRFunctionPointerCandidate> candidates;
    const auto& dataflow = *caller_input->second.dataflow;

    while (!pending.empty())
    {
        auto item = std::move(pending.back());
        pending.pop_back();
        if (!item.value.valid() || !visited.insert(item.value.value()).second) continue;

        ++site.values_examined;
        ++total_value_visits;
        if (site.values_examined > options.maximum_value_visits_per_site ||
            total_value_visits > options.maximum_total_value_visits)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M13 indirect-call value-visit budget exceeded."));
        }
        if (item.depth > options.maximum_trace_depth)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M13 indirect-call value trace exceeded its depth budget."));
        }

        if (const auto address = constant_address(module, dataflow, item.value);
            address.has_value())
        {
            item.path.push_back(IRIndirectCallEvidenceStep{
                address->from_module ? IRIndirectCallEvidenceKind::module_constant :
                    IRIndirectCallEvidenceKind::dataflow_constant,
                item.value, std::nullopt});
            const auto targets = functions_by_address.find(address->value);
            if (targets != functions_by_address.end())
            {
                for (const auto function : targets->second)
                {
                    if (candidates.size() >= options.maximum_candidate_functions_per_site &&
                        !candidates.contains(function.value()))
                    {
                        return std::unexpected(make_error(IRErrorCode::invalid_argument,
                            "M13 candidate-function budget exceeded."));
                    }
                    auto candidate_path = item.path;
                    candidate_path.push_back(IRIndirectCallEvidenceStep{
                        IRIndirectCallEvidenceKind::function_entry_match, item.value, std::nullopt});
                    const auto* record = discovery.find_function(function);
                    if (record == nullptr) continue;
                    IRFunctionPointerCandidate candidate{function, record->entry_address,
                        std::move(candidate_path)};
                    const auto existing = candidates.find(function.value());
                    if (existing == candidates.end() ||
                        candidate.evidence_path.size() < existing->second.evidence_path.size())
                        candidates[function.value()] = std::move(candidate);
                }
            }
            continue;
        }

        const auto* value = module.find_value(item.value);
        if (value == nullptr || !value->defining_operation.has_value())
        {
            add_incomplete_reason(site,
                "A target-value path reaches an input/unknown value without a proven constant address.");
            continue;
        }
        const auto* definition = module.find_operation(*value->defining_operation);
        if (definition == nullptr)
        {
            add_incomplete_reason(site, "A target-value definition is missing from the IR module.");
            continue;
        }

        auto enqueue_operand = [&](std::size_t operand_index,
                                   IRIndirectCallEvidenceKind evidence_kind) -> bool
        {
            if (operand_index >= definition->operands.size()) return false;
            if (scheduled_values >= options.maximum_value_visits_per_site)
            {
                visit_budget_exceeded = true;
                return false;
            }
            ++scheduled_values;
            auto path = item.path;
            path.push_back(IRIndirectCallEvidenceStep{evidence_kind, item.value, definition->id});
            pending.push_back(TraceWorkItem{definition->operands[operand_index],
                std::move(path), item.depth + 1U});
            return true;
        };

        switch (definition->opcode)
        {
        case IROpcode::copy:
            if (definition->operands.size() != 1U ||
                !enqueue_operand(0U, IRIndirectCallEvidenceKind::copy))
                add_incomplete_reason(site, "A copy definition has an unsupported operand shape.");
            break;
        case IROpcode::bitcast:
            if (definition->operands.size() != 1U ||
                !enqueue_operand(0U, IRIndirectCallEvidenceKind::bitcast))
                add_incomplete_reason(site, "A bitcast definition has an unsupported operand shape.");
            break;
        case IROpcode::zero_extend:
            if (definition->operands.size() != 1U ||
                !enqueue_operand(0U, IRIndirectCallEvidenceKind::zero_extend))
                add_incomplete_reason(site, "A zero-extension definition has an unsupported operand shape.");
            break;
        case IROpcode::phi:
            if (definition->operands.empty())
            {
                add_incomplete_reason(site, "A phi target definition has no incoming values.");
                break;
            }
            for (std::size_t index = definition->operands.size(); index > 0U; --index)
                static_cast<void>(enqueue_operand(index - 1U, IRIndirectCallEvidenceKind::phi_input));
            break;
        case IROpcode::select:
            if (definition->operands.size() != 3U)
            {
                add_incomplete_reason(site, "A select target definition does not have three operands.");
                break;
            }
            static_cast<void>(enqueue_operand(2U, IRIndirectCallEvidenceKind::select_false_value));
            static_cast<void>(enqueue_operand(1U, IRIndirectCallEvidenceKind::select_true_value));
            break;
        case IROpcode::add:
            if (definition->operands.size() == 2U &&
                is_zero_constant(module, dataflow, definition->operands[0]))
            {
                static_cast<void>(enqueue_operand(1U, IRIndirectCallEvidenceKind::zero_offset_add));
            }
            else if (definition->operands.size() == 2U &&
                is_zero_constant(module, dataflow, definition->operands[1]))
            {
                static_cast<void>(enqueue_operand(0U, IRIndirectCallEvidenceKind::zero_offset_add));
            }
            else
            {
                add_incomplete_reason(site,
                    "A non-zero or unproven pointer addition prevents exact function-entry resolution.");
            }
            break;
        case IROpcode::subtract:
            if (definition->operands.size() == 2U &&
                is_zero_constant(module, dataflow, definition->operands[1]))
            {
                static_cast<void>(enqueue_operand(0U, IRIndirectCallEvidenceKind::zero_offset_subtract));
            }
            else
            {
                add_incomplete_reason(site,
                    "A non-zero or unproven pointer subtraction prevents exact function-entry resolution.");
            }
            break;
        default:
            add_incomplete_reason(site,
                "The target depends on an operation not modeled by M13 (including memory loads).");
            break;
        }
        if (visit_budget_exceeded)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M13 indirect-call value-visit budget exceeded while expanding a definition."));
        }
    }

    for (auto& [function_id, candidate] : candidates)
    {
        static_cast<void>(function_id);
        site.candidates.push_back(std::move(candidate));
    }
    site.candidate_set_complete = site.incomplete_reasons.empty();
    site.resolution = classify_resolution(site);
    return site;
}

[[nodiscard]] IRResult<IRIndirectCallResult> compute_result(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const InputMap& input_map,
    const IRIndirectCallOptions& options)
{
    IRIndirectCallResult result;
    std::unordered_map<std::uint64_t, std::vector<IRFunctionId>> functions_by_address;
    for (const auto& function : discovery.functions)
    {
        if (function.entry_status == IRFunctionEntryStatus::resolved &&
            function.entry_block.has_value())
            functions_by_address[function.entry_address].push_back(function.id);
    }
    for (auto& [address, functions] : functions_by_address)
    {
        static_cast<void>(address);
        std::sort(functions.begin(), functions.end(),
            [](IRFunctionId left, IRFunctionId right) { return left.value() < right.value(); });
    }

    std::size_t total_value_visits = 0U;
    for (const auto& edge : discovery.call_graph_edges)
    {
        if (edge.kind != IRCallGraphEdgeKind::indirect_call) continue;
        auto site = analyze_site(module, discovery, functions_by_address, input_map,
            edge, options, total_value_visits);
        if (!site) return std::unexpected(site.error());
        result.statistics.indirect_call_sites += 1U;
        result.statistics.values_examined += site->values_examined;
        result.statistics.candidate_functions += site->candidates.size();
        switch (site->resolution)
        {
        case IRIndirectCallResolution::unique_target:
            ++result.statistics.unique_targets;
            if (site->candidates.size() == 1U)
                result.uniquely_resolved_edges.emplace_back(edge.id, site->candidates.front().function);
            break;
        case IRIndirectCallResolution::ambiguous_targets:
            ++result.statistics.ambiguous_sites;
            break;
        case IRIndirectCallResolution::no_function_candidate:
            ++result.statistics.sites_without_function_candidate;
            break;
        case IRIndirectCallResolution::incomplete:
            ++result.statistics.incomplete_sites;
            break;
        }
        for (const auto& reason : site->incomplete_reasons)
            result.diagnostics.push_back(IRIndirectCallDiagnostic{
                reason, edge.source_function, edge.id, site->call_operation, site->target_value});
        if (site->resolution == IRIndirectCallResolution::no_function_candidate)
            result.diagnostics.push_back(IRIndirectCallDiagnostic{
                "The target value is constant, but it does not match a resolved discovered function entry.",
                edge.source_function, edge.id, site->call_operation, site->target_value});
        result.call_sites.push_back(std::move(*site));
    }
    return result;
}

} // namespace

bool IRIndirectCallVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRResult<IRIndirectCallResult> IRIndirectCallAnalyzer::analyze(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRIndirectCallFunctionInput> functions,
    const IRIndirectCallOptions& options) const
{
    InputMap input_map;
    std::size_t total_operations = 0U;
    auto validated = validate_inputs(module, discovery, functions, options, input_map, total_operations);
    if (!validated) return std::unexpected(validated.error());
    return compute_result(module, discovery, input_map, options);
}

IRIndirectCallVerificationReport IRIndirectCallVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRIndirectCallFunctionInput> functions,
    const IRIndirectCallResult& result,
    const IRIndirectCallOptions& options) const
{
    IRIndirectCallVerificationReport report;
    const IRIndirectCallAnalyzer analyzer;
    auto expected = analyzer.analyze(module, discovery, functions, options);
    if (!expected)
    {
        report.diagnostics.push_back(IRIndirectCallDiagnostic{
            "M13 input re-analysis failed: " + expected.error().message,
            std::nullopt, std::nullopt, std::nullopt, std::nullopt});
        return report;
    }
    if (*expected != result)
        report.diagnostics.push_back(IRIndirectCallDiagnostic{
            "M13 result differs from recomputed candidates, evidence, or statistics.",
            std::nullopt, std::nullopt, std::nullopt, std::nullopt});
    return report;
}

std::string_view to_string(IRIndirectCallResolution resolution) noexcept
{
    switch (resolution)
    {
    case IRIndirectCallResolution::unique_target: return "unique_target";
    case IRIndirectCallResolution::ambiguous_targets: return "ambiguous_targets";
    case IRIndirectCallResolution::no_function_candidate: return "no_function_candidate";
    case IRIndirectCallResolution::incomplete: return "incomplete";
    }
    return "unknown";
}

std::string_view to_string(IRIndirectCallEvidenceKind kind) noexcept
{
    switch (kind)
    {
    case IRIndirectCallEvidenceKind::module_constant: return "module_constant";
    case IRIndirectCallEvidenceKind::dataflow_constant: return "dataflow_constant";
    case IRIndirectCallEvidenceKind::copy: return "copy";
    case IRIndirectCallEvidenceKind::bitcast: return "bitcast";
    case IRIndirectCallEvidenceKind::zero_extend: return "zero_extend";
    case IRIndirectCallEvidenceKind::phi_input: return "phi_input";
    case IRIndirectCallEvidenceKind::select_true_value: return "select_true_value";
    case IRIndirectCallEvidenceKind::select_false_value: return "select_false_value";
    case IRIndirectCallEvidenceKind::zero_offset_add: return "zero_offset_add";
    case IRIndirectCallEvidenceKind::zero_offset_subtract: return "zero_offset_subtract";
    case IRIndirectCallEvidenceKind::function_entry_match: return "function_entry_match";
    case IRIndirectCallEvidenceKind::memory_load: return "memory_load";
    case IRIndirectCallEvidenceKind::memory_image_bytes: return "memory_image_bytes";
    case IRIndirectCallEvidenceKind::memory_image_zero_fill: return "memory_image_zero_fill";
    case IRIndirectCallEvidenceKind::memory_relocation: return "memory_relocation";
    case IRIndirectCallEvidenceKind::memory_pointer_table_entry: return "memory_pointer_table_entry";
    case IRIndirectCallEvidenceKind::memory_store: return "memory_store";
    case IRIndirectCallEvidenceKind::memory_phi_input: return "memory_phi_input";
    case IRIndirectCallEvidenceKind::memory_unknown_clobber: return "memory_unknown_clobber";
    }
    return "unknown";
}

} // namespace e3fc::ir
