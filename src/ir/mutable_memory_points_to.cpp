#include "e3fc/ir/mutable_memory_points_to.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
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

using CandidateMap = std::map<std::uint32_t, IRFunctionPointerCandidate>;
using InputMap = std::unordered_map<std::uint32_t, const IRIndirectCallFunctionInput*>;

struct ValueTraceState
{
    bool complete = true;
    bool has_load = false;
    std::vector<IROperationId> loads;
    CandidateMap candidates;
};

struct MemoryTraceState
{
    bool complete = true;
    bool reaches_entry = false;
    bool relevant_write = false;
    bool has_terminal = false;
    bool saw_cycle = false;
};

struct AnalysisContext
{
    const IRModule& module;
    const IRFunctionDiscoveryResult& discovery;
    const IRMemoryImage& image;
    const IRMutableMemoryPointsToOptions& options;
    IRMutableMemoryPointsToResult& result;
    std::unordered_map<std::uint64_t, std::vector<IRFunctionId>> functions_by_address;
    std::size_t total_memory_versions = 0U;
    std::size_t total_stored_value_visits = 0U;
};

[[nodiscard]] IRError make_error(std::string message)
{
    return IRError{IRErrorCode::invalid_argument, std::move(message)};
}

[[nodiscard]] std::optional<std::uint64_t> literal_u64(const BitVectorLiteral& literal) noexcept
{
    if (literal.bit_width == 0U || literal.bit_width > 64U ||
        !literal.has_canonical_storage() || literal.words.empty())
        return std::nullopt;
    return literal.words.front();
}

[[nodiscard]] std::optional<std::uint64_t> constant_value(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value) noexcept
{
    const auto* record = module.find_value(value);
    if (record == nullptr) return std::nullopt;
    if (record->constant.has_value()) return literal_u64(*record->constant);
    const auto* fact = dataflow.find_fact(value);
    if (fact == nullptr || fact->lattice != IRValueLatticeKind::constant || !fact->constant.has_value())
        return std::nullopt;
    return literal_u64(*fact->constant);
}

[[nodiscard]] bool is_zero_constant(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value) noexcept
{
    const auto constant = constant_value(module, dataflow, value);
    return constant.has_value() && *constant == 0U;
}

void add_diagnostic(
    IRMutableMemoryPointsToResult& result,
    const std::string& message,
    IRFunctionId function,
    IRCallGraphEdgeId edge,
    std::optional<IROperationId> load,
    std::optional<IROperationId> related = std::nullopt,
    std::optional<IRValueId> value = std::nullopt)
{
    const auto duplicate = std::find_if(result.diagnostics.begin(), result.diagnostics.end(),
        [&](const IRMutableMemoryDiagnostic& item)
        {
            return item.message == message && item.function == function && item.call_edge == edge &&
                item.load_operation == load && item.related_operation == related && item.value == value;
        });
    if (duplicate == result.diagnostics.end())
        result.diagnostics.push_back(IRMutableMemoryDiagnostic{
            message, function, edge, load, related, value});
}

void add_evidence(
    IRMutableMemoryPointsToResult& result,
    IRCallGraphEdgeId edge,
    IRFunctionId function,
    IROperationId load,
    IRValueId token,
    IRMutableMemoryEvidenceKind kind,
    std::optional<IROperationId> related = std::nullopt,
    std::optional<IRValueId> value = std::nullopt,
    IRAliasKind alias = IRAliasKind::may_alias,
    std::optional<std::uint32_t> predecessor = std::nullopt)
{
    result.evidence.push_back(IRMutableMemoryEvidence{
        edge, function, load, token, kind, related, value, alias, predecessor});
}

[[nodiscard]] bool add_candidate_for_address(
    AnalysisContext& context,
    CandidateMap& candidates,
    std::uint64_t address,
    IRValueId value,
    const std::vector<IRIndirectCallEvidenceStep>& path)
{
    const auto found = context.functions_by_address.find(address);
    if (found == context.functions_by_address.end()) return true;
    for (const auto function : found->second)
    {
        if (candidates.contains(function.value())) continue;
        if (candidates.size() >= context.options.maximum_candidates_per_site)
        {
            return false;
        }
        auto [position, inserted] = candidates.try_emplace(function.value());
        if (inserted)
        {
            position->second.function = function;
            position->second.entry_address = address;
            position->second.evidence_path = path;
            position->second.evidence_path.push_back(IRIndirectCallEvidenceStep{
                IRIndirectCallEvidenceKind::function_entry_match, value, std::nullopt});
        }
    }
    return true;
}

[[nodiscard]] bool trace_function_value(
    AnalysisContext& context,
    const IRDataFlowResult& dataflow,
    IRValueId value_id,
    std::vector<IRIndirectCallEvidenceStep>& path,
    CandidateMap& candidates,
    std::unordered_set<std::uint32_t>& active,
    std::size_t depth,
    std::size_t& site_visits)
{
    ++site_visits;
    ++context.total_stored_value_visits;
    ++context.result.statistics.stored_values_examined;
    if (site_visits > context.options.maximum_stored_value_visits_per_site ||
        context.total_stored_value_visits > context.options.maximum_total_stored_value_visits)
        return false;
    if (depth > context.options.maximum_trace_depth || !active.insert(value_id.value()).second)
        return false;
    const auto finish = [&active, value_id](bool complete)
    {
        active.erase(value_id.value());
        return complete;
    };

    if (const auto address = constant_value(context.module, dataflow, value_id); address.has_value())
    {
        const auto* value = context.module.find_value(value_id);
        path.push_back(IRIndirectCallEvidenceStep{
            value != nullptr && value->constant.has_value()
                ? IRIndirectCallEvidenceKind::module_constant
                : IRIndirectCallEvidenceKind::dataflow_constant,
            value_id, std::nullopt});
        const bool within_budget = add_candidate_for_address(
            context, candidates, *address, value_id, path);
        path.pop_back();
        return finish(within_budget);
    }

    const auto* value = context.module.find_value(value_id);
    if (value == nullptr || !value->defining_operation.has_value()) return finish(false);
    const auto* operation = context.module.find_operation(*value->defining_operation);
    if (operation == nullptr) return finish(false);

    const auto trace_operand = [&](std::size_t index, IRIndirectCallEvidenceKind kind)
    {
        if (index >= operation->operands.size()) return false;
        path.push_back(IRIndirectCallEvidenceStep{kind, value_id, operation->id});
        const bool complete = trace_function_value(context, dataflow,
            operation->operands[index], path, candidates, active, depth + 1U, site_visits);
        path.pop_back();
        return complete;
    };

    switch (operation->opcode)
    {
    case IROpcode::copy:
        return finish(operation->operands.size() == 1U &&
            trace_operand(0U, IRIndirectCallEvidenceKind::copy));
    case IROpcode::bitcast:
        return finish(operation->operands.size() == 1U &&
            trace_operand(0U, IRIndirectCallEvidenceKind::bitcast));
    case IROpcode::zero_extend:
        return finish(operation->operands.size() == 1U &&
            trace_operand(0U, IRIndirectCallEvidenceKind::zero_extend));
    case IROpcode::add:
        if (operation->operands.size() == 2U)
        {
            if (is_zero_constant(context.module, dataflow, operation->operands[1U]))
                return finish(trace_operand(0U, IRIndirectCallEvidenceKind::zero_offset_add));
            if (is_zero_constant(context.module, dataflow, operation->operands[0U]))
                return finish(trace_operand(1U, IRIndirectCallEvidenceKind::zero_offset_add));
        }
        return finish(false);
    case IROpcode::subtract:
        if (operation->operands.size() == 2U &&
            is_zero_constant(context.module, dataflow, operation->operands[1U]))
            return finish(trace_operand(0U, IRIndirectCallEvidenceKind::zero_offset_subtract));
        return finish(false);
    case IROpcode::phi:
    {
        if (operation->operands.empty()) return finish(false);
        bool complete = true;
        for (std::size_t index = 0U; index < operation->operands.size(); ++index)
            complete = trace_operand(index, IRIndirectCallEvidenceKind::phi_input) && complete;
        return finish(complete);
    }
    case IROpcode::select:
    {
        if (operation->operands.size() != 3U) return finish(false);
        const auto condition = constant_value(context.module, dataflow, operation->operands[0U]);
        if (condition.has_value())
        {
            const auto index = *condition != 0U ? 1U : 2U;
            return finish(trace_operand(index, index == 1U
                ? IRIndirectCallEvidenceKind::select_true_value
                : IRIndirectCallEvidenceKind::select_false_value));
        }
        const bool yes_complete = trace_operand(1U, IRIndirectCallEvidenceKind::select_true_value);
        const bool no_complete = trace_operand(2U, IRIndirectCallEvidenceKind::select_false_value);
        return finish(yes_complete && no_complete);
    }
    default:
        return finish(false);
    }
}

[[nodiscard]] ValueTraceState collect_target_loads(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId target,
    std::size_t maximum_visits)
{
    ValueTraceState result;
    std::vector<IRValueId> pending{target};
    std::unordered_set<std::uint32_t> visited;
    std::size_t visits = 0U;
    while (!pending.empty())
    {
        const auto value_id = pending.back();
        pending.pop_back();
        if (!visited.insert(value_id.value()).second) continue;
        ++visits;
        if (visits > maximum_visits)
        {
            result.complete = false;
            break;
        }
        if (constant_value(module, dataflow, value_id).has_value()) continue;
        const auto* value = module.find_value(value_id);
        const auto* operation = value != nullptr && value->defining_operation.has_value()
            ? module.find_operation(*value->defining_operation) : nullptr;
        if (operation == nullptr)
        {
            result.complete = false;
            continue;
        }
        if (operation->opcode == IROpcode::load)
        {
            result.has_load = true;
            if (std::find(result.loads.begin(), result.loads.end(), operation->id) == result.loads.end())
                result.loads.push_back(operation->id);
            continue;
        }
        if (operation->opcode == IROpcode::copy || operation->opcode == IROpcode::bitcast ||
            operation->opcode == IROpcode::zero_extend)
        {
            if (operation->operands.size() != 1U) result.complete = false;
            else pending.push_back(operation->operands.front());
            continue;
        }
        if (operation->opcode == IROpcode::phi)
        {
            if (operation->operands.empty()) result.complete = false;
            else pending.insert(pending.end(), operation->operands.begin(), operation->operands.end());
            continue;
        }
        if (operation->opcode == IROpcode::select && operation->operands.size() == 3U)
        {
            const auto condition = constant_value(module, dataflow, operation->operands[0U]);
            if (condition.has_value())
                pending.push_back(operation->operands[*condition != 0U ? 1U : 2U]);
            else
            {
                pending.push_back(operation->operands[1U]);
                pending.push_back(operation->operands[2U]);
            }
            continue;
        }
        if ((operation->opcode == IROpcode::add || operation->opcode == IROpcode::subtract) &&
            operation->operands.size() == 2U)
        {
            if (is_zero_constant(module, dataflow, operation->operands[1U]))
                pending.push_back(operation->operands[0U]);
            else if (operation->opcode == IROpcode::add &&
                is_zero_constant(module, dataflow, operation->operands[0U]))
                pending.push_back(operation->operands[1U]);
            else result.complete = false;
            continue;
        }
        result.complete = false;
    }
    return result;
}

[[nodiscard]] const IRMemoryReference* find_memory_reference(
    const IRDataFlowResult& dataflow,
    IROperationId operation) noexcept
{
    const auto found = std::find_if(dataflow.memory_references.begin(), dataflow.memory_references.end(),
        [operation](const IRMemoryReference& item) { return item.operation == operation; });
    if (found == dataflow.memory_references.end()) return nullptr;
    const auto next = std::find_if(std::next(found), dataflow.memory_references.end(),
        [operation](const IRMemoryReference& item) { return item.operation == operation; });
    return next == dataflow.memory_references.end() ? &*found : nullptr;
}

[[nodiscard]] std::optional<std::size_t> memory_variable_index(
    const IRSSAFunctionResult& ssa) noexcept
{
    std::optional<std::size_t> result;
    for (std::size_t index = 0U; index < ssa.variables.size(); ++index)
    {
        if (ssa.variables[index].kind != IRSSAVariableKind::memory_state) continue;
        if (result.has_value()) return std::nullopt;
        result = index;
    }
    return result;
}

[[nodiscard]] bool is_memory_clobber(
    const IRSSAFunctionResult& ssa,
    IRValueId value) noexcept
{
    return std::any_of(ssa.memory_clobbers.begin(), ssa.memory_clobbers.end(),
        [value](const IRSSAMemoryClobber& clobber) { return clobber.unknown_value == value; });
}

[[nodiscard]] bool is_executable_phi_predecessor(
    const IRFunctionDiscoveryResult& discovery,
    const IRDataFlowResult& dataflow,
    IRBasicBlockId destination,
    std::uint32_t predecessor) noexcept
{
    if (predecessor == 0U) return true;
    for (const auto edge_id : dataflow.executable_edges)
    {
        const auto* edge = discovery.control_flow_graph.find_edge(edge_id);
        if (edge != nullptr && edge->source.value() == predecessor &&
            edge->destination == destination)
            return true;
    }
    return false;
}

[[nodiscard]] IRAliasKind alias_between(
    const IRDataFlowResult& dataflow,
    IROperationId load,
    IROperationId store) noexcept
{
    const auto* relation = dataflow.find_alias(load, store);
    return relation != nullptr ? relation->kind : IRAliasKind::may_alias;
}

[[nodiscard]] MemoryTraceState trace_memory_version(
    AnalysisContext& context,
    const IRIndirectCallFunctionInput& input,
    IRCallGraphEdgeId edge,
    IROperationId load_id,
    IRValueId token,
    IRValueId entry_token,
    std::vector<IRIndirectCallEvidenceStep>& evidence_path,
    CandidateMap& candidates,
    std::unordered_set<std::uint32_t>& active,
    std::size_t depth,
    std::size_t& site_visits)
{
    MemoryTraceState result;
    ++site_visits;
    ++context.total_memory_versions;
    ++context.result.statistics.memory_versions_examined;
    if (site_visits > context.options.maximum_memory_versions_per_load ||
        context.total_memory_versions > context.options.maximum_total_memory_versions ||
        depth > context.options.maximum_trace_depth)
    {
        result.complete = false;
        add_diagnostic(context.result, "Mutable-memory SSA trace budget exceeded.", input.ssa->function,
            edge, load_id, std::nullopt, token);
        return result;
    }
    if (!active.insert(token.value()).second)
    {
        result.saw_cycle = true;
        add_evidence(context.result, edge, input.ssa->function, load_id, token,
            IRMutableMemoryEvidenceKind::cyclic_memory_version);
        return result;
    }
    const auto finish = [&active, token](MemoryTraceState state)
    {
        active.erase(token.value());
        return state;
    };

    if (token == entry_token)
    {
        result.reaches_entry = true;
        result.has_terminal = true;
        add_evidence(context.result, edge, input.ssa->function, load_id, token,
            IRMutableMemoryEvidenceKind::memory_entry);
        return finish(result);
    }

    if (is_memory_clobber(*input.ssa, token))
    {
        result.complete = false;
        result.relevant_write = true;
        result.has_terminal = true;
        ++context.result.statistics.opaque_memory_clobbers;
        add_evidence(context.result, edge, input.ssa->function, load_id, token,
            IRMutableMemoryEvidenceKind::opaque_memory_clobber);
        add_diagnostic(context.result,
            "A reaching opaque memory-writing operation invalidates the pointer value.",
            input.ssa->function, edge, load_id, std::nullopt, token);
        return finish(result);
    }

    const auto* token_value = context.module.find_value(token);
    const auto* token_type = token_value != nullptr ? context.module.find_type(token_value->type) : nullptr;
    if (token_value == nullptr || token_type == nullptr || token_type->kind != IRTypeKind::memory_state ||
        !token_value->defining_operation.has_value())
    {
        result.complete = false;
        result.has_terminal = true;
        add_diagnostic(context.result,
            "A memory version is neither the function entry token nor a verified memory definition.",
            input.ssa->function, edge, load_id, std::nullopt, token);
        return finish(result);
    }

    const auto* definition = context.module.find_operation(*token_value->defining_operation);
    if (definition == nullptr)
    {
        result.complete = false;
        result.has_terminal = true;
        add_diagnostic(context.result, "A reaching memory-token definition is missing.",
            input.ssa->function, edge, load_id, token_value->defining_operation, token);
        return finish(result);
    }

    if (definition->opcode == IROpcode::phi)
    {
        const auto* attributes = std::get_if<IRPhiAttributes>(&definition->attributes);
        if (attributes == nullptr || attributes->predecessor_block_ids.size() != definition->operands.size() ||
            definition->operands.empty())
        {
            result.complete = false;
            result.has_terminal = true;
            add_diagnostic(context.result, "A memory phi has malformed predecessor metadata.",
                input.ssa->function, edge, load_id, definition->id, token);
            return finish(result);
        }
        IRBasicBlockId phi_block;
        for (const auto& block : input.ssa->blocks)
        {
            if (std::find(block.phi_operations.begin(), block.phi_operations.end(), definition->id) !=
                block.phi_operations.end())
            {
                phi_block = block.id;
                break;
            }
        }
        if (!phi_block.valid())
        {
            result.complete = false;
            result.has_terminal = true;
            add_diagnostic(context.result, "A memory phi is not owned by a block in the supplied SSA result.",
                input.ssa->function, edge, load_id, definition->id, token);
            return finish(result);
        }
        result.has_terminal = false;
        for (std::size_t index = 0U; index < definition->operands.size(); ++index)
        {
            const auto predecessor = attributes->predecessor_block_ids[index];
            if (!is_executable_phi_predecessor(context.discovery, *input.dataflow,
                    phi_block, predecessor))
                continue;
            ++context.result.statistics.memory_phi_inputs_examined;
            add_evidence(context.result, edge, input.ssa->function, load_id,
                definition->operands[index], IRMutableMemoryEvidenceKind::memory_phi_input,
                definition->id, std::nullopt, IRAliasKind::may_alias, predecessor);
            evidence_path.push_back(IRIndirectCallEvidenceStep{
                IRIndirectCallEvidenceKind::memory_phi_input, definition->operands[index], definition->id});
            const auto branch = trace_memory_version(context, input, edge, load_id,
                definition->operands[index], entry_token, evidence_path, candidates,
                active, depth + 1U, site_visits);
            evidence_path.pop_back();
            result.complete = result.complete && branch.complete;
            result.reaches_entry = result.reaches_entry || branch.reaches_entry;
            result.relevant_write = result.relevant_write || branch.relevant_write;
            result.has_terminal = result.has_terminal || branch.has_terminal;
            result.saw_cycle = result.saw_cycle || branch.saw_cycle;
        }
        if (!result.has_terminal)
        {
            result.complete = false;
            add_diagnostic(context.result,
                result.saw_cycle
                    ? "A cyclic memory-SSA path has no visible entry-memory or store definition."
                    : "A memory phi has no executable incoming memory definition.",
                input.ssa->function, edge, load_id, definition->id, token);
        }
        return finish(result);
    }

    if (definition->opcode == IROpcode::copy && definition->operands.size() == 1U)
    {
        const auto branch = trace_memory_version(context, input, edge, load_id,
            definition->operands.front(), entry_token, evidence_path, candidates,
            active, depth + 1U, site_visits);
        return finish(branch);
    }

    const auto* load_reference = find_memory_reference(*input.dataflow, load_id);
    const auto* memory_reference = find_memory_reference(*input.dataflow, definition->id);
    if (memory_reference == nullptr)
    {
        result.complete = false;
        result.has_terminal = true;
        add_diagnostic(context.result, "A reaching memory definition has no unique M9 memory-reference record.",
            input.ssa->function, edge, load_id, definition->id, token);
        return finish(result);
    }
    if (load_reference == nullptr)
    {
        result.complete = false;
        result.has_terminal = true;
        add_diagnostic(context.result, "The target load has no unique M9 memory-reference record.",
            input.ssa->function, edge, load_id, definition->id);
        return finish(result);
    }

    const auto alias = alias_between(*input.dataflow, load_id, definition->id);
    if (definition->opcode == IROpcode::store ||
        definition->opcode == IROpcode::conditional_store ||
        definition->opcode == IROpcode::atomic_rmw)
    {
        ++context.result.statistics.store_definitions_examined;
        if (alias == IRAliasKind::no_alias)
        {
            ++context.result.statistics.non_aliasing_stores_skipped;
            add_evidence(context.result, edge, input.ssa->function, load_id, token,
                IRMutableMemoryEvidenceKind::non_aliasing_store, definition->id,
                memory_reference->pointer, alias);
            if (definition->operands.empty())
            {
                result.complete = false;
                result.has_terminal = true;
                return finish(result);
            }
            const auto branch = trace_memory_version(context, input, edge, load_id,
                definition->operands.front(), entry_token, evidence_path, candidates,
                active, depth + 1U, site_visits);
            return finish(branch);
        }

        result.relevant_write = true;
        result.has_terminal = true;
        if (definition->opcode != IROpcode::store)
        {
            result.complete = false;
            const auto kind = definition->opcode == IROpcode::conditional_store
                ? IRMutableMemoryEvidenceKind::conditional_store
                : IRMutableMemoryEvidenceKind::atomic_memory_write;
            add_evidence(context.result, edge, input.ssa->function, load_id, token,
                kind, definition->id, memory_reference->pointer, alias);
            add_diagnostic(context.result,
                definition->opcode == IROpcode::conditional_store
                    ? "A conditional store may change the loaded pointer and is not path-resolved by M15."
                    : "An atomic read-modify-write may change the loaded pointer and is not value-resolved by M15.",
                input.ssa->function, edge, load_id, definition->id, memory_reference->pointer);
            return finish(result);
        }

        if (alias != IRAliasKind::must_alias || definition->operands.size() != 3U)
        {
            result.complete = false;
            add_diagnostic(context.result,
                alias == IRAliasKind::partial_alias
                    ? "A partially overlapping store prevents exact pointer reconstruction."
                    : "A may-alias store prevents exact pointer reconstruction.",
                input.ssa->function, edge, load_id, definition->id, memory_reference->pointer);
            return finish(result);
        }

        ++context.result.statistics.matching_stores;
        add_evidence(context.result, edge, input.ssa->function, load_id, token,
            IRMutableMemoryEvidenceKind::matching_store, definition->id,
            definition->operands[2U], alias);
        evidence_path.push_back(IRIndirectCallEvidenceStep{
            IRIndirectCallEvidenceKind::memory_store, definition->operands[2U], definition->id});
        const auto candidate_count_before = candidates.size();
        std::unordered_set<std::uint32_t> active_values;
        const bool value_complete = trace_function_value(context, *input.dataflow,
            definition->operands[2U], evidence_path, candidates, active_values, 0U, site_visits);
        evidence_path.pop_back();
        if (!value_complete)
        {
            result.complete = false;
            add_diagnostic(context.result,
                "The value written by a reaching store is not reducible to a complete set of constant function addresses within the supported trace and candidate budgets.",
                input.ssa->function, edge, load_id, definition->id, definition->operands[2U]);
        }
        else
        {
            result.has_terminal = true;
            context.result.statistics.store_resolved_targets += candidates.size() - candidate_count_before;
        }
        return finish(result);
    }

    result.complete = false;
    result.has_terminal = true;
    add_diagnostic(context.result,
        "A reaching memory version is produced by an unsupported memory-writing operation.",
        input.ssa->function, edge, load_id, definition->id, token);
    return finish(result);
}

[[nodiscard]] bool analyze_call_site(
    AnalysisContext& context,
    const IRIndirectCallFunctionInput& input,
    IRIndirectCallSiteResult& site,
    std::size_t& total_target_value_visits)
{
    if (!site.target_value.has_value()) return false;
    const auto image_candidates = site.candidates;
    const bool image_candidate_set_complete = site.candidate_set_complete;
    const auto image_incomplete_reasons = site.incomplete_reasons;
    auto target = collect_target_loads(context.module, *input.dataflow,
        *site.target_value, context.options.maximum_stored_value_visits_per_site);
    if (!target.has_load) return false;

    ++context.result.statistics.call_sites_examined;
    context.result.statistics.target_loads_examined += target.loads.size();
    CandidateMap store_candidates;
    bool saw_store_path = false;
    bool saw_entry_path = false;
    bool saw_incomplete_memory_path = false;
    bool mutable_paths_complete = target.complete;
    std::vector<std::string> call_reasons;
    if (!target.complete)
        call_reasons.push_back("The indirect-call target expression contains an unsupported or incomplete value path.");

    // Preserve direct constant alternatives from a select/phi alongside load alternatives.
    std::vector<IRValueId> target_work{*site.target_value};
    std::unordered_set<std::uint32_t> target_seen;
    while (!target_work.empty())
    {
        const auto value_id = target_work.back();
        target_work.pop_back();
        if (!target_seen.insert(value_id.value()).second) continue;
        if (target_seen.size() > context.options.maximum_stored_value_visits_per_site)
        {
            mutable_paths_complete = false;
            break;
        }
        if (constant_value(context.module, *input.dataflow, value_id).has_value())
        {
            std::vector<IRIndirectCallEvidenceStep> path;
            std::unordered_set<std::uint32_t> active_values;
            std::size_t visits = 0U;
            if (!trace_function_value(context, *input.dataflow, value_id, path,
                    store_candidates, active_values, 0U, visits))
            {
                mutable_paths_complete = false;
                call_reasons.push_back(
                    "A direct function-pointer alternative exceeded a trace or candidate budget.");
            }
            continue;
        }
        const auto* value = context.module.find_value(value_id);
        const auto* definition = value != nullptr && value->defining_operation.has_value()
            ? context.module.find_operation(*value->defining_operation) : nullptr;
        if (definition == nullptr || definition->opcode == IROpcode::load) continue;
        if (definition->opcode == IROpcode::copy || definition->opcode == IROpcode::bitcast ||
            definition->opcode == IROpcode::zero_extend)
        {
            if (definition->operands.size() == 1U) target_work.push_back(definition->operands.front());
        }
        else if (definition->opcode == IROpcode::phi)
            target_work.insert(target_work.end(), definition->operands.begin(), definition->operands.end());
        else if (definition->opcode == IROpcode::select && definition->operands.size() == 3U)
        {
            const auto condition = constant_value(context.module, *input.dataflow, definition->operands[0U]);
            if (condition.has_value())
                target_work.push_back(definition->operands[*condition != 0U ? 1U : 2U]);
            else
            {
                target_work.push_back(definition->operands[1U]);
                target_work.push_back(definition->operands[2U]);
            }
        }
        else if ((definition->opcode == IROpcode::add || definition->opcode == IROpcode::subtract) &&
            definition->operands.size() == 2U)
        {
            if (is_zero_constant(context.module, *input.dataflow, definition->operands[1U]))
                target_work.push_back(definition->operands[0U]);
            else if (definition->opcode == IROpcode::add &&
                is_zero_constant(context.module, *input.dataflow, definition->operands[0U]))
                target_work.push_back(definition->operands[1U]);
        }
    }

    const auto variable_index = memory_variable_index(*input.ssa);
    if (!variable_index.has_value())
    {
        mutable_paths_complete = false;
        call_reasons.push_back("The caller has no unique memory-state variable in its SSA result.");
    }
    else
    {
        const auto entry_token = input.ssa->variables[*variable_index].entry_value;
        for (const auto load_id : target.loads)
        {
            const auto* load = context.module.find_operation(load_id);
            if (load == nullptr || load->opcode != IROpcode::load || load->operands.size() != 2U)
            {
                mutable_paths_complete = false;
                call_reasons.push_back("A target load has malformed memory-token operands.");
                continue;
            }
            std::unordered_set<std::uint32_t> active_tokens;
            std::size_t site_visits = 0U;
            std::vector<IRIndirectCallEvidenceStep> path{
                IRIndirectCallEvidenceStep{IRIndirectCallEvidenceKind::memory_load,
                    load->result.value_or(IRValueId{}), load_id}};
            const auto memory = trace_memory_version(context, input, site.call_edge,
                load_id, load->operands[0U], entry_token, path,
                store_candidates, active_tokens, 0U, site_visits);
            saw_store_path = saw_store_path || memory.relevant_write;
            saw_entry_path = saw_entry_path || memory.reaches_entry;
            saw_incomplete_memory_path = saw_incomplete_memory_path || !memory.complete;
            mutable_paths_complete = mutable_paths_complete && memory.complete;
            if (!memory.complete)
                call_reasons.push_back("At least one memory-SSA path to the target load is incomplete.");
            if (!memory.has_terminal && memory.saw_cycle)
            {
                mutable_paths_complete = false;
                call_reasons.push_back("A cyclic memory-SSA path has no terminating memory definition.");
            }
        }
    }

    // An incomplete memory trace is itself a reason to replace the M14-only
    // result: the static image cannot be trusted when a mutable write may be
    // hidden behind an unresolved memory version or an exhausted budget.
    if (!saw_store_path && !saw_incomplete_memory_path) return false;

    if (saw_entry_path && saw_store_path)
    {
        ++context.result.statistics.sites_with_mixed_entry_and_store_paths;
        mutable_paths_complete = false;
        call_reasons.push_back(
            "The load can reach both mutable stores and entry memory; known candidates from both paths are retained, but path completeness cannot be established.");
        if (!image_candidate_set_complete)
        {
            mutable_paths_complete = false;
            call_reasons.insert(call_reasons.end(), image_incomplete_reasons.begin(),
                image_incomplete_reasons.end());
        }
    }

    CandidateMap final_candidates;
    if (saw_entry_path)
    {
        for (const auto& candidate : image_candidates)
            final_candidates.try_emplace(candidate.function.value(), candidate);
    }
    for (auto& [id, candidate] : store_candidates)
        final_candidates.try_emplace(id, std::move(candidate));

    site.candidates.clear();
    for (auto& [id, candidate] : final_candidates)
    {
        static_cast<void>(id);
        if (site.candidates.size() >= context.options.maximum_candidates_per_site)
        {
            mutable_paths_complete = false;
            call_reasons.push_back("M15 candidate-function budget exceeded.");
            break;
        }
        site.candidates.push_back(std::move(candidate));
    }
    site.incomplete_reasons = std::move(call_reasons);
    site.candidate_set_complete = mutable_paths_complete;
    if (site.candidates.size() > 1U) site.resolution = IRIndirectCallResolution::ambiguous_targets;
    else if (!site.candidate_set_complete) site.resolution = IRIndirectCallResolution::incomplete;
    else if (site.candidates.size() == 1U) site.resolution = IRIndirectCallResolution::unique_target;
    else site.resolution = IRIndirectCallResolution::no_function_candidate;

    if (site.resolution == IRIndirectCallResolution::unique_target && site.candidate_set_complete)
        ++context.result.statistics.sites_resolved_from_stores;
    if (!site.candidate_set_complete) ++context.result.statistics.incomplete_sites;
    total_target_value_visits += target_seen.size();
    return true;
}

void rebuild_indirect_call_summary(IRIndirectCallResult& result)
{
    result.uniquely_resolved_edges.clear();
    result.diagnostics.clear();
    result.statistics = {};
    for (const auto& site : result.call_sites)
    {
        ++result.statistics.indirect_call_sites;
        result.statistics.values_examined += site.values_examined;
        result.statistics.candidate_functions += site.candidates.size();
        switch (site.resolution)
        {
        case IRIndirectCallResolution::unique_target:
            ++result.statistics.unique_targets;
            if (site.candidate_set_complete && site.candidates.size() == 1U)
                result.uniquely_resolved_edges.emplace_back(site.call_edge, site.candidates.front().function);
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
        for (const auto& reason : site.incomplete_reasons)
            result.diagnostics.push_back(IRIndirectCallDiagnostic{
                reason, site.caller, site.call_edge, site.call_operation, site.target_value});
        if (site.resolution == IRIndirectCallResolution::no_function_candidate)
            result.diagnostics.push_back(IRIndirectCallDiagnostic{
                "The complete target set contains no resolved discovered function entry.",
                site.caller, site.call_edge, site.call_operation, site.target_value});
    }
}

[[nodiscard]] IRResult<IRMutableMemoryPointsToResult> compute_result(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRIndirectCallFunctionInput> functions,
    const IRMemoryImage& image,
    const IRMutableMemoryPointsToOptions& options)
{
    auto image_result = IRMemoryPointsToAnalyzer{}.analyze(
        module, discovery, functions, image, options.memory_image);
    if (!image_result) return std::unexpected(image_result.error());

    IRMutableMemoryPointsToResult result;
    result.memory_image_analysis = std::move(*image_result);
    result.indirect_calls = result.memory_image_analysis.indirect_calls;

    InputMap input_map;
    for (const auto& input : functions)
        if (input.ssa != nullptr) input_map.emplace(input.ssa->function.value(), &input);

    AnalysisContext context{module, discovery, image, options, result, {}, 0U, 0U};
    for (const auto& function : discovery.functions)
        if (function.entry_status == IRFunctionEntryStatus::resolved && function.entry_block.has_value())
            context.functions_by_address[function.entry_address].push_back(function.id);
    for (auto& [address, functions_at_address] : context.functions_by_address)
    {
        static_cast<void>(address);
        std::sort(functions_at_address.begin(), functions_at_address.end(),
            [](IRFunctionId left, IRFunctionId right) { return left.value() < right.value(); });
    }

    std::size_t total_target_value_visits = 0U;
    for (auto& site : result.indirect_calls.call_sites)
    {
        const auto input = input_map.find(site.caller.value());
        if (input == input_map.end() || input->second->dataflow == nullptr || input->second->ssa == nullptr)
            continue;
        const bool changed = analyze_call_site(context, *input->second, site, total_target_value_visits);
        if (!changed) continue;
    }
    if (total_target_value_visits > options.maximum_total_stored_value_visits)
        return std::unexpected(make_error("M15 total target-value visit budget exceeded."));
    rebuild_indirect_call_summary(result.indirect_calls);
    return result;
}

} // namespace

bool IRMutableMemoryPointsToVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRResult<IRMutableMemoryPointsToResult> IRMutableMemoryPointsToAnalyzer::analyze(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRIndirectCallFunctionInput> functions,
    const IRMemoryImage& image,
    const IRMutableMemoryPointsToOptions& options) const
{
    if (options.maximum_memory_versions_per_load == 0U ||
        options.maximum_total_memory_versions == 0U ||
        options.maximum_stored_value_visits_per_site == 0U ||
        options.maximum_total_stored_value_visits == 0U ||
        options.maximum_trace_depth == 0U || options.maximum_candidates_per_site == 0U)
        return std::unexpected(make_error("M15 analysis budgets must be non-zero."));
    return compute_result(module, discovery, functions, image, options);
}

IRMutableMemoryPointsToVerificationReport IRMutableMemoryPointsToVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRIndirectCallFunctionInput> functions,
    const IRMemoryImage& image,
    const IRMutableMemoryPointsToResult& result,
    const IRMutableMemoryPointsToOptions& options) const
{
    IRMutableMemoryPointsToVerificationReport report;
    auto expected = compute_result(module, discovery, functions, image, options);
    if (!expected)
    {
        report.diagnostics.push_back(IRMutableMemoryDiagnostic{
            "M15 input re-analysis failed: " + expected.error().message,
            std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt});
        return report;
    }
    if (*expected != result)
        report.diagnostics.push_back(IRMutableMemoryDiagnostic{
            "M15 result differs from recomputed call targets, memory evidence, diagnostics, or statistics.",
            std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt});
    return report;
}

std::string_view to_string(IRMutableMemoryEvidenceKind kind) noexcept
{
    switch (kind)
    {
    case IRMutableMemoryEvidenceKind::memory_phi_input: return "memory_phi_input";
    case IRMutableMemoryEvidenceKind::non_aliasing_store: return "non_aliasing_store";
    case IRMutableMemoryEvidenceKind::matching_store: return "matching_store";
    case IRMutableMemoryEvidenceKind::memory_entry: return "memory_entry";
    case IRMutableMemoryEvidenceKind::opaque_memory_clobber: return "opaque_memory_clobber";
    case IRMutableMemoryEvidenceKind::conditional_store: return "conditional_store";
    case IRMutableMemoryEvidenceKind::atomic_memory_write: return "atomic_memory_write";
    case IRMutableMemoryEvidenceKind::cyclic_memory_version: return "cyclic_memory_version";
    }
    return "unknown";
}

} // namespace e3fc::ir
