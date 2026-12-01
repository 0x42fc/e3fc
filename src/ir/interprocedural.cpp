#include "e3fc/ir/interprocedural.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <string_view>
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
    const IRABIRecoveryResult* abi = nullptr;
    const IRStackFrameResult* stack_frame = nullptr;
};

using InputMap = std::unordered_map<std::uint32_t, FunctionInputView>;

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

[[nodiscard]] bool has_source_instruction(
    const IROperation& operation,
    IRSourceInstructionId instruction) noexcept
{
    return std::find(operation.provenance.source_instructions.begin(),
        operation.provenance.source_instructions.end(), instruction) !=
        operation.provenance.source_instructions.end();
}

[[nodiscard]] std::optional<std::uint32_t> gpr_index(std::string_view location) noexcept
{
    constexpr std::array<std::string_view, 16> names{
        "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI",
        "R8", "R9", "R10", "R11", "R12", "R13", "R14", "R15"};
    for (std::size_t index = 0; index < names.size(); ++index)
    {
        if (names[index] == location) return static_cast<std::uint32_t>(index);
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<std::uint32_t> vector_index(std::string_view location) noexcept
{
    if (location.size() < 4U || location.substr(0U, 3U) != "XMM") return std::nullopt;
    std::uint32_t value = 0;
    for (const char character : location.substr(3U))
    {
        if (character < '0' || character > '9') return std::nullopt;
        const auto digit = static_cast<std::uint32_t>(character - '0');
        if (value > (std::numeric_limits<std::uint32_t>::max() - digit) / 10U)
            return std::nullopt;
        value = value * 10U + digit;
    }
    return value < 32U ? std::optional<std::uint32_t>(value) : std::nullopt;
}

[[nodiscard]] bool block_dominates(
    const IRSSAFunctionResult& ssa,
    IRBasicBlockId dominator,
    IRBasicBlockId block) noexcept
{
    const auto* record = ssa.find_block(block);
    if (record == nullptr) return false;
    return std::find(record->dominators.begin(), record->dominators.end(), dominator) !=
        record->dominators.end();
}

[[nodiscard]] std::size_t block_depth(
    const IRSSAFunctionResult& ssa,
    IRBasicBlockId block) noexcept
{
    const auto* record = ssa.find_block(block);
    return record != nullptr ? record->dominators.size() : 0U;
}

[[nodiscard]] std::optional<std::size_t> operation_position(
    const IRSSAFunctionResult& ssa,
    IRBasicBlockId block,
    IROperationId operation) noexcept
{
    const auto* record = ssa.find_block(block);
    if (record == nullptr) return std::nullopt;
    const auto iterator = std::find(record->operations.begin(), record->operations.end(), operation);
    if (iterator == record->operations.end()) return std::nullopt;
    return static_cast<std::size_t>(std::distance(record->operations.begin(), iterator));
}

[[nodiscard]] std::optional<IRValueId> current_state_value_before(
    const IRSSAFunctionResult& ssa,
    std::size_t variable_index,
    IRBasicBlockId use_block,
    IROperationId use_operation)
{
    if (variable_index >= ssa.variables.size()) return std::nullopt;
    const auto use_position = operation_position(ssa, use_block, use_operation);
    if (!use_position.has_value()) return std::nullopt;

    std::size_t best_depth = 0U;
    std::size_t best_position = 0U;
    IRBasicBlockId best_block;
    bool has_candidate = false;
    IRValueId selected = ssa.variables[variable_index].entry_value;

    for (const auto& phi : ssa.phis)
    {
        if (phi.variable_index != variable_index ||
            !block_dominates(ssa, phi.block, use_block)) continue;
        const auto depth = block_depth(ssa, phi.block);
        if (!has_candidate || depth > best_depth)
        {
            has_candidate = true;
            best_depth = depth;
            best_position = 0U;
            best_block = phi.block;
            selected = phi.result;
        }
    }

    for (const auto& definition : ssa.state_definitions)
    {
        if (definition.variable_index != variable_index ||
            !block_dominates(ssa, definition.block, use_block)) continue;
        const auto depth = block_depth(ssa, definition.block);
        const auto write_position = operation_position(ssa, definition.block,
            definition.write_operation);
        if (!write_position.has_value() ||
            (definition.block == use_block && *write_position >= *use_position)) continue;
        const auto position = *write_position + 1U;
        if (!has_candidate || depth > best_depth ||
            (depth == best_depth && definition.block == best_block && position > best_position))
        {
            has_candidate = true;
            best_depth = depth;
            best_position = position;
            best_block = definition.block;
            selected = definition.version_value;
        }
    }
    // Opaque calls/unknown effects advance SSA state as unknown values. They
    // are the reaching definition for subsequent calls, not the earlier input
    // register value; never let a prior ABI argument leak through this clobber.
    for (const auto& clobber : ssa.state_clobbers)
    {
        if (clobber.variable_index != variable_index ||
            !block_dominates(ssa, clobber.block, use_block)) continue;
        const auto depth = block_depth(ssa, clobber.block);
        const auto clobber_position = operation_position(ssa, clobber.block,
            clobber.source_operation);
        if (!clobber_position.has_value() ||
            (clobber.block == use_block && *clobber_position >= *use_position)) continue;
        const auto position = *clobber_position + 1U;
        if (!has_candidate || depth > best_depth ||
            (depth == best_depth && clobber.block == best_block && position > best_position))
        {
            has_candidate = true;
            best_depth = depth;
            best_position = position;
            best_block = clobber.block;
            selected = clobber.unknown_value;
        }
    }
    return selected.valid() ? std::optional<IRValueId>(selected) : std::nullopt;
}

[[nodiscard]] std::optional<IRValueId> value_at_call_register(
    const IRSSAFunctionResult& caller_ssa,
    IRBasicBlockId call_block,
    IROperationId call_operation,
    std::string_view location,
    std::uint32_t required_width)
{
    const auto gp = gpr_index(location);
    const auto vector = vector_index(location);
    if (!gp.has_value() && !vector.has_value()) return std::nullopt;

    std::optional<std::size_t> selected_variable;
    std::uint32_t selected_width = std::numeric_limits<std::uint32_t>::max();
    for (std::size_t index = 0; index < caller_ssa.variables.size(); ++index)
    {
        const auto& variable = caller_ssa.variables[index];
        if (variable.kind != IRSSAVariableKind::architectural_state_slice) continue;
        if (gp.has_value())
        {
            if (variable.state_space != "x86_64.gpr" || variable.bit_offset != *gp * 64U)
                continue;
        }
        else
        {
            if (variable.state_space != "x86_64.vector" || variable.bit_offset != *vector * 512U)
                continue;
        }
        if (variable.bit_width < required_width || variable.bit_width >= selected_width) continue;
        selected_variable = index;
        selected_width = variable.bit_width;
    }
    if (!selected_variable.has_value()) return std::nullopt;
    return current_state_value_before(caller_ssa, *selected_variable, call_block, call_operation);
}

struct DependencyTracer
{
    const IRModule& module;
    const std::unordered_set<std::uint32_t>& operation_ids;
    const std::unordered_map<std::uint32_t, std::uint32_t>& argument_by_value;
    std::size_t& total_visits;
    std::size_t maximum_visits;
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> cache;

    [[nodiscard]] IRResult<std::vector<std::uint32_t>> trace(IRValueId start)
    {
        if (const auto cached = cache.find(start.value()); cached != cache.end())
            return cached->second;

        std::vector<IRValueId> stack{start};
        std::unordered_set<std::uint32_t> visited;
        std::set<std::uint32_t> arguments;
        while (!stack.empty())
        {
            const auto current = stack.back();
            stack.pop_back();
            if (!current.valid() || !visited.insert(current.value()).second) continue;
            ++total_visits;
            if (total_visits > maximum_visits)
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "M12 dependency-visit budget exceeded."));
            if (const auto argument = argument_by_value.find(current.value());
                argument != argument_by_value.end())
            {
                arguments.insert(argument->second);
                continue;
            }
            const auto* value = module.find_value(current);
            if (value == nullptr || !value->defining_operation.has_value()) continue;
            const auto* definition = module.find_operation(*value->defining_operation);
            if (definition == nullptr || !operation_ids.contains(definition->id.value())) continue;
            for (const auto operand : definition->operands) stack.push_back(operand);
        }
        std::vector<std::uint32_t> result(arguments.begin(), arguments.end());
        cache[start.value()] = result;
        return result;
    }
};

void merge_effects(IRFunctionEffectSummary& destination,
    const IRFunctionEffectSummary& source) noexcept
{
    destination.reads_memory = destination.reads_memory || source.reads_memory;
    destination.writes_memory = destination.writes_memory || source.writes_memory;
    destination.reads_architectural_state = destination.reads_architectural_state ||
        source.reads_architectural_state;
    destination.writes_architectural_state = destination.writes_architectural_state ||
        source.writes_architectural_state;
    destination.may_unwind = destination.may_unwind || source.may_unwind;
    destination.may_trap = destination.may_trap || source.may_trap;
    destination.has_unknown_effects = destination.has_unknown_effects || source.has_unknown_effects;
}

[[nodiscard]] bool has_effect_change(
    const IRFunctionEffectSummary& left,
    const IRFunctionEffectSummary& right) noexcept
{
    return left != right;
}

[[nodiscard]] IRResult<void> validate_inputs(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRInterproceduralFunctionInput> inputs,
    const IRInterproceduralOptions& options,
    InputMap& input_map,
    std::size_t& total_operations)
{
    if (options.maximum_function_count == 0U || options.maximum_call_edge_count == 0U ||
        options.maximum_operation_count == 0U || options.maximum_dependency_visits == 0U ||
        options.maximum_argument_count_per_function == 0U || options.maximum_summary_iterations == 0U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M12 analysis budgets must be non-zero."));
    }
    if (discovery.functions.size() > options.maximum_function_count ||
        discovery.call_graph_edges.size() > options.maximum_call_edge_count)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M12 function or call-edge budget exceeded."));
    }
    const IRCFGVerifier cfg_verifier;
    if (!cfg_verifier.verify(module, discovery).succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "M12 requires a verified function-discovery/call-graph result."));

    for (const auto& input : inputs)
    {
        if (input.ssa == nullptr || input.dataflow == nullptr || input.abi_recovery == nullptr)
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Each M12 function input requires SSA, data-flow, and ABI recovery results."));
        const auto function = input.ssa->function;
        if (!function.valid() || input.dataflow->function != function ||
            input.abi_recovery->function != function || discovery.find_function(function) == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M12 per-function analyses must identify the same discovered function."));
        }
        if (input_map.contains(function.value()))
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M12 received duplicate per-function analysis inputs."));
        if (input.abi_recovery->arguments.size() > options.maximum_argument_count_per_function)
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M12 per-function argument budget exceeded."));

        const IRSSAVerifier ssa_verifier;
        if (!ssa_verifier.verify(module, *input.ssa).succeeded())
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M12 requires verified SSA input for every supplied function."));
        const IRDataFlowVerifier dataflow_verifier;
        if (!dataflow_verifier.verify(module, discovery, *input.ssa, *input.dataflow).succeeded())
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M12 requires verified M9 data-flow input for every supplied function."));
        const IRABIRecoveryVerifier abi_verifier;
        if (!abi_verifier.verify(module, discovery, *input.ssa, *input.dataflow,
            *input.abi_recovery).succeeded())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M12 requires verified M10 ABI/type input for every supplied function."));
        }
        if (input.stack_frame != nullptr)
        {
            const IRStackFrameVerifier stack_verifier;
            if (!stack_verifier.verify(module, discovery, *input.ssa, *input.dataflow,
                *input.abi_recovery, *input.stack_frame).succeeded())
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "M12 received an invalid M11 stack-frame result."));
            }
        }
        const auto operations = collect_operations(*input.ssa);
        if (operations.size() > options.maximum_operation_count -
            std::min(total_operations, options.maximum_operation_count))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M12 aggregate operation budget exceeded."));
        }
        total_operations += operations.size();
        input_map.emplace(function.value(), FunctionInputView{
            input.ssa, input.dataflow, input.abi_recovery, input.stack_frame});
    }
    return {};
}

[[nodiscard]] IRResult<IRInterproceduralResult> compute_result(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const InputMap& input_map,
    const IRInterproceduralOptions& options)
{
    IRInterproceduralResult result;
    result.functions.reserve(discovery.functions.size());
    std::unordered_map<std::uint32_t, std::size_t> function_indices;
    function_indices.reserve(discovery.functions.size());
    for (const auto& function : discovery.functions)
    {
        const auto index = result.functions.size();
        function_indices.emplace(function.id.value(), index);
        IRInterproceduralFunctionSummary summary;
        summary.function = function.id;
        summary.analysis_available = input_map.contains(function.id.value());
        if (!summary.analysis_available)
        {
            ++result.statistics.unanalyzed_functions;
            result.diagnostics.push_back(IRInterproceduralDiagnostic{
                "No SSA/data-flow/ABI input was supplied for this discovered function; no body summary was inferred.",
                function.id, std::nullopt, std::nullopt});
        }
        result.functions.push_back(std::move(summary));
    }

    // Build dense call-graph adjacency. Only a resolved destination contributes
    // an interprocedural dependency; unresolved and indirect edges stay explicit.
    std::vector<std::vector<std::size_t>> adjacency(discovery.functions.size());
    std::vector<std::vector<std::size_t>> reverse_adjacency(discovery.functions.size());
    for (const auto& edge : discovery.call_graph_edges)
    {
        const auto source = function_indices.find(edge.source_function.value());
        if (source == function_indices.end()) continue;
        auto& source_summary = result.functions[source->second];
        if (edge.kind != IRCallGraphEdgeKind::tail_call_candidate)
            ++source_summary.direct_call_count;
        if (edge.kind != IRCallGraphEdgeKind::tail_call_candidate &&
            edge.destination_function.has_value() &&
            edge.resolution == IRCallTargetResolution::resolved_function)
        {
            const auto destination = function_indices.find(edge.destination_function->value());
            if (destination != function_indices.end())
            {
                adjacency[source->second].push_back(destination->second);
                reverse_adjacency[destination->second].push_back(source->second);
                ++source_summary.resolved_callee_count;
            }
            else
            {
                ++source_summary.unresolved_call_count;
            }
        }
        else if (edge.kind != IRCallGraphEdgeKind::tail_call_candidate)
        {
            ++source_summary.unresolved_call_count;
        }
    }

    // Iterative Kosaraju avoids recursion on adversarially deep call graphs.
    std::vector<bool> visited(discovery.functions.size(), false);
    std::vector<std::size_t> finish_order;
    finish_order.reserve(discovery.functions.size());
    for (std::size_t root = 0; root < discovery.functions.size(); ++root)
    {
        if (visited[root]) continue;
        std::vector<std::pair<std::size_t, std::size_t>> stack{{root, 0U}};
        visited[root] = true;
        while (!stack.empty())
        {
            auto& [node, next_edge] = stack.back();
            if (next_edge < adjacency[node].size())
            {
                const auto successor = adjacency[node][next_edge++];
                if (!visited[successor])
                {
                    visited[successor] = true;
                    stack.emplace_back(successor, 0U);
                }
            }
            else
            {
                finish_order.push_back(node);
                stack.pop_back();
            }
        }
    }
    std::vector<std::uint32_t> component_of(discovery.functions.size(), 0U);
    for (auto iterator = finish_order.rbegin(); iterator != finish_order.rend(); ++iterator)
    {
        const auto root = *iterator;
        if (component_of[root] != 0U) continue;
        const auto component_id = static_cast<std::uint32_t>(result.components.size() + 1U);
        IRCallGraphComponent component;
        component.id = component_id;
        std::vector<std::size_t> stack{root};
        component_of[root] = component_id;
        while (!stack.empty())
        {
            const auto node = stack.back();
            stack.pop_back();
            component.functions.push_back(discovery.functions[node].id);
            for (const auto predecessor : reverse_adjacency[node])
            {
                if (component_of[predecessor] == 0U)
                {
                    component_of[predecessor] = component_id;
                    stack.push_back(predecessor);
                }
            }
        }
        std::sort(component.functions.begin(), component.functions.end(),
            [](IRFunctionId left, IRFunctionId right) { return left.value() < right.value(); });
        component.recursive = component.functions.size() > 1U;
        if (!component.recursive)
        {
            const auto member = function_indices.at(component.functions.front().value());
            component.recursive = std::find(adjacency[member].begin(), adjacency[member].end(), member) !=
                adjacency[member].end();
        }
        if (component.recursive) ++result.statistics.recursive_components;
        result.components.push_back(std::move(component));
    }
    for (std::size_t index = 0; index < result.functions.size(); ++index)
    {
        const auto component_id = component_of[index];
        result.functions[index].recursion_component = component_id;
        const auto component = std::find_if(result.components.begin(), result.components.end(),
            [component_id](const IRCallGraphComponent& item) { return item.id == component_id; });
        result.functions[index].recursive = component != result.components.end() && component->recursive;
    }

    // Topologically order the SCC condensation graph (caller before callee).
    std::vector<std::set<std::uint32_t>> component_edges(result.components.size() + 1U);
    std::vector<std::size_t> indegree(result.components.size() + 1U, 0U);
    for (std::size_t source = 0; source < adjacency.size(); ++source)
    {
        const auto source_component = component_of[source];
        for (const auto destination : adjacency[source])
        {
            const auto destination_component = component_of[destination];
            if (source_component != destination_component &&
                component_edges[source_component].insert(destination_component).second)
                ++indegree[destination_component];
        }
    }
    std::priority_queue<std::uint32_t, std::vector<std::uint32_t>, std::greater<>> ready;
    for (std::uint32_t component = 1U;
         component <= static_cast<std::uint32_t>(result.components.size()); ++component)
    {
        if (indegree[component] == 0U) ready.push(component);
    }
    while (!ready.empty())
    {
        const auto component = ready.top();
        ready.pop();
        result.topological_component_order.push_back(component);
        for (const auto destination : component_edges[component])
        {
            --indegree[destination];
            if (indegree[destination] == 0U) ready.push(destination);
        }
    }
    if (result.topological_component_order.size() != result.components.size())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "M12 SCC condensation graph unexpectedly contains a cycle."));

    // Direct function effects and parameter/return dependencies.
    for (std::size_t function_index = 0; function_index < discovery.functions.size(); ++function_index)
    {
        auto& summary = result.functions[function_index];
        const auto input_iterator = input_map.find(summary.function.value());
        if (input_iterator == input_map.end()) continue;
        const auto& input = input_iterator->second;
        const auto operations = collect_operations(*input.ssa);
        std::unordered_set<std::uint32_t> operation_ids;
        operation_ids.reserve(operations.size());
        for (const auto operation : operations) operation_ids.insert(operation.value());

        std::unordered_map<std::uint32_t, std::uint32_t> argument_by_value;
        argument_by_value.reserve(input.abi->arguments.size());
        summary.parameters.reserve(input.abi->arguments.size());
        for (std::size_t argument_index = 0; argument_index < input.abi->arguments.size(); ++argument_index)
        {
            const auto& argument = input.abi->arguments[argument_index];
            const auto stable_index = static_cast<std::uint32_t>(argument_index);
            argument_by_value.emplace(argument.value.value(), stable_index);
            summary.parameters.push_back(IRParameterSummary{
                stable_index, argument.value, argument.location});
        }
        DependencyTracer tracer{module, operation_ids, argument_by_value,
            result.statistics.dependency_visits, options.maximum_dependency_visits, {}};

        for (const auto operation_id : operations)
        {
            const auto* operation = module.find_operation(operation_id);
            if (operation == nullptr) continue;
            const auto effects = operation->effects;
            summary.direct_effects.reads_memory = summary.direct_effects.reads_memory ||
                effects.contains(IREffect::read_memory);
            summary.direct_effects.writes_memory = summary.direct_effects.writes_memory ||
                effects.contains(IREffect::write_memory);
            summary.direct_effects.reads_architectural_state =
                summary.direct_effects.reads_architectural_state ||
                effects.contains(IREffect::read_architectural_state);
            summary.direct_effects.writes_architectural_state =
                summary.direct_effects.writes_architectural_state ||
                effects.contains(IREffect::write_architectural_state);
            summary.direct_effects.may_trap = summary.direct_effects.may_trap ||
                effects.contains(IREffect::may_trap);
            summary.direct_effects.has_unknown_effects = summary.direct_effects.has_unknown_effects ||
                effects.contains(IREffect::unknown) || operation->semantic_status == IRSemanticStatus::unknown ||
                operation->opcode == IROpcode::unknown_effect;
            if (const auto* call = std::get_if<IRCallAttributes>(&operation->attributes))
                summary.direct_effects.may_unwind = summary.direct_effects.may_unwind || call->may_unwind;

            for (const auto operand : operation->operands)
            {
                auto origins = tracer.trace(operand);
                if (!origins) return std::unexpected(origins.error());
                for (const auto argument_index : *origins)
                {
                    if (argument_index < summary.parameters.size())
                        summary.parameters[argument_index].used_in_computation = true;
                }
            }
        }

        // Parameter memory effects are derived only from M9 references whose
        // pointer expression can be traced to one of the M10 ABI arguments.
        for (const auto& reference : input.dataflow->memory_references)
        {
            auto origins = tracer.trace(reference.pointer);
            if (!origins) return std::unexpected(origins.error());
            for (const auto argument_index : *origins)
            {
                if (argument_index >= summary.parameters.size()) continue;
                auto& parameter = summary.parameters[argument_index];
                const bool reads = reference.kind == IRMemoryReferenceKind::load ||
                    reference.kind == IRMemoryReferenceKind::atomic_read_modify_write;
                const bool writes = reference.kind != IRMemoryReferenceKind::load;
                if (reads && writes)
                    parameter.memory_effect = IRParameterMemoryEffect::read_write;
                else if (reads && parameter.memory_effect == IRParameterMemoryEffect::none)
                    parameter.memory_effect = IRParameterMemoryEffect::read;
                else if (writes && parameter.memory_effect == IRParameterMemoryEffect::none)
                    parameter.memory_effect = IRParameterMemoryEffect::write;
                else if (reads && parameter.memory_effect == IRParameterMemoryEffect::write)
                    parameter.memory_effect = IRParameterMemoryEffect::read_write;
                else if (writes && parameter.memory_effect == IRParameterMemoryEffect::read)
                    parameter.memory_effect = IRParameterMemoryEffect::read_write;
            }
        }

        for (const auto& recovered_return : input.abi->returns)
        {
            auto origins = tracer.trace(recovered_return.value);
            if (!origins) return std::unexpected(origins.error());
            IRReturnParameterDependency dependency;
            dependency.return_location = recovered_return.location;
            dependency.return_value = recovered_return.value;
            dependency.argument_indices = *origins;
            for (const auto argument_index : dependency.argument_indices)
            {
                if (argument_index < summary.parameters.size())
                    summary.parameters[argument_index].returned = true;
            }
            summary.return_dependencies.push_back(std::move(dependency));
        }

        // A parameter stored as data into memory may escape. Address operands
        // are excluded because they describe dereference behavior, not escape.
        for (const auto& reference : input.dataflow->memory_references)
        {
            if (reference.kind == IRMemoryReferenceKind::load) continue;
            const auto* operation = module.find_operation(reference.operation);
            if (operation == nullptr || operation->operands.size() < 3U) continue;
            for (std::size_t operand_index = 2U; operand_index < operation->operands.size(); ++operand_index)
            {
                auto origins = tracer.trace(operation->operands[operand_index]);
                if (!origins) return std::unexpected(origins.error());
                for (const auto argument_index : *origins)
                {
                    if (argument_index < summary.parameters.size())
                        summary.parameters[argument_index].stored_to_memory = true;
                }
            }
        }
    }

    // Calls that cannot be mapped to a lifted call or a supplied callee stay
    // conservative. No guessed indirect target or stack-argument binding.
    for (const auto& edge : discovery.call_graph_edges)
    {
        IRCallSiteSummary call_site;
        call_site.call_edge = edge.id;
        call_site.caller = edge.source_function;
        call_site.callee = edge.destination_function;
        call_site.resolved = edge.destination_function.has_value() &&
            edge.resolution == IRCallTargetResolution::resolved_function;
        call_site.tail_call_candidate = edge.kind == IRCallGraphEdgeKind::tail_call_candidate;
        const auto caller_input = input_map.find(edge.source_function.value());
        const FunctionInputView* caller = caller_input != input_map.end()
            ? &caller_input->second : nullptr;
        const FunctionInputView* callee = nullptr;
        if (call_site.resolved && edge.destination_function.has_value())
        {
            const auto callee_iterator = input_map.find(edge.destination_function->value());
            if (callee_iterator != input_map.end()) callee = &callee_iterator->second;
        }

        if (caller != nullptr)
        {
            const auto operations = collect_operations(*caller->ssa);
            for (const auto operation_id : operations)
            {
                const auto* operation = module.find_operation(operation_id);
                if (operation != nullptr && operation->opcode == IROpcode::call &&
                    has_source_instruction(*operation, edge.call_instruction))
                {
                    call_site.call_operation = operation_id;
                    break;
                }
            }
        }

        if (call_site.tail_call_candidate)
        {
            call_site.unbound_argument_statuses.push_back(
                IRCallSiteBindingStatus::call_operation_not_lifted);
        }
        else if (!call_site.resolved || callee == nullptr || caller == nullptr)
        {
            if (!call_site.resolved)
                call_site.unbound_argument_statuses.push_back(IRCallSiteBindingStatus::unresolved_callee);
            else
                call_site.unbound_argument_statuses.push_back(IRCallSiteBindingStatus::callee_abi_unavailable);
            if (caller != nullptr)
            {
                auto& effects = result.functions[function_indices.at(edge.source_function.value())].direct_effects;
                effects.has_unknown_effects = true;
                effects.reads_memory = true;
                effects.writes_memory = true;
                effects.reads_architectural_state = true;
                effects.writes_architectural_state = true;
                effects.may_unwind = true;
                effects.may_trap = true;
            }
        }
        else if (!call_site.call_operation.has_value())
        {
            call_site.unbound_argument_statuses.push_back(IRCallSiteBindingStatus::call_operation_not_lifted);
        }
        else
        {
            const auto caller_ssa_block = std::find_if(caller->ssa->blocks.begin(),
                caller->ssa->blocks.end(), [&](const IRSSABasicBlock& block)
                {
                    return std::find(block.operations.begin(), block.operations.end(),
                        *call_site.call_operation) != block.operations.end();
                });
            if (caller_ssa_block == caller->ssa->blocks.end())
            {
                call_site.unbound_argument_statuses.push_back(IRCallSiteBindingStatus::call_operation_not_lifted);
            }
            else
            {
                for (std::size_t argument_index = 0;
                     argument_index < callee->abi->arguments.size(); ++argument_index)
                {
                    const auto& argument = callee->abi->arguments[argument_index];
                    if (argument.location_kind == IRABIArgumentLocationKind::stack_slot)
                    {
                        call_site.unbound_argument_statuses.push_back(
                            IRCallSiteBindingStatus::unsupported_stack_argument);
                        continue;
                    }
                    const auto* value = module.find_value(argument.value);
                    const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
                    const auto required_width = argument.observed_width_bits != 0U
                        ? argument.observed_width_bits
                        : (type != nullptr ? type->bit_width : 0U);
                    const auto caller_value = value_at_call_register(*caller->ssa,
                        caller_ssa_block->id, *call_site.call_operation,
                        argument.location, required_width);
                    const auto* caller_ir_value = caller_value.has_value()
                        ? module.find_value(*caller_value) : nullptr;
                    if (!caller_value.has_value() || caller_ir_value == nullptr ||
                        caller_ir_value->kind == IRValueKind::unknown)
                    {
                        call_site.unbound_argument_statuses.push_back(
                            IRCallSiteBindingStatus::caller_state_not_tracked);
                        continue;
                    }
                    call_site.argument_bindings.push_back(IRCallSiteArgumentBinding{
                        edge.id, *call_site.call_operation, edge.source_function,
                        *edge.destination_function, static_cast<std::uint32_t>(argument_index),
                        argument.location, *caller_value, argument.value, IRTypeConfidence::medium});
                }
            }
        }
        result.statistics.argument_bindings += call_site.argument_bindings.size();
        result.call_sites.push_back(std::move(call_site));
    }

    result.statistics.analyzed_functions = input_map.size();
    result.statistics.call_sites = result.call_sites.size();
    for (const auto& site : result.call_sites)
    {
        if (site.tail_call_candidate) continue;
        if (site.resolved) ++result.statistics.resolved_call_sites;
        else ++result.statistics.unresolved_call_sites;
    }

    // Unknown call effects are added above. Propagate callee effects to a
    // fixed point; SCC collapsing guarantees recursion cannot cause divergence.
    for (auto& summary : result.functions) summary.transitive_effects = summary.direct_effects;
    bool changed = true;
    while (changed)
    {
        if (++result.statistics.summary_iterations > options.maximum_summary_iterations)
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "M12 interprocedural summary-iteration budget exceeded."));
        changed = false;
        for (std::size_t source = 0; source < adjacency.size(); ++source)
        {
            auto combined = result.functions[source].transitive_effects;
            for (const auto destination : adjacency[source])
                merge_effects(combined, result.functions[destination].transitive_effects);
            if (has_effect_change(combined, result.functions[source].transitive_effects))
            {
                result.functions[source].transitive_effects = combined;
                changed = true;
            }
        }
    }

    return result;
}

[[nodiscard]] IRResult<InputMap> make_input_map(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRInterproceduralFunctionInput> inputs,
    const IRInterproceduralOptions& options,
    std::size_t& total_operations)
{
    InputMap input_map;
    auto validated = validate_inputs(module, discovery, inputs, options, input_map, total_operations);
    if (!validated) return std::unexpected(validated.error());
    return input_map;
}

} // namespace

IRResult<IRInterproceduralResult> IRInterproceduralAnalyzer::analyze(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRInterproceduralFunctionInput> functions,
    const IRInterproceduralOptions& options) const
{
    std::size_t total_operations = 0U;
    auto input_map = make_input_map(module, discovery, functions, options, total_operations);
    if (!input_map) return std::unexpected(input_map.error());
    return compute_result(module, discovery, *input_map, options);
}

bool IRInterproceduralVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRInterproceduralVerificationReport IRInterproceduralVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRInterproceduralFunctionInput> functions,
    const IRInterproceduralResult& result,
    const IRInterproceduralOptions& options) const
{
    IRInterproceduralVerificationReport report;
    std::size_t total_operations = 0U;
    auto input_map = make_input_map(module, discovery, functions, options, total_operations);
    if (!input_map)
    {
        report.diagnostics.push_back(IRInterproceduralDiagnostic{
            input_map.error().message, std::nullopt, std::nullopt, std::nullopt});
        return report;
    }
    auto expected = compute_result(module, discovery, *input_map, options);
    if (!expected)
    {
        report.diagnostics.push_back(IRInterproceduralDiagnostic{
            expected.error().message, std::nullopt, std::nullopt, std::nullopt});
        return report;
    }
    if (result.functions != expected->functions)
        report.diagnostics.push_back(IRInterproceduralDiagnostic{
            "Function summaries, parameter dependencies, or transitive effects do not match recomputed facts.",
            std::nullopt, std::nullopt, std::nullopt});
    if (result.call_sites != expected->call_sites)
        report.diagnostics.push_back(IRInterproceduralDiagnostic{
            "Call-site resolution or ABI argument bindings do not match recomputed facts.",
            std::nullopt, std::nullopt, std::nullopt});
    if (result.components != expected->components ||
        result.topological_component_order != expected->topological_component_order)
    {
        report.diagnostics.push_back(IRInterproceduralDiagnostic{
            "Call-graph strongly connected components or condensation order are invalid.",
            std::nullopt, std::nullopt, std::nullopt});
    }
    if (result.statistics != expected->statistics)
        report.diagnostics.push_back(IRInterproceduralDiagnostic{
            "Interprocedural statistics do not match recomputed facts.",
            std::nullopt, std::nullopt, std::nullopt});
    if (result.diagnostics != expected->diagnostics)
        report.diagnostics.push_back(IRInterproceduralDiagnostic{
            "Interprocedural diagnostics do not match recomputed facts.",
            std::nullopt, std::nullopt, std::nullopt});
    return report;
}

std::string_view to_string(IRParameterMemoryEffect effect) noexcept
{
    switch (effect)
    {
    case IRParameterMemoryEffect::none: return "none";
    case IRParameterMemoryEffect::read: return "read";
    case IRParameterMemoryEffect::write: return "write";
    case IRParameterMemoryEffect::read_write: return "read_write";
    }
    return "unknown";
}

std::string_view to_string(IRCallSiteBindingStatus status) noexcept
{
    switch (status)
    {
    case IRCallSiteBindingStatus::bound: return "bound";
    case IRCallSiteBindingStatus::caller_state_not_tracked: return "caller_state_not_tracked";
    case IRCallSiteBindingStatus::callee_abi_unavailable: return "callee_abi_unavailable";
    case IRCallSiteBindingStatus::unsupported_stack_argument: return "unsupported_stack_argument";
    case IRCallSiteBindingStatus::call_operation_not_lifted: return "call_operation_not_lifted";
    case IRCallSiteBindingStatus::unresolved_callee: return "unresolved_callee";
    }
    return "unknown";
}

} // namespace e3fc::ir
