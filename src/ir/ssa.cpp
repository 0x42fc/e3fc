#include "e3fc/ir/ssa_builder.hpp"

#include "e3fc/ir/ir_verifier.hpp"

#include <algorithm>
#include <bit>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace e3fc::ir
{
namespace
{

[[nodiscard]] IRError make_error(IRErrorCode code, std::string message)
{
    return IRError{code, std::move(message)};
}

[[nodiscard]] bool is_opaque_architectural_state_clobber(
    const IROperation& operation) noexcept
{
    if (!operation.effects.contains(IREffect::write_architectural_state) ||
        operation.opcode == IROpcode::write_state)
        return false;

    // These vector intrinsics return their state-producing values explicitly;
    // the lifter follows them with typed write_state operations for XMM/YMM/
    // ZMM and MXCSR. Treating them as opaque would discard that precision.
    if (std::holds_alternative<IRVectorOperationAttributes>(operation.attributes) ||
        std::holds_alternative<IRAVXVectorOperationAttributes>(operation.attributes))
        return false;

    // Calls use an unknown calling convention until ABI recovery. x87 stack
    // intrinsics and unknown-effect operations likewise hide state writes.
    return true;
}

[[nodiscard]] bool opaque_clobber_affects_variable(
    const IROperation& operation,
    const IRSSAVariable& variable) noexcept
{
    if (!is_opaque_architectural_state_clobber(operation) ||
        variable.kind != IRSSAVariableKind::architectural_state_slice)
        return false;
    if (std::holds_alternative<IRX87StackAttributes>(operation.attributes))
        return variable.state_space.starts_with("x86_64.x87.");
    return true;
}

[[nodiscard]] bool is_memory_state_operation(
    const IROperation& operation,
    const IRModule& module) noexcept
{
    const auto has_memory_type = [&module](IRValueId value_id) noexcept
    {
        const auto* value = module.find_value(value_id);
        const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
        return type != nullptr && type->kind == IRTypeKind::memory_state;
    };
    if (std::any_of(operation.operands.begin(), operation.operands.end(), has_memory_type)) return true;
    if (operation.result.has_value() && has_memory_type(*operation.result)) return true;
    return std::any_of(operation.additional_results.begin(), operation.additional_results.end(), has_memory_type);
}

[[nodiscard]] std::optional<IRValueId> memory_definition_value(
    const IROperation& operation,
    const IRModule& module)
{
    if (!operation.effects.contains(IREffect::write_memory)) return std::nullopt;
    if (operation.result.has_value())
    {
        const auto* value = module.find_value(*operation.result);
        const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
        if (type != nullptr && type->kind == IRTypeKind::memory_state) return operation.result;
    }
    for (const auto additional : operation.additional_results)
    {
        const auto* value = module.find_value(additional);
        const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
        if (type != nullptr && type->kind == IRTypeKind::memory_state) return additional;
    }
    return std::nullopt;
}

[[nodiscard]] bool may_write_memory_without_version(
    const IROperation& operation,
    const IRModule& module) noexcept
{
    const auto* unknown = std::get_if<IRUnknownEffectAttributes>(&operation.attributes);
    const bool may_write = operation.effects.contains(IREffect::write_memory) ||
        operation.effects.contains(IREffect::unknown) ||
        (unknown != nullptr && unknown->may_write_memory);
    return may_write && !memory_definition_value(operation, module).has_value();
}

[[nodiscard]] IRProvenance transformation_provenance(
    const IRProvenance& source,
    std::string rule)
{
    IRProvenance provenance = source;
    provenance.transformation = IRTransformationOrigin{
        "ssa-construction", "1", std::move(rule), IRVerificationStatus::verified_by_rule};
    return provenance;
}

struct StateInterval
{
    std::string state_space;
    std::uint32_t begin = 0;
    std::uint32_t end = 0;
};

struct VariableWork
{
    IRSSAVariable public_record;
    std::vector<std::size_t> definition_blocks;
    std::vector<IRValueId> version_stack;
    std::map<std::size_t, IROperationId> phi_by_block;
};

struct BlockWork
{
    IRBasicBlockId id;
    std::vector<std::size_t> predecessors;
    std::vector<std::size_t> successors;
    std::vector<IROperationId> original_operations;
    std::vector<std::vector<IROperationId>> operations_by_instruction;
    std::vector<std::size_t> dominators;
    std::optional<std::size_t> immediate_dominator;
    std::vector<std::size_t> dominator_children;
    std::vector<std::size_t> dominance_frontier;
    std::vector<std::size_t> phi_variables;
    std::vector<IROperationId> phi_operations;
    std::vector<IROperationId> ordered_operations;
};

[[nodiscard]] bool bit_is_set(const std::vector<std::uint64_t>& bits, std::size_t index) noexcept
{
    const auto word = index / 64U;
    const auto mask = std::uint64_t{1} << (index % 64U);
    return (bits[word] & mask) != 0U;
}

void set_bit(std::vector<std::uint64_t>& bits, std::size_t index) noexcept
{
    bits[index / 64U] |= std::uint64_t{1} << (index % 64U);
}

[[nodiscard]] std::vector<std::size_t> set_indices(
    const std::vector<std::uint64_t>& bits,
    std::size_t bit_count)
{
    std::vector<std::size_t> result;
    for (std::size_t word_index = 0; word_index < bits.size(); ++word_index)
    {
        auto word = bits[word_index];
        while (word != 0U)
        {
            const auto bit = static_cast<std::size_t>(std::countr_zero(word));
            const auto index = word_index * 64U + bit;
            if (index < bit_count) result.push_back(index);
            word &= word - 1U;
        }
    }
    return result;
}

[[nodiscard]] std::size_t bit_count(const std::vector<std::uint64_t>& bits) noexcept
{
    std::size_t count = 0;
    for (const auto word : bits) count += static_cast<std::size_t>(std::popcount(word));
    return count;
}

[[nodiscard]] bool is_dominator(
    const std::vector<std::vector<std::uint64_t>>& dominators,
    std::size_t dominator,
    std::size_t block) noexcept
{
    return bit_is_set(dominators[block], dominator);
}

[[nodiscard]] bool value_is_external_to_function(
    const IRModule& module,
    IRValueId value_id,
    const std::map<IROperationId, std::size_t>& operation_blocks)
{
    const auto* value = module.find_value(value_id);
    if (value == nullptr || !value->defining_operation.has_value()) return true;
    return !operation_blocks.contains(*value->defining_operation);
}

[[nodiscard]] std::optional<std::size_t> definition_block(
    const IRModule& module,
    IRValueId value_id,
    const std::map<IROperationId, std::size_t>& operation_blocks)
{
    const auto* value = module.find_value(value_id);
    if (value == nullptr || !value->defining_operation.has_value()) return std::nullopt;
    const auto it = operation_blocks.find(*value->defining_operation);
    if (it == operation_blocks.end()) return std::nullopt;
    return it->second;
}

[[nodiscard]] IRResult<IRValueId> append_extract(
    IRModule& module,
    IRValueId source,
    std::uint32_t offset,
    std::uint32_t width,
    const IRProvenance& source_provenance)
{
    auto type = module.intern_type(IRTypeSpec::bits(width));
    if (!type) return std::unexpected(type.error());
    IROperationSpec spec;
    spec.opcode = IROpcode::extract_bits;
    spec.operands = {source};
    spec.result_type = *type;
    spec.attributes = IRBitSliceAttributes{offset};
    spec.provenance = transformation_provenance(source_provenance, "split-state-write");
    spec.result_debug_name = "ssa.state.slice";
    auto built = module.append_operation(std::move(spec));
    if (!built) return std::unexpected(built.error());
    if (!built->result.has_value())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "SSA state extraction unexpectedly produced no result."));
    return *built->result;
}

[[nodiscard]] IRResult<IRValueId> append_concat(
    IRModule& module,
    IRValueId low,
    IRValueId high,
    std::uint32_t width,
    const IRProvenance& source_provenance)
{
    auto type = module.intern_type(IRTypeSpec::bits(width));
    if (!type) return std::unexpected(type.error());
    IROperationSpec spec;
    spec.opcode = IROpcode::concat;
    spec.operands = {low, high};
    spec.result_type = *type;
    spec.provenance = transformation_provenance(source_provenance, "compose-state-read");
    spec.result_debug_name = "ssa.state.composed";
    auto built = module.append_operation(std::move(spec));
    if (!built) return std::unexpected(built.error());
    if (!built->result.has_value())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "SSA state concatenation unexpectedly produced no result."));
    return *built->result;
}

[[nodiscard]] IRResult<IRValueId> append_state_version(
    IRModule& module,
    IRValueId source,
    IRTypeId result_type,
    const IRProvenance& source_provenance)
{
    IROperationSpec spec;
    spec.opcode = IROpcode::copy;
    spec.operands = {source};
    spec.result_type = result_type;
    spec.provenance = transformation_provenance(source_provenance, "define-state-version");
    spec.result_debug_name = "ssa.state.version";
    auto built = module.append_operation(std::move(spec));
    if (!built) return std::unexpected(built.error());
    if (!built->result.has_value())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "SSA state-version copy unexpectedly produced no result."));
    return *built->result;
}

[[nodiscard]] std::vector<std::size_t> find_state_atoms(
    const std::vector<IRSSAVariable>& variables,
    const IRStateAccessAttributes& access)
{
    const auto end = static_cast<std::uint64_t>(access.bit_offset) + access.bit_width;
    std::vector<std::size_t> result;
    std::uint64_t cursor = access.bit_offset;
    for (std::size_t index = 0; index < variables.size(); ++index)
    {
        const auto& variable = variables[index];
        if (variable.kind != IRSSAVariableKind::architectural_state_slice ||
            variable.state_space != access.state_space) continue;
        const auto atom_begin = static_cast<std::uint64_t>(variable.bit_offset);
        const auto atom_end = atom_begin + variable.bit_width;
        if (atom_begin < access.bit_offset || atom_end > end) continue;
        if (atom_begin == cursor)
        {
            result.push_back(index);
            cursor = atom_end;
        }
    }
    if (cursor != end) return {};
    return result;
}

[[nodiscard]] IRResult<void> build_dominators(
    std::vector<BlockWork>& blocks,
    std::size_t entry_index,
    IRSSAStatistics& statistics)
{
    const auto count = blocks.size();
    const auto word_count = (count + 63U) / 64U;
    std::vector<std::vector<std::uint64_t>> dominators(
        count, std::vector<std::uint64_t>(word_count, 0U));
    for (std::size_t block = 0; block < count; ++block)
    {
        if (block == entry_index)
        {
            set_bit(dominators[block], block);
        }
        else
        {
            for (std::size_t word = 0; word < word_count; ++word)
                dominators[block][word] = std::numeric_limits<std::uint64_t>::max();
            if ((count % 64U) != 0U)
                dominators[block].back() &= (std::uint64_t{1} << (count % 64U)) - 1U;
        }
    }

    bool changed = true;
    while (changed)
    {
        changed = false;
        ++statistics.dominator_iterations;
        for (std::size_t block = 0; block < count; ++block)
        {
            if (block == entry_index) continue;
            if (blocks[block].predecessors.empty())
            {
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "A reachable non-entry block has no reachable predecessor."));
            }
            auto updated = dominators[blocks[block].predecessors.front()];
            for (std::size_t pred_index = 1; pred_index < blocks[block].predecessors.size(); ++pred_index)
            {
                const auto& pred = dominators[blocks[block].predecessors[pred_index]];
                for (std::size_t word = 0; word < word_count; ++word) updated[word] &= pred[word];
            }
            set_bit(updated, block);
            if (updated != dominators[block])
            {
                dominators[block] = std::move(updated);
                changed = true;
            }
        }
        if (statistics.dominator_iterations > count + 1U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Dominator iteration exceeded the monotonic convergence bound."));
        }
    }

    for (std::size_t block = 0; block < count; ++block)
    {
        blocks[block].dominators = set_indices(dominators[block], count);
        if (block == entry_index) continue;
        const auto strict = blocks[block].dominators;
        std::optional<std::size_t> best;
        std::size_t best_depth = 0;
        for (const auto candidate : strict)
        {
            if (candidate == block) continue;
            const auto depth = bit_count(dominators[candidate]);
            if (!best.has_value() || depth > best_depth)
            {
                best = candidate;
                best_depth = depth;
            }
        }
        if (!best.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Could not determine an immediate dominator for a reachable block."));
        }
        blocks[block].immediate_dominator = *best;
        blocks[*best].dominator_children.push_back(block);
    }

    // Dominance frontier: x is in DF(y) iff x dominates a predecessor of y
    // and x does not strictly dominate y. This definition handles self-loops
    // and irreducible control flow without relying on a reducibility assumption.
    for (std::size_t block = 0; block < count; ++block)
    {
        for (const auto predecessor : blocks[block].predecessors)
        {
            for (const auto candidate : blocks[predecessor].dominators)
            {
                const bool strictly_dominates_block = candidate != block &&
                    is_dominator(dominators, candidate, block);
                if (!strictly_dominates_block)
                    blocks[candidate].dominance_frontier.push_back(block);
            }
        }
    }
    for (auto& block : blocks)
    {
        std::sort(block.dominator_children.begin(), block.dominator_children.end());
        std::sort(block.dominance_frontier.begin(), block.dominance_frontier.end());
        block.dominance_frontier.erase(
            std::unique(block.dominance_frontier.begin(), block.dominance_frontier.end()),
            block.dominance_frontier.end());
    }
    return {};
}


} // namespace

IRSSABasicBlock* IRSSAFunctionResult::find_block(IRBasicBlockId id) noexcept
{
    const auto it = std::find_if(blocks.begin(), blocks.end(), [id](const IRSSABasicBlock& block)
    {
        return block.id == id;
    });
    return it != blocks.end() ? &*it : nullptr;
}

const IRSSABasicBlock* IRSSAFunctionResult::find_block(IRBasicBlockId id) const noexcept
{
    const auto it = std::find_if(blocks.begin(), blocks.end(), [id](const IRSSABasicBlock& block)
    {
        return block.id == id;
    });
    return it != blocks.end() ? &*it : nullptr;
}

bool IRSSAVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRResult<IRSSAFunctionResult> IRSSABuilder::build(
    IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    IRFunctionId function_id,
    const IRSSAOptions& options) const
{
    if (!function_id.valid())
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "SSA requires a valid function ID."));
    if (options.maximum_block_count == 0U || options.maximum_edge_count == 0U ||
        options.maximum_operation_count == 0U || options.maximum_variable_count == 0U ||
        options.maximum_phi_count == 0U || options.maximum_block_count > 16'384U ||
        options.maximum_edge_count > 1'000'000U || options.maximum_variable_count > 1'000'000U ||
        options.maximum_phi_count > 2'000'000U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "SSA analysis budgets are zero or exceed the implementation's hard ceilings."));
    }
    const auto* function = discovery.find_function(function_id);
    if (function == nullptr || !function->entry_block.has_value() || function->basic_blocks.empty())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "SSA requires a discovered function with a resolved entry block and body."));
    if (function->has_overlapping_ownership)
        return std::unexpected(make_error(IRErrorCode::unsupported_operation,
            "SSA refuses a function whose ownership overlaps another function."));
    if (discovery.control_flow_graph.blocks.size() > options.maximum_block_count ||
        discovery.control_flow_graph.edges.size() > options.maximum_edge_count ||
        module.operations().size() > options.maximum_operation_count)
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "SSA input exceeds a configured analysis budget."));

    const auto cfg_report = IRCFGVerifier{}.verify(module, discovery);
    if (!cfg_report.succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "SSA requires a valid CFG: " +
            (cfg_report.diagnostics.empty() ? std::string("unknown CFG error") : cfg_report.diagnostics.front().message)));
    const auto input_ir_report = IRVerifier{}.verify(module);
    if (!input_ir_report.succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "SSA input IR is invalid: " +
            (input_ir_report.diagnostics.empty() ? std::string("unknown IR error") : input_ir_report.diagnostics.front().message)));

    // Work on a complete copy because the pass rewrites existing read-state
    // and memory-token operands in addition to appending SSA operations.
    IRModule working = module;
    IRSSAFunctionResult result;
    result.function = function_id;
    result.entry_block = *function->entry_block;

    std::vector<IRBasicBlockId> function_block_ids = function->basic_blocks;
    std::sort(function_block_ids.begin(), function_block_ids.end());
    function_block_ids.erase(std::unique(function_block_ids.begin(), function_block_ids.end()),
                             function_block_ids.end());
    if (function_block_ids.size() > options.maximum_block_count)
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Function block count exceeds SSA budget."));

    std::map<IRBasicBlockId, std::size_t> block_indices;
    std::vector<BlockWork> blocks(function_block_ids.size());
    for (std::size_t index = 0; index < function_block_ids.size(); ++index)
    {
        const auto* block = discovery.control_flow_graph.find_block(function_block_ids[index]);
        if (block == nullptr)
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                "Function references a basic block missing from the CFG."));
        if (block->function_owners.size() > 1U)
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "SSA refuses a basic block owned by multiple functions."));
        blocks[index].id = function_block_ids[index];
        block_indices.emplace(function_block_ids[index], index);
    }
    const auto entry_it = block_indices.find(*function->entry_block);
    if (entry_it == block_indices.end())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "Function entry block is not part of its block membership."));
    const std::size_t entry_index = entry_it->second;

    for (const auto& edge : discovery.control_flow_graph.edges)
    {
        const auto source_it = block_indices.find(edge.source);
        if (source_it == block_indices.end()) continue;
        if (edge.resolution != IRTargetResolution::resolved_block)
        {
            const bool explicit_exit = !edge.destination.has_value() &&
                edge.resolution == IRTargetResolution::no_sequential_successor &&
                (edge.kind == IRControlFlowEdgeKind::return_exit ||
                 edge.kind == IRControlFlowEdgeKind::trap_exit ||
                 edge.kind == IRControlFlowEdgeKind::halt_exit);
            if (!explicit_exit)
                return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                    "SSA requires resolved intra-function control flow; an indirect, undecoded, or discontinuous edge remains unresolved."));
            continue;
        }
        if (!edge.destination.has_value())
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "Resolved CFG edge is missing its destination block."));
        const auto destination_it = block_indices.find(*edge.destination);
        if (destination_it != block_indices.end())
        {
            blocks[source_it->second].successors.push_back(destination_it->second);
            blocks[destination_it->second].predecessors.push_back(source_it->second);
        }
    }
    for (auto& block : blocks)
    {
        auto normalize = [](std::vector<std::size_t>& items)
        {
            std::sort(items.begin(), items.end());
            items.erase(std::unique(items.begin(), items.end()), items.end());
        };
        normalize(block.predecessors);
        normalize(block.successors);
    }

    // A discovered function's basic-block membership must be reachable from
    // its entry. Disconnected blocks are reported explicitly, not silently
    // assigned an arbitrary synthetic execution path.
    std::vector<bool> reachable(blocks.size(), false);
    std::deque<std::size_t> reachability_queue;
    reachable[entry_index] = true;
    reachability_queue.push_back(entry_index);
    while (!reachability_queue.empty())
    {
        const auto current = reachability_queue.front();
        reachability_queue.pop_front();
        for (const auto successor : blocks[current].successors)
        {
            if (!reachable[successor])
            {
                reachable[successor] = true;
                reachability_queue.push_back(successor);
            }
        }
    }
    for (std::size_t index = 0; index < blocks.size(); ++index)
    {
        if (!reachable[index]) result.unreachable_blocks.push_back(blocks[index].id);
    }
    if (!result.unreachable_blocks.empty())
        return std::unexpected(make_error(IRErrorCode::unsupported_operation,
            "SSA refuses disconnected blocks inside the discovered function; analyze those regions separately."));

    result.statistics.reachable_blocks = blocks.size();
    for (const auto& block : blocks) result.statistics.control_flow_edges += block.successors.size();

    std::map<IRSourceInstructionId, std::pair<std::size_t, std::size_t>> source_locations;
    for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index)
    {
        const auto* block_record = discovery.control_flow_graph.find_block(blocks[block_index].id);
        blocks[block_index].operations_by_instruction.resize(block_record->instructions.size());
        for (std::size_t instruction_index = 0; instruction_index < block_record->instructions.size(); ++instruction_index)
        {
            const auto source_id = block_record->instructions[instruction_index];
            if (!source_locations.emplace(source_id, std::pair{block_index, instruction_index}).second)
                return std::unexpected(make_error(IRErrorCode::invalid_argument,
                    "A source instruction appears in multiple blocks of one function."));
        }
    }

    std::map<IROperationId, std::size_t> operation_blocks;
    for (const auto& operation : working.operations())
    {
        std::optional<std::pair<std::size_t, std::size_t>> location;
        for (const auto source_id : operation.provenance.source_instructions)
        {
            const auto source_it = source_locations.find(source_id);
            if (source_it == source_locations.end()) continue;
            if (location.has_value() && location->first != source_it->second.first)
                return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                    "An IR operation has provenance spanning multiple basic blocks; split it before SSA."));
            if (location.has_value() && location->second != source_it->second.second)
                return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                    "An IR operation has provenance spanning multiple instructions; split it before SSA."));
            location = source_it->second;
        }
        if (location.has_value())
        {
            if (operation.opcode == IROpcode::phi)
                return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                    "SSA input already contains a phi operation in the selected function."));
            blocks[location->first].operations_by_instruction[location->second].push_back(operation.id);
            blocks[location->first].original_operations.push_back(operation.id);
            operation_blocks.emplace(operation.id, location->first);
        }
    }
    for (auto& block : blocks)
    {
        for (const auto& instruction_operations : block.operations_by_instruction)
            block.ordered_operations.insert(block.ordered_operations.end(),
                instruction_operations.begin(), instruction_operations.end());
    }

    // Collect state-slice interval boundaries. Disjoint atoms allow a 64-bit
    // read to observe an earlier 32-bit write without conflating aliases.
    std::map<std::string, std::set<std::uint32_t>> state_boundaries;
    std::vector<StateInterval> state_intervals;
    std::set<IRValueId> memory_entry_candidates;
    std::set<IRValueId> memory_outputs;
    bool has_memory_operations = false;
    for (const auto& block : blocks)
    {
        for (const auto operation_id : block.original_operations)
        {
            const auto* operation = working.find_operation(operation_id);
            if (operation == nullptr)
                return std::unexpected(make_error(IRErrorCode::invalid_operation, "Block references an invalid IR operation."));
            if (operation->opcode == IROpcode::read_state || operation->opcode == IROpcode::write_state)
            {
                const auto* attributes = std::get_if<IRStateAccessAttributes>(&operation->attributes);
                if (attributes == nullptr || attributes->state_space.empty() || attributes->bit_width == 0U ||
                    static_cast<std::uint64_t>(attributes->bit_offset) + attributes->bit_width >
                        std::numeric_limits<std::uint32_t>::max())
                    return std::unexpected(make_error(IRErrorCode::invalid_argument,
                        "SSA encountered a malformed architectural-state slice."));
                const auto end = attributes->bit_offset + attributes->bit_width;
                state_boundaries[attributes->state_space].insert(attributes->bit_offset);
                state_boundaries[attributes->state_space].insert(end);
                state_intervals.push_back(StateInterval{attributes->state_space, attributes->bit_offset, end});
            }
            if (is_memory_state_operation(*operation, working))
            {
                has_memory_operations = true;
                if (operation->operands.empty())
                    return std::unexpected(make_error(IRErrorCode::invalid_operation,
                        "SSA encountered a memory operation without a memory-state operand."));
                const auto token = operation->operands[0];
                const auto* value = working.find_value(token);
                const auto* type = value != nullptr ? working.find_type(value->type) : nullptr;
                if (type == nullptr || type->kind != IRTypeKind::memory_state)
                    return std::unexpected(make_error(IRErrorCode::invalid_type,
                        "SSA memory operation operand zero must be a memory-state token."));
                if (const auto output = memory_definition_value(*operation, working); output.has_value())
                    memory_outputs.insert(*output);
            }
        }
    }

    // Materialize non-overlapping state atoms, omitting gaps that are never
    // observed or written by this function.
    for (const auto& [state_space, points_set] : state_boundaries)
    {
        const std::vector<std::uint32_t> points(points_set.begin(), points_set.end());
        for (std::size_t point_index = 0; point_index + 1U < points.size(); ++point_index)
        {
            const auto begin = points[point_index];
            const auto end = points[point_index + 1U];
            if (begin == end) continue;
            const bool covered = std::any_of(state_intervals.begin(), state_intervals.end(),
                [&](const StateInterval& interval)
                {
                    return interval.state_space == state_space && interval.begin <= begin && interval.end >= end;
                });
            if (!covered) continue;
            if (result.variables.size() >= options.maximum_variable_count)
                return std::unexpected(make_error(IRErrorCode::invalid_argument, "SSA variable budget exceeded."));
            auto type = working.intern_type(IRTypeSpec::bits(end - begin));
            if (!type) return std::unexpected(type.error());
            std::ostringstream name;
            name << "ssa.entry.state." << state_space << '.' << begin << '.' << (end - begin);
            auto entry = working.add_input_value(*type, name.str(), transformation_provenance({}, "entry-state-version"));
            if (!entry) return std::unexpected(entry.error());
            result.variables.push_back(IRSSAVariable{
                IRSSAVariableKind::architectural_state_slice, state_space, begin, end - begin, *type, *entry});
        }
    }
    result.statistics.architectural_state_variables = result.variables.size();

    // Find the unique incoming memory token used by this function. Tokens
    // produced by stores and atomic RMWs within this function are definitions,
    // not entry seeds. Multiple independent seeds are ambiguous and rejected.
    if (has_memory_operations)
    {
        for (const auto& block : blocks)
        {
            for (const auto operation_id : block.original_operations)
            {
                const auto* operation = working.find_operation(operation_id);
                if (operation == nullptr || !is_memory_state_operation(*operation, working)) continue;
                if (!memory_outputs.contains(operation->operands[0]))
                    memory_entry_candidates.insert(operation->operands[0]);
            }
        }
        if (memory_entry_candidates.size() != 1U)
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "SSA requires exactly one incoming memory-state token for the selected function."));
        const auto entry_value = *memory_entry_candidates.begin();
        const auto* value = working.find_value(entry_value);
        const auto* type = value != nullptr ? working.find_type(value->type) : nullptr;
        if (type == nullptr || type->kind != IRTypeKind::memory_state)
            return std::unexpected(make_error(IRErrorCode::invalid_type, "SSA memory entry token has an invalid type."));
        result.variables.push_back(IRSSAVariable{
            IRSSAVariableKind::memory_state, "memory", 0U, 0U, value->type, entry_value});
        result.statistics.memory_state_variables = 1U;
    }

    if (result.variables.size() > options.maximum_variable_count)
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "SSA variable budget exceeded."));

    // Identify write sites for every state atom and memory token.
    std::vector<std::set<std::size_t>> definition_sites(result.variables.size());
    for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index)
    {
        for (const auto operation_id : blocks[block_index].original_operations)
        {
            const auto* operation = working.find_operation(operation_id);
            if (operation == nullptr) continue;
            if (operation->opcode == IROpcode::write_state)
            {
                const auto* attributes = std::get_if<IRStateAccessAttributes>(&operation->attributes);
                if (attributes == nullptr) continue;
                for (const auto variable_index : find_state_atoms(result.variables, *attributes))
                    definition_sites[variable_index].insert(block_index);
            }
            if (is_opaque_architectural_state_clobber(*operation))
            {
                for (std::size_t variable_index = 0; variable_index < result.variables.size(); ++variable_index)
                {
                    if (opaque_clobber_affects_variable(*operation, result.variables[variable_index]))
                        definition_sites[variable_index].insert(block_index);
                }
            }
            if (result.statistics.memory_state_variables != 0U &&
                (memory_definition_value(*operation, working).has_value() ||
                 may_write_memory_without_version(*operation, working)))
                definition_sites.back().insert(block_index);
        }
    }

    auto dominators_result = build_dominators(blocks, entry_index, result.statistics);
    if (!dominators_result) return std::unexpected(dominators_result.error());

    // Iterated dominance-frontier phi placement, independently for each
    // architectural state atom and the memory-state token.
    std::size_t phi_count = 0;
    std::vector<std::map<std::size_t, IROperationId>> phi_by_variable(result.variables.size());
    for (std::size_t variable_index = 0; variable_index < result.variables.size(); ++variable_index)
    {
        std::deque<std::size_t> worklist;
        std::set<std::size_t> queued = definition_sites[variable_index];
        for (const auto site : definition_sites[variable_index]) worklist.push_back(site);
        std::set<std::size_t> placed;
        while (!worklist.empty())
        {
            const auto definition_block = worklist.front();
            worklist.pop_front();
            for (const auto frontier_block : blocks[definition_block].dominance_frontier)
            {
                if (!placed.insert(frontier_block).second) continue;
                if (++phi_count > options.maximum_phi_count)
                    return std::unexpected(make_error(IRErrorCode::invalid_argument, "SSA phi-node budget exceeded."));
                auto& target = blocks[frontier_block];
                target.phi_variables.push_back(variable_index);
                if (!queued.contains(frontier_block))
                {
                    queued.insert(frontier_block);
                    worklist.push_back(frontier_block);
                }
            }
        }
    }

    // Reserve phi result IDs before renaming so loop back-edges can refer to
    // stable results. The incoming predecessor order is numeric and stable.
    for (std::size_t block_index = 0; block_index < blocks.size(); ++block_index)
    {
        auto& block = blocks[block_index];
        std::sort(block.phi_variables.begin(), block.phi_variables.end());
        for (const auto variable_index : block.phi_variables)
        {
            std::vector<std::uint32_t> predecessor_ids;
            if (block_index == entry_index) predecessor_ids.push_back(0U);
            for (const auto predecessor : block.predecessors)
                predecessor_ids.push_back(blocks[predecessor].id.value());
            std::sort(predecessor_ids.begin() + (block_index == entry_index ? 1 : 0), predecessor_ids.end());
            IROperationSpec phi_spec;
            phi_spec.opcode = IROpcode::phi;
            phi_spec.result_type = result.variables[variable_index].type;
            phi_spec.attributes = IRPhiAttributes{predecessor_ids};
            phi_spec.provenance = transformation_provenance({}, "insert-dominance-frontier-phi");
            phi_spec.result_debug_name = "ssa.phi." + std::to_string(block.id.value()) + "." +
                std::to_string(variable_index);
            auto built = working.append_operation(std::move(phi_spec));
            if (!built) return std::unexpected(built.error());
            if (!built->result.has_value())
                return std::unexpected(make_error(IRErrorCode::invalid_operation, "SSA phi did not produce a result."));
            phi_by_variable[variable_index].emplace(block_index, built->operation);
            block.phi_operations.push_back(built->operation);
            block.ordered_operations.insert(block.ordered_operations.begin() +
                static_cast<std::ptrdiff_t>(block.phi_operations.size() - 1U), built->operation);
            result.phis.push_back(IRSSAPhiRecord{
                variable_index, block.id, built->operation, *built->result, predecessor_ids});
        }
    }
    result.statistics.phi_operations = phi_count;

    std::vector<std::vector<IRValueId>> version_stacks(result.variables.size());
    for (std::size_t variable_index = 0; variable_index < result.variables.size(); ++variable_index)
        version_stacks[variable_index].push_back(result.variables[variable_index].entry_value);

    std::map<std::pair<IROperationId, std::uint32_t>, IRValueId> phi_incoming_values;

    const auto apply_opaque_state_clobber = [&](
        IROperationId source_operation,
        IRBasicBlockId block_id) -> IRResult<void>
    {
        const auto* operation = working.find_operation(source_operation);
        if (operation == nullptr || !is_opaque_architectural_state_clobber(*operation)) return {};
        const auto source_provenance = operation->provenance;
        for (std::size_t variable_index = 0; variable_index < result.variables.size(); ++variable_index)
        {
            const auto& variable = result.variables[variable_index];
            if (!opaque_clobber_affects_variable(*operation, variable)) continue;
            const auto reason = "Architectural state slice '" + variable.state_space + "' [" +
                std::to_string(variable.bit_offset) + ", " +
                std::to_string(variable.bit_offset + variable.bit_width) +
                ") may be modified by opaque operation #" + std::to_string(source_operation.value()) + ".";
            auto unknown = working.add_unknown_value(
                variable.type, reason, "ssa.opaque.state.clobber",
                transformation_provenance(source_provenance, "opaque-state-clobber"));
            if (!unknown) return std::unexpected(unknown.error());
            version_stacks[variable_index].push_back(*unknown);
            result.state_clobbers.push_back(IRSSAStateClobber{
                variable_index, block_id, source_operation, *unknown});
            ++result.statistics.opaque_state_clobbers;
        }
        return {};
    };

    const auto apply_opaque_memory_clobber = [&](
        IROperationId source_operation,
        IRBasicBlockId block_id) -> IRResult<void>
    {
        if (result.statistics.memory_state_variables == 0U) return {};
        const auto* operation = working.find_operation(source_operation);
        if (operation == nullptr || !may_write_memory_without_version(*operation, working)) return {};

        const auto variable_index = result.variables.size() - 1U;
        const auto& variable = result.variables[variable_index];
        if (variable.kind != IRSSAVariableKind::memory_state)
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                "SSA memory variable is not the final tracked state variable."));
        const auto reason = "Memory contents may be modified by opaque operation #" +
            std::to_string(source_operation.value()) + ".";
        auto unknown = working.add_unknown_value(
            variable.type, reason, "ssa.opaque.memory.clobber",
            transformation_provenance(operation->provenance, "opaque-memory-clobber"));
        if (!unknown) return std::unexpected(unknown.error());
        version_stacks[variable_index].push_back(*unknown);
        result.memory_clobbers.push_back(IRSSAMemoryClobber{
            variable_index, block_id, source_operation, *unknown});
        ++result.statistics.opaque_memory_clobbers;
        return {};
    };

    const auto process_block_body = [&](std::size_t block_index) -> IRResult<std::vector<std::size_t>>
    {
        auto& block = blocks[block_index];
        std::vector<std::size_t> stack_sizes;
        stack_sizes.reserve(version_stacks.size());
        for (const auto& stack : version_stacks) stack_sizes.push_back(stack.size());

        for (const auto variable_index : block.phi_variables)
        {
            const auto phi_it = phi_by_variable[variable_index].find(block_index);
            if (phi_it == phi_by_variable[variable_index].end())
                return std::unexpected(make_error(IRErrorCode::invalid_operation, "SSA phi reservation was lost."));
            const auto* phi_operation = working.find_operation(phi_it->second);
            if (phi_operation == nullptr || !phi_operation->result.has_value())
                return std::unexpected(make_error(IRErrorCode::invalid_operation, "SSA phi operation is invalid."));
            version_stacks[variable_index].push_back(*phi_operation->result);
            if (block_index == entry_index)
                phi_incoming_values.emplace(std::pair{phi_it->second, 0U}, result.variables[variable_index].entry_value);
        }

        // Preserve the original machine-instruction order. Generated extracts
        // and concatenations are inserted immediately before the instruction
        // whose state semantics they implement.
        std::vector<IROperationId> renamed_operations = block.phi_operations;
        for (std::size_t instruction_index = 0;
             instruction_index < block.operations_by_instruction.size(); ++instruction_index)
        {
            for (const auto operation_id : block.operations_by_instruction[instruction_index])
            {
                const auto* operation = working.find_operation(operation_id);
                if (operation == nullptr)
                    return std::unexpected(make_error(IRErrorCode::invalid_operation, "SSA encountered a missing operation."));

                if (operation->opcode == IROpcode::read_state)
                {
                    const auto* attributes = std::get_if<IRStateAccessAttributes>(&operation->attributes);
                    if (attributes == nullptr)
                        return std::unexpected(make_error(IRErrorCode::invalid_argument, "State read lost its slice metadata."));
                    const auto atoms = find_state_atoms(result.variables, *attributes);
                    if (atoms.empty())
                        return std::unexpected(make_error(IRErrorCode::invalid_argument, "SSA could not resolve a state read into atoms."));
                    IRValueId reaching = version_stacks[atoms.front()].back();
                    std::uint32_t composed_width = result.variables[atoms.front()].bit_width;
                    const auto source_provenance = operation->provenance;
                    for (std::size_t atom_index = 1; atom_index < atoms.size(); ++atom_index)
                    {
                        const auto next_value = version_stacks[atoms[atom_index]].back();
                        const auto next_width = result.variables[atoms[atom_index]].bit_width;
                        auto combined = append_concat(
                            working, reaching, next_value, composed_width + next_width, source_provenance);
                        if (!combined) return std::unexpected(combined.error());
                        const auto appended_id = working.operations().back().id;
                        renamed_operations.push_back(appended_id);
                        ++result.statistics.inserted_concats;
                        reaching = *combined;
                        composed_width += next_width;
                    }
                    auto rewritten = working.rewrite_state_read_as_copy(operation_id, reaching);
                    if (!rewritten) return std::unexpected(rewritten.error());
                    ++result.statistics.rewritten_state_reads;
                    renamed_operations.push_back(operation_id);
                    continue;
                }

                if (operation->opcode == IROpcode::write_state)
                {
                    const auto* attributes_pointer = std::get_if<IRStateAccessAttributes>(&operation->attributes);
                    if (attributes_pointer == nullptr || operation->operands.size() != 1U)
                        return std::unexpected(make_error(IRErrorCode::invalid_argument, "State write has malformed operands or attributes."));
                    const auto attributes = *attributes_pointer;
                    const auto atoms = find_state_atoms(result.variables, attributes);
                    if (atoms.empty())
                        return std::unexpected(make_error(IRErrorCode::invalid_argument, "SSA could not resolve a state write into atoms."));
                    const auto source_value = operation->operands.front();
                    const auto source_provenance = operation->provenance;
                    for (const auto variable_index : atoms)
                    {
                        const auto& variable = result.variables[variable_index];
                        IRValueId version = source_value;
                        if (atoms.size() > 1U)
                        {
                            const auto relative_offset = variable.bit_offset - attributes.bit_offset;
                            auto extracted = append_extract(
                                working, source_value, relative_offset, variable.bit_width, source_provenance);
                            if (!extracted) return std::unexpected(extracted.error());
                            version = *extracted;
                            const auto appended_id = working.operations().back().id;
                            renamed_operations.push_back(appended_id);
                            ++result.statistics.inserted_bit_extracts;
                        }
                        auto state_version = append_state_version(
                            working, version, variable.type, source_provenance);
                        if (!state_version) return std::unexpected(state_version.error());
                        const auto version_operation = working.operations().back().id;
                        renamed_operations.push_back(version_operation);
                        version_stacks[variable_index].push_back(*state_version);
                        result.state_definitions.push_back(IRSSAStateDefinition{
                            variable_index, block.id, operation_id, version_operation, *state_version});
                        ++result.statistics.inserted_state_copies;
                    }
                    renamed_operations.push_back(operation_id);
                    continue;
                }

                if (is_memory_state_operation(*operation, working))
                {
                    if (result.statistics.memory_state_variables != 0U)
                    {
                        const auto memory_variable_index = result.variables.size() - 1U;
                        if (version_stacks[memory_variable_index].empty())
                            return std::unexpected(make_error(IRErrorCode::invalid_operation, "Memory SSA version stack is empty."));
                        auto replaced = working.replace_operation_operand(
                            operation_id, 0U, version_stacks[memory_variable_index].back());
                        if (!replaced) return std::unexpected(replaced.error());
                        ++result.statistics.rewritten_memory_uses;
                        operation = working.find_operation(operation_id);
                        if (memory_definition_value(*operation, working).has_value())
                        {
                            const auto output = memory_definition_value(*operation, working);
                            if (!output.has_value())
                                return std::unexpected(make_error(IRErrorCode::invalid_operation,
                                    "Memory definition has no state-token result."));
                            version_stacks[memory_variable_index].push_back(*output);
                        }
                    }
                    auto memory_clobbered = apply_opaque_memory_clobber(operation_id, block.id);
                    if (!memory_clobbered) return std::unexpected(memory_clobbered.error());
                    auto clobbered = apply_opaque_state_clobber(operation_id, block.id);
                    if (!clobbered) return std::unexpected(clobbered.error());
                    renamed_operations.push_back(operation_id);
                    continue;
                }

                auto memory_clobbered = apply_opaque_memory_clobber(operation_id, block.id);
                if (!memory_clobbered) return std::unexpected(memory_clobbered.error());
                auto clobbered = apply_opaque_state_clobber(operation_id, block.id);
                if (!clobbered) return std::unexpected(clobbered.error());
                renamed_operations.push_back(operation_id);
            }
        }
        block.ordered_operations = std::move(renamed_operations);

        // Each outgoing CFG edge contributes the current version to a phi in
        // its destination. Loop-header phis are completed when back-edges are
        // visited later in the dominator-tree walk.
        for (const auto successor : block.successors)
        {
            for (const auto variable_index : blocks[successor].phi_variables)
            {
                const auto phi_it = phi_by_variable[variable_index].find(successor);
                if (phi_it == phi_by_variable[variable_index].end()) continue;
                const auto current_value = version_stacks[variable_index].back();
                const auto predecessor_id = block.id.value();
                if (!phi_incoming_values.emplace(std::pair{phi_it->second, predecessor_id}, current_value).second)
                    return std::unexpected(make_error(IRErrorCode::invalid_operation,
                        "SSA generated duplicate incoming values for a phi predecessor."));
            }
        }

        return stack_sizes;
    };

    // Iterative dominator-tree traversal avoids recursion depth proportional
    // to the number of basic blocks in a pathological or generated function.
    struct RenameFrame
    {
        std::size_t block_index = 0;
        std::size_t next_child = 0;
        std::vector<std::size_t> stack_sizes;
        bool entered = false;
    };
    std::vector<RenameFrame> traversal;
    traversal.push_back(RenameFrame{entry_index, 0U, {}, false});
    while (!traversal.empty())
    {
        auto& frame = traversal.back();
        const auto& children = blocks[frame.block_index].dominator_children;
        if (!frame.entered)
        {
            auto body_result = process_block_body(frame.block_index);
            if (!body_result) return std::unexpected(body_result.error());
            frame.stack_sizes = std::move(*body_result);
            frame.entered = true;
            continue;
        }
        if (frame.next_child < children.size())
        {
            const auto child = children[frame.next_child++];
            traversal.push_back(RenameFrame{child, 0U, {}, false});
            continue;
        }
        for (std::size_t variable_index = 0; variable_index < version_stacks.size(); ++variable_index)
            version_stacks[variable_index].resize(frame.stack_sizes[variable_index]);
        traversal.pop_back();
    }

    // Bind phi operands in the exact predecessor order recorded on the phi.
    for (const auto& phi_record : result.phis)
    {
        std::vector<IRValueId> incoming;
        incoming.reserve(phi_record.predecessor_block_ids.size());
        for (const auto predecessor_id : phi_record.predecessor_block_ids)
        {
            const auto found = phi_incoming_values.find(std::pair{phi_record.operation, predecessor_id});
            if (found == phi_incoming_values.end())
                return std::unexpected(make_error(IRErrorCode::invalid_operation,
                    "SSA could not resolve every incoming value for a phi node."));
            incoming.push_back(found->second);
        }
        auto bound = working.set_phi_inputs(phi_record.operation, incoming);
        if (!bound) return std::unexpected(bound.error());
    }

    // Publish the dominator analysis and per-block executable operation order.
    result.blocks.reserve(blocks.size());
    for (std::size_t index = 0; index < blocks.size(); ++index)
    {
        IRSSABasicBlock block_record;
        block_record.id = blocks[index].id;
        if (blocks[index].immediate_dominator.has_value())
            block_record.immediate_dominator = blocks[*blocks[index].immediate_dominator].id;
        for (const auto dominator : blocks[index].dominators)
            block_record.dominators.push_back(blocks[dominator].id);
        for (const auto frontier : blocks[index].dominance_frontier)
            block_record.dominance_frontier.push_back(blocks[frontier].id);
        for (const auto predecessor : blocks[index].predecessors)
            block_record.predecessors.push_back(blocks[predecessor].id);
        for (const auto successor : blocks[index].successors)
            block_record.successors.push_back(blocks[successor].id);
        block_record.phi_operations = blocks[index].phi_operations;
        block_record.operations = blocks[index].ordered_operations;
        result.blocks.push_back(std::move(block_record));
    }

    // Verify the complete IR module and the SSA-specific dominance/phi rules
    // before committing the private copy to the caller.
    const auto module_report = IRVerifier{}.verify(working);
    if (!module_report.succeeded())
    {
        const auto message = module_report.diagnostics.empty()
            ? std::string("IR verifier rejected the SSA module.")
            : module_report.diagnostics.front().message;
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "SSA construction produced invalid IR: " + message));
    }
    const auto ssa_report = IRSSAVerifier{}.verify(working, result);
    if (!ssa_report.succeeded())
    {
        const auto message = ssa_report.diagnostics.empty()
            ? std::string("SSA verifier rejected the function.") : ssa_report.diagnostics.front().message;
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "SSA construction failed verification: " + message));
    }

    module = std::move(working);
    return result;
}

IRSSAVerificationReport IRSSAVerifier::verify(
    const IRModule& module,
    const IRSSAFunctionResult& function) const
{
    IRSSAVerificationReport report;
    const auto add = [&](std::string message,
                         std::optional<IRBasicBlockId> block = std::nullopt,
                         std::optional<IROperationId> operation = std::nullopt)
    {
        report.diagnostics.push_back(IRSSADiagnostic{std::move(message), block, operation});
    };

    if (!function.function.valid() || !function.entry_block.valid() || function.blocks.empty())
    {
        add("SSA function metadata is incomplete.");
        return report;
    }

    std::map<IRBasicBlockId, std::size_t> block_indices;
    for (std::size_t index = 0; index < function.blocks.size(); ++index)
    {
        if (!block_indices.emplace(function.blocks[index].id, index).second)
            add("SSA function contains duplicate basic-block IDs.", function.blocks[index].id);
    }
    if (!block_indices.contains(function.entry_block))
        add("SSA entry block is missing from its block list.");

    // Independently recompute dominator sets and frontiers from the supplied
    // CFG. The verifier does not trust cached analysis produced by the builder.
    const auto block_count = function.blocks.size();
    const auto entry_index = block_indices.contains(function.entry_block)
        ? block_indices.at(function.entry_block) : block_count;
    std::vector<std::set<std::size_t>> expected_dominators(block_count);
    for (std::size_t index = 0; index < block_count; ++index)
    {
        if (index == entry_index)
        {
            expected_dominators[index].insert(index);
        }
        else
        {
            for (std::size_t candidate = 0; candidate < block_count; ++candidate)
                expected_dominators[index].insert(candidate);
        }
    }
    bool dominators_changed = true;
    std::size_t dominator_iterations = 0;
    while (dominators_changed && entry_index < block_count)
    {
        dominators_changed = false;
        ++dominator_iterations;
        for (std::size_t index = 0; index < block_count; ++index)
        {
            if (index == entry_index) continue;
            const auto& predecessors = function.blocks[index].predecessors;
            std::set<std::size_t> updated;
            if (!predecessors.empty())
            {
                const auto first = block_indices.find(predecessors.front());
                if (first != block_indices.end()) updated = expected_dominators[first->second];
                for (std::size_t pred_index = 1; pred_index < predecessors.size(); ++pred_index)
                {
                    const auto pred = block_indices.find(predecessors[pred_index]);
                    if (pred == block_indices.end()) continue;
                    std::set<std::size_t> intersection;
                    std::set_intersection(updated.begin(), updated.end(),
                        expected_dominators[pred->second].begin(), expected_dominators[pred->second].end(),
                        std::inserter(intersection, intersection.begin()));
                    updated = std::move(intersection);
                }
            }
            updated.insert(index);
            if (updated != expected_dominators[index])
            {
                expected_dominators[index] = std::move(updated);
                dominators_changed = true;
            }
        }
        if (dominator_iterations > block_count + 1U)
        {
            add("SSA verifier dominator recomputation exceeded its convergence bound.");
            break;
        }
    }
    std::vector<std::set<std::size_t>> expected_frontiers(block_count);
    for (std::size_t block_index = 0; block_index < block_count; ++block_index)
    {
        for (const auto predecessor_id : function.blocks[block_index].predecessors)
        {
            const auto predecessor = block_indices.find(predecessor_id);
            if (predecessor == block_indices.end()) continue;
            for (const auto candidate : expected_dominators[predecessor->second])
            {
                const bool strictly_dominates = candidate != block_index &&
                    expected_dominators[block_index].contains(candidate);
                if (!strictly_dominates) expected_frontiers[candidate].insert(block_index);
            }
        }
    }
    for (std::size_t index = 0; index < block_count; ++index)
    {
        const auto& block = function.blocks[index];
        std::vector<IRBasicBlockId> expected_dom_ids;
        for (const auto dominator : expected_dominators[index])
            expected_dom_ids.push_back(function.blocks[dominator].id);
        if (expected_dom_ids != block.dominators)
            add("Stored dominator set differs from independently recomputed CFG dominators.", block.id);
        std::vector<IRBasicBlockId> expected_df_ids;
        for (const auto frontier : expected_frontiers[index])
            expected_df_ids.push_back(function.blocks[frontier].id);
        if (expected_df_ids != block.dominance_frontier)
            add("Stored dominance frontier differs from independently recomputed CFG frontiers.", block.id);
        if (index != entry_index)
        {
            std::optional<std::size_t> expected_idom;
            std::size_t deepest = 0;
            for (const auto candidate : expected_dominators[index])
            {
                if (candidate == index) continue;
                if (!expected_idom.has_value() || expected_dominators[candidate].size() > deepest)
                {
                    expected_idom = candidate;
                    deepest = expected_dominators[candidate].size();
                }
            }
            if (!expected_idom.has_value() ||
                block.immediate_dominator != std::optional<IRBasicBlockId>(function.blocks[*expected_idom].id))
                add("Immediate dominator differs from independently recomputed result.", block.id);
        }
    }

    std::map<IROperationId, std::pair<std::size_t, std::size_t>> operation_positions;
    std::map<IROperationId, std::size_t> operation_blocks;
    std::set<IROperationId> phi_ids;
    for (std::size_t block_index = 0; block_index < function.blocks.size(); ++block_index)
    {
        const auto& block = function.blocks[block_index];
        const auto check_membership = [&](const std::vector<IRBasicBlockId>& ids, bool are_predecessors)
        {
            std::set<IRBasicBlockId> unique_ids;
            for (const auto id : ids)
            {
                if (!unique_ids.insert(id).second)
                    add("SSA block contains a duplicate predecessor or successor.", block.id);
            }
            for (const auto id : ids)
            {
                const auto other = block_indices.find(id);
                if (other == block_indices.end())
                {
                    add("SSA block references a block outside the function.", block.id);
                    continue;
                }
                const auto& reciprocal = are_predecessors
                    ? function.blocks[other->second].successors : function.blocks[other->second].predecessors;
                if (std::find(reciprocal.begin(), reciprocal.end(), block.id) == reciprocal.end())
                    add("SSA predecessor/successor relationships are not reciprocal.", block.id);
            }
        };
        check_membership(block.predecessors, true);
        check_membership(block.successors, false);

        if (std::find(block.dominators.begin(), block.dominators.end(), block.id) == block.dominators.end())
            add("A block must dominate itself.", block.id);
        if (block.id == function.entry_block)
        {
            if (block.immediate_dominator.has_value() || block.dominators.size() != 1U)
                add("Function entry must have no immediate dominator and only itself in its dominator set.", block.id);
        }
        else if (!block.immediate_dominator.has_value() ||
                 std::find(block.dominators.begin(), block.dominators.end(), *block.immediate_dominator) == block.dominators.end())
        {
            add("Non-entry block has an invalid immediate dominator.", block.id);
        }
        for (const auto frontier : block.dominance_frontier)
            if (!block_indices.contains(frontier)) add("Dominance frontier references an unknown block.", block.id);

        if (block.phi_operations.size() > block.operations.size())
            add("Block phi count exceeds its operation count.", block.id);
        for (std::size_t phi_index = 0; phi_index < block.phi_operations.size(); ++phi_index)
        {
            const auto phi_id = block.phi_operations[phi_index];
            if (phi_index >= block.operations.size() || block.operations[phi_index] != phi_id)
                add("Phi operations must precede ordinary operations in block execution order.", block.id, phi_id);
            if (!phi_ids.insert(phi_id).second)
                add("An SSA phi operation appears in more than one block.", block.id, phi_id);
        }
        for (std::size_t position = 0; position < block.operations.size(); ++position)
        {
            const auto operation_id = block.operations[position];
            if (!operation_positions.emplace(operation_id, std::pair{block_index, position}).second)
                add("An operation appears in multiple SSA blocks.", block.id, operation_id);
            operation_blocks.emplace(operation_id, block_index);
            if (module.find_operation(operation_id) == nullptr)
                add("SSA block references a missing IR operation.", block.id, operation_id);
        }
    }

    std::map<IROperationId, std::set<std::size_t>> expected_state_definitions;
    for (const auto& [operation_id, location] : operation_positions)
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation == nullptr || operation->opcode != IROpcode::write_state) continue;
        const auto* attributes = std::get_if<IRStateAccessAttributes>(&operation->attributes);
        if (attributes == nullptr || operation->operands.size() != 1U)
        {
            add("SSA state write has invalid slice attributes or operand count.",
                function.blocks[location.first].id, operation_id);
            continue;
        }
        for (const auto variable_index : find_state_atoms(function.variables, *attributes))
            expected_state_definitions[operation_id].insert(variable_index);
        if (expected_state_definitions[operation_id].empty())
            add("SSA state write does not define any declared state variable.",
                function.blocks[location.first].id, operation_id);
    }

    std::set<std::pair<IROperationId, std::size_t>> state_definition_keys;
    for (const auto& definition : function.state_definitions)
    {
        const auto key = std::pair{definition.write_operation, definition.variable_index};
        if (!state_definition_keys.insert(key).second)
            add("SSA state write has duplicate variable-definition records.", definition.block,
                definition.write_operation);
        if (definition.variable_index >= function.variables.size())
        {
            add("SSA state definition references an unknown variable.", definition.block,
                definition.write_operation);
            continue;
        }
        const auto write_position = operation_positions.find(definition.write_operation);
        const auto version_position = operation_positions.find(definition.version_operation);
        const auto* write = module.find_operation(definition.write_operation);
        const auto* version = module.find_operation(definition.version_operation);
        const auto* value = module.find_value(definition.version_value);
        const auto& variable = function.variables[definition.variable_index];
        if (variable.kind != IRSSAVariableKind::architectural_state_slice ||
            write == nullptr || write->opcode != IROpcode::write_state ||
            version == nullptr || version->opcode != IROpcode::copy ||
            version->result != definition.version_value || value == nullptr ||
            value->type != variable.type || value->defining_operation != definition.version_operation)
        {
            add("SSA state definition does not point to a typed copy result for its write.",
                definition.block, definition.write_operation);
            continue;
        }
        if (write_position == operation_positions.end() || version_position == operation_positions.end() ||
            write_position->second.first != version_position->second.first ||
            write_position->second.first >= function.blocks.size() ||
            function.blocks[write_position->second.first].id != definition.block ||
            version_position->second.second >= write_position->second.second)
        {
            add("SSA state-version copy must occur before its write in the same basic block.",
                definition.block, definition.version_operation);
            continue;
        }
        const auto* attributes = std::get_if<IRStateAccessAttributes>(&write->attributes);
        if (attributes == nullptr || write->operands.size() != 1U ||
            attributes->state_space != variable.state_space ||
            variable.bit_offset < attributes->bit_offset ||
            static_cast<std::uint64_t>(variable.bit_offset) + variable.bit_width >
                static_cast<std::uint64_t>(attributes->bit_offset) + attributes->bit_width)
        {
            add("SSA state definition variable is not covered by its source write slice.",
                definition.block, definition.write_operation);
            continue;
        }
        if (version->operands.size() != 1U)
        {
            add("SSA state-version copy must have exactly one source operand.",
                definition.block, definition.version_operation);
            continue;
        }
        if (attributes->bit_width == variable.bit_width)
        {
            if (version->operands.front() != write->operands.front())
                add("Whole-slice SSA state version must copy the original write value.",
                    definition.block, definition.version_operation);
        }
        else
        {
            const auto* extraction_value = module.find_value(version->operands.front());
            const auto* extraction = extraction_value != nullptr && extraction_value->defining_operation.has_value()
                ? module.find_operation(*extraction_value->defining_operation) : nullptr;
            const auto* extraction_attributes = extraction != nullptr
                ? std::get_if<IRBitSliceAttributes>(&extraction->attributes) : nullptr;
            if (extraction == nullptr || extraction->opcode != IROpcode::extract_bits ||
                extraction->operands.size() != 1U || extraction->operands.front() != write->operands.front() ||
                extraction->result != version->operands.front() || extraction_attributes == nullptr ||
                extraction_attributes->bit_offset != variable.bit_offset - attributes->bit_offset ||
                extraction_value->type != variable.type)
            {
                add("Split-register SSA version must extract the matching source bit interval.",
                    definition.block, definition.version_operation);
            }
        }
        const auto expected_for_write = expected_state_definitions.find(definition.write_operation);
        if (expected_for_write == expected_state_definitions.end() ||
            !expected_for_write->second.contains(definition.variable_index))
            add("SSA state definition is not required by its source write.",
                definition.block, definition.write_operation);
    }
    for (const auto& [write_operation, expected_variables] : expected_state_definitions)
    {
        for (const auto variable_index : expected_variables)
        {
            if (!state_definition_keys.contains(std::pair{write_operation, variable_index}))
                add("SSA state write is missing a variable-version definition record.",
                    std::nullopt, write_operation);
        }
    }

    std::map<IROperationId, std::set<std::size_t>> expected_state_clobbers;
    for (const auto& [operation_id, location] : operation_positions)
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation == nullptr || !is_opaque_architectural_state_clobber(*operation)) continue;
        for (std::size_t variable_index = 0; variable_index < function.variables.size(); ++variable_index)
        {
            if (opaque_clobber_affects_variable(*operation, function.variables[variable_index]))
                expected_state_clobbers[operation_id].insert(variable_index);
        }
        (void)location;
    }

    std::set<std::pair<IROperationId, std::size_t>> state_clobber_keys;
    for (const auto& clobber : function.state_clobbers)
    {
        const auto key = std::pair{clobber.source_operation, clobber.variable_index};
        if (!state_clobber_keys.insert(key).second)
            add("Opaque architectural-state operation has duplicate clobber records.",
                clobber.block, clobber.source_operation);
        if (clobber.variable_index >= function.variables.size())
        {
            add("SSA state clobber references an unknown variable.", clobber.block,
                clobber.source_operation);
            continue;
        }
        const auto source_position = operation_positions.find(clobber.source_operation);
        const auto* source_operation = module.find_operation(clobber.source_operation);
        const auto* unknown = module.find_value(clobber.unknown_value);
        const auto& variable = function.variables[clobber.variable_index];
        if (variable.kind != IRSSAVariableKind::architectural_state_slice ||
            source_position == operation_positions.end() || source_operation == nullptr ||
            !is_opaque_architectural_state_clobber(*source_operation) ||
            unknown == nullptr || unknown->kind != IRValueKind::unknown ||
            unknown->type != variable.type || unknown->unknown_reason.empty() ||
            unknown->defining_operation.has_value())
        {
            add("SSA state clobber must map an opaque state-writing operation to a typed unknown version.",
                clobber.block, clobber.source_operation);
            continue;
        }
        if (source_position->second.first >= function.blocks.size() ||
            function.blocks[source_position->second.first].id != clobber.block)
            add("SSA state clobber source operation is not in its recorded basic block.",
                clobber.block, clobber.source_operation);
        const auto expected = expected_state_clobbers.find(clobber.source_operation);
        if (expected == expected_state_clobbers.end() || !expected->second.contains(clobber.variable_index))
            add("SSA state clobber record is not required by its source operation.",
                clobber.block, clobber.source_operation);
    }
    for (const auto& [source_operation, expected_variables] : expected_state_clobbers)
    {
        for (const auto variable_index : expected_variables)
        {
            if (!state_clobber_keys.contains(std::pair{source_operation, variable_index}))
                add("Opaque architectural-state operation is missing a state-slice clobber version.",
                    std::nullopt, source_operation);
        }
    }

    std::optional<std::size_t> memory_variable_index;
    for (std::size_t index = 0U; index < function.variables.size(); ++index)
    {
        if (function.variables[index].kind == IRSSAVariableKind::memory_state)
        {
            if (memory_variable_index.has_value())
                add("SSA function contains more than one memory-state variable.");
            memory_variable_index = index;
        }
    }

    std::set<IROperationId> expected_memory_clobbers;
    if (memory_variable_index.has_value())
    {
        for (const auto& [operation_id, location] : operation_positions)
        {
            const auto* operation = module.find_operation(operation_id);
            if (operation != nullptr && may_write_memory_without_version(*operation, module))
                expected_memory_clobbers.insert(operation_id);
            (void)location;
        }
    }

    std::set<IROperationId> memory_clobber_keys;
    for (const auto& clobber : function.memory_clobbers)
    {
        if (!memory_clobber_keys.insert(clobber.source_operation).second)
            add("Opaque memory-writing operation has duplicate memory-clobber records.",
                clobber.block, clobber.source_operation);
        if (!memory_variable_index.has_value() || clobber.variable_index != *memory_variable_index)
        {
            add("SSA memory clobber references an invalid memory-state variable.",
                clobber.block, clobber.source_operation);
            continue;
        }
        const auto source_position = operation_positions.find(clobber.source_operation);
        const auto* source_operation = module.find_operation(clobber.source_operation);
        const auto* unknown = module.find_value(clobber.unknown_value);
        const auto& variable = function.variables[*memory_variable_index];
        if (source_position == operation_positions.end() || source_operation == nullptr ||
            !may_write_memory_without_version(*source_operation, module) ||
            unknown == nullptr || unknown->kind != IRValueKind::unknown ||
            unknown->type != variable.type || unknown->unknown_reason.empty() ||
            unknown->defining_operation.has_value())
        {
            add("SSA memory clobber must map an opaque memory writer to a typed unknown memory token.",
                clobber.block, clobber.source_operation);
            continue;
        }
        if (source_position->second.first >= function.blocks.size() ||
            function.blocks[source_position->second.first].id != clobber.block)
            add("SSA memory clobber source operation is not in its recorded basic block.",
                clobber.block, clobber.source_operation);
        if (!expected_memory_clobbers.contains(clobber.source_operation))
            add("SSA memory clobber record is not required by its source operation.",
                clobber.block, clobber.source_operation);
    }
    if (memory_clobber_keys != expected_memory_clobbers)
        add("Opaque memory-writing operations are missing required memory-clobber versions.");

    for (const auto phi_id : phi_ids)
    {
        const auto* operation = module.find_operation(phi_id);
        if (operation == nullptr || operation->opcode != IROpcode::phi || !operation->result.has_value())
        {
            add("SSA phi record does not reference a result-producing phi operation.", std::nullopt, phi_id);
            continue;
        }
        const auto* attributes = std::get_if<IRPhiAttributes>(&operation->attributes);
        if (attributes == nullptr || attributes->predecessor_block_ids.size() != operation->operands.size())
        {
            add("SSA phi is missing predecessor metadata parallel to its operands.", std::nullopt, phi_id);
            continue;
        }
        const auto position = operation_positions.find(phi_id);
        if (position == operation_positions.end()) continue;
        const auto& block = function.blocks[position->second.first];
        std::vector<std::uint32_t> expected;
        if (block.id == function.entry_block) expected.push_back(0U);
        for (const auto predecessor : block.predecessors) expected.push_back(predecessor.value());
        std::sort(expected.begin() + (block.id == function.entry_block ? 1 : 0), expected.end());
        if (expected != attributes->predecessor_block_ids)
            add("SSA phi predecessor list does not match the CFG predecessor set.", block.id, phi_id);

        for (std::size_t operand_index = 0; operand_index < operation->operands.size(); ++operand_index)
        {
            const auto incoming_value = operation->operands[operand_index];
            const auto predecessor_id = attributes->predecessor_block_ids[operand_index];
            if (predecessor_id == 0U)
            {
                if (block.id != function.entry_block ||
                    !value_is_external_to_function(module, incoming_value, operation_blocks))
                    add("Synthetic function-entry phi input must be an external value.", block.id, phi_id);
                continue;
            }
            const auto predecessor = block_indices.find(IRBasicBlockId(predecessor_id));
            if (predecessor == block_indices.end())
            {
                add("SSA phi incoming predecessor is not a CFG predecessor.", block.id, phi_id);
                continue;
            }
            const auto def = definition_block(module, incoming_value, operation_blocks);
            if (def.has_value() && *def != predecessor->second)
            {
                const auto& predecessor_dominators = function.blocks[predecessor->second].dominators;
                if (std::find(predecessor_dominators.begin(), predecessor_dominators.end(),
                              function.blocks[*def].id) == predecessor_dominators.end())
                    add("SSA phi input is not defined along its incoming predecessor edge.", block.id, phi_id);
            }
        }
    }

    for (const auto& [operation_id, location] : operation_positions)
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation == nullptr || operation->opcode == IROpcode::phi) continue;
        const auto& block = function.blocks[location.first];
        for (const auto operand : operation->operands)
        {
            const auto* value = module.find_value(operand);
            if (value == nullptr)
            {
                add("SSA operation uses an unknown value.", block.id, operation_id);
                continue;
            }
            const auto def_block = definition_block(module, operand, operation_blocks);
            if (!def_block.has_value()) continue;
            if (*def_block == location.first)
            {
                if (!value->defining_operation.has_value()) continue;
                const auto def_position = operation_positions.find(*value->defining_operation);
                if (def_position != operation_positions.end() && def_position->second.second >= location.second)
                    add("SSA value is used before its definition in the same block.", block.id, operation_id);
            }
            else if (std::find(block.dominators.begin(), block.dominators.end(), function.blocks[*def_block].id) ==
                     block.dominators.end())
            {
                add("SSA operand definition does not dominate its use.", block.id, operation_id);
            }
        }
        if (operation->opcode == IROpcode::read_state)
            add("SSA block retains a non-SSA architectural read_state operation.", block.id, operation_id);
    }

    std::set<IROperationId> phi_record_ids;
    for (const auto& variable : function.variables)
    {
        const auto* type = module.find_type(variable.type);
        const auto* entry = module.find_value(variable.entry_value);
        if (type == nullptr || entry == nullptr || entry->type != variable.type)
            add("SSA variable has an invalid type or entry value.");
        if (variable.kind == IRSSAVariableKind::architectural_state_slice &&
            (variable.state_space.empty() || variable.bit_width == 0U || type == nullptr ||
             type->kind != IRTypeKind::bit_vector || type->bit_width != variable.bit_width))
            add("Architectural SSA variable has an invalid state-space interval or type.");
        if (variable.kind == IRSSAVariableKind::memory_state &&
            (type == nullptr || type->kind != IRTypeKind::memory_state))
            add("Memory SSA variable does not use the memory-state token type.");
    }

    for (const auto& phi : function.phis)
    {
        if (!phi_record_ids.insert(phi.operation).second)
            add("SSA phi operation has duplicate phi records.", phi.block, phi.operation);
        const auto* operation = module.find_operation(phi.operation);
        if (phi.variable_index >= function.variables.size() || !phi.result.valid() ||
            operation == nullptr || operation->opcode != IROpcode::phi || operation->result != phi.result)
            add("SSA phi record references invalid variable, operation, or result metadata.", phi.block, phi.operation);
        if (!block_indices.contains(phi.block))
            add("SSA phi record references a block outside the function.", phi.block, phi.operation);
    }
    if (phi_record_ids != phi_ids)
        add("SSA phi records do not exactly cover the phi operations listed in the blocks.");

    const auto module_report = IRVerifier{}.verify(module);
    if (!module_report.succeeded())
        add("Underlying IR module does not pass the generic IR verifier.");

    return report;
}

} // namespace e3fc::ir
