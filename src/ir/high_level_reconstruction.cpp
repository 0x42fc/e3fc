#include "e3fc/ir/high_level_reconstruction.hpp"

#include <algorithm>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace e3fc::ir
{

namespace
{

using IdSet = std::set<std::uint32_t>;
using Adjacency = std::map<std::uint32_t, std::vector<std::uint32_t>>;

[[nodiscard]] bool provenance_equal(const IRProvenance& left, const IRProvenance& right)
{
    if (left.source_instructions != right.source_instructions ||
        left.parent_operations != right.parent_operations ||
        left.assumptions.size() != right.assumptions.size() ||
        left.transformation.has_value() != right.transformation.has_value())
        return false;
    for (std::size_t index = 0; index < left.assumptions.size(); ++index)
    {
        if (left.assumptions[index].kind != right.assumptions[index].kind ||
            left.assumptions[index].description != right.assumptions[index].description)
            return false;
    }
    if (left.transformation.has_value())
    {
        const auto& a = *left.transformation;
        const auto& b = right.transformation.value();
        if (a.pass_name != b.pass_name || a.pass_version != b.pass_version ||
            a.rule_name != b.rule_name || a.verification != b.verification)
            return false;
    }
    return true;
}

[[nodiscard]] bool literal_equal(
    const std::optional<BitVectorLiteral>& left,
    const std::optional<BitVectorLiteral>& right)
{
    if (left.has_value() != right.has_value()) return false;
    if (!left.has_value()) return true;
    return left->bit_width == right->bit_width && left->words == right->words;
}

[[nodiscard]] bool is_comparison(IROpcode opcode) noexcept
{
    switch (opcode)
    {
        case IROpcode::equal:
        case IROpcode::not_equal:
        case IROpcode::unsigned_less_than:
        case IROpcode::unsigned_less_equal:
        case IROpcode::signed_less_than:
        case IROpcode::signed_less_equal:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] bool is_unary(IROpcode opcode) noexcept
{
    switch (opcode)
    {
        case IROpcode::bit_not:
        case IROpcode::negate:
        case IROpcode::population_count:
        case IROpcode::count_leading_zeros:
        case IROpcode::count_trailing_zeros:
        case IROpcode::byte_swap:
            return true;
        default:
            return false;
    }
}

[[nodiscard]] bool is_cast(IROpcode opcode) noexcept
{
    return opcode == IROpcode::zero_extend || opcode == IROpcode::sign_extend ||
        opcode == IROpcode::truncate || opcode == IROpcode::bitcast ||
        opcode == IROpcode::extract_bits || opcode == IROpcode::zero_high_bits;
}

[[nodiscard]] IRHIRExpressionKind expression_kind(
    const IRValue& value,
    const IROperation* operation) noexcept
{
    if (value.kind == IRValueKind::constant) return IRHIRExpressionKind::constant;
    if (value.kind == IRValueKind::unknown) return IRHIRExpressionKind::unknown_value;
    if (operation == nullptr)
        return value.kind == IRValueKind::operation_result ? IRHIRExpressionKind::external_value :
            IRHIRExpressionKind::input_value;

    switch (operation->opcode)
    {
        case IROpcode::read_state: return IRHIRExpressionKind::state_value;
        case IROpcode::copy: return IRHIRExpressionKind::copy;
        case IROpcode::select: return IRHIRExpressionKind::select;
        case IROpcode::phi: return IRHIRExpressionKind::phi;
        case IROpcode::load: return IRHIRExpressionKind::memory_load;
        case IROpcode::call: return IRHIRExpressionKind::call_result;
        case IROpcode::intrinsic: return IRHIRExpressionKind::intrinsic;
        default: break;
    }
    if (is_comparison(operation->opcode)) return IRHIRExpressionKind::comparison;
    if (is_cast(operation->opcode)) return IRHIRExpressionKind::cast;
    if (is_unary(operation->opcode)) return IRHIRExpressionKind::unary_operation;
    switch (operation->opcode)
    {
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
        case IROpcode::shift_left:
        case IROpcode::logical_shift_right:
        case IROpcode::arithmetic_shift_right:
        case IROpcode::rotate_left:
        case IROpcode::rotate_right:
        case IROpcode::rotate_carry_left:
        case IROpcode::rotate_carry_right:
        case IROpcode::concat:
        case IROpcode::insert_bits:
        case IROpcode::floating_add:
        case IROpcode::floating_subtract:
        case IROpcode::floating_multiply:
        case IROpcode::floating_divide:
        case IROpcode::bit_and_not:
        case IROpcode::bit_field_extract:
        case IROpcode::parallel_bit_deposit:
        case IROpcode::parallel_bit_extract:
            return IRHIRExpressionKind::binary_operation;
        default:
            return IRHIRExpressionKind::unknown_operation;
    }
}

[[nodiscard]] bool is_statement_operation(const IROperation& operation) noexcept
{
    switch (operation.opcode)
    {
        case IROpcode::load:
        case IROpcode::store:
        case IROpcode::conditional_store:
        case IROpcode::atomic_rmw:
        case IROpcode::call:
        case IROpcode::write_state:
        case IROpcode::return_from_function:
        case IROpcode::unknown_effect:
        case IROpcode::intrinsic:
            return true;
        case IROpcode::jump:
        case IROpcode::conditional_branch:
        case IROpcode::nop:
            return false;
        default:
            return !operation.effects.empty();
    }
}

[[nodiscard]] IRHIRStatementKind statement_kind(const IROperation& operation) noexcept
{
    switch (operation.opcode)
    {
        case IROpcode::load: return IRHIRStatementKind::memory_load;
        case IROpcode::store: return IRHIRStatementKind::memory_store;
        case IROpcode::conditional_store: return IRHIRStatementKind::conditional_store;
        case IROpcode::atomic_rmw: return IRHIRStatementKind::atomic_memory_operation;
        case IROpcode::call: return IRHIRStatementKind::call;
        case IROpcode::write_state: return IRHIRStatementKind::architectural_state_write;
        case IROpcode::return_from_function: return IRHIRStatementKind::return_statement;
        case IROpcode::intrinsic: return IRHIRStatementKind::intrinsic_effect;
        case IROpcode::unknown_effect: return IRHIRStatementKind::unknown_effect;
        default: return IRHIRStatementKind::other_effect;
    }
}

[[nodiscard]] bool is_memory_state_type(const IRModule& module, IRTypeId type_id) noexcept
{
    const auto* type = module.find_type(type_id);
    return type != nullptr && type->kind == IRTypeKind::memory_state;
}

[[nodiscard]] const IROperation* find_defining_operation(
    const IRModule& module,
    const IRValue& value,
    const std::unordered_set<std::uint32_t>& function_operations) noexcept
{
    if (!value.defining_operation.has_value() ||
        !function_operations.contains(value.defining_operation->value()))
        return nullptr;
    return module.find_operation(*value.defining_operation);
}

[[nodiscard]] std::optional<std::uint32_t> expression_for_value(
    const std::map<std::uint32_t, IRHIRExpressionId>& value_expressions,
    IRValueId value)
{
    const auto found = value_expressions.find(value.value());
    if (found == value_expressions.end()) return std::nullopt;
    return found->second;
}

[[nodiscard]] bool edge_is_executable(
    const IRDataFlowResult& dataflow,
    IRControlFlowEdgeId edge)
{
    return std::find(dataflow.executable_edges.begin(), dataflow.executable_edges.end(), edge) !=
        dataflow.executable_edges.end();
}

[[nodiscard]] std::optional<IRHIRExpressionId> find_branch_condition(
    const IRModule& module,
    const IRSSABasicBlock& block,
    const std::map<std::uint32_t, IRHIRExpressionId>& value_expressions)
{
    for (const auto operation_id : block.operations)
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation == nullptr || operation->opcode != IROpcode::conditional_branch)
            continue;
        for (const auto operand : operation->operands)
        {
            const auto expression = expression_for_value(value_expressions, operand);
            if (expression.has_value()) return expression;
        }
    }
    return std::nullopt;
}

[[nodiscard]] bool dominates(
    const IRSSAFunctionResult& ssa,
    std::uint32_t dominator,
    std::uint32_t block)
{
    const auto* record = ssa.find_block(IRBasicBlockId(block));
    if (record == nullptr) return false;
    if (dominator == block) return true;
    return std::find_if(ssa.blocks.begin(), ssa.blocks.end(),
        [&](const IRSSABasicBlock& candidate)
        {
            return candidate.id.value() == block &&
                std::find(candidate.dominators.begin(), candidate.dominators.end(),
                    IRBasicBlockId(dominator)) != candidate.dominators.end();
        }) != ssa.blocks.end();
}

[[nodiscard]] std::map<std::uint32_t, IdSet> calculate_postdominators(
    const Adjacency& successors,
    std::size_t maximum_iterations,
    bool& complete)
{
    std::map<std::uint32_t, IdSet> postdominators;
    complete = true;
    if (successors.empty()) return postdominators;

    IdSet all_blocks;
    bool has_exit = false;
    for (const auto& [block, outgoing] : successors)
    {
        all_blocks.insert(block);
        if (outgoing.empty()) has_exit = true;
        for (const auto destination : outgoing) all_blocks.insert(destination);
    }
    for (const auto& [block, outgoing] : successors)
        postdominators[block] = outgoing.empty() ? IdSet{block} : all_blocks;
    // Ensure destination-only nodes receive a set even if malformed input left
    // them out of the source map (the SSA verifier normally prevents this).
    for (const auto block : all_blocks)
    {
        if (!postdominators.contains(block))
            postdominators[block] = IdSet{block};
    }
    if (!has_exit)
    {
        complete = false;
        return postdominators;
    }

    std::vector<std::uint32_t> order(all_blocks.begin(), all_blocks.end());
    std::reverse(order.begin(), order.end());
    bool changed = true;
    std::size_t iterations = 0;
    while (changed && iterations < maximum_iterations)
    {
        changed = false;
        ++iterations;
        for (const auto block : order)
        {
            const auto successors_found = successors.find(block);
            if (successors_found == successors.end() || successors_found->second.empty())
                continue;
            IdSet intersection;
            bool first = true;
            for (const auto successor : successors_found->second)
            {
                const auto found = postdominators.find(successor);
                if (found == postdominators.end()) continue;
                if (first)
                {
                    intersection = found->second;
                    first = false;
                }
                else
                {
                    IdSet next;
                    std::set_intersection(intersection.begin(), intersection.end(),
                        found->second.begin(), found->second.end(),
                        std::inserter(next, next.end()));
                    intersection = std::move(next);
                }
            }
            intersection.insert(block);
            if (intersection != postdominators[block])
            {
                postdominators[block] = std::move(intersection);
                changed = true;
            }
        }
    }
    if (changed) complete = false;
    return postdominators;
}

[[nodiscard]] std::optional<std::uint32_t> immediate_common_postdominator(
    const std::vector<std::uint32_t>& successors,
    const std::map<std::uint32_t, IdSet>& postdominators)
{
    if (successors.size() < 2U) return std::nullopt;
    const auto first = postdominators.find(successors.front());
    if (first == postdominators.end()) return std::nullopt;
    IdSet common = first->second;
    for (std::size_t index = 1; index < successors.size(); ++index)
    {
        const auto found = postdominators.find(successors[index]);
        if (found == postdominators.end()) return std::nullopt;
        IdSet next;
        std::set_intersection(common.begin(), common.end(),
            found->second.begin(), found->second.end(),
            std::inserter(next, next.end()));
        common = std::move(next);
    }
    for (const auto candidate : common)
    {
        const auto candidate_postdom = postdominators.find(candidate);
        if (candidate_postdom == postdominators.end()) continue;
        bool nearest = true;
        for (const auto other : common)
        {
            if (other != candidate && !candidate_postdom->second.contains(other))
            {
                nearest = false;
                break;
            }
        }
        if (nearest) return candidate;
    }
    return std::nullopt;
}

[[nodiscard]] std::vector<IRBasicBlockId> natural_loop_members(
    std::uint32_t header,
    std::uint32_t latch,
    const Adjacency& predecessors,
    const IRSSAFunctionResult& ssa,
    std::size_t maximum_block_count)
{
    IdSet members{header, latch};
    std::vector<std::uint32_t> pending{latch};
    while (!pending.empty() && members.size() <= maximum_block_count)
    {
        const auto current = pending.back();
        pending.pop_back();
        const auto found = predecessors.find(current);
        if (found == predecessors.end()) continue;
        for (const auto predecessor : found->second)
        {
            if (predecessor == header || members.contains(predecessor)) continue;
            if (!dominates(ssa, header, predecessor)) continue;
            members.insert(predecessor);
            pending.push_back(predecessor);
            if (members.size() > maximum_block_count) break;
        }
    }
    std::vector<IRBasicBlockId> result;
    result.reserve(members.size());
    for (const auto member : members) result.emplace_back(member);
    return result;
}

[[nodiscard]] bool find_operation_ids(
    const IRModule& module,
    const IRSSAFunctionResult& ssa,
    std::unordered_set<std::uint32_t>& operation_ids,
    std::vector<IROperationId>& ordered_operations)
{
    for (const auto& block : ssa.blocks)
    {
        for (const auto operation_id : block.phi_operations)
        {
            if (module.find_operation(operation_id) == nullptr) return false;
            if (operation_ids.insert(operation_id.value()).second)
                ordered_operations.push_back(operation_id);
        }
        for (const auto operation_id : block.operations)
        {
            if (module.find_operation(operation_id) == nullptr) return false;
            if (operation_ids.insert(operation_id.value()).second)
                ordered_operations.push_back(operation_id);
        }
    }
    return true;
}

[[nodiscard]] std::vector<IROperationId> get_block_operations(const IRSSABasicBlock& block)
{
    std::vector<IROperationId> result = block.phi_operations;
    result.insert(result.end(), block.operations.begin(), block.operations.end());
    return result;
}

[[nodiscard]] IRResult<void> validate_inputs(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRHighLevelFunctionInput& input,
    const IRInstrumentationNormalizationResult* instrumentation,
    const IRHighLevelReconstructionOptions& options)
{
    if (input.ssa == nullptr || input.dataflow == nullptr)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M18 requires SSA and data-flow inputs."});
    if (options.maximum_block_count == 0U || options.maximum_operation_count == 0U ||
        options.maximum_value_count == 0U || options.maximum_expression_count == 0U ||
        options.maximum_statement_count == 0U || options.maximum_control_construct_count == 0U ||
        options.maximum_postdominator_iterations == 0U)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M18 analysis budgets must be non-zero."});
    if (input.ssa->blocks.size() > options.maximum_block_count ||
        module.operations().size() > options.maximum_operation_count ||
        module.values().size() > options.maximum_value_count)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M18 block, operation or value budget exceeded."});
    if (input.ssa->function != input.dataflow->function ||
        discovery.find_function(input.ssa->function) == nullptr)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M18 SSA/data-flow inputs do not identify one discovered function."});
    if (!IRCFGVerifier{}.verify(module, discovery).succeeded() ||
        !IRSSAVerifier{}.verify(module, *input.ssa).succeeded() ||
        !IRDataFlowVerifier{}.verify(module, discovery, *input.ssa, *input.dataflow).succeeded())
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M18 requires verified CFG, SSA and data-flow inputs."});

    if (instrumentation != nullptr)
    {
        std::set<std::uint32_t> hidden;
        for (const auto operation : instrumentation->source_intent_hidden_operations)
        {
            if (!operation.valid() || module.find_operation(operation) == nullptr ||
                !hidden.insert(operation.value()).second)
                return std::unexpected(IRError{IRErrorCode::invalid_argument,
                    "M18 received invalid or duplicate instrumentation projection entries."});
        }
    }
    return {};
}

} // namespace

bool IRHIRExpression::operator==(const IRHIRExpression& other) const
{
    return id == other.id && kind == other.kind && type == other.type &&
        result_value == other.result_value && source_operation == other.source_operation &&
        opcode == other.opcode && operands == other.operands &&
        incoming_predecessor_block_ids == other.incoming_predecessor_block_ids &&
        literal_equal(constant, other.constant) && source_name == other.source_name &&
        semantic_status == other.semantic_status && effects == other.effects &&
        provenance_equal(provenance, other.provenance) &&
        fully_represented == other.fully_represented;
}

bool IRHIRStatement::operator==(const IRHIRStatement& other) const
{
    return id == other.id && kind == other.kind && source_operation == other.source_operation &&
        operands == other.operands && result_expression == other.result_expression &&
        semantic_status == other.semantic_status && effects == other.effects &&
        provenance_equal(provenance, other.provenance);
}

IRResult<IRHIRFunctionResult> IRHighLevelReconstructor::reconstruct(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRHighLevelFunctionInput& input,
    const IRInstrumentationNormalizationResult* instrumentation,
    const IRHighLevelReconstructionOptions& options) const
{
    if (const auto valid = validate_inputs(module, discovery, input, instrumentation, options); !valid)
        return std::unexpected(valid.error());

    const auto& ssa = *input.ssa;
    const auto& dataflow = *input.dataflow;
    IRHIRFunctionResult result;
    result.function = ssa.function;

    std::unordered_set<std::uint32_t> operation_ids;
    std::vector<IROperationId> ordered_operations;
    if (!find_operation_ids(module, ssa, operation_ids, ordered_operations))
        return std::unexpected(IRError{IRErrorCode::invalid_operation,
            "M18 encountered a missing operation in the SSA block lists."});
    if (ordered_operations.size() > options.maximum_operation_count)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M18 function operation budget exceeded."});

    std::set<std::uint32_t> hidden_operations;
    if (options.use_source_intent_projection && instrumentation != nullptr)
    {
        for (const auto operation : instrumentation->source_intent_hidden_operations)
            hidden_operations.insert(operation.value());
    }

    std::map<std::uint32_t, IRValueId> relevant_values;
    for (const auto operation_id : ordered_operations)
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation == nullptr) continue;
        for (const auto operand : operation->operands)
            relevant_values.emplace(operand.value(), operand);
        if (operation->result.has_value())
            relevant_values.emplace(operation->result->value(), *operation->result);
        for (const auto additional : operation->additional_results)
            relevant_values.emplace(additional.value(), additional);
    }
    if (relevant_values.size() > options.maximum_value_count)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M18 function value budget exceeded."});

    std::map<std::uint32_t, IRHIRExpressionId> value_expressions;
    result.expressions.reserve(std::min(relevant_values.size(), options.maximum_expression_count));
    for (const auto& [numeric_id, value_id] : relevant_values)
    {
        const auto* value = module.find_value(value_id);
        if (value == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_value,
                "M18 encountered a missing operand/result value."});
        if (is_memory_state_type(module, value->type)) continue;
        if (result.expressions.size() >= options.maximum_expression_count)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M18 expression budget exceeded."});
        if (result.expressions.size() >= std::numeric_limits<IRHIRExpressionId>::max())
            return std::unexpected(IRError{IRErrorCode::id_space_exhausted,
                "M18 expression ID space exhausted."});

        const auto* defining_operation = find_defining_operation(module, *value, operation_ids);
        const auto* type = module.find_type(value->type);
        if (type == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_type,
                "M18 encountered a value with a missing type."});
        IRHIRExpression expression;
        expression.id = static_cast<IRHIRExpressionId>(result.expressions.size() + 1U);
        expression.kind = expression_kind(*value, defining_operation);
        expression.type = value->type;
        expression.result_value = value_id;
        expression.constant = value->constant;
        expression.source_name = value->debug_name;
        expression.provenance = value->provenance;
        if (defining_operation != nullptr)
        {
            expression.source_operation = defining_operation->id;
            expression.opcode = defining_operation->opcode;
            expression.semantic_status = defining_operation->semantic_status;
            expression.effects = defining_operation->effects;
            expression.provenance = defining_operation->provenance;
            if (const auto* phi = std::get_if<IRPhiAttributes>(&defining_operation->attributes))
                expression.incoming_predecessor_block_ids = phi->predecessor_block_ids;
        }
        else if (value->kind == IRValueKind::unknown)
        {
            expression.fully_represented = false;
        }
        value_expressions.emplace(numeric_id, expression.id);
        result.expressions.push_back(std::move(expression));
        ++result.values_examined;
    }

    // Fill expression operands only after every result has an ID. This keeps
    // phi/back-edge references stable and avoids recursive expansion cycles.
    for (auto& expression : result.expressions)
    {
        if (!expression.source_operation.has_value()) continue;
        const auto* operation = module.find_operation(*expression.source_operation);
        if (operation == nullptr) continue;
        for (const auto operand : operation->operands)
        {
            const auto* value = module.find_value(operand);
            if (value == nullptr) continue;
            const bool memory_token = is_memory_state_type(module, value->type);
            expression.operands.push_back(IRHIRExpressionOperand{
                operand, memory_token ? std::nullopt : expression_for_value(value_expressions, operand),
                memory_token});
            if (!memory_token && !expression.operands.back().expression.has_value())
                expression.fully_represented = false;
        }
    }

    std::map<std::uint32_t, std::size_t> block_indices;
    result.blocks.reserve(ssa.blocks.size());
    for (const auto& ssa_block : ssa.blocks)
    {
        const auto* cfg_block = discovery.control_flow_graph.find_block(ssa_block.id);
        if (cfg_block == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M18 SSA block has no matching discovered CFG block."});
        IRHIRBlock block;
        block.source_block = ssa_block.id;
        block.start_address = cfg_block->start_address;
        block.terminator_kind = cfg_block->terminator_kind;
        block_indices.emplace(ssa_block.id.value(), result.blocks.size());
        result.blocks.push_back(std::move(block));
    }

    std::map<std::uint32_t, std::vector<std::uint32_t>> successors;
    std::map<std::uint32_t, std::vector<std::uint32_t>> predecessors;
    for (const auto& ssa_block : ssa.blocks)
    {
        auto& successor_ids = successors[ssa_block.id.value()];
        for (const auto successor : ssa_block.successors)
        {
            if (!block_indices.contains(successor.value())) continue;
            successor_ids.push_back(successor.value());
            predecessors[successor.value()].push_back(ssa_block.id.value());
        }
        std::sort(successor_ids.begin(), successor_ids.end());
        successor_ids.erase(std::unique(successor_ids.begin(), successor_ids.end()),
            successor_ids.end());
    }
    for (auto& [block, predecessor_ids] : predecessors)
    {
        (void)block;
        std::sort(predecessor_ids.begin(), predecessor_ids.end());
        predecessor_ids.erase(std::unique(predecessor_ids.begin(), predecessor_ids.end()),
            predecessor_ids.end());
    }

    for (const auto& ssa_block : ssa.blocks)
    {
        auto& hir_block = result.blocks[block_indices.at(ssa_block.id.value())];
        const auto condition = find_branch_condition(module, ssa_block, value_expressions);
        hir_block.branch_condition = condition;
        hir_block.branch_condition_reconstructed = condition.has_value();
        if (hir_block.terminator_kind == IRDecodedFlowKind::conditional_branch && !condition.has_value())
        {
            hir_block.control_flow_complete = false;
            result.diagnostics.push_back("Conditional branch has no represented IR condition value.");
        }

        for (const auto& edge : discovery.control_flow_graph.edges)
        {
            if (edge.source != ssa_block.id) continue;
            const bool executable = edge_is_executable(dataflow, edge.id);
            hir_block.successors.push_back(IRHIRSuccessor{
                edge.id, edge.destination, edge.target_address, edge.kind, edge.resolution, executable});
            if (!edge.destination.has_value() ||
                edge.resolution != IRTargetResolution::resolved_block ||
                !block_indices.contains(edge.destination->value()))
                hir_block.control_flow_complete = false;
        }

        for (const auto operation_id : get_block_operations(ssa_block))
        {
            const auto* operation = module.find_operation(operation_id);
            if (operation == nullptr) continue;
            ++result.operations_examined;
            if (hidden_operations.contains(operation_id.value()))
            {
                result.omitted_in_source_intent_view.push_back(operation_id);
                continue;
            }
            if (!is_statement_operation(*operation)) continue;
            if (result.statements.size() >= options.maximum_statement_count ||
                result.statements.size() >= std::numeric_limits<IRHIRStatementId>::max())
                return std::unexpected(IRError{IRErrorCode::invalid_argument,
                    "M18 statement budget or statement ID space exhausted."});

            IRHIRStatement statement;
            statement.id = static_cast<IRHIRStatementId>(result.statements.size() + 1U);
            statement.kind = statement_kind(*operation);
            statement.source_operation = operation_id;
            statement.semantic_status = operation->semantic_status;
            statement.effects = operation->effects;
            statement.provenance = operation->provenance;
            if (operation->result.has_value())
                statement.result_expression = expression_for_value(value_expressions, *operation->result);
            for (const auto operand : operation->operands)
            {
                const auto* value = module.find_value(operand);
                if (value == nullptr) continue;
                const bool memory_token = is_memory_state_type(module, value->type);
                statement.operands.push_back(IRHIRExpressionOperand{
                    operand, memory_token ? std::nullopt : expression_for_value(value_expressions, operand),
                    memory_token});
            }
            hir_block.statements.push_back(statement.id);
            result.statements.push_back(std::move(statement));
        }
    }

    bool postdominators_complete = false;
    const auto postdominators = calculate_postdominators(
        successors, options.maximum_postdominator_iterations, postdominators_complete);
    if (!postdominators_complete)
        result.diagnostics.push_back(
            "Post-dominator computation was incomplete; affected conditionals remain unstructured.");

    std::set<std::uint32_t> loop_headers;
    for (const auto& [latch, successor_ids] : successors)
    {
        for (const auto header : successor_ids)
        {
            if (!dominates(ssa, header, latch)) continue;
            auto members = natural_loop_members(header, latch, predecessors, ssa,
                options.maximum_block_count);
            if (members.size() > options.maximum_block_count)
                return std::unexpected(IRError{IRErrorCode::invalid_argument,
                    "M18 natural-loop block budget exceeded."});
            if (!loop_headers.insert(header).second)
            {
                auto existing = std::find_if(result.control_constructs.begin(),
                    result.control_constructs.end(), [&](const IRHIRControlConstruct& construct)
                    {
                        return construct.header.value() == header &&
                            (construct.kind == IRHIRControlConstructKind::natural_loop ||
                             construct.kind == IRHIRControlConstructKind::while_loop);
                    });
                if (existing != result.control_constructs.end())
                {
                    for (const auto member : members)
                    {
                        if (std::find(existing->member_blocks.begin(), existing->member_blocks.end(), member) ==
                            existing->member_blocks.end())
                            existing->member_blocks.push_back(member);
                    }
                }
                continue;
            }
            if (result.control_constructs.size() >= options.maximum_control_construct_count)
                return std::unexpected(IRError{IRErrorCode::invalid_argument,
                    "M18 control-construct budget exceeded."});

            IRHIRControlConstruct construct;
            construct.header = IRBasicBlockId(header);
            construct.member_blocks = std::move(members);
            const auto* ssa_header = ssa.find_block(IRBasicBlockId(header));
            const auto* hir_header = &result.blocks[block_indices.at(header)];
            construct.condition = hir_header->branch_condition;
            if (ssa_header != nullptr && ssa_header->successors.size() == 2U)
            {
                const auto first = ssa_header->successors[0].value();
                const auto second = ssa_header->successors[1].value();
                const auto inside = [&](std::uint32_t id)
                {
                    return std::any_of(construct.member_blocks.begin(), construct.member_blocks.end(),
                        [&](IRBasicBlockId candidate) { return candidate.value() == id; });
                };
                if (inside(first) != inside(second))
                {
                    construct.kind = IRHIRControlConstructKind::while_loop;
                    construct.structurally_complete = construct.condition.has_value();
                    const auto exit = inside(first) ? second : first;
                    construct.loop_exit = IRBasicBlockId(exit);
                    for (const auto& successor : hir_header->successors)
                    {
                        if (successor.edge_kind == IRControlFlowEdgeKind::conditional_taken &&
                            successor.block.has_value())
                            construct.true_successor = *successor.block;
                        else if (successor.edge_kind == IRControlFlowEdgeKind::fallthrough &&
                            successor.block.has_value())
                            construct.false_successor = *successor.block;
                    }
                    construct.structurally_complete = construct.structurally_complete &&
                        hir_header->control_flow_complete && construct.true_successor.has_value() &&
                        construct.false_successor.has_value();
                    construct.explanation = "Natural loop with a conditional header; decoded taken/fallthrough polarity is retained.";
                }
                else
                {
                    construct.kind = IRHIRControlConstructKind::natural_loop;
                    construct.structurally_complete = false;
                    construct.explanation = "Natural loop recovered from a dominance back-edge; loop condition is not proven at the header.";
                }
            }
            else
            {
                construct.kind = IRHIRControlConstructKind::natural_loop;
                construct.structurally_complete = false;
                construct.explanation = "Natural loop recovered from a dominance back-edge.";
            }
            result.control_constructs.push_back(std::move(construct));
            ++result.natural_loops;
        }
    }

    for (const auto& ssa_block : ssa.blocks)
    {
        const auto block_id = ssa_block.id.value();
        if (loop_headers.contains(block_id)) continue;
        const auto successor_found = successors.find(block_id);
        if (successor_found == successors.end() || successor_found->second.size() != 2U)
            continue;
        const auto& hir_block = result.blocks[block_indices.at(block_id)];
        if (hir_block.terminator_kind != IRDecodedFlowKind::conditional_branch) continue;

        if (result.control_constructs.size() >= options.maximum_control_construct_count)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M18 control-construct budget exceeded."});
        IRHIRControlConstruct construct;
        construct.header = ssa_block.id;
        construct.condition = hir_block.branch_condition;
        const auto first = successor_found->second[0];
        const auto second = successor_found->second[1];
        for (const auto& successor : hir_block.successors)
        {
            if (successor.edge_kind == IRControlFlowEdgeKind::conditional_taken)
                construct.true_successor = successor.block;
            else if (successor.edge_kind == IRControlFlowEdgeKind::fallthrough)
                construct.false_successor = successor.block;
        }
        if (!construct.true_successor.has_value()) construct.true_successor = IRBasicBlockId(first);
        if (!construct.false_successor.has_value()) construct.false_successor = IRBasicBlockId(second);

        const auto merge = immediate_common_postdominator(successor_found->second, postdominators);
        if (merge.has_value())
        {
            construct.merge_block = IRBasicBlockId(*merge);
            const bool one_arm_empty = first == *merge || second == *merge;
            construct.kind = one_arm_empty ? IRHIRControlConstructKind::if_then :
                IRHIRControlConstructKind::if_then_else;
            construct.structurally_complete = construct.condition.has_value();
            construct.member_blocks.push_back(ssa_block.id);
            const auto add_arm_blocks = [&](std::uint32_t start)
            {
                std::vector<std::uint32_t> pending{start};
                std::set<std::uint32_t> visited;
                while (!pending.empty() && visited.size() <= options.maximum_block_count)
                {
                    const auto current = pending.back();
                    pending.pop_back();
                    if (current == *merge || !visited.insert(current).second) continue;
                    construct.member_blocks.emplace_back(current);
                    const auto next = successors.find(current);
                    if (next != successors.end())
                        pending.insert(pending.end(), next->second.begin(), next->second.end());
                }
            };
            add_arm_blocks(first);
            add_arm_blocks(second);
            construct.explanation = "Conditional region bounded by an immediate common post-dominator; source branch polarity is retained.";
            ++result.structured_conditionals;
        }
        else
        {
            construct.kind = IRHIRControlConstructKind::unstructured_conditional;
            construct.structurally_complete = false;
            construct.member_blocks = {ssa_block.id, IRBasicBlockId(first), IRBasicBlockId(second)};
            construct.explanation = "No common post-dominator was established; branch structure is retained without inventing an if/else region.";
            ++result.incomplete_control_flow_regions;
        }
        if (!construct.condition.has_value())
        {
            construct.structurally_complete = false;
            ++result.incomplete_control_flow_regions;
        }
        result.control_constructs.push_back(std::move(construct));
    }

    std::sort(result.omitted_in_source_intent_view.begin(),
        result.omitted_in_source_intent_view.end());
    result.omitted_in_source_intent_view.erase(std::unique(
        result.omitted_in_source_intent_view.begin(), result.omitted_in_source_intent_view.end()),
        result.omitted_in_source_intent_view.end());
    return result;
}

bool IRHighLevelVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRHighLevelVerificationReport IRHighLevelVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRHighLevelFunctionInput& input,
    const IRHIRFunctionResult& result,
    const IRInstrumentationNormalizationResult* instrumentation,
    const IRHighLevelReconstructionOptions& options) const
{
    IRHighLevelVerificationReport report;
    const auto expected = IRHighLevelReconstructor{}.reconstruct(
        module, discovery, input, instrumentation, options);
    if (!expected)
    {
        report.diagnostics.push_back(IRHighLevelDiagnostic{
            "M18 input verification/recomputation failed: " + expected.error().message,
            std::nullopt, std::nullopt, std::nullopt});
        return report;
    }
    if (*expected != result)
        report.diagnostics.push_back(IRHighLevelDiagnostic{
            "M18 result differs from independent reconstruction.",
            result.function, std::nullopt, std::nullopt});
    return report;
}

std::string_view to_string(IRHIRExpressionKind kind) noexcept
{
    switch (kind)
    {
        case IRHIRExpressionKind::input_value: return "input_value";
        case IRHIRExpressionKind::constant: return "constant";
        case IRHIRExpressionKind::unknown_value: return "unknown_value";
        case IRHIRExpressionKind::external_value: return "external_value";
        case IRHIRExpressionKind::state_value: return "state_value";
        case IRHIRExpressionKind::copy: return "copy";
        case IRHIRExpressionKind::unary_operation: return "unary_operation";
        case IRHIRExpressionKind::binary_operation: return "binary_operation";
        case IRHIRExpressionKind::comparison: return "comparison";
        case IRHIRExpressionKind::select: return "select";
        case IRHIRExpressionKind::phi: return "phi";
        case IRHIRExpressionKind::memory_load: return "memory_load";
        case IRHIRExpressionKind::call_result: return "call_result";
        case IRHIRExpressionKind::cast: return "cast";
        case IRHIRExpressionKind::intrinsic: return "intrinsic";
        case IRHIRExpressionKind::unknown_operation: return "unknown_operation";
    }
    return "unknown";
}

std::string_view to_string(IRHIRStatementKind kind) noexcept
{
    switch (kind)
    {
        case IRHIRStatementKind::memory_load: return "memory_load";
        case IRHIRStatementKind::memory_store: return "memory_store";
        case IRHIRStatementKind::conditional_store: return "conditional_store";
        case IRHIRStatementKind::atomic_memory_operation: return "atomic_memory_operation";
        case IRHIRStatementKind::call: return "call";
        case IRHIRStatementKind::architectural_state_write: return "architectural_state_write";
        case IRHIRStatementKind::return_statement: return "return_statement";
        case IRHIRStatementKind::intrinsic_effect: return "intrinsic_effect";
        case IRHIRStatementKind::unknown_effect: return "unknown_effect";
        case IRHIRStatementKind::other_effect: return "other_effect";
    }
    return "unknown";
}

std::string_view to_string(IRHIRControlConstructKind kind) noexcept
{
    switch (kind)
    {
        case IRHIRControlConstructKind::if_then: return "if_then";
        case IRHIRControlConstructKind::if_then_else: return "if_then_else";
        case IRHIRControlConstructKind::while_loop: return "while_loop";
        case IRHIRControlConstructKind::natural_loop: return "natural_loop";
        case IRHIRControlConstructKind::unstructured_conditional: return "unstructured_conditional";
        case IRHIRControlConstructKind::irreducible_cycle_candidate:
            return "irreducible_cycle_candidate";
    }
    return "unknown";
}

} // namespace e3fc::ir
