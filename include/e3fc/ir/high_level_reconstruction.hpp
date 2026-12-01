#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "e3fc/ir/dataflow.hpp"
#include "e3fc/ir/instrumentation_normalization.hpp"

namespace e3fc::ir
{

using IRHIRExpressionId = std::uint32_t;
using IRHIRStatementId = std::uint32_t;

enum class IRHIRExpressionKind : std::uint8_t
{
    input_value,
    constant,
    unknown_value,
    external_value,
    state_value,
    copy,
    unary_operation,
    binary_operation,
    comparison,
    select,
    phi,
    memory_load,
    call_result,
    cast,
    intrinsic,
    unknown_operation,
};

struct IRHIRExpressionOperand
{
    IRValueId value;
    std::optional<IRHIRExpressionId> expression;
    bool is_memory_state_token = false;

    bool operator==(const IRHIRExpressionOperand&) const = default;
};

struct IRHIRExpression
{
    IRHIRExpressionId id = 0;
    IRHIRExpressionKind kind = IRHIRExpressionKind::unknown_value;
    IRTypeId type;
    std::optional<IRValueId> result_value;
    std::optional<IROperationId> source_operation;
    std::optional<IROpcode> opcode;
    std::vector<IRHIRExpressionOperand> operands;
    std::vector<std::uint32_t> incoming_predecessor_block_ids;
    std::optional<BitVectorLiteral> constant;
    std::string source_name;
    IRSemanticStatus semantic_status = IRSemanticStatus::exact;
    IREffectSet effects;
    IRProvenance provenance;
    bool fully_represented = true;

    bool operator==(const IRHIRExpression& other) const;
};

enum class IRHIRStatementKind : std::uint8_t
{
    memory_load,
    memory_store,
    conditional_store,
    atomic_memory_operation,
    call,
    architectural_state_write,
    return_statement,
    intrinsic_effect,
    unknown_effect,
    other_effect,
};

struct IRHIRStatement
{
    IRHIRStatementId id = 0;
    IRHIRStatementKind kind = IRHIRStatementKind::other_effect;
    IROperationId source_operation;
    std::vector<IRHIRExpressionOperand> operands;
    std::optional<IRHIRExpressionId> result_expression;
    IRSemanticStatus semantic_status = IRSemanticStatus::exact;
    IREffectSet effects;
    IRProvenance provenance;

    bool operator==(const IRHIRStatement& other) const;
};

struct IRHIRSuccessor
{
    IRControlFlowEdgeId source_edge;
    std::optional<IRBasicBlockId> block;
    std::optional<std::uint64_t> target_address;
    IRControlFlowEdgeKind edge_kind = IRControlFlowEdgeKind::fallthrough;
    IRTargetResolution resolution = IRTargetResolution::resolved_block;
    bool executable_by_dataflow = true;

    bool operator==(const IRHIRSuccessor&) const = default;
};

struct IRHIRBlock
{
    IRBasicBlockId source_block;
    std::uint64_t start_address = 0;
    std::vector<IRHIRStatementId> statements;
    std::vector<IRHIRSuccessor> successors;
    IRDecodedFlowKind terminator_kind = IRDecodedFlowKind::ordinary;
    std::optional<IRHIRExpressionId> branch_condition;
    bool branch_condition_reconstructed = false;
    bool control_flow_complete = true;

    bool operator==(const IRHIRBlock&) const = default;
};

enum class IRHIRControlConstructKind : std::uint8_t
{
    if_then,
    if_then_else,
    while_loop,
    natural_loop,
    unstructured_conditional,
    irreducible_cycle_candidate,
};

struct IRHIRControlConstruct
{
    IRHIRControlConstructKind kind = IRHIRControlConstructKind::unstructured_conditional;
    IRBasicBlockId header;
    std::vector<IRBasicBlockId> member_blocks;
    std::optional<IRBasicBlockId> merge_block;
    std::optional<IRBasicBlockId> true_successor;
    std::optional<IRBasicBlockId> false_successor;
    std::optional<IRBasicBlockId> loop_exit;
    std::optional<IRHIRExpressionId> condition;
    bool structurally_complete = false;
    std::string explanation;

    bool operator==(const IRHIRControlConstruct&) const = default;
};

struct IRHIRFunctionResult
{
    IRFunctionId function;
    std::vector<IRHIRExpression> expressions;
    std::vector<IRHIRStatement> statements;
    std::vector<IRHIRBlock> blocks;
    std::vector<IRHIRControlConstruct> control_constructs;
    std::vector<IROperationId> omitted_in_source_intent_view;
    std::vector<std::string> diagnostics;
    std::size_t values_examined = 0;
    std::size_t operations_examined = 0;
    std::size_t structured_conditionals = 0;
    std::size_t natural_loops = 0;
    std::size_t incomplete_control_flow_regions = 0;

    bool operator==(const IRHIRFunctionResult&) const = default;
};

struct IRHighLevelFunctionInput
{
    const IRSSAFunctionResult* ssa = nullptr;
    const IRDataFlowResult* dataflow = nullptr;
};

struct IRHighLevelReconstructionOptions
{
    bool use_source_intent_projection = true;
    std::size_t maximum_block_count = 8192;
    std::size_t maximum_operation_count = 2'000'000;
    std::size_t maximum_value_count = 2'000'000;
    std::size_t maximum_expression_count = 2'000'000;
    std::size_t maximum_statement_count = 2'000'000;
    std::size_t maximum_control_construct_count = 100'000;
    std::size_t maximum_postdominator_iterations = 100'000;
};

struct IRHighLevelDiagnostic
{
    std::string message;
    std::optional<IRFunctionId> function;
    std::optional<IRBasicBlockId> block;
    std::optional<IROperationId> operation;
};

struct IRHighLevelVerificationReport
{
    std::vector<IRHighLevelDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRHighLevelReconstructor
{
public:
    // Produces a provenance-preserving HIR expression DAG, effect statements,
    // CFG edge view, and conservative if/loop candidates. It does not emit C,
    // invent source declarations, or mutate the input module.
    [[nodiscard]] IRResult<IRHIRFunctionResult> reconstruct(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRHighLevelFunctionInput& input,
        const IRInstrumentationNormalizationResult* instrumentation = nullptr,
        const IRHighLevelReconstructionOptions& options = {}) const;
};

class IRHighLevelVerifier
{
public:
    [[nodiscard]] IRHighLevelVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRHighLevelFunctionInput& input,
        const IRHIRFunctionResult& result,
        const IRInstrumentationNormalizationResult* instrumentation = nullptr,
        const IRHighLevelReconstructionOptions& options = {}) const;
};

[[nodiscard]] std::string_view to_string(IRHIRExpressionKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRHIRStatementKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRHIRControlConstructKind kind) noexcept;

} // namespace e3fc::ir
