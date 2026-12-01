#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "e3fc/ir/control_flow_graph.hpp"

namespace e3fc::ir
{

enum class IRSSAVariableKind : std::uint8_t
{
    architectural_state_slice,
    memory_state,
};

struct IRSSAVariable
{
    IRSSAVariableKind kind = IRSSAVariableKind::architectural_state_slice;
    std::string state_space;
    std::uint32_t bit_offset = 0;
    std::uint32_t bit_width = 0;
    IRTypeId type;
    IRValueId entry_value;
};

struct IRSSAPhiRecord
{
    std::size_t variable_index = 0;
    IRBasicBlockId block;
    IROperationId operation;
    IRValueId result;
    // Zero denotes the synthetic function-entry edge. Other IDs are real
    // predecessor blocks, ordered identically to the phi operands.
    std::vector<std::uint32_t> predecessor_block_ids;
};

// A machine write_state remains as an architectural side effect, while this
// record makes its corresponding SSA definition explicit for later passes.
// version_operation is a unique copy definition whose result is version_value.
struct IRSSAStateDefinition
{
    std::size_t variable_index = 0;
    IRBasicBlockId block;
    IROperationId write_operation;
    IROperationId version_operation;
    IRValueId version_value;
};

// Calls and opaque operations may change architectural state without exposing
// register-specific write_state operations. Each such boundary advances every
// tracked state slice to a fresh, typed unknown value.
struct IRSSAStateClobber
{
    std::size_t variable_index = 0;
    IRBasicBlockId block;
    IROperationId source_operation;
    IRValueId unknown_value;
};

// Opaque operations that may write memory advance the memory SSA version to
// an explicit unknown token. Later loads therefore cannot incorrectly reach
// stores that precede an unmodeled call or other memory-writing operation.
struct IRSSAMemoryClobber
{
    std::size_t variable_index = 0;
    IRBasicBlockId block;
    IROperationId source_operation;
    IRValueId unknown_value;
};

struct IRSSABasicBlock
{
    IRBasicBlockId id;
    std::optional<IRBasicBlockId> immediate_dominator;
    std::vector<IRBasicBlockId> dominators;
    std::vector<IRBasicBlockId> dominance_frontier;
    std::vector<IRBasicBlockId> predecessors;
    std::vector<IRBasicBlockId> successors;
    // Phi operations are always first in this execution-order list. The
    // IRModule's dense operation table remains append-ordered for ID stability.
    std::vector<IROperationId> phi_operations;
    std::vector<IROperationId> operations;
};

struct IRSSAStatistics
{
    std::size_t reachable_blocks = 0;
    std::size_t control_flow_edges = 0;
    std::size_t architectural_state_variables = 0;
    std::size_t memory_state_variables = 0;
    std::size_t phi_operations = 0;
    std::size_t rewritten_state_reads = 0;
    std::size_t rewritten_memory_uses = 0;
    std::size_t inserted_bit_extracts = 0;
    std::size_t inserted_concats = 0;
    std::size_t inserted_state_copies = 0;
    std::size_t opaque_state_clobbers = 0;
    std::size_t opaque_memory_clobbers = 0;
    std::size_t dominator_iterations = 0;
};

struct IRSSAFunctionResult
{
    IRFunctionId function;
    IRBasicBlockId entry_block;
    std::vector<IRSSABasicBlock> blocks;
    std::vector<IRSSAVariable> variables;
    std::vector<IRSSAPhiRecord> phis;
    std::vector<IRSSAStateDefinition> state_definitions;
    std::vector<IRSSAStateClobber> state_clobbers;
    std::vector<IRSSAMemoryClobber> memory_clobbers;
    std::vector<IRBasicBlockId> unreachable_blocks;
    IRSSAStatistics statistics;

    [[nodiscard]] IRSSABasicBlock* find_block(IRBasicBlockId id) noexcept;
    [[nodiscard]] const IRSSABasicBlock* find_block(IRBasicBlockId id) const noexcept;
};

struct IRSSAOptions
{
    std::size_t maximum_block_count = 8192;
    std::size_t maximum_edge_count = 100'000;
    std::size_t maximum_operation_count = 2'000'000;
    std::size_t maximum_variable_count = 100'000;
    std::size_t maximum_phi_count = 1'000'000;
};

struct IRSSADiagnostic
{
    std::string message;
    std::optional<IRBasicBlockId> block;
    std::optional<IROperationId> operation;
};

struct IRSSAVerificationReport
{
    std::vector<IRSSADiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRSSABuilder
{
public:
    // Construction is transactional. The input module is replaced only after
    // CFG, SSA, type, phi-edge, and dominance validation all succeed.
    [[nodiscard]] IRResult<IRSSAFunctionResult> build(
        IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        IRFunctionId function,
        const IRSSAOptions& options = {}) const;
};

class IRSSAVerifier
{
public:
    [[nodiscard]] IRSSAVerificationReport verify(
        const IRModule& module,
        const IRSSAFunctionResult& function) const;
};

} // namespace e3fc::ir
