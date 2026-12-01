#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "e3fc/ir/ssa_builder.hpp"

namespace e3fc::ir
{

enum class IRValueLatticeKind : std::uint8_t
{
    uninitialized,
    constant,
    overdefined,
};

struct IRKnownBits
{
    std::uint32_t bit_width = 0;
    // A bit set in known_zero_bits is known to be zero. A bit set in
    // known_one_bits is known to be one. The vectors use LSB-first words.
    std::vector<std::uint64_t> known_zero_bits;
    std::vector<std::uint64_t> known_one_bits;
};

struct IRUnsignedIntegerRange
{
    bool known = false;
    std::uint64_t minimum = 0;
    std::uint64_t maximum = 0;
};

struct IRSignedIntegerRange
{
    bool known = false;
    std::int64_t minimum = 0;
    std::int64_t maximum = 0;
};

struct IRValueDataFlowFact
{
    IRValueId value;
    IRValueLatticeKind lattice = IRValueLatticeKind::uninitialized;
    std::optional<BitVectorLiteral> constant;
    IRKnownBits known_bits;
    IRUnsignedIntegerRange unsigned_range;
    IRSignedIntegerRange signed_range;
};

enum class IRMemoryReferenceKind : std::uint8_t
{
    load,
    store,
    conditional_store,
    atomic_read_modify_write,
};

struct IRMemoryReference
{
    IROperationId operation;
    IRMemoryReferenceKind kind = IRMemoryReferenceKind::load;
    IRValueId pointer;
    std::uint32_t address_space = 0;
    std::uint32_t access_width_bits = 0;
    IRValueId canonical_base;
    std::int64_t canonical_offset = 0;
    bool canonical_address_known = false;
    bool absolute_address_known = false;
    std::uint64_t absolute_address = 0;
};

enum class IRAliasKind : std::uint8_t
{
    no_alias,
    must_alias,
    partial_alias,
    may_alias,
};

struct IRAliasRelation
{
    IROperationId first_operation;
    IROperationId second_operation;
    IRAliasKind kind = IRAliasKind::may_alias;
};

struct IRDataFlowBlockFacts
{
    IRBasicBlockId block;
    bool executable = false;
    std::vector<IRValueId> live_in;
    std::vector<IRValueId> live_out;
};

struct IRDataFlowStatistics
{
    std::size_t fixed_point_iterations = 0;
    std::size_t executable_blocks = 0;
    std::size_t executable_edges = 0;
    std::size_t constant_values = 0;
    std::size_t overdefined_values = 0;
    std::size_t values_with_known_bits = 0;
    std::size_t values_with_unsigned_ranges = 0;
    std::size_t values_with_signed_ranges = 0;
    std::size_t dead_operations = 0;
    std::size_t memory_references = 0;
    std::size_t alias_pairs = 0;
};

struct IRDataFlowResult
{
    IRFunctionId function;
    std::vector<IRValueDataFlowFact> value_facts;
    std::vector<IRDataFlowBlockFacts> blocks;
    std::vector<IRControlFlowEdgeId> executable_edges;
    std::vector<IROperationId> dead_operations;
    std::vector<IRMemoryReference> memory_references;
    std::vector<IRAliasRelation> alias_relations;
    std::size_t pointer_expression_depth = 24;
    std::size_t maximum_liveness_iterations = 100'000;
    IRDataFlowStatistics statistics;

    [[nodiscard]] const IRValueDataFlowFact* find_fact(IRValueId value) const noexcept;
    [[nodiscard]] const IRDataFlowBlockFacts* find_block(IRBasicBlockId block) const noexcept;
    [[nodiscard]] const IRAliasRelation* find_alias(
        IROperationId first,
        IROperationId second) const noexcept;
};

struct IRDataFlowOptions
{
    std::size_t maximum_iterations = 100'000;
    std::size_t maximum_value_count = 2'000'000;
    std::size_t maximum_memory_references = 100'000;
    std::size_t maximum_alias_pairs = 2'000'000;
    std::size_t maximum_liveness_iterations = 100'000;
    std::size_t pointer_expression_depth = 24;
};

struct IRDataFlowDiagnostic
{
    std::string message;
    std::optional<IRBasicBlockId> block;
    std::optional<IROperationId> operation;
    std::optional<IRValueId> value;
};

struct IRDataFlowVerificationReport
{
    std::vector<IRDataFlowDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRDataFlowAnalyzer
{
public:
    // Analyzes an already verified SSA function. The module is never mutated.
    [[nodiscard]] IRResult<IRDataFlowResult> analyze(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRSSAFunctionResult& ssa,
        const IRDataFlowOptions& options = {}) const;
};

class IRDataFlowVerifier
{
public:
    // Rechecks graph reachability, fact shape, liveness equations, dead-code
    // eligibility, and memory-alias conclusions independently of the analyzer.
    [[nodiscard]] IRDataFlowVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRSSAFunctionResult& ssa,
        const IRDataFlowResult& result) const;
};

[[nodiscard]] std::string_view to_string(IRValueLatticeKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRAliasKind kind) noexcept;

} // namespace e3fc::ir
