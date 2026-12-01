#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "e3fc/ir/dataflow.hpp"

namespace e3fc::ir
{

enum class IRIndirectCallResolution : std::uint8_t
{
    unique_target,
    ambiguous_targets,
    no_function_candidate,
    incomplete,
};

enum class IRIndirectCallEvidenceKind : std::uint8_t
{
    module_constant,
    dataflow_constant,
    copy,
    bitcast,
    zero_extend,
    phi_input,
    select_true_value,
    select_false_value,
    zero_offset_add,
    zero_offset_subtract,
    function_entry_match,
    memory_load,
    memory_image_bytes,
    memory_image_zero_fill,
    memory_relocation,
    memory_pointer_table_entry,
    memory_store,
    memory_phi_input,
    memory_unknown_clobber,
};

struct IRIndirectCallEvidenceStep
{
    IRIndirectCallEvidenceKind kind = IRIndirectCallEvidenceKind::module_constant;
    IRValueId value;
    std::optional<IROperationId> operation;

    bool operator==(const IRIndirectCallEvidenceStep&) const = default;
};

struct IRFunctionPointerCandidate
{
    IRFunctionId function;
    std::uint64_t entry_address = 0;
    std::vector<IRIndirectCallEvidenceStep> evidence_path;

    bool operator==(const IRFunctionPointerCandidate&) const = default;
};

struct IRIndirectCallSiteResult
{
    IRCallGraphEdgeId call_edge;
    IRFunctionId caller;
    std::optional<IROperationId> call_operation;
    std::optional<IRValueId> target_value;
    IRIndirectCallResolution resolution = IRIndirectCallResolution::incomplete;
    bool candidate_set_complete = false;
    std::vector<IRFunctionPointerCandidate> candidates;
    std::vector<std::string> incomplete_reasons;
    std::size_t values_examined = 0;

    bool operator==(const IRIndirectCallSiteResult&) const = default;
};

struct IRIndirectCallDiagnostic
{
    std::string message;
    std::optional<IRFunctionId> function;
    std::optional<IRCallGraphEdgeId> call_edge;
    std::optional<IROperationId> operation;
    std::optional<IRValueId> value;

    bool operator==(const IRIndirectCallDiagnostic&) const = default;
};

struct IRIndirectCallStatistics
{
    std::size_t indirect_call_sites = 0;
    std::size_t unique_targets = 0;
    std::size_t ambiguous_sites = 0;
    std::size_t sites_without_function_candidate = 0;
    std::size_t incomplete_sites = 0;
    std::size_t candidate_functions = 0;
    std::size_t values_examined = 0;

    bool operator==(const IRIndirectCallStatistics&) const = default;
};

struct IRIndirectCallResult
{
    std::vector<IRIndirectCallSiteResult> call_sites;
    // Only complete singleton candidate sets are promoted to resolved edges.
    // The discovery result itself is immutable and remains unchanged.
    std::vector<std::pair<IRCallGraphEdgeId, IRFunctionId>> uniquely_resolved_edges;
    std::vector<IRIndirectCallDiagnostic> diagnostics;
    IRIndirectCallStatistics statistics;

    bool operator==(const IRIndirectCallResult&) const = default;
};

struct IRIndirectCallFunctionInput
{
    const IRSSAFunctionResult* ssa = nullptr;
    const IRDataFlowResult* dataflow = nullptr;
};

struct IRIndirectCallOptions
{
    std::size_t maximum_function_count = 500'000;
    std::size_t maximum_call_edge_count = 4'000'000;
    std::size_t maximum_operation_count = 4'000'000;
    std::size_t maximum_value_visits_per_site = 100'000;
    std::size_t maximum_total_value_visits = 2'000'000;
    std::size_t maximum_candidate_functions_per_site = 4096;
    std::size_t maximum_trace_depth = 512;
};

struct IRIndirectCallVerificationReport
{
    std::vector<IRIndirectCallDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRIndirectCallAnalyzer
{
public:
    // Resolves indirect calls only when the value graph proves a complete
    // singleton set of discovered function-entry addresses. The module,
    // discovery graph, SSA, and data-flow inputs remain immutable.
    [[nodiscard]] IRResult<IRIndirectCallResult> analyze(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRIndirectCallFunctionInput> functions,
        const IRIndirectCallOptions& options = {}) const;
};

class IRIndirectCallVerifier
{
public:
    // Re-runs the analysis from verified inputs and rejects changed evidence,
    // candidate sets, resolution states, or promoted call edges.
    [[nodiscard]] IRIndirectCallVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRIndirectCallFunctionInput> functions,
        const IRIndirectCallResult& result,
        const IRIndirectCallOptions& options = {}) const;
};

[[nodiscard]] std::string_view to_string(IRIndirectCallResolution resolution) noexcept;
[[nodiscard]] std::string_view to_string(IRIndirectCallEvidenceKind kind) noexcept;

} // namespace e3fc::ir
