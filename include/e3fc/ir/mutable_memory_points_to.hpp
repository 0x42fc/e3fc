#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "e3fc/ir/memory_points_to.hpp"

namespace e3fc::ir
{

enum class IRMutableMemoryEvidenceKind : std::uint8_t
{
    memory_phi_input,
    non_aliasing_store,
    matching_store,
    memory_entry,
    opaque_memory_clobber,
    conditional_store,
    atomic_memory_write,
    cyclic_memory_version,
};

struct IRMutableMemoryEvidence
{
    IRCallGraphEdgeId call_edge;
    IRFunctionId function;
    IROperationId load_operation;
    IRValueId memory_token;
    IRMutableMemoryEvidenceKind kind = IRMutableMemoryEvidenceKind::memory_entry;
    std::optional<IROperationId> related_operation;
    std::optional<IRValueId> related_value;
    IRAliasKind alias = IRAliasKind::may_alias;
    std::optional<std::uint32_t> predecessor_block_id;

    bool operator==(const IRMutableMemoryEvidence&) const = default;
};

struct IRMutableMemoryDiagnostic
{
    std::string message;
    std::optional<IRFunctionId> function;
    std::optional<IRCallGraphEdgeId> call_edge;
    std::optional<IROperationId> load_operation;
    std::optional<IROperationId> related_operation;
    std::optional<IRValueId> value;

    bool operator==(const IRMutableMemoryDiagnostic&) const = default;
};

struct IRMutableMemoryPointsToStatistics
{
    std::size_t call_sites_examined = 0;
    std::size_t target_loads_examined = 0;
    std::size_t memory_versions_examined = 0;
    std::size_t memory_phi_inputs_examined = 0;
    std::size_t store_definitions_examined = 0;
    std::size_t non_aliasing_stores_skipped = 0;
    std::size_t matching_stores = 0;
    std::size_t opaque_memory_clobbers = 0;
    std::size_t stored_values_examined = 0;
    std::size_t store_resolved_targets = 0;
    std::size_t sites_resolved_from_stores = 0;
    std::size_t sites_with_mixed_entry_and_store_paths = 0;
    std::size_t incomplete_sites = 0;

    bool operator==(const IRMutableMemoryPointsToStatistics&) const = default;
};

struct IRMutableMemoryPointsToResult
{
    // M14 image-backed analysis is retained as a separate evidence product.
    // `indirect_calls` is the M15 result after incorporating reaching stores.
    IRMemoryPointsToResult memory_image_analysis;
    IRIndirectCallResult indirect_calls;
    std::vector<IRMutableMemoryEvidence> evidence;
    std::vector<IRMutableMemoryDiagnostic> diagnostics;
    IRMutableMemoryPointsToStatistics statistics;

    bool operator==(const IRMutableMemoryPointsToResult&) const = default;
};

struct IRMutableMemoryPointsToOptions
{
    IRMemoryPointsToOptions memory_image;
    std::size_t maximum_memory_versions_per_load = 100'000;
    std::size_t maximum_total_memory_versions = 2'000'000;
    std::size_t maximum_stored_value_visits_per_site = 100'000;
    std::size_t maximum_total_stored_value_visits = 2'000'000;
    std::size_t maximum_trace_depth = 512;
    std::size_t maximum_candidates_per_site = 4096;
};

struct IRMutableMemoryPointsToVerificationReport
{
    std::vector<IRMutableMemoryDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRMutableMemoryPointsToAnalyzer
{
public:
    // Extends M14 image-backed function-pointer recovery with stores reaching
    // a pointer load through the function's memory SSA. Exact must-alias stores
    // provide values; no-alias stores are skipped; may/partial aliases and
    // opaque memory clobbers make the affected call site incomplete.
    [[nodiscard]] IRResult<IRMutableMemoryPointsToResult> analyze(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRIndirectCallFunctionInput> functions,
        const IRMemoryImage& image,
        const IRMutableMemoryPointsToOptions& options = {}) const;
};

class IRMutableMemoryPointsToVerifier
{
public:
    // Recomputes M15 from the immutable IR, discovery, SSA, M9 and image inputs.
    [[nodiscard]] IRMutableMemoryPointsToVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRIndirectCallFunctionInput> functions,
        const IRMemoryImage& image,
        const IRMutableMemoryPointsToResult& result,
        const IRMutableMemoryPointsToOptions& options = {}) const;
};

[[nodiscard]] std::string_view to_string(IRMutableMemoryEvidenceKind kind) noexcept;

} // namespace e3fc::ir
