#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "e3fc/ir/interprocedural.hpp"
#include "e3fc/ir/mutable_memory_points_to.hpp"

namespace e3fc::ir
{

struct IRMemoryObjectIdTag;
using IRMemoryObjectId = IRGraphId<IRMemoryObjectIdTag>;

enum class IRMemoryObjectKind : std::uint8_t
{
    stack_storage_candidate,
    dynamic_stack_region_candidate,
    global_object,
    heap_allocation,
};

enum class IRMemoryObjectLifetimeKind : std::uint8_t
{
    function_activation,
    module_lifetime,
    allocation_without_observed_release,
    release_observed_on_all_normal_exits,
    release_observed_on_some_paths,
    unknown,
};

enum class IRMemoryObjectEscapeKind : std::uint8_t
{
    no_escape_observed,
    passed_to_call,
    stored_through_memory,
    returned_from_function,
    multiple_escape_paths,
    analysis_incomplete,
};

enum class IRMemoryObjectAccessKind : std::uint8_t
{
    read,
    write,
    conditional_write,
    atomic_read_modify_write,
};

enum class IRMemoryObjectEvidenceKind : std::uint8_t
{
    stack_frame_slot,
    dynamic_stack_adjustment,
    explicit_global_seed,
    allocation_call_model,
    constant_allocation_size,
    deallocation_call_model,
    pointer_origin_trace,
    memory_reference,
    escape_operation,
};

struct IRGlobalMemoryObjectSeed
{
    std::uint64_t virtual_address = 0;
    std::uint64_t size_bytes = 0;
    std::uint32_t address_space = 0;
    std::string name;
    // Exact means the supplied extent comes from an authoritative object
    // declaration (for example, a sized ELF object symbol), not a segment.
    bool extent_is_exact = false;

    bool operator==(const IRGlobalMemoryObjectSeed&) const = default;
};

// Call-site models are explicit adapter input. The analyzer never guesses that
// a function named malloc/new/free has allocator semantics from its spelling.
struct IRHeapAllocationSiteModel
{
    IRFunctionId function;
    IROperationId call_operation;
    // Index in IROperation::operands. Operand zero is conventionally the callee.
    std::optional<std::size_t> size_operand_index;
    std::optional<std::uint64_t> fixed_size_bytes;
    std::string model_name;

    bool operator==(const IRHeapAllocationSiteModel&) const = default;
};

struct IRHeapDeallocationSiteModel
{
    IRFunctionId function;
    IROperationId call_operation;
    // Index in IROperation::operands. Operand zero is conventionally the callee.
    std::size_t pointer_operand_index = 1U;
    std::string model_name;

    bool operator==(const IRHeapDeallocationSiteModel&) const = default;
};

struct IRMemoryObjectFunctionInput
{
    const IRSSAFunctionResult* ssa = nullptr;
    const IRDataFlowResult* dataflow = nullptr;
    const IRABIRecoveryResult* abi_recovery = nullptr;
    const IRStackFrameResult* stack_frame = nullptr;
};

struct IRMemoryObjectEvidence
{
    IRMemoryObjectEvidenceKind kind = IRMemoryObjectEvidenceKind::memory_reference;
    std::optional<IRFunctionId> function;
    std::optional<IROperationId> operation;
    std::optional<IRValueId> value;
    std::string explanation;

    bool operator==(const IRMemoryObjectEvidence&) const = default;
};

struct IRMemoryObject
{
    IRMemoryObjectId id;
    IRMemoryObjectKind kind = IRMemoryObjectKind::stack_storage_candidate;
    std::optional<IRFunctionId> function;
    std::string label;
    std::optional<IROperationId> creation_operation;
    std::optional<IRValueId> base_pointer;
    std::optional<std::uint64_t> image_virtual_address;
    std::optional<std::int64_t> stack_offset_from_entry_rsp;
    std::optional<std::uint64_t> size_bytes;
    std::uint32_t address_space = 0;
    bool size_is_exact = false;
    bool boundary_is_exact = false;
    bool may_overlap_another_candidate = false;
    IRMemoryObjectLifetimeKind lifetime = IRMemoryObjectLifetimeKind::unknown;
    IRMemoryObjectEscapeKind escape = IRMemoryObjectEscapeKind::no_escape_observed;
    bool may_outlive_function = false;
    std::vector<IROperationId> access_operations;
    std::vector<IROperationId> deallocation_operations;
    std::vector<IROperationId> escape_operations;
    std::vector<IROperationId> possible_use_after_release_operations;
    std::vector<IROperationId> possible_double_release_operations;
    std::vector<IRMemoryObjectEvidence> evidence;

    bool operator==(const IRMemoryObject&) const = default;
};

struct IRMemoryObjectAccess
{
    IROperationId operation;
    IRFunctionId function;
    IRMemoryObjectAccessKind kind = IRMemoryObjectAccessKind::read;
    std::vector<IRMemoryObjectId> candidate_objects;
    std::optional<std::int64_t> offset_from_object_base;
    std::optional<std::uint64_t> access_size_bytes;
    bool association_complete = false;
    std::string explanation;

    bool operator==(const IRMemoryObjectAccess&) const = default;
};

struct IRMemoryObjectDiagnostic
{
    std::string message;
    std::optional<IRFunctionId> function;
    std::optional<IROperationId> operation;
    std::optional<IRValueId> value;
    std::optional<IRMemoryObjectId> object;

    bool operator==(const IRMemoryObjectDiagnostic&) const = default;
};

struct IRMemoryObjectStatistics
{
    std::size_t functions_examined = 0;
    std::size_t stack_storage_candidates = 0;
    std::size_t dynamic_stack_candidates = 0;
    std::size_t global_objects = 0;
    std::size_t heap_allocations = 0;
    std::size_t memory_references_examined = 0;
    std::size_t accesses_associated = 0;
    std::size_t ambiguous_accesses = 0;
    std::size_t unknown_accesses = 0;
    std::size_t pointer_origin_values_examined = 0;
    std::size_t deallocation_sites_matched = 0;
    std::size_t escaped_objects = 0;
    std::size_t possible_use_after_release = 0;
    std::size_t possible_double_release = 0;

    bool operator==(const IRMemoryObjectStatistics&) const = default;
};

struct IRMemoryObjectAnalysisResult
{
    std::vector<IRMemoryObject> objects;
    std::vector<IRMemoryObjectAccess> accesses;
    std::vector<IRMemoryObjectDiagnostic> diagnostics;
    IRMemoryObjectStatistics statistics;

    [[nodiscard]] const IRMemoryObject* find_object(IRMemoryObjectId id) const noexcept;
    bool operator==(const IRMemoryObjectAnalysisResult&) const = default;
};

struct IRMemoryObjectAnalysisOptions
{
    std::size_t maximum_function_count = 100'000;
    std::size_t maximum_object_count = 1'000'000;
    std::size_t maximum_global_seed_count = 1'000'000;
    std::size_t maximum_allocation_model_count = 1'000'000;
    std::size_t maximum_deallocation_model_count = 1'000'000;
    std::size_t maximum_memory_reference_count = 2'000'000;
    std::size_t maximum_image_region_count = 65'536;
    std::size_t maximum_image_initialized_bytes = 1'073'741'824;
    std::size_t maximum_pointer_origin_visits_per_value = 4096;
    std::size_t maximum_total_pointer_origin_visits = 2'000'000;
    std::size_t maximum_pointer_trace_depth = 256;
    std::size_t maximum_accesses_per_object = 1'000'000;
};

struct IRMemoryObjectVerificationReport
{
    std::vector<IRMemoryObjectDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRMemoryObjectAnalyzer
{
public:
    // Builds evidence-backed storage candidates and object-lifetime summaries
    // from verified M8-M11 analyses plus explicit format/allocation models.
    // Stack slots are deliberately not promoted to source variables. Global
    // objects require explicit object seeds; image segments alone are not
    // treated as object boundaries. Heap semantics require explicit call-site
    // models and are never inferred from symbol names.
    [[nodiscard]] IRResult<IRMemoryObjectAnalysisResult> analyze(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRMemoryObjectFunctionInput> functions,
        const IRMemoryImage& image,
        std::span<const IRGlobalMemoryObjectSeed> global_objects,
        std::span<const IRHeapAllocationSiteModel> allocation_models,
        std::span<const IRHeapDeallocationSiteModel> deallocation_models,
        const IRMemoryObjectAnalysisOptions& options = {}) const;
};

class IRMemoryObjectVerifier
{
public:
    // Recomputes the complete result from immutable inputs. This catches result
    // mutation and analyzer inconsistency; it is not a formal proof of C/C++ types.
    [[nodiscard]] IRMemoryObjectVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRMemoryObjectFunctionInput> functions,
        const IRMemoryImage& image,
        std::span<const IRGlobalMemoryObjectSeed> global_objects,
        std::span<const IRHeapAllocationSiteModel> allocation_models,
        std::span<const IRHeapDeallocationSiteModel> deallocation_models,
        const IRMemoryObjectAnalysisResult& result,
        const IRMemoryObjectAnalysisOptions& options = {}) const;
};

[[nodiscard]] std::string_view to_string(IRMemoryObjectKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRMemoryObjectLifetimeKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRMemoryObjectEscapeKind kind) noexcept;

} // namespace e3fc::ir
