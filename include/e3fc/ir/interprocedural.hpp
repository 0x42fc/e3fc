#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "e3fc/ir/stack_frame_recovery.hpp"

namespace e3fc::ir
{

enum class IRParameterMemoryEffect : std::uint8_t
{
    none,
    read,
    write,
    read_write,
};

struct IRParameterSummary
{
    std::uint32_t argument_index = 0;
    IRValueId entry_value;
    std::string abi_location;
    IRParameterMemoryEffect memory_effect = IRParameterMemoryEffect::none;
    bool used_in_computation = false;
    bool returned = false;
    bool stored_to_memory = false;

    bool operator==(const IRParameterSummary&) const = default;
};

struct IRReturnParameterDependency
{
    std::string return_location;
    IRValueId return_value;
    std::vector<std::uint32_t> argument_indices;

    bool operator==(const IRReturnParameterDependency&) const = default;
};

struct IRFunctionEffectSummary
{
    bool reads_memory = false;
    bool writes_memory = false;
    bool reads_architectural_state = false;
    bool writes_architectural_state = false;
    bool may_unwind = false;
    bool may_trap = false;
    bool has_unknown_effects = false;

    bool operator==(const IRFunctionEffectSummary&) const = default;
};

struct IRInterproceduralFunctionSummary
{
    IRFunctionId function;
    bool analysis_available = false;
    bool recursive = false;
    std::uint32_t recursion_component = 0;
    IRFunctionEffectSummary direct_effects;
    IRFunctionEffectSummary transitive_effects;
    std::vector<IRParameterSummary> parameters;
    std::vector<IRReturnParameterDependency> return_dependencies;
    std::size_t direct_call_count = 0;
    std::size_t resolved_callee_count = 0;
    std::size_t unresolved_call_count = 0;

    bool operator==(const IRInterproceduralFunctionSummary&) const = default;
};

enum class IRCallSiteBindingStatus : std::uint8_t
{
    bound,
    caller_state_not_tracked,
    callee_abi_unavailable,
    unsupported_stack_argument,
    call_operation_not_lifted,
    unresolved_callee,
};

struct IRCallSiteArgumentBinding
{
    IRCallGraphEdgeId call_edge;
    IROperationId call_operation;
    IRFunctionId caller;
    IRFunctionId callee;
    std::uint32_t callee_argument_index = 0;
    std::string abi_location;
    IRValueId caller_value;
    IRValueId callee_entry_value;
    IRTypeConfidence confidence = IRTypeConfidence::low;

    bool operator==(const IRCallSiteArgumentBinding&) const = default;
};

struct IRCallSiteSummary
{
    IRCallGraphEdgeId call_edge;
    IRFunctionId caller;
    std::optional<IRFunctionId> callee;
    std::optional<IROperationId> call_operation;
    bool resolved = false;
    bool tail_call_candidate = false;
    std::vector<IRCallSiteArgumentBinding> argument_bindings;
    std::vector<IRCallSiteBindingStatus> unbound_argument_statuses;

    bool operator==(const IRCallSiteSummary&) const = default;
};

struct IRCallGraphComponent
{
    std::uint32_t id = 0;
    std::vector<IRFunctionId> functions;
    bool recursive = false;

    bool operator==(const IRCallGraphComponent&) const = default;
};

struct IRInterproceduralDiagnostic
{
    std::string message;
    std::optional<IRFunctionId> function;
    std::optional<IRCallGraphEdgeId> call_edge;
    std::optional<IROperationId> operation;

    bool operator==(const IRInterproceduralDiagnostic&) const = default;
};

struct IRInterproceduralStatistics
{
    std::size_t analyzed_functions = 0;
    std::size_t unanalyzed_functions = 0;
    std::size_t call_sites = 0;
    std::size_t resolved_call_sites = 0;
    std::size_t unresolved_call_sites = 0;
    std::size_t argument_bindings = 0;
    std::size_t recursive_components = 0;
    std::size_t dependency_visits = 0;
    std::size_t summary_iterations = 0;

    bool operator==(const IRInterproceduralStatistics&) const = default;
};

struct IRInterproceduralResult
{
    std::vector<IRInterproceduralFunctionSummary> functions;
    std::vector<IRCallSiteSummary> call_sites;
    std::vector<IRCallGraphComponent> components;
    // Components are ordered caller-before-callee in the condensation DAG.
    std::vector<std::uint32_t> topological_component_order;
    std::vector<IRInterproceduralDiagnostic> diagnostics;
    IRInterproceduralStatistics statistics;
};

// Each pointer refers to an immutable per-function result. stack_frame is
// optional because stack analysis may be unavailable for an otherwise valid
// function; the M12 analysis does not invent missing stack facts.
struct IRInterproceduralFunctionInput
{
    const IRSSAFunctionResult* ssa = nullptr;
    const IRDataFlowResult* dataflow = nullptr;
    const IRABIRecoveryResult* abi_recovery = nullptr;
    const IRStackFrameResult* stack_frame = nullptr;
};

struct IRInterproceduralOptions
{
    std::size_t maximum_function_count = 500'000;
    std::size_t maximum_call_edge_count = 4'000'000;
    std::size_t maximum_operation_count = 4'000'000;
    std::size_t maximum_dependency_visits = 2'000'000;
    std::size_t maximum_argument_count_per_function = 4096;
    std::size_t maximum_summary_iterations = 100'000;
};

struct IRInterproceduralVerificationReport
{
    std::vector<IRInterproceduralDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRInterproceduralAnalyzer
{
public:
    // Consumes a verified call graph and per-function M8-M11 analyses. The
    // module and supplied analyses remain immutable.
    [[nodiscard]] IRResult<IRInterproceduralResult> analyze(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRInterproceduralFunctionInput> functions,
        const IRInterproceduralOptions& options = {}) const;
};

class IRInterproceduralVerifier
{
public:
    // Recomputes the interprocedural facts and rejects modified summaries,
    // recursion components, or call-site argument bindings.
    [[nodiscard]] IRInterproceduralVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRInterproceduralFunctionInput> functions,
        const IRInterproceduralResult& result,
        const IRInterproceduralOptions& options = {}) const;
};

[[nodiscard]] std::string_view to_string(IRParameterMemoryEffect effect) noexcept;
[[nodiscard]] std::string_view to_string(IRCallSiteBindingStatus status) noexcept;

} // namespace e3fc::ir
