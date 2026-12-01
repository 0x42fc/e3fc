#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "e3fc/ir/abi_recovery.hpp"

namespace e3fc::ir
{

enum class IRStackSlotRegion : std::uint8_t
{
    return_address,
    sysv_red_zone_candidate,
    local_frame_candidate,
    negative_stack_access_candidate,
    microsoft_home_space,
    incoming_stack_argument_area,
    positive_stack_access_candidate,
    abi_boundary_overlap,
};

struct IRStackPointerAdjustment
{
    IROperationId write_operation;
    IRValueId version_value;
    std::optional<std::int64_t> offset_from_entry_rsp;
};

// This is a machine-stack access candidate, not a source-language local
// variable declaration. Different source variables can reuse the same slot.
struct IRStackSlotCandidate
{
    std::int64_t offset_from_entry_rsp = 0;
    std::uint64_t maximum_observed_access_size_bytes = 0;
    IRStackSlotRegion region = IRStackSlotRegion::positive_stack_access_candidate;
    std::size_t load_count = 0;
    std::size_t store_count = 0;
    std::size_t atomic_count = 0;
    std::vector<std::uint32_t> access_widths_bits;
    std::vector<IROperationId> operations;
};

struct IRStackFrameDiagnostic
{
    std::string message;
    std::optional<IROperationId> operation;
    std::optional<IRValueId> value;
};

struct IRStackFrameStatistics
{
    std::size_t analyzed_operations = 0;
    std::size_t memory_references = 0;
    std::size_t entry_rsp_relative_references = 0;
    std::size_t unresolved_stack_references = 0;
    std::size_t stack_pointer_writes = 0;
    std::size_t dynamic_stack_pointer_writes = 0;
    std::size_t stack_slots = 0;
};

struct IRStackFrameResult
{
    IRFunctionId function;
    IRX64ABIKind abi = IRX64ABIKind::unknown;
    std::optional<IRValueId> entry_rsp_value;
    std::vector<IRStackPointerAdjustment> stack_pointer_adjustments;
    std::vector<IRStackSlotCandidate> slots;
    std::vector<IROperationId> unresolved_stack_memory_operations;
    std::vector<IRStackFrameDiagnostic> diagnostics;
    std::optional<std::int64_t> minimum_rsp_offset_from_entry;
    std::optional<std::int64_t> maximum_rsp_offset_from_entry;
    // Lower bound from observed stack accesses/adjustments, not a claim about
    // the complete allocated frame size or compiler-reserved padding.
    std::uint64_t observed_stack_extent_lower_bound_bytes = 0;
    bool has_dynamic_stack_pointer_adjustment = false;
    bool has_call_operations = false;
    std::size_t pointer_expression_depth = 64;
    IRStackFrameStatistics statistics;
};

struct IRStackFrameOptions
{
    std::size_t maximum_operation_count = 2'000'000;
    std::size_t maximum_memory_reference_count = 100'000;
    std::size_t maximum_stack_slot_count = 100'000;
    std::size_t maximum_pointer_expression_depth = 64;
};

struct IRStackFrameVerificationReport
{
    std::vector<IRStackFrameDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRStackFrameAnalyzer
{
public:
    // Consumes verified M8-M10 results and does not mutate any input.
    [[nodiscard]] IRResult<IRStackFrameResult> analyze(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRSSAFunctionResult& ssa,
        const IRDataFlowResult& dataflow,
        const IRABIRecoveryResult& abi_recovery,
        const IRStackFrameOptions& options = {}) const;
};

class IRStackFrameVerifier
{
public:
    [[nodiscard]] IRStackFrameVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRSSAFunctionResult& ssa,
        const IRDataFlowResult& dataflow,
        const IRABIRecoveryResult& abi_recovery,
        const IRStackFrameResult& result) const;
};

[[nodiscard]] std::string_view to_string(IRStackSlotRegion region) noexcept;

} // namespace e3fc::ir
