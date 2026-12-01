#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "e3fc/ir/dataflow.hpp"

namespace e3fc::ir
{

enum class IRX64ABIKind : std::uint8_t
{
    unknown,
    system_v_amd64,
    microsoft_x64,
};

enum class IRRecoveredTypeKind : std::uint8_t
{
    unknown,
    integer,
    floating_point,
    pointer,
    vector,
};

enum class IRTypeConfidence : std::uint8_t
{
    low,
    medium,
    high,
};

enum class IRTypeEvidenceKind : std::uint8_t
{
    observed_width,
    signed_operation,
    unsigned_operation,
    floating_operation,
    pointer_dereference,
    vector_operation,
    abi_location,
    return_register,
    memory_field_access,
};

struct IRTypeEvidence
{
    IRTypeEvidenceKind kind = IRTypeEvidenceKind::observed_width;
    std::optional<IRValueId> value;
    std::optional<IROperationId> operation;
    std::string explanation;
};

// This is an evidence-backed candidate, not a source-language type assertion.
struct IRRecoveredType
{
    IRRecoveredTypeKind kind = IRRecoveredTypeKind::unknown;
    std::uint32_t bit_width = 0;
    IntegerSignedness signedness = IntegerSignedness::signless;
    FloatingPointFormat floating_format = FloatingPointFormat::none;
    std::uint32_t element_count = 0;
    std::uint32_t element_width_bits = 0;
    IRTypeConfidence confidence = IRTypeConfidence::low;
    std::vector<IRTypeEvidence> evidence;
};

enum class IRABIArgumentLocationKind : std::uint8_t
{
    general_purpose_register,
    vector_register,
    stack_slot,
};

struct IRRecoveredArgument
{
    IRABIArgumentLocationKind location_kind = IRABIArgumentLocationKind::general_purpose_register;
    // Index in the ABI's corresponding register sequence. Stack arguments use
    // their byte offset from the entry RSP instead of a guessed source ordinal.
    std::uint32_t location_index = 0;
    std::string location;
    // Register locations refer to the incoming SSA state value. Stack
    // locations refer to the load result observed at that incoming slot.
    IRValueId value;
    std::uint32_t observed_width_bits = 0;
    std::optional<std::int64_t> stack_offset_bytes;
    IRRecoveredType type;
};

struct IRRecoveredReturn
{
    std::string location;
    IRValueId value;
    IROperationId write_operation;
    IRRecoveredType type;
};

struct IRRecoveredStructureField
{
    std::uint64_t offset_bytes = 0;
    std::uint32_t access_width_bits = 0;
    std::size_t access_count = 0;
};

// Multiple constant offsets from one incoming pointer suggest a structure-like
// layout. This deliberately does not invent C/C++ field types or padding.
struct IRRecoveredStructureLayout
{
    IRValueId base_argument;
    std::vector<IRRecoveredStructureField> fields;
    std::optional<std::uint64_t> minimum_observed_size_bytes;
    IRTypeConfidence confidence = IRTypeConfidence::low;
};

struct IRABIRecoveryDiagnostic
{
    std::string message;
    std::optional<IRValueId> value;
    std::optional<IROperationId> operation;
};

struct IRABIRecoveryResult
{
    IRFunctionId function;
    IRX64ABIKind abi = IRX64ABIKind::unknown;
    bool abi_selected_from_metadata = false;
    std::vector<IRRecoveredArgument> arguments;
    std::vector<IRRecoveredReturn> returns;
    std::vector<IRRecoveredStructureLayout> structure_layouts;
    std::vector<IRABIRecoveryDiagnostic> diagnostics;
    std::size_t analyzed_operations = 0;
    std::size_t used_entry_state_values = 0;

    [[nodiscard]] const IRRecoveredArgument* find_argument(IRValueId value) const noexcept;
};

struct IRABIRecoveryOptions
{
    IRX64ABIKind abi_override = IRX64ABIKind::unknown;
    std::size_t maximum_operation_count = 2'000'000;
    std::size_t maximum_memory_reference_count = 100'000;
    std::size_t maximum_structure_field_count = 4096;
    std::size_t maximum_type_evidence_per_value = 256;
};

struct IRABIRecoveryVerificationReport
{
    std::vector<IRABIRecoveryDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRABIRecoveryAnalyzer
{
public:
    // Consumes verified CFG, SSA and M9 data-flow results. The module and all
    // earlier analysis results are read-only and are never rewritten.
    [[nodiscard]] IRResult<IRABIRecoveryResult> analyze(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRSSAFunctionResult& ssa,
        const IRDataFlowResult& dataflow,
        const IRABIRecoveryOptions& options = {}) const;
};

class IRABIRecoveryVerifier
{
public:
    // Checks locations, entry-value ownership, return-write evidence and
    // structure-layout backing references against the input analyses.
    [[nodiscard]] IRABIRecoveryVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRSSAFunctionResult& ssa,
        const IRDataFlowResult& dataflow,
        const IRABIRecoveryResult& result) const;
};

[[nodiscard]] std::string_view to_string(IRX64ABIKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRRecoveredTypeKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRTypeConfidence confidence) noexcept;

} // namespace e3fc::ir
