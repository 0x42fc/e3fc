#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "e3fc/ir/ir.hpp"

namespace e3fc::ir
{

template <typename Tag>
class IRGraphId
{
public:
    constexpr IRGraphId() noexcept = default;
    explicit constexpr IRGraphId(std::uint32_t value) noexcept : value_(value) {}

    [[nodiscard]] constexpr std::uint32_t value() const noexcept { return value_; }
    [[nodiscard]] constexpr bool valid() const noexcept { return value_ != 0; }
    explicit constexpr operator bool() const noexcept { return valid(); }
    auto operator<=>(const IRGraphId&) const = default;

private:
    std::uint32_t value_ = 0;
};

struct IRFunctionIdTag;
struct IRBasicBlockIdTag;
struct IRControlFlowEdgeIdTag;
struct IRCallGraphEdgeIdTag;
struct IRStructuralEvidenceIdTag;

using IRFunctionId = IRGraphId<IRFunctionIdTag>;
using IRBasicBlockId = IRGraphId<IRBasicBlockIdTag>;
using IRControlFlowEdgeId = IRGraphId<IRControlFlowEdgeIdTag>;
using IRCallGraphEdgeId = IRGraphId<IRCallGraphEdgeIdTag>;
using IRStructuralEvidenceId = IRGraphId<IRStructuralEvidenceIdTag>;

// The decoder supplies instruction identity and control-transfer facts. It
// does not supply guessed function boundaries or high-level semantics.
enum class IRDecodedFlowKind : std::uint8_t
{
    ordinary,
    conditional_branch,
    direct_branch,
    indirect_branch,
    direct_call,
    indirect_call,
    return_instruction,
    trap,
    halt,
    unknown_control_transfer,
};

struct IRDecodedFlow
{
    IRSourceInstructionId source_instruction;
    IRDecodedFlowKind kind = IRDecodedFlowKind::ordinary;
    std::optional<std::uint64_t> direct_target;
};

enum class IRFunctionSeedKind : std::uint8_t
{
    binary_entry,
    exported_symbol,
    function_symbol,
    unwind_entry,
    relocation_target,
    user_defined,
    direct_call_target,
    heuristic,
};

struct IRFunctionSeed
{
    std::uint64_t address = 0;
    IRFunctionSeedKind kind = IRFunctionSeedKind::user_defined;
    std::string name;
    std::optional<IRSourceInstructionId> source_instruction;
    std::string explanation;
};

enum class IRFunctionEntryStatus : std::uint8_t
{
    resolved,
    not_in_instruction_stream,
    inside_instruction,
};

enum class IRControlFlowEdgeKind : std::uint8_t
{
    conditional_taken,
    fallthrough,
    direct_branch,
    indirect_branch,
    return_exit,
    trap_exit,
    halt_exit,
    unknown_transfer,
};

enum class IRTargetResolution : std::uint8_t
{
    resolved_block,
    // A direct target was decoded by the source instruction, but no supplied
    // instruction begins there and it is not inside another supplied instruction.
    target_not_decoded,
    target_inside_instruction,
    unresolved_indirect,
    no_sequential_successor,
};

struct IRBasicBlock
{
    IRBasicBlockId id;
    std::uint64_t start_address = 0;
    std::uint64_t end_address = 0; // Exclusive.
    std::string section_name;
    std::vector<IRSourceInstructionId> instructions;
    std::vector<IRFunctionId> function_owners;
    std::vector<IRStructuralEvidenceId> evidence;
    IRDecodedFlowKind terminator_kind = IRDecodedFlowKind::ordinary;
    IRSourceInstructionId terminator_instruction;
};

struct IRControlFlowEdge
{
    IRControlFlowEdgeId id;
    IRBasicBlockId source;
    std::optional<IRBasicBlockId> destination;
    IRControlFlowEdgeKind kind = IRControlFlowEdgeKind::fallthrough;
    IRTargetResolution resolution = IRTargetResolution::resolved_block;
    std::optional<std::uint64_t> target_address;
    std::optional<IRSourceInstructionId> source_instruction;
    std::vector<IRStructuralEvidenceId> evidence;
};

struct IRControlFlowGraph
{
    std::vector<IRBasicBlock> blocks;
    std::vector<IRControlFlowEdge> edges;

    [[nodiscard]] IRBasicBlock* find_block(IRBasicBlockId id) noexcept;
    [[nodiscard]] const IRBasicBlock* find_block(IRBasicBlockId id) const noexcept;
    [[nodiscard]] const IRBasicBlock* find_block_at(std::uint64_t address) const noexcept;
    [[nodiscard]] IRControlFlowEdge* find_edge(IRControlFlowEdgeId id) noexcept;
    [[nodiscard]] const IRControlFlowEdge* find_edge(IRControlFlowEdgeId id) const noexcept;
};

enum class IRCallGraphEdgeKind : std::uint8_t
{
    direct_call,
    indirect_call,
    tail_call_candidate,
};

enum class IRCallTargetResolution : std::uint8_t
{
    resolved_function,
    target_not_in_instruction_stream,
    target_not_seeded,
    target_inside_instruction,
    call_next_idiom,
    unresolved_indirect,
};

struct IRCallGraphEdge
{
    IRCallGraphEdgeId id;
    IRFunctionId source_function;
    std::optional<IRFunctionId> destination_function;
    IRCallGraphEdgeKind kind = IRCallGraphEdgeKind::direct_call;
    IRCallTargetResolution resolution = IRCallTargetResolution::unresolved_indirect;
    std::optional<std::uint64_t> target_address;
    IRSourceInstructionId call_instruction;
    std::vector<IRStructuralEvidenceId> evidence;
};

enum class IREvidenceStrength : std::uint8_t
{
    architectural_encoding,
    binary_metadata,
    decoded_reference,
    structural,
    heuristic,
    user_assertion,
};

enum class IRStructuralEvidenceKind : std::uint8_t
{
    binary_entry_point,
    exported_symbol,
    function_symbol,
    unwind_function_start,
    relocation_function_target,
    user_function_seed,
    heuristic_function_seed,
    direct_call_target,
    call_next_idiom,
    direct_branch_target,
    conditional_branch_target,
    sequential_fallthrough,
    section_start,
    section_discontinuity,
    instruction_after_terminator,
    return_encoding,
    trap_encoding,
    halt_encoding,
    indirect_control_transfer,
    unknown_control_transfer,
    function_ownership_overlap,
};

using IRStructuralEvidenceSubject = std::variant<
    IRFunctionId,
    IRBasicBlockId,
    IRControlFlowEdgeId,
    IRCallGraphEdgeId>;

struct IRStructuralEvidence
{
    IRStructuralEvidenceId id;
    IRStructuralEvidenceSubject subject;
    IRStructuralEvidenceKind kind = IRStructuralEvidenceKind::section_start;
    IREvidenceStrength strength = IREvidenceStrength::structural;
    std::optional<IRSourceInstructionId> source_instruction;
    std::optional<std::uint64_t> address;
    std::vector<IRStructuralEvidenceId> supports;
    std::string explanation;
};

struct IRFunctionRecord
{
    IRFunctionId id;
    std::uint64_t entry_address = 0;
    std::string name;
    IRFunctionSeedKind primary_seed_kind = IRFunctionSeedKind::user_defined;
    IRFunctionEntryStatus entry_status = IRFunctionEntryStatus::not_in_instruction_stream;
    std::optional<IRBasicBlockId> entry_block;
    std::vector<IRBasicBlockId> basic_blocks;
    std::vector<IRStructuralEvidenceId> evidence;
    bool has_overlapping_ownership = false;
};

enum class IRCFGDiagnosticSeverity : std::uint8_t
{
    info,
    warning,
    error,
};

enum class IRCFGDiagnosticCode : std::uint16_t
{
    seed_not_decoded,
    seed_inside_instruction,
    branch_target_not_decoded,
    branch_target_inside_instruction,
    indirect_control_transfer,
    unknown_control_transfer,
    code_region_discontinuity,
    overlapping_function_ownership,
    unattributed_block,
    verifier_invariant_violation,
};

struct IRCFGDiagnostic
{
    IRCFGDiagnosticSeverity severity = IRCFGDiagnosticSeverity::warning;
    IRCFGDiagnosticCode code = IRCFGDiagnosticCode::seed_not_decoded;
    std::optional<std::uint64_t> address;
    std::optional<IRSourceInstructionId> source_instruction;
    std::string message;
};

struct IRFunctionDiscoveryOptions
{
    bool discover_direct_call_targets = true;
    bool infer_tail_call_candidates = true;
    // Configurable analysis budgets are additionally bounded by hard ceilings
    // in the implementation so 32-bit graph/evidence IDs cannot wrap and an
    // untrusted input cannot request effectively unbounded allocations.
    std::size_t maximum_instruction_count = 2'000'000;
    std::size_t maximum_block_count = 2'000'000;
    std::size_t maximum_function_count = 500'000;
    std::size_t maximum_edge_count = 4'000'000;
    std::size_t maximum_seed_count = 500'000;
    std::size_t maximum_function_block_visits = 10'000'000;
};

struct IRFunctionDiscoveryInput
{
    std::span<const IRDecodedFlow> instructions;
    std::span<const IRFunctionSeed> function_seeds;
};

struct IRFunctionDiscoveryStatistics
{
    std::size_t input_instruction_count = 0;
    std::size_t basic_block_count = 0;
    std::size_t control_flow_edge_count = 0;
    std::size_t function_count = 0;
    std::size_t resolved_function_count = 0;
    std::size_t unresolved_function_count = 0;
    std::size_t call_graph_edge_count = 0;
    std::size_t unattributed_block_count = 0;
    std::size_t overlapping_block_count = 0;
    std::size_t function_block_membership_count = 0;
};

struct IRFunctionDiscoveryResult
{
    // The exact control-flow facts consumed by this analysis are retained so
    // the graph can be independently verified and later lifted.
    std::vector<IRDecodedFlow> decoded_instructions;
    IRControlFlowGraph control_flow_graph;
    std::vector<IRFunctionRecord> functions;
    std::vector<IRCallGraphEdge> call_graph_edges;
    std::vector<IRStructuralEvidence> evidence;
    std::vector<IRCFGDiagnostic> diagnostics;
    IRFunctionDiscoveryStatistics statistics;

    [[nodiscard]] bool succeeded() const noexcept;
    [[nodiscard]] IRFunctionRecord* find_function(IRFunctionId id) noexcept;
    [[nodiscard]] const IRFunctionRecord* find_function(IRFunctionId id) const noexcept;
    [[nodiscard]] const IRFunctionRecord* find_function_at(std::uint64_t address) const noexcept;
    [[nodiscard]] const IRCallGraphEdge* find_call_edge(IRCallGraphEdgeId id) const noexcept;
    [[nodiscard]] const IRStructuralEvidence* find_evidence(
        IRStructuralEvidenceId id) const noexcept;
};

class IRFunctionDiscoverer
{
public:
    [[nodiscard]] IRResult<IRFunctionDiscoveryResult> discover(
        const IRModule& module,
        const IRFunctionDiscoveryInput& input,
        const IRFunctionDiscoveryOptions& options = {}) const;
};

struct IRCFGVerificationReport
{
    std::vector<IRCFGDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
    [[nodiscard]] std::size_t error_count() const noexcept;
    [[nodiscard]] std::size_t warning_count() const noexcept;
};

class IRCFGVerifier
{
public:
    [[nodiscard]] IRCFGVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& result) const;
};

[[nodiscard]] std::string_view to_string(IRDecodedFlowKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRFunctionSeedKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRFunctionEntryStatus status) noexcept;
[[nodiscard]] std::string_view to_string(IRControlFlowEdgeKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRTargetResolution resolution) noexcept;
[[nodiscard]] std::string_view to_string(IRCallGraphEdgeKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRCallTargetResolution resolution) noexcept;
[[nodiscard]] std::string_view to_string(IRStructuralEvidenceKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IREvidenceStrength strength) noexcept;
[[nodiscard]] std::string_view to_string(IRCFGDiagnosticCode code) noexcept;

} // namespace e3fc::ir
