#include "e3fc/ir/control_flow_graph.hpp"

#include <algorithm>
#include <limits>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace e3fc::ir
{
namespace
{

[[nodiscard]] IRError make_error(IRErrorCode code, std::string message)
{
    return IRError{code, std::move(message)};
}

[[nodiscard]] bool is_valid_flow_kind(IRDecodedFlowKind kind) noexcept
{
    switch (kind)
    {
    case IRDecodedFlowKind::ordinary:
    case IRDecodedFlowKind::conditional_branch:
    case IRDecodedFlowKind::direct_branch:
    case IRDecodedFlowKind::indirect_branch:
    case IRDecodedFlowKind::direct_call:
    case IRDecodedFlowKind::indirect_call:
    case IRDecodedFlowKind::return_instruction:
    case IRDecodedFlowKind::trap:
    case IRDecodedFlowKind::halt:
    case IRDecodedFlowKind::unknown_control_transfer:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_seed_kind(IRFunctionSeedKind kind) noexcept
{
    switch (kind)
    {
    case IRFunctionSeedKind::binary_entry:
    case IRFunctionSeedKind::exported_symbol:
    case IRFunctionSeedKind::function_symbol:
    case IRFunctionSeedKind::unwind_entry:
    case IRFunctionSeedKind::relocation_target:
    case IRFunctionSeedKind::user_defined:
    case IRFunctionSeedKind::direct_call_target:
    case IRFunctionSeedKind::heuristic:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_function_entry_status(IRFunctionEntryStatus status) noexcept
{
    switch (status)
    {
    case IRFunctionEntryStatus::resolved:
    case IRFunctionEntryStatus::not_in_instruction_stream:
    case IRFunctionEntryStatus::inside_instruction:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_control_flow_edge_kind(IRControlFlowEdgeKind kind) noexcept
{
    switch (kind)
    {
    case IRControlFlowEdgeKind::conditional_taken:
    case IRControlFlowEdgeKind::fallthrough:
    case IRControlFlowEdgeKind::direct_branch:
    case IRControlFlowEdgeKind::indirect_branch:
    case IRControlFlowEdgeKind::return_exit:
    case IRControlFlowEdgeKind::trap_exit:
    case IRControlFlowEdgeKind::halt_exit:
    case IRControlFlowEdgeKind::unknown_transfer:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_target_resolution(IRTargetResolution resolution) noexcept
{
    switch (resolution)
    {
    case IRTargetResolution::resolved_block:
    case IRTargetResolution::target_not_decoded:
    case IRTargetResolution::target_inside_instruction:
    case IRTargetResolution::unresolved_indirect:
    case IRTargetResolution::no_sequential_successor:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_call_edge_kind(IRCallGraphEdgeKind kind) noexcept
{
    switch (kind)
    {
    case IRCallGraphEdgeKind::direct_call:
    case IRCallGraphEdgeKind::indirect_call:
    case IRCallGraphEdgeKind::tail_call_candidate:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_call_resolution(IRCallTargetResolution resolution) noexcept
{
    switch (resolution)
    {
    case IRCallTargetResolution::resolved_function:
    case IRCallTargetResolution::target_not_in_instruction_stream:
    case IRCallTargetResolution::target_not_seeded:
    case IRCallTargetResolution::target_inside_instruction:
    case IRCallTargetResolution::call_next_idiom:
    case IRCallTargetResolution::unresolved_indirect:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_evidence_strength(IREvidenceStrength strength) noexcept
{
    switch (strength)
    {
    case IREvidenceStrength::architectural_encoding:
    case IREvidenceStrength::binary_metadata:
    case IREvidenceStrength::decoded_reference:
    case IREvidenceStrength::structural:
    case IREvidenceStrength::heuristic:
    case IREvidenceStrength::user_assertion:
        return true;
    }
    return false;
}

[[nodiscard]] bool is_valid_diagnostic_severity(IRCFGDiagnosticSeverity severity) noexcept
{
    switch (severity)
    {
    case IRCFGDiagnosticSeverity::info:
    case IRCFGDiagnosticSeverity::warning:
    case IRCFGDiagnosticSeverity::error:
        return true;
    }
    return false;
}

[[nodiscard]] bool requires_direct_target(IRDecodedFlowKind kind) noexcept
{
    return kind == IRDecodedFlowKind::conditional_branch ||
           kind == IRDecodedFlowKind::direct_branch ||
           kind == IRDecodedFlowKind::direct_call;
}

[[nodiscard]] bool is_terminator(IRDecodedFlowKind kind) noexcept
{
    switch (kind)
    {
    case IRDecodedFlowKind::conditional_branch:
    case IRDecodedFlowKind::direct_branch:
    case IRDecodedFlowKind::indirect_branch:
    case IRDecodedFlowKind::return_instruction:
    case IRDecodedFlowKind::trap:
    case IRDecodedFlowKind::halt:
    case IRDecodedFlowKind::unknown_control_transfer:
        return true;
    case IRDecodedFlowKind::ordinary:
    case IRDecodedFlowKind::direct_call:
    case IRDecodedFlowKind::indirect_call:
        return false;
    }
    return true;
}

[[nodiscard]] int seed_priority(IRFunctionSeedKind kind) noexcept
{
    switch (kind)
    {
    case IRFunctionSeedKind::binary_entry: return 100;
    case IRFunctionSeedKind::exported_symbol: return 90;
    case IRFunctionSeedKind::function_symbol: return 80;
    case IRFunctionSeedKind::unwind_entry: return 70;
    case IRFunctionSeedKind::user_defined: return 65;
    case IRFunctionSeedKind::relocation_target: return 55;
    case IRFunctionSeedKind::direct_call_target: return 45;
    case IRFunctionSeedKind::heuristic: return 10;
    }
    return 0;
}

[[nodiscard]] IREvidenceStrength seed_strength(IRFunctionSeedKind kind) noexcept
{
    switch (kind)
    {
    case IRFunctionSeedKind::binary_entry:
    case IRFunctionSeedKind::exported_symbol:
    case IRFunctionSeedKind::function_symbol:
    case IRFunctionSeedKind::unwind_entry:
    case IRFunctionSeedKind::relocation_target:
        return IREvidenceStrength::binary_metadata;
    case IRFunctionSeedKind::direct_call_target:
        return IREvidenceStrength::decoded_reference;
    case IRFunctionSeedKind::user_defined:
        return IREvidenceStrength::user_assertion;
    case IRFunctionSeedKind::heuristic:
        return IREvidenceStrength::heuristic;
    }
    return IREvidenceStrength::heuristic;
}

[[nodiscard]] IRStructuralEvidenceKind seed_evidence_kind(IRFunctionSeedKind kind) noexcept
{
    switch (kind)
    {
    case IRFunctionSeedKind::binary_entry: return IRStructuralEvidenceKind::binary_entry_point;
    case IRFunctionSeedKind::exported_symbol: return IRStructuralEvidenceKind::exported_symbol;
    case IRFunctionSeedKind::function_symbol: return IRStructuralEvidenceKind::function_symbol;
    case IRFunctionSeedKind::unwind_entry: return IRStructuralEvidenceKind::unwind_function_start;
    case IRFunctionSeedKind::relocation_target: return IRStructuralEvidenceKind::relocation_function_target;
    case IRFunctionSeedKind::user_defined: return IRStructuralEvidenceKind::user_function_seed;
    case IRFunctionSeedKind::direct_call_target: return IRStructuralEvidenceKind::direct_call_target;
    case IRFunctionSeedKind::heuristic: return IRStructuralEvidenceKind::heuristic_function_seed;
    }
    return IRStructuralEvidenceKind::user_function_seed;
}

[[nodiscard]] bool is_same_region(const IRSourceInstruction& left,
                                  const IRSourceInstruction& right) noexcept
{
    return left.section_name == right.section_name;
}

[[nodiscard]] bool is_contiguous(const IRSourceInstruction& left,
                                 const IRSourceInstruction& right) noexcept
{
    if (!is_same_region(left, right) || left.bytes.empty())
    {
        return false;
    }

    const auto length = static_cast<std::uint64_t>(left.bytes.size());
    if (left.virtual_address > std::numeric_limits<std::uint64_t>::max() - length)
    {
        return false;
    }
    return left.virtual_address + length == right.virtual_address;
}

struct InstructionRecord
{
    const IRSourceInstruction* source = nullptr;
    IRDecodedFlow flow;
    std::uint64_t end_address = 0;
};

struct EvidenceDraft
{
    IRStructuralEvidenceKind kind = IRStructuralEvidenceKind::section_start;
    IREvidenceStrength strength = IREvidenceStrength::structural;
    std::optional<IRSourceInstructionId> source_instruction;
    std::optional<std::uint64_t> address;
    std::string explanation;
    std::vector<IRStructuralEvidenceId> supports{};
};

struct MergedSeed
{
    std::uint64_t address = 0;
    IRFunctionSeedKind primary_kind = IRFunctionSeedKind::heuristic;
    std::string name;
    std::vector<IRFunctionSeed> evidence;
};

[[nodiscard]] IRStructuralEvidenceId append_evidence(
    IRFunctionDiscoveryResult& result,
    IRStructuralEvidenceSubject subject,
    const EvidenceDraft& draft)
{
    const auto next = static_cast<std::uint32_t>(result.evidence.size() + 1U);
    const IRStructuralEvidenceId id(next);
    result.evidence.push_back(IRStructuralEvidence{
        id,
        std::move(subject),
        draft.kind,
        draft.strength,
        draft.source_instruction,
        draft.address,
        draft.supports,
        draft.explanation});
    return id;
}

[[nodiscard]] IRCFGDiagnostic make_diagnostic(
    IRCFGDiagnosticSeverity severity,
    IRCFGDiagnosticCode code,
    std::string message,
    std::optional<std::uint64_t> address = std::nullopt,
    std::optional<IRSourceInstructionId> source = std::nullopt)
{
    return IRCFGDiagnostic{severity, code, address, source, std::move(message)};
}

[[nodiscard]] bool valid_subject(const IRStructuralEvidenceSubject& subject,
                                 const IRFunctionDiscoveryResult& result) noexcept
{
    return std::visit(
        [&result](const auto id) -> bool
        {
            using Id = std::remove_cvref_t<decltype(id)>;
            if constexpr (std::is_same_v<Id, IRFunctionId>)
            {
                return result.find_function(id) != nullptr;
            }
            else if constexpr (std::is_same_v<Id, IRBasicBlockId>)
            {
                return result.control_flow_graph.find_block(id) != nullptr;
            }
            else if constexpr (std::is_same_v<Id, IRControlFlowEdgeId>)
            {
                return result.control_flow_graph.find_edge(id) != nullptr;
            }
            else
            {
                return result.find_call_edge(id) != nullptr;
            }
        },
        subject);
}

} // namespace

IRBasicBlock* IRControlFlowGraph::find_block(IRBasicBlockId id) noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > blocks.size())
    {
        return nullptr;
    }
    auto& block = blocks[static_cast<std::size_t>(id.value() - 1U)];
    return block.id == id ? &block : nullptr;
}

const IRBasicBlock* IRControlFlowGraph::find_block(IRBasicBlockId id) const noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > blocks.size())
    {
        return nullptr;
    }
    const auto& block = blocks[static_cast<std::size_t>(id.value() - 1U)];
    return block.id == id ? &block : nullptr;
}

const IRBasicBlock* IRControlFlowGraph::find_block_at(std::uint64_t address) const noexcept
{
    const auto iterator = std::lower_bound(
        blocks.begin(), blocks.end(), address,
        [](const IRBasicBlock& block, std::uint64_t value)
        {
            return block.start_address < value;
        });
    return iterator != blocks.end() && iterator->start_address == address ? &*iterator : nullptr;
}

IRControlFlowEdge* IRControlFlowGraph::find_edge(IRControlFlowEdgeId id) noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > edges.size())
    {
        return nullptr;
    }
    auto& edge = edges[static_cast<std::size_t>(id.value() - 1U)];
    return edge.id == id ? &edge : nullptr;
}

const IRControlFlowEdge* IRControlFlowGraph::find_edge(IRControlFlowEdgeId id) const noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > edges.size())
    {
        return nullptr;
    }
    const auto& edge = edges[static_cast<std::size_t>(id.value() - 1U)];
    return edge.id == id ? &edge : nullptr;
}

bool IRFunctionDiscoveryResult::succeeded() const noexcept
{
    return std::none_of(diagnostics.begin(), diagnostics.end(),
                        [](const IRCFGDiagnostic& diagnostic)
                        {
                            return diagnostic.severity == IRCFGDiagnosticSeverity::error;
                        });
}

IRFunctionRecord* IRFunctionDiscoveryResult::find_function(IRFunctionId id) noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > functions.size())
    {
        return nullptr;
    }
    auto& function = functions[static_cast<std::size_t>(id.value() - 1U)];
    return function.id == id ? &function : nullptr;
}

const IRFunctionRecord* IRFunctionDiscoveryResult::find_function(IRFunctionId id) const noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > functions.size())
    {
        return nullptr;
    }
    const auto& function = functions[static_cast<std::size_t>(id.value() - 1U)];
    return function.id == id ? &function : nullptr;
}

const IRFunctionRecord* IRFunctionDiscoveryResult::find_function_at(
    std::uint64_t address) const noexcept
{
    const auto iterator = std::lower_bound(
        functions.begin(), functions.end(), address,
        [](const IRFunctionRecord& function, std::uint64_t value)
        {
            return function.entry_address < value;
        });
    return iterator != functions.end() && iterator->entry_address == address ? &*iterator : nullptr;
}

const IRCallGraphEdge* IRFunctionDiscoveryResult::find_call_edge(IRCallGraphEdgeId id) const noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > call_graph_edges.size())
    {
        return nullptr;
    }
    const auto& edge = call_graph_edges[static_cast<std::size_t>(id.value() - 1U)];
    return edge.id == id ? &edge : nullptr;
}

const IRStructuralEvidence* IRFunctionDiscoveryResult::find_evidence(
    IRStructuralEvidenceId id) const noexcept
{
    if (!id.valid() || static_cast<std::size_t>(id.value()) > evidence.size())
    {
        return nullptr;
    }
    const auto& record = evidence[static_cast<std::size_t>(id.value() - 1U)];
    return record.id == id ? &record : nullptr;
}

IRResult<IRFunctionDiscoveryResult> IRFunctionDiscoverer::discover(
    const IRModule& module,
    const IRFunctionDiscoveryInput& input,
    const IRFunctionDiscoveryOptions& options) const
{
    if (input.instructions.empty())
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                          "Function discovery requires at least one decoded instruction."));
    }
    if (input.instructions.size() > options.maximum_instruction_count)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                          "Decoded instruction count exceeds the configured analysis limit."));
    }
    if (options.maximum_instruction_count == 0 || options.maximum_block_count == 0 ||
        options.maximum_function_count == 0 || options.maximum_edge_count == 0 ||
        options.maximum_seed_count == 0 || options.maximum_function_block_visits == 0)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                          "All function-discovery resource limits must be non-zero."));
    }

    // The public IDs are 32-bit. With these ceilings, evidence is bounded by
    // at most 3*instructions + 2*seeds + blocks + 2*edges records: leader and
    // terminator evidence, seed evidence, overlap evidence, CFG edges and call
    // edges. That keeps graph/evidence IDs far below UINT32_MAX.
    constexpr std::size_t hard_instruction_limit = 10'000'000;
    constexpr std::size_t hard_block_limit = 10'000'000;
    constexpr std::size_t hard_function_limit = 2'000'000;
    constexpr std::size_t hard_edge_limit = 20'000'000;
    constexpr std::size_t hard_seed_limit = 2'000'000;
    constexpr std::size_t hard_function_block_visit_limit = 100'000'000;
    if (options.maximum_instruction_count > hard_instruction_limit ||
        options.maximum_block_count > hard_block_limit ||
        options.maximum_function_count > hard_function_limit ||
        options.maximum_edge_count > hard_edge_limit ||
        options.maximum_seed_count > hard_seed_limit ||
        options.maximum_function_block_visits > hard_function_block_visit_limit)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "A function-discovery resource limit exceeds its hard safety ceiling."));
    }

    std::vector<InstructionRecord> records;
    records.reserve(input.instructions.size());
    std::set<IRSourceInstructionId> seen_source_ids;

    for (const auto& flow : input.instructions)
    {
        if (!flow.source_instruction.valid() || !seen_source_ids.insert(flow.source_instruction).second)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Decoded-flow input contains an invalid or duplicate source-instruction ID."));
        }
        if (!is_valid_flow_kind(flow.kind))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Decoded-flow input contains an invalid control-flow kind."));
        }
        if (requires_direct_target(flow.kind) != flow.direct_target.has_value())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Direct branch/call kinds require exactly one direct target; other kinds must not provide one."));
        }

        const auto* source = module.find_source_instruction(flow.source_instruction);
        if (source == nullptr || source->bytes.empty())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_provenance,
                                              "Decoded-flow input references a missing or empty source instruction."));
        }
        if (source->bytes.size() > 15U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "An x86-64 source instruction cannot exceed 15 bytes."));
        }
        const auto size = static_cast<std::uint64_t>(source->bytes.size());
        if (source->virtual_address > std::numeric_limits<std::uint64_t>::max() - size)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Source instruction address plus length would overflow."));
        }
        records.push_back(InstructionRecord{source, flow, source->virtual_address + size});
    }

    std::sort(records.begin(), records.end(),
              [](const InstructionRecord& left, const InstructionRecord& right)
              {
                  if (left.source->virtual_address != right.source->virtual_address)
                  {
                      return left.source->virtual_address < right.source->virtual_address;
                  }
                  if (left.source->section_name != right.source->section_name)
                  {
                      return left.source->section_name < right.source->section_name;
                  }
                  return left.flow.source_instruction < right.flow.source_instruction;
              });

    std::map<std::uint64_t, std::size_t> address_to_instruction;
    for (std::size_t index = 0; index < records.size(); ++index)
    {
        if (!address_to_instruction.emplace(records[index].source->virtual_address, index).second)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Two decoded instructions have the same virtual address."));
        }
        if (index != 0 && records[index - 1U].end_address > records[index].source->virtual_address)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Decoded source instructions overlap in virtual address space."));
        }
    }

    if (input.function_seeds.size() > options.maximum_seed_count)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                          "Function seed evidence count exceeds the configured analysis limit."));
    }
    for (const auto& seed : input.function_seeds)
    {
        if (!is_valid_seed_kind(seed.kind))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Function seed contains an invalid seed kind."));
        }
        if (seed.source_instruction.has_value())
        {
            const auto* source = module.find_source_instruction(*seed.source_instruction);
            if (source == nullptr || source->virtual_address != seed.address)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_provenance,
                                                  "Function seed source evidence is missing or does not match the seed address."));
            }
        }
    }

    std::map<std::uint64_t, MergedSeed> merged_seeds;
    const auto merge_seed = [&merged_seeds](IRFunctionSeed seed)
    {
        auto [iterator, inserted] = merged_seeds.try_emplace(seed.address);
        auto& merged = iterator->second;
        if (inserted)
        {
            merged.address = seed.address;
            merged.primary_kind = seed.kind;
        }
        else if (seed_priority(seed.kind) > seed_priority(merged.primary_kind))
        {
            merged.primary_kind = seed.kind;
        }
        if (merged.name.empty() && !seed.name.empty())
        {
            merged.name = seed.name;
        }
        merged.evidence.push_back(std::move(seed));
    };

    std::set<std::uint64_t> explicit_seed_addresses;
    for (const auto& seed : input.function_seeds)
    {
        explicit_seed_addresses.insert(seed.address);
        merge_seed(seed);
    }
    if (options.discover_direct_call_targets)
    {
        for (const auto& record : records)
        {
            if (record.flow.kind == IRDecodedFlowKind::direct_call)
            {
                const auto target = *record.flow.direct_target;
                const bool call_next = target == record.end_address;
                if (!call_next || explicit_seed_addresses.contains(target))
                {
                    merge_seed(IRFunctionSeed{
                        target,
                        IRFunctionSeedKind::direct_call_target,
                        {},
                        record.flow.source_instruction,
                        "Direct call target recovered from the decoded relative call."});
                }
            }
        }
    }
    for (auto& [address, seed] : merged_seeds)
    {
        static_cast<void>(address);
        std::sort(seed.evidence.begin(), seed.evidence.end(),
                  [](const IRFunctionSeed& left, const IRFunctionSeed& right)
                  {
                      if (seed_priority(left.kind) != seed_priority(right.kind))
                      {
                          return seed_priority(left.kind) > seed_priority(right.kind);
                      }
                      if (left.kind != right.kind)
                      {
                          return left.kind < right.kind;
                      }
                      if (left.name != right.name)
                      {
                          return left.name < right.name;
                      }
                      const auto left_source = left.source_instruction.has_value()
                          ? left.source_instruction->value() : 0U;
                      const auto right_source = right.source_instruction.has_value()
                          ? right.source_instruction->value() : 0U;
                      if (left_source != right_source)
                      {
                          return left_source < right_source;
                      }
                      return left.explanation < right.explanation;
                  });
        if (!seed.evidence.empty())
        {
            seed.primary_kind = seed.evidence.front().kind;
        }
        seed.name.clear();
        for (const auto& item : seed.evidence)
        {
            if (!item.name.empty())
            {
                seed.name = item.name;
                break;
            }
        }
    }
    if (merged_seeds.size() > options.maximum_function_count)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                          "Function seed count exceeds the configured analysis limit."));
    }

    IRFunctionDiscoveryResult result;
    result.decoded_instructions.reserve(records.size());
    for (const auto& record : records)
    {
        result.decoded_instructions.push_back(record.flow);
    }
    result.statistics.input_instruction_count = records.size();

    // Establish block leaders from region starts, function seeds, direct branch
    // destinations, and instructions following terminating control transfers.
    std::vector<bool> leaders(records.size(), false);
    std::vector<std::vector<EvidenceDraft>> leader_evidence(records.size());
    const auto mark_leader = [&leaders, &leader_evidence](std::size_t index,
                                                          EvidenceDraft evidence)
    {
        leaders[index] = true;
        leader_evidence[index].push_back(std::move(evidence));
    };

    for (std::size_t index = 0; index < records.size(); ++index)
    {
        const auto& current = records[index];
        if (index == 0)
        {
            mark_leader(index, EvidenceDraft{
                IRStructuralEvidenceKind::section_start,
                IREvidenceStrength::structural,
                current.flow.source_instruction,
                current.source->virtual_address,
                "First decoded instruction in the supplied instruction stream."});
        }
        else if (!is_contiguous(*records[index - 1U].source, *current.source))
        {
            mark_leader(index, EvidenceDraft{
                records[index - 1U].source->section_name != current.source->section_name
                    ? IRStructuralEvidenceKind::section_start
                    : IRStructuralEvidenceKind::section_discontinuity,
                IREvidenceStrength::structural,
                current.flow.source_instruction,
                current.source->virtual_address,
                "Instruction follows a section change or a gap in the decoded address stream."});
        }

        if (is_terminator(current.flow.kind) && index + 1U < records.size() &&
            is_contiguous(*current.source, *records[index + 1U].source))
        {
            mark_leader(index + 1U, EvidenceDraft{
                IRStructuralEvidenceKind::instruction_after_terminator,
                IREvidenceStrength::structural,
                current.flow.source_instruction,
                records[index + 1U].source->virtual_address,
                "Instruction begins a new block after a control-flow terminator."});
        }

        if ((current.flow.kind == IRDecodedFlowKind::direct_branch ||
             current.flow.kind == IRDecodedFlowKind::conditional_branch) &&
            current.flow.direct_target.has_value())
        {
            const auto target = address_to_instruction.find(*current.flow.direct_target);
            if (target != address_to_instruction.end())
            {
                const auto evidence_kind = current.flow.kind == IRDecodedFlowKind::conditional_branch
                    ? IRStructuralEvidenceKind::conditional_branch_target
                    : IRStructuralEvidenceKind::direct_branch_target;
                mark_leader(target->second, EvidenceDraft{
                    evidence_kind,
                    IREvidenceStrength::decoded_reference,
                    current.flow.source_instruction,
                    *current.flow.direct_target,
                    "Decoded direct control-transfer target identifies a basic-block entry."});
            }
        }
    }

    for (const auto& [address, seed] : merged_seeds)
    {
        const auto exact = address_to_instruction.find(address);
        if (exact != address_to_instruction.end())
        {
            mark_leader(exact->second, EvidenceDraft{
                seed_evidence_kind(seed.primary_kind),
                seed_strength(seed.primary_kind),
                std::nullopt,
                address,
                "Function-entry candidate supplied by " + std::string(to_string(seed.primary_kind)) + "."});
        }
    }

    // Materialize blocks in deterministic address order. Every supplied decoded
    // instruction is retained, including code not reachable from a seed.
    std::vector<IRBasicBlockId> instruction_to_block(records.size());
    std::map<std::uint64_t, IRBasicBlockId> block_at_address;
    std::size_t index = 0;
    while (index < records.size())
    {
        if (result.control_flow_graph.blocks.size() >= options.maximum_block_count ||
            result.control_flow_graph.blocks.size() >= std::numeric_limits<std::uint32_t>::max())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Basic-block count exceeds the configured or representable limit."));
        }

        const std::size_t start = index;
        while (index + 1U < records.size() && !leaders[index + 1U] &&
               is_contiguous(*records[index].source, *records[index + 1U].source) &&
               !is_terminator(records[index].flow.kind))
        {
            ++index;
        }
        const std::size_t finish = index;

        const auto block_id = IRBasicBlockId(
            static_cast<std::uint32_t>(result.control_flow_graph.blocks.size() + 1U));
        IRBasicBlock block;
        block.id = block_id;
        block.start_address = records[start].source->virtual_address;
        block.end_address = records[finish].end_address;
        block.section_name = records[start].source->section_name;
        block.terminator_kind = records[finish].flow.kind;
        block.terminator_instruction = records[finish].flow.source_instruction;
        block.instructions.reserve(finish - start + 1U);
        for (std::size_t cursor = start; cursor <= finish; ++cursor)
        {
            block.instructions.push_back(records[cursor].flow.source_instruction);
            instruction_to_block[cursor] = block_id;
        }
        block_at_address.emplace(block.start_address, block_id);
        result.control_flow_graph.blocks.push_back(std::move(block));
        index = finish + 1U;
    }

    std::map<IRSourceInstructionId, std::size_t> record_index_by_source;
    for (std::size_t record_index = 0; record_index < records.size(); ++record_index)
    {
        record_index_by_source.emplace(records[record_index].flow.source_instruction, record_index);
    }

    // Add evidence for each block leader after stable block IDs are assigned.
    for (std::size_t record_index = 0; record_index < records.size(); ++record_index)
    {
        if (!leaders[record_index])
        {
            continue;
        }
        const auto block_id = instruction_to_block[record_index];
        auto* block = result.control_flow_graph.find_block(block_id);
        if (block == nullptr)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                                              "Internal CFG block lookup failed while attaching evidence."));
        }
        for (const auto& draft : leader_evidence[record_index])
        {
            const auto evidence_id = append_evidence(result, block_id, draft);
            block->evidence.push_back(evidence_id);
        }
    }

    const auto find_instruction_containing = [&records](std::uint64_t address)
        -> std::optional<std::size_t>
    {
        const auto iterator = std::upper_bound(
            records.begin(), records.end(), address,
            [](std::uint64_t value, const InstructionRecord& record)
            {
                return value < record.source->virtual_address;
            });
        if (iterator == records.begin())
        {
            return std::nullopt;
        }
        const auto candidate = static_cast<std::size_t>(std::distance(records.begin(), iterator) - 1);
        if (address > records[candidate].source->virtual_address &&
            address < records[candidate].end_address)
        {
            return candidate;
        }
        return std::nullopt;
    };

    const auto append_edge = [&](IRBasicBlockId source,
                                 std::optional<IRBasicBlockId> destination,
                                 IRControlFlowEdgeKind kind,
                                 IRTargetResolution resolution,
                                 std::optional<std::uint64_t> target_address,
                                 std::optional<IRSourceInstructionId> source_instruction,
                                 IRStructuralEvidenceKind evidence_kind,
                                 IREvidenceStrength strength,
                                 std::string explanation) -> IRResult<IRControlFlowEdgeId>
    {
        if (result.control_flow_graph.edges.size() >= options.maximum_edge_count ||
            result.control_flow_graph.edges.size() >= std::numeric_limits<std::uint32_t>::max())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Control-flow edge count exceeds the configured or representable limit."));
        }
        const auto id = IRControlFlowEdgeId(
            static_cast<std::uint32_t>(result.control_flow_graph.edges.size() + 1U));
        result.control_flow_graph.edges.push_back(IRControlFlowEdge{
            id, source, destination, kind, resolution, target_address, source_instruction, {}});
        std::vector<IRStructuralEvidenceId> supports{};
        if (destination.has_value())
        {
            const auto* destination_block = result.control_flow_graph.find_block(*destination);
            if (destination_block != nullptr)
            {
                for (const auto evidence_id : destination_block->evidence)
                {
                    const auto* evidence = result.find_evidence(evidence_id);
                    if (evidence != nullptr && evidence->address == target_address)
                    {
                        supports.push_back(evidence_id);
                    }
                }
            }
        }
        const auto evidence_id = append_evidence(result, id, EvidenceDraft{
            evidence_kind, strength, source_instruction, target_address,
            std::move(explanation), std::move(supports)});
        result.control_flow_graph.edges.back().evidence.push_back(evidence_id);
        return id;
    };

    for (const auto& block : result.control_flow_graph.blocks)
    {
        const auto record_index_iterator = record_index_by_source.find(block.terminator_instruction);
        if (record_index_iterator == record_index_by_source.end())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_operation,
                                              "CFG block terminator does not reference an input instruction."));
        }
        const auto terminal_index = record_index_iterator->second;
        const auto& terminal = records[terminal_index];
        const auto block_end = block.end_address;
        const auto next_index = terminal_index + 1U;
        const bool has_sequential_successor = next_index < records.size() &&
            is_contiguous(*terminal.source, *records[next_index].source);
        const auto sequential_block = has_sequential_successor
            ? std::optional<IRBasicBlockId>(instruction_to_block[next_index])
            : std::nullopt;

        switch (terminal.flow.kind)
        {
        case IRDecodedFlowKind::ordinary:
        case IRDecodedFlowKind::direct_call:
        case IRDecodedFlowKind::indirect_call:
        {
            const auto resolution = sequential_block.has_value()
                ? IRTargetResolution::resolved_block
                : IRTargetResolution::no_sequential_successor;
            const auto target = sequential_block.has_value()
                ? std::optional<std::uint64_t>(records[next_index].source->virtual_address)
                : std::optional<std::uint64_t>(block_end);
            const auto added = append_edge(
                block.id, sequential_block, IRControlFlowEdgeKind::fallthrough,
                resolution, target, terminal.flow.source_instruction,
                IRStructuralEvidenceKind::sequential_fallthrough,
                IREvidenceStrength::structural,
                sequential_block.has_value()
                    ? "Sequential execution continues at the next contiguous instruction."
                    : "No contiguous decoded successor was supplied for this block.");
            if (!added) return std::unexpected(added.error());
            if (!sequential_block.has_value() && next_index < records.size())
            {
                result.diagnostics.push_back(make_diagnostic(
                    IRCFGDiagnosticSeverity::info,
                    IRCFGDiagnosticCode::code_region_discontinuity,
                    "Basic block ends before a section change or undecoded address gap.",
                    block_end,
                    terminal.flow.source_instruction));
            }
            break;
        }
        case IRDecodedFlowKind::conditional_branch:
        case IRDecodedFlowKind::direct_branch:
        {
            const auto target_address = *terminal.flow.direct_target;
            const auto target_block = block_at_address.find(target_address);
            std::optional<IRBasicBlockId> destination;
            IRTargetResolution resolution = IRTargetResolution::target_not_decoded;
            if (target_block != block_at_address.end())
            {
                destination = target_block->second;
                resolution = IRTargetResolution::resolved_block;
            }
            else if (find_instruction_containing(target_address).has_value())
            {
                resolution = IRTargetResolution::target_inside_instruction;
                result.diagnostics.push_back(make_diagnostic(
                    IRCFGDiagnosticSeverity::warning,
                    IRCFGDiagnosticCode::branch_target_inside_instruction,
                    "Direct control-transfer target points into the bytes of another decoded instruction.",
                    target_address,
                    terminal.flow.source_instruction));
            }
            else
            {
                result.diagnostics.push_back(make_diagnostic(
                    IRCFGDiagnosticSeverity::info,
                    IRCFGDiagnosticCode::branch_target_not_decoded,
                    "Direct control-transfer target is not present in the supplied decoded instruction stream.",
                    target_address,
                    terminal.flow.source_instruction));
            }

            const auto edge_kind = terminal.flow.kind == IRDecodedFlowKind::conditional_branch
                ? IRControlFlowEdgeKind::conditional_taken
                : IRControlFlowEdgeKind::direct_branch;
            const auto evidence_kind = terminal.flow.kind == IRDecodedFlowKind::conditional_branch
                ? IRStructuralEvidenceKind::conditional_branch_target
                : IRStructuralEvidenceKind::direct_branch_target;
            const auto added = append_edge(
                block.id, destination, edge_kind, resolution, target_address,
                terminal.flow.source_instruction, evidence_kind,
                IREvidenceStrength::decoded_reference,
                "Destination is taken from the decoded direct branch displacement.");
            if (!added) return std::unexpected(added.error());

            if (terminal.flow.kind == IRDecodedFlowKind::conditional_branch)
            {
                const auto fallthrough_resolution = sequential_block.has_value()
                    ? IRTargetResolution::resolved_block
                    : IRTargetResolution::no_sequential_successor;
                const auto fallthrough_target = sequential_block.has_value()
                    ? std::optional<std::uint64_t>(records[next_index].source->virtual_address)
                    : std::optional<std::uint64_t>(block_end);
                const auto fallthrough_added = append_edge(
                    block.id, sequential_block, IRControlFlowEdgeKind::fallthrough,
                    fallthrough_resolution, fallthrough_target,
                    terminal.flow.source_instruction,
                    IRStructuralEvidenceKind::sequential_fallthrough,
                    IREvidenceStrength::structural,
                    "Conditional branch not taken: execution continues sequentially.");
                if (!fallthrough_added) return std::unexpected(fallthrough_added.error());
            }
            break;
        }
        case IRDecodedFlowKind::indirect_branch:
        {
            const auto added = append_edge(
                block.id, std::nullopt, IRControlFlowEdgeKind::indirect_branch,
                IRTargetResolution::unresolved_indirect, std::nullopt,
                terminal.flow.source_instruction,
                IRStructuralEvidenceKind::indirect_control_transfer,
                IREvidenceStrength::decoded_reference,
                "Indirect branch target requires value analysis and is intentionally unresolved in M3.");
            if (!added) return std::unexpected(added.error());
            result.diagnostics.push_back(make_diagnostic(
                IRCFGDiagnosticSeverity::warning,
                IRCFGDiagnosticCode::indirect_control_transfer,
                "Indirect branch target is unresolved; no destination block was guessed.",
                terminal.source->virtual_address,
                terminal.flow.source_instruction));
            break;
        }
        case IRDecodedFlowKind::return_instruction:
        {
            const auto added = append_edge(
                block.id, std::nullopt, IRControlFlowEdgeKind::return_exit,
                IRTargetResolution::no_sequential_successor, std::nullopt,
                terminal.flow.source_instruction,
                IRStructuralEvidenceKind::return_encoding,
                IREvidenceStrength::architectural_encoding,
                "Decoded return instruction terminates this path.");
            if (!added) return std::unexpected(added.error());
            break;
        }
        case IRDecodedFlowKind::trap:
        {
            const auto added = append_edge(
                block.id, std::nullopt, IRControlFlowEdgeKind::trap_exit,
                IRTargetResolution::no_sequential_successor, std::nullopt,
                terminal.flow.source_instruction,
                IRStructuralEvidenceKind::trap_encoding,
                IREvidenceStrength::architectural_encoding,
                "Decoded trap instruction terminates normal control flow.");
            if (!added) return std::unexpected(added.error());
            break;
        }
        case IRDecodedFlowKind::halt:
        {
            const auto added = append_edge(
                block.id, std::nullopt, IRControlFlowEdgeKind::halt_exit,
                IRTargetResolution::no_sequential_successor, std::nullopt,
                terminal.flow.source_instruction,
                IRStructuralEvidenceKind::halt_encoding,
                IREvidenceStrength::architectural_encoding,
                "Decoded halt instruction terminates normal control flow.");
            if (!added) return std::unexpected(added.error());
            break;
        }
        case IRDecodedFlowKind::unknown_control_transfer:
        {
            const auto added = append_edge(
                block.id, std::nullopt, IRControlFlowEdgeKind::unknown_transfer,
                IRTargetResolution::unresolved_indirect, std::nullopt,
                terminal.flow.source_instruction,
                IRStructuralEvidenceKind::unknown_control_transfer,
                IREvidenceStrength::decoded_reference,
                "Instruction is known to transfer control, but its destination semantics are not modelled.");
            if (!added) return std::unexpected(added.error());
            result.diagnostics.push_back(make_diagnostic(
                IRCFGDiagnosticSeverity::warning,
                IRCFGDiagnosticCode::unknown_control_transfer,
                "Control transfer is not understood; traversal stops without inventing a target.",
                terminal.source->virtual_address,
                terminal.flow.source_instruction));
            break;
        }
        }
    }

    // Materialize function candidates and their boundary evidence.
    std::map<std::uint64_t, IRFunctionId> function_at_address;
    for (const auto& [address, seed] : merged_seeds)
    {
        if (result.functions.size() >= options.maximum_function_count ||
            result.functions.size() >= std::numeric_limits<std::uint32_t>::max())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Function count exceeds the configured or representable limit."));
        }
        const auto id = IRFunctionId(static_cast<std::uint32_t>(result.functions.size() + 1U));
        IRFunctionRecord function;
        function.id = id;
        function.entry_address = address;
        function.name = seed.name;
        function.primary_seed_kind = seed.primary_kind;

        const auto block_iterator = block_at_address.find(address);
        if (block_iterator != block_at_address.end())
        {
            function.entry_status = IRFunctionEntryStatus::resolved;
            function.entry_block = block_iterator->second;
            function_at_address.emplace(address, id);
        }
        else if (find_instruction_containing(address).has_value())
        {
            function.entry_status = IRFunctionEntryStatus::inside_instruction;
            result.diagnostics.push_back(make_diagnostic(
                IRCFGDiagnosticSeverity::warning,
                IRCFGDiagnosticCode::seed_inside_instruction,
                "Function seed points into the byte range of a decoded instruction, not to an instruction boundary.",
                address));
        }
        else
        {
            function.entry_status = IRFunctionEntryStatus::not_in_instruction_stream;
            result.diagnostics.push_back(make_diagnostic(
                IRCFGDiagnosticSeverity::info,
                IRCFGDiagnosticCode::seed_not_decoded,
                "Function seed is not present in the supplied decoded instruction stream.",
                address));
        }

        for (const auto& seed_evidence : seed.evidence)
        {
            EvidenceDraft draft{
                seed_evidence_kind(seed_evidence.kind),
                seed_strength(seed_evidence.kind),
                seed_evidence.source_instruction,
                seed_evidence.address,
                seed_evidence.explanation.empty()
                    ? "Function candidate supplied by " + std::string(to_string(seed_evidence.kind)) + "."
                    : seed_evidence.explanation};
            const auto evidence_id = append_evidence(result, id, draft);
            function.evidence.push_back(evidence_id);
        }
        result.functions.push_back(std::move(function));
    }

    // Reachability assigns blocks to functions. Other seeded entries are hard
    // boundaries; shared body blocks are retained and explicitly diagnosed.
    std::map<IRBasicBlockId, std::vector<IRFunctionId>> seeded_entries;
    for (const auto& function : result.functions)
    {
        if (function.entry_block.has_value())
        {
            seeded_entries[*function.entry_block].push_back(function.id);
        }
    }

    std::map<IRBasicBlockId, std::vector<std::size_t>> outgoing_edges;
    for (std::size_t edge_index = 0; edge_index < result.control_flow_graph.edges.size(); ++edge_index)
    {
        const auto& edge = result.control_flow_graph.edges[edge_index];
        if (edge.destination.has_value())
        {
            outgoing_edges[edge.source].push_back(edge_index);
        }
    }

    std::size_t total_function_block_visits = 0;
    for (auto& function : result.functions)
    {
        if (!function.entry_block.has_value())
        {
            ++result.statistics.unresolved_function_count;
            continue;
        }
        ++result.statistics.resolved_function_count;

        std::set<IRBasicBlockId> visited;
        std::vector<IRBasicBlockId> pending{*function.entry_block};
        while (!pending.empty())
        {
            const auto current = pending.back();
            pending.pop_back();
            if (!visited.insert(current).second)
            {
                continue;
            }
            if (current != *function.entry_block)
            {
                const auto seeded = seeded_entries.find(current);
                if (seeded != seeded_entries.end() &&
                    std::any_of(seeded->second.begin(), seeded->second.end(),
                                [&function](IRFunctionId id) { return id != function.id; }))
                {
                    visited.erase(current);
                    continue;
                }
            }

            ++total_function_block_visits;
            if (total_function_block_visits > options.maximum_function_block_visits)
            {
                return std::unexpected(make_error(
                    IRErrorCode::invalid_argument,
                    "Function reachability exceeded the configured block-membership analysis budget."));
            }
            function.basic_blocks.push_back(current);
            const auto outgoing = outgoing_edges.find(current);
            if (outgoing != outgoing_edges.end())
            {
                for (const auto edge_index : outgoing->second)
                {
                    const auto& edge = result.control_flow_graph.edges[edge_index];
                    if (edge.destination.has_value())
                    {
                        pending.push_back(*edge.destination);
                    }
                }
            }
        }
        std::sort(function.basic_blocks.begin(), function.basic_blocks.end());
    }

    result.statistics.function_block_membership_count = total_function_block_visits;
    for (const auto& function : result.functions)
    {
        for (const auto block_id : function.basic_blocks)
        {
            auto* block = result.control_flow_graph.find_block(block_id);
            if (block == nullptr)
            {
                return std::unexpected(make_error(IRErrorCode::invalid_operation,
                                                  "Function reachability produced an invalid basic-block reference."));
            }
            block->function_owners.push_back(function.id);
        }
    }

    for (auto& block : result.control_flow_graph.blocks)
    {
        if (block.function_owners.size() > 1U)
        {
            ++result.statistics.overlapping_block_count;
            result.diagnostics.push_back(make_diagnostic(
                IRCFGDiagnosticSeverity::warning,
                IRCFGDiagnosticCode::overlapping_function_ownership,
                "Basic block is reachable from multiple function candidates; ownership remains ambiguous.",
                block.start_address));
            for (const auto function_id : block.function_owners)
            {
                auto* function = result.find_function(function_id);
                if (function != nullptr)
                {
                    function->has_overlapping_ownership = true;
                }
            }
            EvidenceDraft draft{
                IRStructuralEvidenceKind::function_ownership_overlap,
                IREvidenceStrength::structural,
                std::nullopt,
                block.start_address,
                "Multiple function candidates reach this block; no exclusive owner is asserted."};
            const auto evidence_id = append_evidence(result, block.id, draft);
            block.evidence.push_back(evidence_id);
        }
    }

    // Build the call graph separately from intraprocedural CFG edges. Calls do
    // not terminate their caller's basic block; direct targets are candidates.
    const auto append_call_edge = [&](IRFunctionId source_function,
                                      std::optional<IRFunctionId> destination_function,
                                      IRCallGraphEdgeKind kind,
                                      IRCallTargetResolution resolution,
                                      std::optional<std::uint64_t> target_address,
                                      IRSourceInstructionId call_instruction,
                                      IREvidenceStrength strength,
                                      std::string explanation) -> IRResult<IRCallGraphEdgeId>
    {
        if (result.call_graph_edges.size() >= options.maximum_edge_count ||
            result.call_graph_edges.size() >= std::numeric_limits<std::uint32_t>::max())
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument,
                                              "Call-graph edge count exceeds the configured or representable limit."));
        }
        const auto id = IRCallGraphEdgeId(static_cast<std::uint32_t>(result.call_graph_edges.size() + 1U));
        result.call_graph_edges.push_back(IRCallGraphEdge{
            id, source_function, destination_function, kind, resolution,
            target_address, call_instruction, {}});
        std::vector<IRStructuralEvidenceId> supports{};
        if (destination_function.has_value())
        {
            const auto* destination = result.find_function(*destination_function);
            if (destination != nullptr)
            {
                for (const auto evidence_id : destination->evidence)
                {
                    const auto* evidence = result.find_evidence(evidence_id);
                    if (evidence == nullptr)
                    {
                        continue;
                    }
                    const bool supports_target_candidate = target_address.has_value() &&
                        evidence->address == target_address;
                    if (supports_target_candidate)
                    {
                        supports.push_back(evidence_id);
                    }
                }
            }
        }
        const auto evidence_id = append_evidence(result, id, EvidenceDraft{
            kind == IRCallGraphEdgeKind::tail_call_candidate
                ? IRStructuralEvidenceKind::direct_branch_target
                : (resolution == IRCallTargetResolution::call_next_idiom
                    ? IRStructuralEvidenceKind::call_next_idiom
                    : IRStructuralEvidenceKind::direct_call_target),
            strength, call_instruction, target_address, std::move(explanation),
            std::move(supports)});
        result.call_graph_edges.back().evidence.push_back(evidence_id);
        return id;
    };

    std::map<IRSourceInstructionId, IRDecodedFlow> flow_by_source;
    for (const auto& flow : result.decoded_instructions)
    {
        flow_by_source.emplace(flow.source_instruction, flow);
    }
    for (const auto& function : result.functions)
    {
        for (const auto block_id : function.basic_blocks)
        {
            const auto* block = result.control_flow_graph.find_block(block_id);
            if (block == nullptr)
            {
                continue;
            }
            for (const auto source_id : block->instructions)
            {
                const auto flow_iterator = flow_by_source.find(source_id);
                if (flow_iterator == flow_by_source.end())
                {
                    continue;
                }
                const auto& flow = flow_iterator->second;
                if (flow.kind == IRDecodedFlowKind::direct_call)
                {
                    const auto target_address = *flow.direct_target;
                    const auto target_function = result.find_function_at(target_address);
                    const auto* call_source = module.find_source_instruction(source_id);
                    const bool call_next_idiom = call_source != nullptr &&
                        target_address == call_source->virtual_address +
                            static_cast<std::uint64_t>(call_source->bytes.size()) &&
                        !explicit_seed_addresses.contains(target_address);
                    std::optional<IRFunctionId> destination;
                    IRCallTargetResolution resolution = IRCallTargetResolution::target_not_in_instruction_stream;
                    if (call_next_idiom)
                    {
                        resolution = IRCallTargetResolution::call_next_idiom;
                    }
                    else if (target_function != nullptr)
                    {
                        destination = target_function->id;
                        resolution = target_function->entry_status == IRFunctionEntryStatus::resolved
                            ? IRCallTargetResolution::resolved_function
                            : (target_function->entry_status == IRFunctionEntryStatus::inside_instruction
                                ? IRCallTargetResolution::target_inside_instruction
                                : IRCallTargetResolution::target_not_in_instruction_stream);
                    }
                    else if (find_instruction_containing(target_address).has_value())
                    {
                        resolution = IRCallTargetResolution::target_inside_instruction;
                    }
                    else if (address_to_instruction.contains(target_address))
                    {
                        resolution = IRCallTargetResolution::target_not_seeded;
                    }
                    const auto added = append_call_edge(
                        function.id, destination, IRCallGraphEdgeKind::direct_call,
                        resolution, target_address, source_id,
                        IREvidenceStrength::decoded_reference,
                        call_next_idiom
                            ? "Call target equals the return address; preserved as a call-next idiom, not misclassified as a new function."
                            : "Direct call edge derived from a decoded call instruction.");
                    if (!added) return std::unexpected(added.error());
                }
                else if (flow.kind == IRDecodedFlowKind::indirect_call)
                {
                    const auto added = append_call_edge(
                        function.id, std::nullopt, IRCallGraphEdgeKind::indirect_call,
                        IRCallTargetResolution::unresolved_indirect, std::nullopt,
                        source_id, IREvidenceStrength::decoded_reference,
                        "Indirect call target is unresolved pending value and points-to analysis.");
                    if (!added) return std::unexpected(added.error());
                }
                else if (options.infer_tail_call_candidates && flow.kind == IRDecodedFlowKind::direct_branch)
                {
                    const auto target_function = result.find_function_at(*flow.direct_target);
                    if (target_function != nullptr && target_function->id != function.id)
                    {
                        const auto added = append_call_edge(
                            function.id, target_function->id,
                            IRCallGraphEdgeKind::tail_call_candidate,
                            target_function->entry_status == IRFunctionEntryStatus::resolved
                                ? IRCallTargetResolution::resolved_function
                                : (target_function->entry_status == IRFunctionEntryStatus::inside_instruction
                                    ? IRCallTargetResolution::target_inside_instruction
                                    : IRCallTargetResolution::target_not_in_instruction_stream),
                            *flow.direct_target, source_id,
                            IREvidenceStrength::heuristic,
                            "Unconditional branch targets another function seed; this is a tail-call candidate, not a proven tail call.");
                        if (!added) return std::unexpected(added.error());
                    }
                }
            }
        }
    }

    // Blocks without a known function owner remain in the graph. Do not call
    // them unreachable: missing entry metadata, indirect flow, or a partial
    // code-region input can all leave reachable code unattributed.
    for (const auto& block : result.control_flow_graph.blocks)
    {
        if (block.function_owners.empty())
        {
            ++result.statistics.unattributed_block_count;
            result.diagnostics.push_back(make_diagnostic(
                IRCFGDiagnosticSeverity::info,
                IRCFGDiagnosticCode::unattributed_block,
                "Decoded block has no known function owner; it may be dead code, belong to a function with a missing seed, or be part of an incomplete code region.",
                block.start_address));
        }
    }

    result.statistics.basic_block_count = result.control_flow_graph.blocks.size();
    result.statistics.control_flow_edge_count = result.control_flow_graph.edges.size();
    result.statistics.function_count = result.functions.size();
    result.statistics.call_graph_edge_count = result.call_graph_edges.size();

    IRCFGVerifier verifier;
    const auto verification = verifier.verify(module, result);
    if (!verification.succeeded())
    {
        std::string message = "Constructed CFG failed its structural verifier with " +
            std::to_string(verification.error_count()) + " error(s).";
        for (const auto& diagnostic : verification.diagnostics)
        {
            if (diagnostic.severity == IRCFGDiagnosticSeverity::error)
            {
                message += " [" + std::string(to_string(diagnostic.code)) + "] " + diagnostic.message;
            }
        }
        return std::unexpected(make_error(IRErrorCode::invalid_operation, std::move(message)));
    }
    return result;
}

bool IRCFGVerificationReport::succeeded() const noexcept
{
    return std::none_of(diagnostics.begin(), diagnostics.end(),
                        [](const IRCFGDiagnostic& diagnostic)
                        {
                            return diagnostic.severity == IRCFGDiagnosticSeverity::error;
                        });
}

std::size_t IRCFGVerificationReport::error_count() const noexcept
{
    return static_cast<std::size_t>(std::count_if(
        diagnostics.begin(), diagnostics.end(),
        [](const IRCFGDiagnostic& diagnostic)
        {
            return diagnostic.severity == IRCFGDiagnosticSeverity::error;
        }));
}

std::size_t IRCFGVerificationReport::warning_count() const noexcept
{
    return static_cast<std::size_t>(std::count_if(
        diagnostics.begin(), diagnostics.end(),
        [](const IRCFGDiagnostic& diagnostic)
        {
            return diagnostic.severity == IRCFGDiagnosticSeverity::warning;
        }));
}

IRCFGVerificationReport IRCFGVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& result) const
{
    IRCFGVerificationReport report;
    const auto add_error = [&report](std::string message,
                                     std::optional<std::uint64_t> address = std::nullopt,
                                     std::optional<IRSourceInstructionId> source = std::nullopt)
    {
        report.diagnostics.push_back(make_diagnostic(
            IRCFGDiagnosticSeverity::error,
            IRCFGDiagnosticCode::verifier_invariant_violation,
            std::move(message), address, source));
    };

    std::map<IRSourceInstructionId, IRDecodedFlow> flow_by_source;
    std::map<std::uint64_t, IRSourceInstructionId> decoded_address_to_source;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> decoded_ranges;
    decoded_ranges.reserve(result.decoded_instructions.size());
    for (const auto& flow : result.decoded_instructions)
    {
        if (!flow.source_instruction.valid() || !flow_by_source.emplace(flow.source_instruction, flow).second)
        {
            add_error("Decoded-flow record has an invalid or duplicate source-instruction ID.");
            continue;
        }
        if (!is_valid_flow_kind(flow.kind) ||
            requires_direct_target(flow.kind) != flow.direct_target.has_value())
        {
            add_error("Decoded-flow record has an invalid kind/target combination.", std::nullopt,
                      flow.source_instruction);
        }
        const auto* source = module.find_source_instruction(flow.source_instruction);
        if (source == nullptr)
        {
            add_error("Decoded-flow record references a source instruction absent from the IR module.");
            continue;
        }
        if (source->bytes.empty() || source->bytes.size() > 15U ||
            source->bytes.size() > std::numeric_limits<std::uint64_t>::max() - source->virtual_address)
        {
            add_error("Decoded-flow source instruction has an invalid byte length or overflowing address.",
                      source->virtual_address, flow.source_instruction);
            continue;
        }
        if (!decoded_address_to_source.emplace(source->virtual_address, flow.source_instruction).second)
        {
            add_error("Two decoded-flow records refer to the same virtual address.",
                      source->virtual_address, flow.source_instruction);
        }
        decoded_ranges.emplace_back(
            source->virtual_address,
            source->virtual_address + static_cast<std::uint64_t>(source->bytes.size()));
    }
    std::sort(decoded_ranges.begin(), decoded_ranges.end());
    for (std::size_t range_index = 1; range_index < decoded_ranges.size(); ++range_index)
    {
        if (decoded_ranges[range_index - 1U].second > decoded_ranges[range_index].first)
        {
            add_error("Decoded-flow source instruction byte ranges overlap.", decoded_ranges[range_index].first);
        }
    }
    const auto target_is_inside_decoded_instruction = [&decoded_ranges](std::uint64_t address)
    {
        const auto iterator = std::upper_bound(
            decoded_ranges.begin(), decoded_ranges.end(), address,
            [](std::uint64_t value, const auto& range) { return value < range.first; });
        if (iterator == decoded_ranges.begin())
        {
            return false;
        }
        const auto& candidate = *std::prev(iterator);
        return address > candidate.first && address < candidate.second;
    };

    const auto evidence_list_is_unique = [](const std::vector<IRStructuralEvidenceId>& ids)
    {
        std::set<IRStructuralEvidenceId> unique(ids.begin(), ids.end());
        return unique.size() == ids.size();
    };

    std::map<IRSourceInstructionId, IRBasicBlockId> instruction_owner;
    for (std::size_t index = 0; index < result.control_flow_graph.blocks.size(); ++index)
    {
        const auto& block = result.control_flow_graph.blocks[index];
        if (index != 0 &&
            result.control_flow_graph.blocks[index - 1U].start_address >= block.start_address)
        {
            add_error("Basic blocks are not stored in strictly increasing address order.", block.start_address);
        }
        if (block.id.value() != index + 1U || !block.id.valid())
        {
            add_error("Basic-block IDs are not contiguous, one-based and deterministic.", block.start_address);
        }
        if (!is_valid_flow_kind(block.terminator_kind))
        {
            add_error("Basic block contains an invalid terminator kind.", block.start_address);
        }
        if (block.instructions.empty() || block.start_address >= block.end_address)
        {
            add_error("Basic block is empty or has an invalid address range.", block.start_address);
            continue;
        }

        const IRSourceInstruction* previous = nullptr;
        for (std::size_t instruction_index = 0; instruction_index < block.instructions.size(); ++instruction_index)
        {
            const auto source_id = block.instructions[instruction_index];
            const auto* source = module.find_source_instruction(source_id);
            const auto flow_iterator = flow_by_source.find(source_id);
            if (source == nullptr || flow_iterator == flow_by_source.end())
            {
                add_error("Basic block references an instruction missing from the decoded-flow input.",
                          block.start_address, source_id);
                continue;
            }
            if (!instruction_owner.emplace(source_id, block.id).second)
            {
                add_error("A decoded instruction belongs to more than one basic block.",
                          source->virtual_address, source_id);
            }
            if (previous != nullptr && !is_contiguous(*previous, *source))
            {
                add_error("Instructions inside one basic block are not contiguous within the same section.",
                          source->virtual_address, source_id);
            }
            if (instruction_index + 1U < block.instructions.size() && is_terminator(flow_iterator->second.kind))
            {
                add_error("A control-flow terminator appears before the end of a basic block.",
                          source->virtual_address, source_id);
            }
            previous = source;
        }

        const auto* first_source = module.find_source_instruction(block.instructions.front());
        const auto* last_source = module.find_source_instruction(block.instructions.back());
        if (first_source != nullptr && first_source->virtual_address != block.start_address)
        {
            add_error("Basic-block start address does not match its first instruction.", block.start_address);
        }
        if (last_source != nullptr &&
            (last_source->bytes.size() > std::numeric_limits<std::uint64_t>::max() - last_source->virtual_address ||
             last_source->virtual_address + static_cast<std::uint64_t>(last_source->bytes.size()) != block.end_address))
        {
            add_error("Basic-block exclusive end address does not match its last instruction.", block.start_address);
        }
        if (block.terminator_instruction != block.instructions.back())
        {
            add_error("Basic-block terminator ID does not identify its final instruction.", block.start_address,
                      block.terminator_instruction);
        }
        const auto terminal_flow = flow_by_source.find(block.terminator_instruction);
        if (terminal_flow == flow_by_source.end() || terminal_flow->second.kind != block.terminator_kind)
        {
            add_error("Basic-block terminator kind disagrees with its decoded-flow record.", block.start_address,
                      block.terminator_instruction);
        }
        if (block.evidence.empty())
        {
            add_error("Basic block has no attached leader evidence.", block.start_address);
        }
        if (!evidence_list_is_unique(block.evidence))
        {
            add_error("Basic block contains duplicate evidence references.", block.start_address);
        }
        for (const auto evidence_id : block.evidence)
        {
            const auto* evidence = result.find_evidence(evidence_id);
            if (evidence == nullptr || !std::holds_alternative<IRBasicBlockId>(evidence->subject) ||
                std::get<IRBasicBlockId>(evidence->subject) != block.id)
            {
                add_error("Basic-block evidence is missing or attached to a different subject.",
                          block.start_address);
            }
        }
        std::set<IRFunctionId> unique_owners;
        for (const auto owner : block.function_owners)
        {
            if (result.find_function(owner) == nullptr || !unique_owners.insert(owner).second)
            {
                add_error("Basic block has an invalid or duplicate function owner.", block.start_address);
            }
        }
    }

    if (instruction_owner.size() != result.decoded_instructions.size())
    {
        add_error("Not every decoded instruction is represented exactly once in the CFG.");
    }

    std::set<std::tuple<IRBasicBlockId, std::optional<IRBasicBlockId>, IRControlFlowEdgeKind,
                        std::optional<std::uint64_t>>> unique_edges;
    std::map<IRBasicBlockId, std::vector<const IRControlFlowEdge*>> edges_by_source;
    for (std::size_t index = 0; index < result.control_flow_graph.edges.size(); ++index)
    {
        const auto& edge = result.control_flow_graph.edges[index];
        if (edge.id.value() != index + 1U || !edge.id.valid())
        {
            add_error("Control-flow edge IDs are not contiguous, one-based and deterministic.");
        }
        if (!is_valid_control_flow_edge_kind(edge.kind) || !is_valid_target_resolution(edge.resolution))
        {
            add_error("Control-flow edge contains an invalid edge kind or target resolution.", edge.target_address);
        }
        const auto* source = result.control_flow_graph.find_block(edge.source);
        if (source == nullptr)
        {
            add_error("Control-flow edge has an invalid source block.");
            continue;
        }
        if (edge.destination.has_value() && result.control_flow_graph.find_block(*edge.destination) == nullptr)
        {
            add_error("Control-flow edge has an invalid destination block.", edge.target_address);
        }
        edges_by_source[edge.source].push_back(&edge);
        if (!edge.source_instruction.has_value() || *edge.source_instruction != source->terminator_instruction)
        {
            add_error("Control-flow edge must be justified by its source block's final instruction.",
                      source->start_address, edge.source_instruction);
        }
        if (edge.source_instruction.has_value() &&
            std::find(source->instructions.begin(), source->instructions.end(), *edge.source_instruction) == source->instructions.end())
        {
            add_error("Control-flow edge source instruction does not belong to its source block.",
                      source->start_address, edge.source_instruction);
        }
        if (edge.resolution == IRTargetResolution::resolved_block)
        {
            if (!edge.destination.has_value() || !edge.target_address.has_value())
            {
                add_error("Resolved control-flow edge lacks a destination block or target address.");
            }
            else
            {
                const auto* destination = result.control_flow_graph.find_block(*edge.destination);
                if (destination != nullptr && destination->start_address != *edge.target_address)
                {
                    add_error("Resolved control-flow edge target does not match destination block start.",
                              *edge.target_address);
                }
            }
        }
        else if (edge.destination.has_value())
        {
            add_error("Unresolved control-flow edge must not claim a destination block.", edge.target_address);
        }

        const auto terminal_flow = flow_by_source.find(source->terminator_instruction);
        if (terminal_flow != flow_by_source.end())
        {
            const auto& flow = terminal_flow->second;
            switch (edge.kind)
            {
            case IRControlFlowEdgeKind::fallthrough:
            {
                const bool supported_terminator = flow.kind == IRDecodedFlowKind::ordinary ||
                    flow.kind == IRDecodedFlowKind::direct_call ||
                    flow.kind == IRDecodedFlowKind::indirect_call ||
                    flow.kind == IRDecodedFlowKind::conditional_branch;
                if (!supported_terminator ||
                    edge.target_address != std::optional<std::uint64_t>(source->end_address))
                {
                    add_error("Fallthrough edge is inconsistent with its terminator or block end.",
                              edge.target_address, source->terminator_instruction);
                }
                if (edge.resolution == IRTargetResolution::resolved_block)
                {
                    const auto* destination = edge.destination.has_value()
                        ? result.control_flow_graph.find_block(*edge.destination) : nullptr;
                    if (destination == nullptr || destination->start_address != source->end_address)
                    {
                        add_error("Resolved fallthrough must lead to the block beginning at the exclusive end address.",
                                  edge.target_address, source->terminator_instruction);
                    }
                }
                else if (edge.resolution != IRTargetResolution::no_sequential_successor ||
                         edge.destination.has_value())
                {
                    add_error("Unresolved fallthrough must explicitly report no sequential successor.",
                              edge.target_address, source->terminator_instruction);
                }
                break;
            }
            case IRControlFlowEdgeKind::conditional_taken:
            case IRControlFlowEdgeKind::direct_branch:
            {
                const auto expected_kind = edge.kind == IRControlFlowEdgeKind::conditional_taken
                    ? IRDecodedFlowKind::conditional_branch : IRDecodedFlowKind::direct_branch;
                if (flow.kind != expected_kind || edge.target_address != flow.direct_target)
                {
                    add_error("Direct branch edge does not match the decoded branch kind and target.",
                              edge.target_address, source->terminator_instruction);
                }
                const auto target = edge.target_address;
                if (edge.resolution == IRTargetResolution::target_inside_instruction)
                {
                    if (!target.has_value() || edge.destination.has_value() ||
                        !target_is_inside_decoded_instruction(*target))
                    {
                        add_error("Interior-instruction target resolution is not supported by the decoded byte ranges.",
                                  target, source->terminator_instruction);
                    }
                }
                else if (edge.resolution == IRTargetResolution::target_not_decoded)
                {
                    if (!target.has_value() || edge.destination.has_value() ||
                        decoded_address_to_source.contains(*target) ||
                        target_is_inside_decoded_instruction(*target))
                    {
                        add_error("Undecoded branch target is present in the decoded instruction stream.",
                                  target, source->terminator_instruction);
                    }
                }
                else if (edge.resolution != IRTargetResolution::resolved_block)
                {
                    add_error("Direct branch has an invalid target-resolution state.",
                              target, source->terminator_instruction);
                }
                break;
            }
            case IRControlFlowEdgeKind::indirect_branch:
                if (flow.kind != IRDecodedFlowKind::indirect_branch ||
                    edge.resolution != IRTargetResolution::unresolved_indirect ||
                    edge.destination.has_value() || edge.target_address.has_value())
                {
                    add_error("Indirect branch edge must remain unresolved without an invented destination.",
                              edge.target_address, source->terminator_instruction);
                }
                break;
            case IRControlFlowEdgeKind::return_exit:
                if (flow.kind != IRDecodedFlowKind::return_instruction ||
                    edge.resolution != IRTargetResolution::no_sequential_successor ||
                    edge.destination.has_value() || edge.target_address.has_value())
                {
                    add_error("Return exit edge does not match its decoded return instruction.",
                              edge.target_address, source->terminator_instruction);
                }
                break;
            case IRControlFlowEdgeKind::trap_exit:
                if (flow.kind != IRDecodedFlowKind::trap ||
                    edge.resolution != IRTargetResolution::no_sequential_successor ||
                    edge.destination.has_value() || edge.target_address.has_value())
                {
                    add_error("Trap exit edge does not match its decoded trap instruction.",
                              edge.target_address, source->terminator_instruction);
                }
                break;
            case IRControlFlowEdgeKind::halt_exit:
                if (flow.kind != IRDecodedFlowKind::halt ||
                    edge.resolution != IRTargetResolution::no_sequential_successor ||
                    edge.destination.has_value() || edge.target_address.has_value())
                {
                    add_error("Halt exit edge does not match its decoded halt instruction.",
                              edge.target_address, source->terminator_instruction);
                }
                break;
            case IRControlFlowEdgeKind::unknown_transfer:
                if (flow.kind != IRDecodedFlowKind::unknown_control_transfer ||
                    edge.resolution != IRTargetResolution::unresolved_indirect ||
                    edge.destination.has_value() || edge.target_address.has_value())
                {
                    add_error("Unknown control transfer must remain unresolved without a guessed destination.",
                              edge.target_address, source->terminator_instruction);
                }
                break;
            }
        }
        if (!unique_edges.emplace(edge.source, edge.destination, edge.kind, edge.target_address).second)
        {
            add_error("Duplicate control-flow edge was emitted.", edge.target_address);
        }
        if (edge.evidence.empty())
        {
            add_error("Control-flow edge has no attached structural evidence.", edge.target_address);
        }
        if (!evidence_list_is_unique(edge.evidence))
        {
            add_error("Control-flow edge contains duplicate evidence references.", edge.target_address);
        }
        for (const auto evidence_id : edge.evidence)
        {
            const auto* evidence = result.find_evidence(evidence_id);
            if (evidence == nullptr || !std::holds_alternative<IRControlFlowEdgeId>(evidence->subject) ||
                std::get<IRControlFlowEdgeId>(evidence->subject) != edge.id)
            {
                add_error("Control-flow edge evidence is missing or attached to a different subject.",
                          edge.target_address);
            }
        }
    }

    // Enforce one exact terminator contract per basic block. This prevents a
    // malformed graph from silently dropping a branch or inventing successors.
    for (const auto& block : result.control_flow_graph.blocks)
    {
        const auto flow = flow_by_source.find(block.terminator_instruction);
        if (flow == flow_by_source.end())
        {
            continue;
        }
        const auto outgoing = edges_by_source.find(block.id);
        const std::vector<const IRControlFlowEdge*> empty_edges;
        const auto& edges = outgoing == edges_by_source.end() ? empty_edges : outgoing->second;
        std::map<IRControlFlowEdgeKind, std::size_t> counts;
        for (const auto* edge : edges)
        {
            ++counts[edge->kind];
        }
        std::map<IRControlFlowEdgeKind, std::size_t> expected;
        switch (flow->second.kind)
        {
        case IRDecodedFlowKind::ordinary:
        case IRDecodedFlowKind::direct_call:
        case IRDecodedFlowKind::indirect_call:
            expected[IRControlFlowEdgeKind::fallthrough] = 1U;
            break;
        case IRDecodedFlowKind::conditional_branch:
            expected[IRControlFlowEdgeKind::conditional_taken] = 1U;
            expected[IRControlFlowEdgeKind::fallthrough] = 1U;
            break;
        case IRDecodedFlowKind::direct_branch:
            expected[IRControlFlowEdgeKind::direct_branch] = 1U;
            break;
        case IRDecodedFlowKind::indirect_branch:
            expected[IRControlFlowEdgeKind::indirect_branch] = 1U;
            break;
        case IRDecodedFlowKind::return_instruction:
            expected[IRControlFlowEdgeKind::return_exit] = 1U;
            break;
        case IRDecodedFlowKind::trap:
            expected[IRControlFlowEdgeKind::trap_exit] = 1U;
            break;
        case IRDecodedFlowKind::halt:
            expected[IRControlFlowEdgeKind::halt_exit] = 1U;
            break;
        case IRDecodedFlowKind::unknown_control_transfer:
            expected[IRControlFlowEdgeKind::unknown_transfer] = 1U;
            break;
        }
        if (counts != expected)
        {
            add_error("Basic-block outgoing edges do not match the decoded terminator kind.",
                      block.start_address, block.terminator_instruction);
        }
        for (const auto* edge : edges)
        {
            if (edge->kind == IRControlFlowEdgeKind::fallthrough)
            {
                if (edge->target_address != std::optional<std::uint64_t>(block.end_address))
                {
                    add_error("Fallthrough edge target does not equal the block's exclusive end address.",
                              block.start_address, block.terminator_instruction);
                }
            }
            if ((edge->kind == IRControlFlowEdgeKind::conditional_taken ||
                 edge->kind == IRControlFlowEdgeKind::direct_branch) &&
                edge->target_address != flow->second.direct_target)
            {
                add_error("Direct branch edge target disagrees with decoded branch metadata.",
                          block.start_address, block.terminator_instruction);
            }
        }
    }

    for (std::size_t index = 0; index < result.functions.size(); ++index)
    {
        const auto& function = result.functions[index];
        if (index != 0 && result.functions[index - 1U].entry_address >= function.entry_address)
        {
            add_error("Function candidates are not stored in strictly increasing entry-address order.",
                      function.entry_address);
        }
        if (function.id.value() != index + 1U || !function.id.valid())
        {
            add_error("Function IDs are not contiguous, one-based and deterministic.", function.entry_address);
        }
        if (!is_valid_seed_kind(function.primary_seed_kind) ||
            !is_valid_function_entry_status(function.entry_status))
        {
            add_error("Function record contains an invalid seed kind or entry status.", function.entry_address);
        }
        if (function.entry_status == IRFunctionEntryStatus::resolved)
        {
            if (!function.entry_block.has_value())
            {
                add_error("Resolved function candidate has no entry block.", function.entry_address);
            }
            else
            {
                const auto* entry = result.control_flow_graph.find_block(*function.entry_block);
                if (entry == nullptr || entry->start_address != function.entry_address)
                {
                    add_error("Function entry block does not start at the candidate entry address.",
                              function.entry_address);
                }
                if (std::find(function.basic_blocks.begin(), function.basic_blocks.end(), *function.entry_block) ==
                    function.basic_blocks.end())
                {
                    add_error("Resolved function does not own its entry block.", function.entry_address);
                }
            }
        }
        else if (function.entry_block.has_value() || !function.basic_blocks.empty())
        {
            add_error("Unresolved function candidate unexpectedly contains CFG blocks.", function.entry_address);
        }

        std::set<IRBasicBlockId> unique_blocks;
        if (!std::is_sorted(function.basic_blocks.begin(), function.basic_blocks.end()))
        {
            add_error("Function basic-block membership is not stored in deterministic block-ID order.",
                      function.entry_address);
        }
        for (const auto block_id : function.basic_blocks)
        {
            const auto* block = result.control_flow_graph.find_block(block_id);
            if (block == nullptr || !unique_blocks.insert(block_id).second)
            {
                add_error("Function contains an invalid or duplicate basic-block reference.", function.entry_address);
                continue;
            }
            if (std::find(block->function_owners.begin(), block->function_owners.end(), function.id) ==
                block->function_owners.end())
            {
                add_error("Function/block ownership is not reciprocal.", block->start_address);
            }
        }
        if (function.evidence.empty())
        {
            add_error("Function candidate has no attached seed/boundary evidence.", function.entry_address);
        }
        if (!evidence_list_is_unique(function.evidence))
        {
            add_error("Function candidate contains duplicate evidence references.", function.entry_address);
        }
        for (const auto evidence_id : function.evidence)
        {
            const auto* evidence = result.find_evidence(evidence_id);
            if (evidence == nullptr || !std::holds_alternative<IRFunctionId>(evidence->subject) ||
                std::get<IRFunctionId>(evidence->subject) != function.id)
            {
                add_error("Function references missing evidence or evidence attached to another subject.",
                          function.entry_address);
            }
        }
    }

    for (std::size_t index = 0; index < result.control_flow_graph.blocks.size(); ++index)
    {
        const auto& block = result.control_flow_graph.blocks[index];
        for (const auto owner : block.function_owners)
        {
            const auto* function = result.find_function(owner);
            if (function == nullptr ||
                std::find(function->basic_blocks.begin(), function->basic_blocks.end(), block.id) == function->basic_blocks.end())
            {
                add_error("Block/function ownership is not reciprocal.", block.start_address);
            }
        }
    }

    for (std::size_t index = 0; index < result.call_graph_edges.size(); ++index)
    {
        const auto& edge = result.call_graph_edges[index];
        if (edge.id.value() != index + 1U || !edge.id.valid())
        {
            add_error("Call-graph edge IDs are not contiguous, one-based and deterministic.");
        }
        if (!is_valid_call_edge_kind(edge.kind) || !is_valid_call_resolution(edge.resolution))
        {
            add_error("Call-graph edge contains an invalid edge kind or target resolution.", edge.target_address);
        }
        const auto* source = result.find_function(edge.source_function);
        if (source == nullptr)
        {
            add_error("Call-graph edge has an invalid source function.");
            continue;
        }
        if (edge.destination_function.has_value() && result.find_function(*edge.destination_function) == nullptr)
        {
            add_error("Call-graph edge has an invalid destination function.", edge.target_address);
        }
        const auto* source_instruction = module.find_source_instruction(edge.call_instruction);
        const auto flow = flow_by_source.find(edge.call_instruction);
        if (source_instruction == nullptr || flow == flow_by_source.end())
        {
            add_error("Call-graph edge references a missing source instruction.", edge.target_address,
                      edge.call_instruction);
        }
        else
        {
            const bool kind_matches =
                (edge.kind == IRCallGraphEdgeKind::direct_call &&
                 flow->second.kind == IRDecodedFlowKind::direct_call) ||
                (edge.kind == IRCallGraphEdgeKind::indirect_call &&
                 flow->second.kind == IRDecodedFlowKind::indirect_call) ||
                (edge.kind == IRCallGraphEdgeKind::tail_call_candidate &&
                 flow->second.kind == IRDecodedFlowKind::direct_branch);
            if (!kind_matches ||
                ((edge.kind == IRCallGraphEdgeKind::direct_call ||
                  edge.kind == IRCallGraphEdgeKind::tail_call_candidate) &&
                 edge.target_address != flow->second.direct_target))
            {
                add_error("Call-graph edge kind or target disagrees with decoded control-flow metadata.",
                          source_instruction->virtual_address, edge.call_instruction);
            }
            if (std::find(source->basic_blocks.begin(), source->basic_blocks.end(),
                          instruction_owner.contains(edge.call_instruction)
                              ? instruction_owner.at(edge.call_instruction)
                              : IRBasicBlockId{}) == source->basic_blocks.end())
            {
                add_error("Call-graph source function does not own the call-site block.",
                          source_instruction->virtual_address, edge.call_instruction);
            }
        }
        if (edge.kind == IRCallGraphEdgeKind::direct_call &&
            (!edge.target_address.has_value() ||
             edge.resolution == IRCallTargetResolution::unresolved_indirect))
        {
            add_error("Direct call edge must retain its decoded target and a direct-target resolution.",
                      edge.target_address, edge.call_instruction);
        }
        if (edge.kind == IRCallGraphEdgeKind::indirect_call &&
            (edge.target_address.has_value() || edge.destination_function.has_value() ||
             edge.resolution != IRCallTargetResolution::unresolved_indirect))
        {
            add_error("Indirect call edge must preserve an unresolved target without a guessed callee.",
                      edge.target_address, edge.call_instruction);
        }
        if (edge.resolution == IRCallTargetResolution::call_next_idiom)
        {
            const auto* call_source = module.find_source_instruction(edge.call_instruction);
            const bool valid_call_next = edge.kind == IRCallGraphEdgeKind::direct_call &&
                call_source != nullptr && edge.target_address.has_value() &&
                call_source->bytes.size() <= std::numeric_limits<std::uint64_t>::max() - call_source->virtual_address &&
                *edge.target_address == call_source->virtual_address +
                    static_cast<std::uint64_t>(call_source->bytes.size()) &&
                !edge.destination_function.has_value();
            if (!valid_call_next)
            {
                add_error("Call-next idiom resolution does not match a direct call to its return address.",
                          edge.target_address, edge.call_instruction);
            }
        }
        if (edge.resolution == IRCallTargetResolution::target_not_seeded &&
            (edge.kind != IRCallGraphEdgeKind::direct_call || edge.destination_function.has_value()))
        {
            add_error("Unseeded direct-call target must not reference a function candidate.",
                      edge.target_address, edge.call_instruction);
        }
        if (edge.resolution == IRCallTargetResolution::resolved_function)
        {
            const auto* destination = edge.destination_function.has_value()
                ? result.find_function(*edge.destination_function)
                : nullptr;
            if (destination == nullptr || destination->entry_status != IRFunctionEntryStatus::resolved)
            {
                add_error("Resolved call-graph edge does not reference a resolved function.", edge.target_address);
            }
            else if (edge.target_address != std::optional<std::uint64_t>(destination->entry_address))
            {
                add_error("Resolved call-graph edge target disagrees with callee entry address.", edge.target_address);
            }
        }
        if (edge.kind == IRCallGraphEdgeKind::direct_call && source_instruction != nullptr)
        {
            const auto target = edge.target_address;
            if (edge.resolution == IRCallTargetResolution::target_not_in_instruction_stream)
            {
                const auto* candidate = edge.destination_function.has_value()
                    ? result.find_function(*edge.destination_function) : nullptr;
                const bool destination_is_consistent = candidate == nullptr ||
                    (candidate->entry_address == *target &&
                     candidate->entry_status == IRFunctionEntryStatus::not_in_instruction_stream);
                if (!target.has_value() || !destination_is_consistent ||
                    decoded_address_to_source.contains(*target) ||
                    target_is_inside_decoded_instruction(*target))
                {
                    add_error("Direct-call target marked outside the stream has an inconsistent destination candidate or overlaps decoded code.",
                              target, edge.call_instruction);
                }
            }
            else if (edge.resolution == IRCallTargetResolution::target_not_seeded)
            {
                if (!target.has_value() || edge.destination_function.has_value() ||
                    !decoded_address_to_source.contains(*target))
                {
                    add_error("Unseeded direct-call target must identify a decoded instruction without a function candidate.",
                              target, edge.call_instruction);
                }
            }
            else if (edge.resolution == IRCallTargetResolution::target_inside_instruction)
            {
                if (!target.has_value() || !target_is_inside_decoded_instruction(*target))
                {
                    add_error("Direct-call target marked interior does not lie inside a decoded instruction.",
                              target, edge.call_instruction);
                }
                if (edge.destination_function.has_value())
                {
                    const auto* candidate = result.find_function(*edge.destination_function);
                    if (candidate == nullptr || candidate->entry_address != *target ||
                        candidate->entry_status != IRFunctionEntryStatus::inside_instruction)
                    {
                        add_error("Interior direct-call target references an inconsistent function candidate.",
                                  target, edge.call_instruction);
                    }
                }
            }
        }
        if (edge.kind == IRCallGraphEdgeKind::tail_call_candidate)
        {
            const auto* candidate = edge.destination_function.has_value()
                ? result.find_function(*edge.destination_function) : nullptr;
            const bool candidate_matches = candidate != nullptr && edge.target_address.has_value() &&
                candidate->entry_address == *edge.target_address;
            const bool resolution_matches = candidate_matches &&
                ((candidate->entry_status == IRFunctionEntryStatus::resolved &&
                  edge.resolution == IRCallTargetResolution::resolved_function) ||
                 (candidate->entry_status == IRFunctionEntryStatus::inside_instruction &&
                  edge.resolution == IRCallTargetResolution::target_inside_instruction) ||
                 (candidate->entry_status == IRFunctionEntryStatus::not_in_instruction_stream &&
                  edge.resolution == IRCallTargetResolution::target_not_in_instruction_stream));
            if (!resolution_matches)
            {
                add_error("Tail-call candidate does not resolve consistently to its target function candidate.",
                          edge.target_address, edge.call_instruction);
            }
        }
        if (edge.evidence.empty())
        {
            add_error("Call-graph edge has no attached structural evidence.", edge.target_address);
        }
        if (!evidence_list_is_unique(edge.evidence))
        {
            add_error("Call-graph edge contains duplicate evidence references.", edge.target_address);
        }
        for (const auto evidence_id : edge.evidence)
        {
            const auto* evidence = result.find_evidence(evidence_id);
            if (evidence == nullptr || !std::holds_alternative<IRCallGraphEdgeId>(evidence->subject) ||
                std::get<IRCallGraphEdgeId>(evidence->subject) != edge.id)
            {
                add_error("Call-graph evidence is missing or attached to a different subject.",
                          edge.target_address);
            }
        }
        if (edge.kind == IRCallGraphEdgeKind::indirect_call &&
            edge.resolution != IRCallTargetResolution::unresolved_indirect)
        {
            add_error("Indirect call edge must preserve its unresolved target status.", edge.target_address);
        }
    }

    for (std::size_t index = 0; index < result.evidence.size(); ++index)
    {
        const auto& evidence = result.evidence[index];
        if (evidence.id.value() != index + 1U || !evidence.id.valid())
        {
            add_error("Structural-evidence IDs are not contiguous, one-based and deterministic.", evidence.address,
                      evidence.source_instruction);
        }
        if (!valid_subject(evidence.subject, result) ||
            !is_valid_evidence_strength(evidence.strength) ||
            to_string(evidence.kind) == "invalid")
        {
            add_error("Structural evidence references a missing subject or contains an invalid kind/strength.",
                      evidence.address, evidence.source_instruction);
        }
        if (evidence.source_instruction.has_value() &&
            module.find_source_instruction(*evidence.source_instruction) == nullptr)
        {
            add_error("Structural evidence references a missing source instruction.", evidence.address,
                      evidence.source_instruction);
        }
        bool attached_to_subject = false;
        std::visit(
            [&](const auto subject_id)
            {
                using SubjectId = std::remove_cvref_t<decltype(subject_id)>;
                if constexpr (std::is_same_v<SubjectId, IRFunctionId>)
                {
                    const auto* subject = result.find_function(subject_id);
                    attached_to_subject = subject != nullptr &&
                        std::find(subject->evidence.begin(), subject->evidence.end(), evidence.id) != subject->evidence.end();
                }
                else if constexpr (std::is_same_v<SubjectId, IRBasicBlockId>)
                {
                    const auto* subject = result.control_flow_graph.find_block(subject_id);
                    attached_to_subject = subject != nullptr &&
                        std::find(subject->evidence.begin(), subject->evidence.end(), evidence.id) != subject->evidence.end();
                }
                else if constexpr (std::is_same_v<SubjectId, IRControlFlowEdgeId>)
                {
                    const auto* subject = result.control_flow_graph.find_edge(subject_id);
                    attached_to_subject = subject != nullptr &&
                        std::find(subject->evidence.begin(), subject->evidence.end(), evidence.id) != subject->evidence.end();
                }
                else
                {
                    const auto* subject = result.find_call_edge(subject_id);
                    attached_to_subject = subject != nullptr &&
                        std::find(subject->evidence.begin(), subject->evidence.end(), evidence.id) != subject->evidence.end();
                }
            },
            evidence.subject);
        if (!attached_to_subject)
        {
            add_error("Structural evidence record is not attached to the evidence list of its declared subject.",
                      evidence.address, evidence.source_instruction);
        }
        std::set<IRStructuralEvidenceId> unique_supports;
        for (const auto support : evidence.supports)
        {
            if (!support.valid() || support.value() >= evidence.id.value() ||
                result.find_evidence(support) == nullptr || !unique_supports.insert(support).second)
            {
                add_error("Evidence dependency must reference one unique, existing, earlier evidence record.",
                          evidence.address, evidence.source_instruction);
            }
        }
        if (const auto* edge_id = std::get_if<IRControlFlowEdgeId>(&evidence.subject))
        {
            const auto* edge = result.control_flow_graph.find_edge(*edge_id);
            if (edge != nullptr && edge->destination.has_value())
            {
                const bool supports_destination = std::any_of(
                    evidence.supports.begin(), evidence.supports.end(),
                    [&result, edge](IRStructuralEvidenceId support_id)
                    {
                        const auto* support = result.find_evidence(support_id);
                        return support != nullptr &&
                            std::holds_alternative<IRBasicBlockId>(support->subject) &&
                            std::get<IRBasicBlockId>(support->subject) == *edge->destination;
                    });
                if (!supports_destination)
                {
                    add_error("Resolved CFG-edge evidence must link to evidence for its destination block.",
                              edge->target_address, edge->source_instruction);
                }
            }
        }
        else if (const auto* call_edge_id = std::get_if<IRCallGraphEdgeId>(&evidence.subject))
        {
            const auto* edge = result.find_call_edge(*call_edge_id);
            if (edge != nullptr && edge->destination_function.has_value())
            {
                const bool supports_destination = std::any_of(
                    evidence.supports.begin(), evidence.supports.end(),
                    [&result, edge](IRStructuralEvidenceId support_id)
                    {
                        const auto* support = result.find_evidence(support_id);
                        return support != nullptr &&
                            std::holds_alternative<IRFunctionId>(support->subject) &&
                            std::get<IRFunctionId>(support->subject) == *edge->destination_function;
                    });
                if (!supports_destination)
                {
                    add_error("Resolved call-graph evidence must link to evidence for its destination function candidate.",
                              edge->target_address, edge->call_instruction);
                }
            }
        }
    }

    for (const auto& diagnostic : result.diagnostics)
    {
        if (!is_valid_diagnostic_severity(diagnostic.severity) ||
            to_string(diagnostic.code) == "invalid" || diagnostic.message.empty())
        {
            add_error("CFG diagnostic contains an invalid severity/code or an empty message.",
                      diagnostic.address, diagnostic.source_instruction);
        }
        if (diagnostic.source_instruction.has_value() &&
            module.find_source_instruction(*diagnostic.source_instruction) == nullptr)
        {
            add_error("CFG diagnostic references a source instruction absent from the IR module.",
                      diagnostic.address, diagnostic.source_instruction);
        }
    }

    const auto resolved_functions = static_cast<std::size_t>(std::count_if(
        result.functions.begin(), result.functions.end(),
        [](const IRFunctionRecord& function)
        {
            return function.entry_status == IRFunctionEntryStatus::resolved;
        }));
    const auto unresolved_functions = result.functions.size() - resolved_functions;
    const auto unowned_blocks = static_cast<std::size_t>(std::count_if(
        result.control_flow_graph.blocks.begin(), result.control_flow_graph.blocks.end(),
        [](const IRBasicBlock& block) { return block.function_owners.empty(); }));
    const auto overlapping_blocks = static_cast<std::size_t>(std::count_if(
        result.control_flow_graph.blocks.begin(), result.control_flow_graph.blocks.end(),
        [](const IRBasicBlock& block) { return block.function_owners.size() > 1U; }));
    const auto membership_count = std::accumulate(
        result.functions.begin(), result.functions.end(), std::size_t{0},
        [](std::size_t total, const IRFunctionRecord& function)
        {
            return total + function.basic_blocks.size();
        });
    for (const auto& function : result.functions)
    {
        const bool computed_overlap = std::any_of(
            function.basic_blocks.begin(), function.basic_blocks.end(),
            [&result](IRBasicBlockId block_id)
            {
                const auto* block = result.control_flow_graph.find_block(block_id);
                return block != nullptr && block->function_owners.size() > 1U;
            });
        if (function.has_overlapping_ownership != computed_overlap)
        {
            add_error("Function overlap flag disagrees with its block ownership records.", function.entry_address);
        }
    }
    if (result.statistics.input_instruction_count != result.decoded_instructions.size() ||
        result.statistics.basic_block_count != result.control_flow_graph.blocks.size() ||
        result.statistics.control_flow_edge_count != result.control_flow_graph.edges.size() ||
        result.statistics.function_count != result.functions.size() ||
        result.statistics.resolved_function_count != resolved_functions ||
        result.statistics.unresolved_function_count != unresolved_functions ||
        result.statistics.unattributed_block_count != unowned_blocks ||
        result.statistics.overlapping_block_count != overlapping_blocks ||
        result.statistics.function_block_membership_count != membership_count ||
        result.statistics.call_graph_edge_count != result.call_graph_edges.size())
    {
        add_error("CFG statistics do not match the graph's stored object counts.");
    }

    return report;
}

std::string_view to_string(IRDecodedFlowKind kind) noexcept
{
    switch (kind)
    {
    case IRDecodedFlowKind::ordinary: return "ordinary";
    case IRDecodedFlowKind::conditional_branch: return "conditional_branch";
    case IRDecodedFlowKind::direct_branch: return "direct_branch";
    case IRDecodedFlowKind::indirect_branch: return "indirect_branch";
    case IRDecodedFlowKind::direct_call: return "direct_call";
    case IRDecodedFlowKind::indirect_call: return "indirect_call";
    case IRDecodedFlowKind::return_instruction: return "return";
    case IRDecodedFlowKind::trap: return "trap";
    case IRDecodedFlowKind::halt: return "halt";
    case IRDecodedFlowKind::unknown_control_transfer: return "unknown_control_transfer";
    }
    return "invalid";
}

std::string_view to_string(IRFunctionSeedKind kind) noexcept
{
    switch (kind)
    {
    case IRFunctionSeedKind::binary_entry: return "binary_entry";
    case IRFunctionSeedKind::exported_symbol: return "exported_symbol";
    case IRFunctionSeedKind::function_symbol: return "function_symbol";
    case IRFunctionSeedKind::unwind_entry: return "unwind_entry";
    case IRFunctionSeedKind::relocation_target: return "relocation_target";
    case IRFunctionSeedKind::user_defined: return "user_defined";
    case IRFunctionSeedKind::direct_call_target: return "direct_call_target";
    case IRFunctionSeedKind::heuristic: return "heuristic";
    }
    return "invalid";
}

std::string_view to_string(IRFunctionEntryStatus status) noexcept
{
    switch (status)
    {
    case IRFunctionEntryStatus::resolved: return "resolved";
    case IRFunctionEntryStatus::not_in_instruction_stream: return "not_in_instruction_stream";
    case IRFunctionEntryStatus::inside_instruction: return "inside_instruction";
    }
    return "invalid";
}

std::string_view to_string(IRControlFlowEdgeKind kind) noexcept
{
    switch (kind)
    {
    case IRControlFlowEdgeKind::conditional_taken: return "conditional_taken";
    case IRControlFlowEdgeKind::fallthrough: return "fallthrough";
    case IRControlFlowEdgeKind::direct_branch: return "direct_branch";
    case IRControlFlowEdgeKind::indirect_branch: return "indirect_branch";
    case IRControlFlowEdgeKind::return_exit: return "return_exit";
    case IRControlFlowEdgeKind::trap_exit: return "trap_exit";
    case IRControlFlowEdgeKind::halt_exit: return "halt_exit";
    case IRControlFlowEdgeKind::unknown_transfer: return "unknown_transfer";
    }
    return "invalid";
}

std::string_view to_string(IRTargetResolution resolution) noexcept
{
    switch (resolution)
    {
    case IRTargetResolution::resolved_block: return "resolved_block";
    case IRTargetResolution::target_not_decoded: return "target_not_decoded";
    case IRTargetResolution::target_inside_instruction: return "target_inside_instruction";
    case IRTargetResolution::unresolved_indirect: return "unresolved_indirect";
    case IRTargetResolution::no_sequential_successor: return "no_sequential_successor";
    }
    return "invalid";
}

std::string_view to_string(IRCallGraphEdgeKind kind) noexcept
{
    switch (kind)
    {
    case IRCallGraphEdgeKind::direct_call: return "direct_call";
    case IRCallGraphEdgeKind::indirect_call: return "indirect_call";
    case IRCallGraphEdgeKind::tail_call_candidate: return "tail_call_candidate";
    }
    return "invalid";
}

std::string_view to_string(IRCallTargetResolution resolution) noexcept
{
    switch (resolution)
    {
    case IRCallTargetResolution::resolved_function: return "resolved_function";
    case IRCallTargetResolution::target_not_in_instruction_stream: return "target_not_in_instruction_stream";
    case IRCallTargetResolution::target_not_seeded: return "target_not_seeded";
    case IRCallTargetResolution::target_inside_instruction: return "target_inside_instruction";
    case IRCallTargetResolution::call_next_idiom: return "call_next_idiom";
    case IRCallTargetResolution::unresolved_indirect: return "unresolved_indirect";
    }
    return "invalid";
}

std::string_view to_string(IRStructuralEvidenceKind kind) noexcept
{
    switch (kind)
    {
    case IRStructuralEvidenceKind::binary_entry_point: return "binary_entry_point";
    case IRStructuralEvidenceKind::exported_symbol: return "exported_symbol";
    case IRStructuralEvidenceKind::function_symbol: return "function_symbol";
    case IRStructuralEvidenceKind::unwind_function_start: return "unwind_function_start";
    case IRStructuralEvidenceKind::relocation_function_target: return "relocation_function_target";
    case IRStructuralEvidenceKind::user_function_seed: return "user_function_seed";
    case IRStructuralEvidenceKind::heuristic_function_seed: return "heuristic_function_seed";
    case IRStructuralEvidenceKind::direct_call_target: return "direct_call_target";
    case IRStructuralEvidenceKind::call_next_idiom: return "call_next_idiom";
    case IRStructuralEvidenceKind::direct_branch_target: return "direct_branch_target";
    case IRStructuralEvidenceKind::conditional_branch_target: return "conditional_branch_target";
    case IRStructuralEvidenceKind::sequential_fallthrough: return "sequential_fallthrough";
    case IRStructuralEvidenceKind::section_start: return "section_start";
    case IRStructuralEvidenceKind::section_discontinuity: return "section_discontinuity";
    case IRStructuralEvidenceKind::instruction_after_terminator: return "instruction_after_terminator";
    case IRStructuralEvidenceKind::return_encoding: return "return_encoding";
    case IRStructuralEvidenceKind::trap_encoding: return "trap_encoding";
    case IRStructuralEvidenceKind::halt_encoding: return "halt_encoding";
    case IRStructuralEvidenceKind::indirect_control_transfer: return "indirect_control_transfer";
    case IRStructuralEvidenceKind::unknown_control_transfer: return "unknown_control_transfer";
    case IRStructuralEvidenceKind::function_ownership_overlap: return "function_ownership_overlap";
    }
    return "invalid";
}

std::string_view to_string(IREvidenceStrength strength) noexcept
{
    switch (strength)
    {
    case IREvidenceStrength::architectural_encoding: return "architectural_encoding";
    case IREvidenceStrength::binary_metadata: return "binary_metadata";
    case IREvidenceStrength::decoded_reference: return "decoded_reference";
    case IREvidenceStrength::structural: return "structural";
    case IREvidenceStrength::heuristic: return "heuristic";
    case IREvidenceStrength::user_assertion: return "user_assertion";
    }
    return "invalid";
}

std::string_view to_string(IRCFGDiagnosticCode code) noexcept
{
    switch (code)
    {
    case IRCFGDiagnosticCode::seed_not_decoded: return "seed_not_decoded";
    case IRCFGDiagnosticCode::seed_inside_instruction: return "seed_inside_instruction";
    case IRCFGDiagnosticCode::branch_target_not_decoded: return "branch_target_not_decoded";
    case IRCFGDiagnosticCode::branch_target_inside_instruction: return "branch_target_inside_instruction";
    case IRCFGDiagnosticCode::indirect_control_transfer: return "indirect_control_transfer";
    case IRCFGDiagnosticCode::unknown_control_transfer: return "unknown_control_transfer";
    case IRCFGDiagnosticCode::code_region_discontinuity: return "code_region_discontinuity";
    case IRCFGDiagnosticCode::overlapping_function_ownership: return "overlapping_function_ownership";
    case IRCFGDiagnosticCode::unattributed_block: return "unattributed_block";
    case IRCFGDiagnosticCode::verifier_invariant_violation: return "verifier_invariant_violation";
    }
    return "invalid";
}

} // namespace e3fc::ir
