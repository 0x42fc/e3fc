#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "e3fc/ir/indirect_call_analysis.hpp"

namespace e3fc::ir
{

enum class IRMemoryImageByteOrder : std::uint8_t
{
    little_endian,
    big_endian,
};

enum class IRMemoryRelocationStatus : std::uint8_t
{
    resolved,
    unresolved_symbol,
    unsupported,
};

// Addresses in this model are image virtual addresses, never file offsets.
// `bytes` contains initialized bytes beginning at `virtual_address`. If
// `zero_fill_tail` is true, the remaining bytes up to `memory_size` are known
// to be zero; otherwise that tail is mapped but its contents are unknown.
struct IRMemoryImageRegion
{
    std::uint64_t virtual_address = 0;
    std::uint64_t memory_size = 0;
    std::vector<std::uint8_t> bytes;
    std::uint32_t address_space = 0;
    bool readable = true;
    bool zero_fill_tail = false;

    bool operator==(const IRMemoryImageRegion&) const = default;
};

// Relocations are normalized by the binary-format adapter. For a resolved
// entry, `resolved_value` is the final pointer value in the same image-virtual-
// address coordinate system used by function entries and memory regions.
// Format-specific relocation arithmetic is deliberately outside this pass.
struct IRMemoryRelocation
{
    std::uint64_t address = 0;
    std::uint32_t width_bits = 0;
    std::uint32_t address_space = 0;
    IRMemoryRelocationStatus status = IRMemoryRelocationStatus::unsupported;
    std::optional<std::uint64_t> resolved_value;
    std::string symbol_name;

    bool operator==(const IRMemoryRelocation&) const = default;
};

// A declared pointer table gives M14 a bounded set of legitimate pointer
// slots. Dynamic-index loads are scanned only when M9 supplies a finite range
// wholly contained in one of these declarations.
struct IRMemoryPointerTable
{
    std::uint64_t base_address = 0;
    std::uint64_t entry_count = 0;
    std::uint32_t entry_stride_bytes = 0;
    std::uint32_t entry_width_bits = 0;
    std::uint32_t address_space = 0;

    bool operator==(const IRMemoryPointerTable&) const = default;
};

struct IRMemoryImage
{
    IRMemoryImageByteOrder byte_order = IRMemoryImageByteOrder::little_endian;
    std::vector<IRMemoryImageRegion> regions;
    std::vector<IRMemoryRelocation> relocations;
    std::vector<IRMemoryPointerTable> pointer_tables;

    bool operator==(const IRMemoryImage&) const = default;
};

enum class IRMemoryPointerReadSource : std::uint8_t
{
    initialized_image_bytes,
    zero_filled_image_tail,
    resolved_relocation,
};

struct IRMemoryLoadEvidence
{
    IRCallGraphEdgeId call_edge;
    IRFunctionId function;
    IRValueId loaded_value;
    IROperationId load_operation;
    std::uint64_t slot_address = 0;
    std::uint64_t pointer_value = 0;
    IRMemoryPointerReadSource source = IRMemoryPointerReadSource::initialized_image_bytes;
    std::optional<std::size_t> relocation_index;
    std::optional<std::uint64_t> table_entry_index;

    bool operator==(const IRMemoryLoadEvidence&) const = default;
};

struct IRMemoryPointsToDiagnostic
{
    std::string message;
    std::optional<IRFunctionId> function;
    std::optional<IRCallGraphEdgeId> call_edge;
    std::optional<IROperationId> operation;
    std::optional<IRValueId> value;

    bool operator==(const IRMemoryPointsToDiagnostic&) const = default;
};

struct IRMemoryPointsToStatistics
{
    std::size_t indirect_call_sites = 0;
    std::size_t memory_loads_examined = 0;
    std::size_t memory_slots_resolved = 0;
    std::size_t relocation_slots_resolved = 0;
    std::size_t zero_fill_slots_resolved = 0;
    std::size_t pointer_table_entries_examined = 0;
    std::size_t candidate_functions = 0;
    std::size_t unique_targets = 0;
    std::size_t ambiguous_sites = 0;
    std::size_t sites_without_function_candidate = 0;
    std::size_t incomplete_sites = 0;
    std::size_t values_examined = 0;

    bool operator==(const IRMemoryPointsToStatistics&) const = default;
};

struct IRMemoryPointsToResult
{
    // M13-compatible call-site results, augmented with M14 memory evidence.
    // This is a new result; the caller's IR, discovery, SSA and M9 products
    // remain unchanged.
    IRIndirectCallResult indirect_calls;
    std::vector<IRMemoryLoadEvidence> memory_loads;
    std::vector<IRMemoryPointsToDiagnostic> diagnostics;
    IRMemoryPointsToStatistics statistics;

    bool operator==(const IRMemoryPointsToResult&) const = default;
};

struct IRMemoryPointsToOptions
{
    IRIndirectCallOptions indirect_call;
    std::uint32_t pointer_width_bits = 64;
    std::size_t maximum_region_count = 65'536;
    std::size_t maximum_image_bytes = 1'073'741'824;
    std::size_t maximum_relocation_count = 4'000'000;
    std::size_t maximum_pointer_table_count = 1'000'000;
    std::size_t maximum_total_table_entries = 4'000'000;
    std::size_t maximum_memory_reads_per_site = 100'000;
    std::size_t maximum_total_memory_reads = 2'000'000;
    std::size_t maximum_table_entries_per_load = 65'536;
    std::size_t maximum_address_expression_depth = 128;
};

struct IRMemoryPointsToVerificationReport
{
    std::vector<IRMemoryPointsToDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRMemoryPointsToAnalyzer
{
public:
    // Resolves memory-backed function pointers only from exact initialized
    // bytes, explicitly known zero-fill, or normalized resolved relocations.
    // Dynamic-index loads require a finite M9 range and a declared pointer
    // table. Unknown or partial memory evidence keeps a call site incomplete.
    [[nodiscard]] IRResult<IRMemoryPointsToResult> analyze(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRIndirectCallFunctionInput> functions,
        const IRMemoryImage& image,
        const IRMemoryPointsToOptions& options = {}) const;
};

class IRMemoryPointsToVerifier
{
public:
    // Recomputes M14 from the immutable inputs and rejects changed results.
    [[nodiscard]] IRMemoryPointsToVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRIndirectCallFunctionInput> functions,
        const IRMemoryImage& image,
        const IRMemoryPointsToResult& result,
        const IRMemoryPointsToOptions& options = {}) const;
};

[[nodiscard]] std::string_view to_string(IRMemoryImageByteOrder order) noexcept;
[[nodiscard]] std::string_view to_string(IRMemoryRelocationStatus status) noexcept;
[[nodiscard]] std::string_view to_string(IRMemoryPointerReadSource source) noexcept;

} // namespace e3fc::ir
