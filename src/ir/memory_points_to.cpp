#include "e3fc/ir/memory_points_to.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "e3fc/ir/ir_verifier.hpp"

namespace e3fc::ir
{
namespace
{

[[nodiscard]] IRError make_error(std::string message)
{
    return IRError{IRErrorCode::invalid_argument, std::move(message)};
}

struct FunctionInputView
{
    const IRSSAFunctionResult* ssa = nullptr;
    const IRDataFlowResult* dataflow = nullptr;
    std::vector<const IRMemoryReference*> load_references;
};

using InputMap = std::unordered_map<std::uint32_t, FunctionInputView>;

struct RelocationViewEntry
{
    const IRMemoryRelocation* relocation = nullptr;
    std::size_t source_index = 0U;
};

struct ImageView
{
    std::vector<const IRMemoryImageRegion*> regions;
    std::vector<RelocationViewEntry> relocations;
    std::vector<const IRMemoryPointerTable*> tables;
};

struct AddressInterval
{
    std::uint64_t minimum = 0;
    std::uint64_t maximum = 0;
};

struct IntegerInterval
{
    std::uint64_t minimum = 0;
    std::uint64_t maximum = 0;
};

struct PointerReadOutcome
{
    bool resolved = false;
    std::uint64_t value = 0;
    IRMemoryPointerReadSource source = IRMemoryPointerReadSource::initialized_image_bytes;
    std::optional<std::size_t> relocation_index;
    std::string reason;
};

struct TableMatch
{
    const IRMemoryPointerTable* table = nullptr;
    std::uint64_t first_index = 0;
    std::uint64_t last_index = 0;
};

struct TraceWorkItem
{
    IRValueId value;
    std::vector<IRIndirectCallEvidenceStep> path;
    std::size_t depth = 0;
};

[[nodiscard]] bool add_overflows(std::uint64_t left, std::uint64_t right) noexcept
{
    return left > std::numeric_limits<std::uint64_t>::max() - right;
}

[[nodiscard]] bool multiply_overflows(std::uint64_t left, std::uint64_t right) noexcept
{
    return right != 0U && left > std::numeric_limits<std::uint64_t>::max() / right;
}

[[nodiscard]] std::optional<std::uint64_t> literal_u64(
    const BitVectorLiteral& literal) noexcept
{
    if (literal.bit_width == 0U || literal.bit_width > 64U ||
        !literal.has_canonical_storage() || literal.words.empty())
        return std::nullopt;
    return literal.words.front();
}

[[nodiscard]] std::optional<std::uint64_t> constant_value(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value) noexcept
{
    const auto* record = module.find_value(value);
    if (record == nullptr) return std::nullopt;
    if (record->constant.has_value())
        return literal_u64(*record->constant);
    const auto* fact = dataflow.find_fact(value);
    if (fact == nullptr || fact->lattice != IRValueLatticeKind::constant ||
        !fact->constant.has_value())
        return std::nullopt;
    return literal_u64(*fact->constant);
}

[[nodiscard]] bool is_zero_constant(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value) noexcept
{
    const auto constant = constant_value(module, dataflow, value);
    return constant.has_value() && *constant == 0U;
}

[[nodiscard]] std::optional<IntegerInterval> integer_interval(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value) noexcept
{
    if (const auto constant = constant_value(module, dataflow, value);
        constant.has_value())
        return IntegerInterval{*constant, *constant};

    const auto* fact = dataflow.find_fact(value);
    if (fact == nullptr || !fact->unsigned_range.known ||
        fact->unsigned_range.minimum > fact->unsigned_range.maximum)
        return std::nullopt;
    return IntegerInterval{fact->unsigned_range.minimum, fact->unsigned_range.maximum};
}

[[nodiscard]] std::optional<AddressInterval> pointer_interval_impl(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value_id,
    std::size_t depth,
    std::uint32_t pointer_width_bits,
    std::unordered_set<std::uint32_t>& active)
{
    if (depth == 0U || !active.insert(value_id.value()).second) return std::nullopt;
    const auto finish = [&active, value_id](std::optional<AddressInterval> result)
    {
        active.erase(value_id.value());
        return result;
    };

    if (const auto constant = constant_value(module, dataflow, value_id);
        constant.has_value())
        return finish(AddressInterval{*constant, *constant});

    const auto* value = module.find_value(value_id);
    if (value == nullptr || !value->defining_operation.has_value())
        return finish(std::nullopt);
    const auto* operation = module.find_operation(*value->defining_operation);
    if (operation == nullptr) return finish(std::nullopt);

    if ((operation->opcode == IROpcode::copy || operation->opcode == IROpcode::bitcast ||
         operation->opcode == IROpcode::zero_extend) && operation->operands.size() == 1U)
    {
        return finish(pointer_interval_impl(module, dataflow, operation->operands.front(),
            depth - 1U, pointer_width_bits, active));
    }

    if (operation->opcode == IROpcode::add && operation->operands.size() == 2U)
    {
        for (std::size_t base_index = 0U; base_index < 2U; ++base_index)
        {
            const auto offset_index = 1U - base_index;
            auto base = pointer_interval_impl(module, dataflow,
                operation->operands[base_index], depth - 1U, pointer_width_bits, active);
            const auto offset = integer_interval(module, dataflow,
                operation->operands[offset_index]);
            if (!base.has_value() || !offset.has_value()) continue;
            const auto* result_type = module.find_type(value->type);
            if (result_type == nullptr || result_type->bit_width == 0U ||
                result_type->bit_width > pointer_width_bits)
                continue;
            const auto maximum_value = result_type->bit_width == 64U
                ? std::numeric_limits<std::uint64_t>::max()
                : (std::uint64_t{1} << result_type->bit_width) - 1U;
            if (add_overflows(base->minimum, offset->minimum) ||
                add_overflows(base->maximum, offset->maximum) ||
                base->maximum > maximum_value || offset->maximum > maximum_value - base->maximum)
                continue;
            base->minimum += offset->minimum;
            base->maximum += offset->maximum;
            if (base->minimum <= base->maximum) return finish(base);
        }
    }
    else if (operation->opcode == IROpcode::subtract && operation->operands.size() == 2U)
    {
        auto base = pointer_interval_impl(module, dataflow,
            operation->operands[0], depth - 1U, pointer_width_bits, active);
        const auto offset = integer_interval(module, dataflow, operation->operands[1]);
        const auto* result_type = module.find_type(value->type);
        if (base.has_value() && offset.has_value() && result_type != nullptr &&
            result_type->bit_width != 0U && result_type->bit_width <= pointer_width_bits)
        {
            const auto maximum_value = result_type->bit_width == 64U
                ? std::numeric_limits<std::uint64_t>::max()
                : (std::uint64_t{1} << result_type->bit_width) - 1U;
            if (base->maximum > maximum_value || offset->maximum > maximum_value ||
                base->minimum < offset->maximum)
                return finish(std::nullopt);
            base->minimum -= offset->maximum;
            base->maximum -= offset->minimum;
            if (base->minimum <= base->maximum) return finish(base);
        }
    }
    else if (operation->opcode == IROpcode::select && operation->operands.size() == 3U)
    {
        const auto yes = pointer_interval_impl(module, dataflow,
            operation->operands[1], depth - 1U, pointer_width_bits, active);
        const auto no = pointer_interval_impl(module, dataflow,
            operation->operands[2], depth - 1U, pointer_width_bits, active);
        if (yes.has_value() && no.has_value())
            return finish(AddressInterval{std::min(yes->minimum, no->minimum),
                std::max(yes->maximum, no->maximum)});
    }
    else if (operation->opcode == IROpcode::phi && !operation->operands.empty())
    {
        std::optional<AddressInterval> combined;
        for (const auto operand : operation->operands)
        {
            const auto incoming = pointer_interval_impl(module, dataflow, operand,
                depth - 1U, pointer_width_bits, active);
            if (!incoming.has_value()) return finish(std::nullopt);
            if (!combined.has_value()) combined = incoming;
            else
            {
                combined->minimum = std::min(combined->minimum, incoming->minimum);
                combined->maximum = std::max(combined->maximum, incoming->maximum);
            }
        }
        return finish(combined);
    }
    return finish(std::nullopt);
}

[[nodiscard]] std::optional<AddressInterval> pointer_interval(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value,
    std::size_t maximum_depth,
    std::uint32_t pointer_width_bits)
{
    std::unordered_set<std::uint32_t> active;
    return pointer_interval_impl(module, dataflow, value, maximum_depth,
        pointer_width_bits, active);
}

[[nodiscard]] const IRMemoryImageRegion* find_region(
    const ImageView& image,
    std::uint32_t address_space,
    std::uint64_t address,
    std::uint64_t size) noexcept
{
    if (add_overflows(address, size)) return nullptr;
    const auto key = std::pair{address_space, address};
    const auto it = std::upper_bound(image.regions.begin(), image.regions.end(), key,
        [](const auto& sought, const IRMemoryImageRegion* region)
        {
            return sought < std::pair{region->address_space, region->virtual_address};
        });
    if (it == image.regions.begin()) return nullptr;
    const auto* region = *std::prev(it);
    if (region->address_space != address_space || address < region->virtual_address ||
        add_overflows(region->virtual_address, region->memory_size))
        return nullptr;
    const auto region_end = region->virtual_address + region->memory_size;
    if (address + size > region_end) return nullptr;
    return region;
}

[[nodiscard]] std::optional<TableMatch> find_table(
    const ImageView& image,
    std::uint32_t address_space,
    const AddressInterval& interval,
    std::uint32_t pointer_width_bits) noexcept
{
    if (interval.maximum < interval.minimum) return std::nullopt;
    const auto key = std::pair{address_space, interval.minimum};
    const auto it = std::upper_bound(image.tables.begin(), image.tables.end(), key,
        [](const auto& sought, const IRMemoryPointerTable* table)
        {
            return sought < std::pair{table->address_space, table->base_address};
        });
    if (it == image.tables.begin()) return std::nullopt;
    const auto* table = *std::prev(it);
    if (table->address_space != address_space || table->entry_width_bits != pointer_width_bits)
        return std::nullopt;

    const auto pointer_bytes = static_cast<std::uint64_t>(pointer_width_bits / 8U);
    const auto extent = table->entry_count * static_cast<std::uint64_t>(table->entry_stride_bytes);
    const auto end = table->base_address + extent;
    if (interval.minimum < table->base_address || add_overflows(interval.maximum, pointer_bytes) ||
        interval.maximum + pointer_bytes > end)
        return std::nullopt;
    const auto first_delta = interval.minimum - table->base_address;
    const auto last_delta = interval.maximum - table->base_address;
    if (first_delta % table->entry_stride_bytes != 0U ||
        last_delta % table->entry_stride_bytes != 0U)
        return std::nullopt;
    const auto first_index = first_delta / table->entry_stride_bytes;
    const auto last_index = last_delta / table->entry_stride_bytes;
    if (last_index >= table->entry_count || first_index > last_index) return std::nullopt;
    return TableMatch{table, first_index, last_index};
}

[[nodiscard]] std::vector<std::size_t> overlapping_relocations(
    const ImageView& image,
    std::uint32_t address_space,
    std::uint64_t address,
    std::uint64_t size)
{
    std::vector<std::size_t> result;
    if (add_overflows(address, size)) return result;
    const auto end = address + size;
    const auto key = std::pair{address_space, address};
    auto it = std::lower_bound(image.relocations.begin(), image.relocations.end(), key,
        [](const RelocationViewEntry& entry, const auto& sought)
        {
            return std::pair{entry.relocation->address_space, entry.relocation->address} < sought;
        });
    if (it != image.relocations.begin())
    {
        auto previous = std::prev(it);
        const auto& relocation = *previous->relocation;
        if (relocation.address_space == address_space &&
            !add_overflows(relocation.address,
                static_cast<std::uint64_t>(relocation.width_bits / 8U)) &&
            relocation.address + static_cast<std::uint64_t>(relocation.width_bits / 8U) > address)
            result.push_back(previous->source_index);
    }
    for (; it != image.relocations.end() && it->relocation->address_space == address_space &&
           it->relocation->address < end; ++it)
    {
        const auto index = it->source_index;
        if (result.empty() || result.back() != index) result.push_back(index);
    }
    return result;
}

[[nodiscard]] PointerReadOutcome read_pointer(
    const IRMemoryImage& image_data,
    const ImageView& image,
    std::uint32_t address_space,
    std::uint64_t address,
    std::uint32_t pointer_width_bits)
{
    PointerReadOutcome outcome;
    const auto pointer_size = static_cast<std::uint64_t>(pointer_width_bits / 8U);
    const auto* region = find_region(image, address_space, address, pointer_size);
    if (region == nullptr)
    {
        outcome.reason = "The pointer slot is not fully contained in one mapped image region.";
        return outcome;
    }
    if (!region->readable)
    {
        outcome.reason = "The pointer slot is mapped but not readable in the supplied image.";
        return outcome;
    }

    const auto relocation_matches = overlapping_relocations(image, address_space, address, pointer_size);
    if (!relocation_matches.empty())
    {
        if (relocation_matches.size() != 1U)
        {
            outcome.reason = "The pointer slot overlaps multiple relocation fields.";
            return outcome;
        }
        const auto relocation_index = relocation_matches.front();
        const auto& relocation = image_data.relocations[relocation_index];
        if (relocation.address != address || relocation.width_bits != pointer_width_bits)
        {
            outcome.reason = "A relocation partially overlaps the pointer slot or has a different width.";
            return outcome;
        }
        if (relocation.status != IRMemoryRelocationStatus::resolved ||
            !relocation.resolved_value.has_value())
        {
            outcome.reason = relocation.status == IRMemoryRelocationStatus::unresolved_symbol
                ? "The pointer slot has an unresolved relocation" +
                    (relocation.symbol_name.empty() ? std::string{} : " for symbol '" + relocation.symbol_name + "'") + "."
                : "The pointer slot has a relocation expression that M14 does not support.";
            return outcome;
        }
        if (pointer_width_bits < 64U &&
            *relocation.resolved_value >= (std::uint64_t{1} << pointer_width_bits))
        {
            outcome.reason = "The normalized relocation value does not fit the pointer width.";
            return outcome;
        }
        outcome.resolved = true;
        outcome.value = *relocation.resolved_value;
        outcome.source = IRMemoryPointerReadSource::resolved_relocation;
        outcome.relocation_index = relocation_index;
        return outcome;
    }

    const auto offset = address - region->virtual_address;
    std::uint64_t value = 0U;
    bool used_zero_fill = false;
    for (std::uint64_t index = 0U; index < pointer_size; ++index)
    {
        const auto byte_offset = offset + index;
        std::uint8_t byte = 0U;
        if (byte_offset < static_cast<std::uint64_t>(region->bytes.size()))
        {
            byte = region->bytes[static_cast<std::size_t>(byte_offset)];
        }
        else if (region->zero_fill_tail)
        {
            used_zero_fill = true;
        }
        else
        {
            outcome.reason = "The pointer slot enters mapped memory whose initial contents are unavailable.";
            return outcome;
        }

        const auto shift = static_cast<unsigned int>(index * 8U);
        if (image_data.byte_order == IRMemoryImageByteOrder::little_endian)
            value |= static_cast<std::uint64_t>(byte) << shift;
        else
            value = (value << 8U) | static_cast<std::uint64_t>(byte);
    }
    outcome.resolved = true;
    outcome.value = value;
    outcome.source = used_zero_fill
        ? IRMemoryPointerReadSource::zero_filled_image_tail
        : IRMemoryPointerReadSource::initialized_image_bytes;
    return outcome;
}

[[nodiscard]] IRMemoryPointsToResult base_result_from_m13(const IRIndirectCallResult& source)
{
    IRMemoryPointsToResult result;
    result.indirect_calls = source;
    result.indirect_calls.uniquely_resolved_edges.clear();
    result.indirect_calls.diagnostics.clear();
    result.indirect_calls.statistics = {};
    for (auto& site : result.indirect_calls.call_sites)
    {
        site.candidates.clear();
        site.incomplete_reasons.clear();
        site.candidate_set_complete = false;
        site.resolution = IRIndirectCallResolution::incomplete;
        site.values_examined = 0U;
    }
    return result;
}

void add_incomplete_reason(IRIndirectCallSiteResult& site, std::string reason)
{
    if (std::find(site.incomplete_reasons.begin(), site.incomplete_reasons.end(), reason) ==
        site.incomplete_reasons.end())
        site.incomplete_reasons.push_back(std::move(reason));
}

[[nodiscard]] IRIndirectCallResolution classify_resolution(
    const IRIndirectCallSiteResult& site) noexcept
{
    if (site.candidates.size() > 1U) return IRIndirectCallResolution::ambiguous_targets;
    if (!site.candidate_set_complete) return IRIndirectCallResolution::incomplete;
    if (site.candidates.size() == 1U) return IRIndirectCallResolution::unique_target;
    return IRIndirectCallResolution::no_function_candidate;
}

void add_candidates_for_address(
    const IRFunctionDiscoveryResult& discovery,
    const std::unordered_map<std::uint64_t, std::vector<IRFunctionId>>& functions_by_address,
    IRValueId value,
    const std::optional<IROperationId>& operation,
    std::uint64_t address,
    const std::vector<IRIndirectCallEvidenceStep>& path,
    std::size_t maximum_candidates,
    std::map<std::uint32_t, IRFunctionPointerCandidate>& candidates,
    IRResult<void>& budget_status)
{
    const auto targets = functions_by_address.find(address);
    if (targets == functions_by_address.end()) return;
    for (const auto function : targets->second)
    {
        if (candidates.size() >= maximum_candidates && !candidates.contains(function.value()))
        {
            budget_status = std::unexpected(make_error("M14 candidate-function budget exceeded."));
            return;
        }
        const auto* record = discovery.find_function(function);
        if (record == nullptr) continue;
        auto evidence = path;
        evidence.push_back(IRIndirectCallEvidenceStep{
            IRIndirectCallEvidenceKind::function_entry_match, value, operation});
        IRFunctionPointerCandidate candidate{function, record->entry_address, std::move(evidence)};
        const auto existing = candidates.find(function.value());
        if (existing == candidates.end() ||
            candidate.evidence_path.size() < existing->second.evidence_path.size())
            candidates[function.value()] = std::move(candidate);
    }
}

[[nodiscard]] IRResult<void> validate_image(
    const IRMemoryImage& image,
    const IRMemoryPointsToOptions& options,
    ImageView& view)
{
    if (options.pointer_width_bits != 32U && options.pointer_width_bits != 64U)
        return std::unexpected(make_error("M14 supports 32-bit or 64-bit pointer values only."));
    if (image.byte_order != IRMemoryImageByteOrder::little_endian &&
        image.byte_order != IRMemoryImageByteOrder::big_endian)
        return std::unexpected(make_error("M14 memory image has an unsupported byte order."));
    if (options.maximum_address_expression_depth > 256U)
        return std::unexpected(make_error("M14 address-expression depth exceeds its hard safety ceiling."));
    if (options.maximum_region_count == 0U || options.maximum_image_bytes == 0U ||
        options.maximum_relocation_count == 0U || options.maximum_pointer_table_count == 0U ||
        options.maximum_total_table_entries == 0U || options.maximum_memory_reads_per_site == 0U ||
        options.maximum_total_memory_reads == 0U || options.maximum_table_entries_per_load == 0U ||
        options.maximum_address_expression_depth == 0U)
        return std::unexpected(make_error("M14 image and analysis budgets must be non-zero."));
    if (image.regions.size() > options.maximum_region_count ||
        image.relocations.size() > options.maximum_relocation_count ||
        image.pointer_tables.size() > options.maximum_pointer_table_count)
        return std::unexpected(make_error("M14 image region, relocation, or table budget exceeded."));

    std::size_t total_bytes = 0U;
    view.regions.reserve(image.regions.size());
    for (const auto& region : image.regions)
    {
        if (region.memory_size == 0U || region.bytes.size() > region.memory_size ||
            add_overflows(region.virtual_address, region.memory_size))
            return std::unexpected(make_error("M14 memory region has an invalid size or overflowing address range."));
        if (region.bytes.size() > options.maximum_image_bytes -
            std::min(total_bytes, options.maximum_image_bytes))
            return std::unexpected(make_error("M14 initialized image-byte budget exceeded."));
        total_bytes += region.bytes.size();
        view.regions.push_back(&region);
    }
    std::sort(view.regions.begin(), view.regions.end(),
        [](const IRMemoryImageRegion* left, const IRMemoryImageRegion* right)
        {
            return std::pair{left->address_space, left->virtual_address} <
                std::pair{right->address_space, right->virtual_address};
        });
    for (std::size_t index = 1U; index < view.regions.size(); ++index)
    {
        const auto& previous = *view.regions[index - 1U];
        const auto& current = *view.regions[index];
        if (previous.address_space == current.address_space &&
            previous.virtual_address + previous.memory_size > current.virtual_address)
            return std::unexpected(make_error("M14 memory regions overlap in the same address space."));
    }

    view.relocations.reserve(image.relocations.size());
    for (std::size_t source_index = 0U; source_index < image.relocations.size(); ++source_index)
    {
        const auto& relocation = image.relocations[source_index];
        if (relocation.width_bits != 8U && relocation.width_bits != 16U &&
            relocation.width_bits != 32U && relocation.width_bits != 64U)
            return std::unexpected(make_error("M14 relocation width must be 8, 16, 32, or 64 bits."));
        const auto size = static_cast<std::uint64_t>(relocation.width_bits / 8U);
        if (add_overflows(relocation.address, size) ||
            find_region(view, relocation.address_space, relocation.address, size) == nullptr)
            return std::unexpected(make_error("M14 relocation does not fit inside a mapped image region."));
        if (relocation.status != IRMemoryRelocationStatus::resolved &&
            relocation.status != IRMemoryRelocationStatus::unresolved_symbol &&
            relocation.status != IRMemoryRelocationStatus::unsupported)
            return std::unexpected(make_error("M14 relocation has an unsupported status value."));
        if (relocation.status == IRMemoryRelocationStatus::resolved)
        {
            if (!relocation.resolved_value.has_value() ||
                (relocation.width_bits < 64U &&
                    *relocation.resolved_value >= (std::uint64_t{1} << relocation.width_bits)))
                return std::unexpected(make_error("Resolved M14 relocation has a missing or out-of-width value."));
        }
        else if (relocation.resolved_value.has_value())
        {
            return std::unexpected(make_error("Unresolved/unsupported M14 relocation must not carry a resolved value."));
        }
        view.relocations.push_back(RelocationViewEntry{&relocation, source_index});
    }
    std::sort(view.relocations.begin(), view.relocations.end(),
        [](const RelocationViewEntry& left, const RelocationViewEntry& right)
        {
            return std::pair{left.relocation->address_space, left.relocation->address} <
                std::pair{right.relocation->address_space, right.relocation->address};
        });
    for (std::size_t index = 1U; index < view.relocations.size(); ++index)
    {
        const auto& previous = *view.relocations[index - 1U].relocation;
        const auto& current = *view.relocations[index].relocation;
        const auto previous_end = previous.address + static_cast<std::uint64_t>(previous.width_bits / 8U);
        if (previous.address_space == current.address_space && previous_end > current.address)
            return std::unexpected(make_error("M14 relocation fields overlap."));
    }

    std::size_t total_table_entries = 0U;
    view.tables.reserve(image.pointer_tables.size());
    for (const auto& table : image.pointer_tables)
    {
        if (table.entry_count == 0U || table.entry_stride_bytes == 0U ||
            table.entry_width_bits != options.pointer_width_bits ||
            table.entry_stride_bytes < options.pointer_width_bits / 8U ||
            multiply_overflows(table.entry_count, table.entry_stride_bytes))
            return std::unexpected(make_error("M14 pointer-table dimensions are invalid."));
        const auto extent = table.entry_count * static_cast<std::uint64_t>(table.entry_stride_bytes);
        if (add_overflows(table.base_address, extent) ||
            find_region(view, table.address_space, table.base_address, extent) == nullptr)
            return std::unexpected(make_error("M14 pointer table is not fully mapped in one image region."));
        if (table.entry_count > options.maximum_total_table_entries -
            std::min(total_table_entries, options.maximum_total_table_entries))
            return std::unexpected(make_error("M14 total pointer-table entry budget exceeded."));
        total_table_entries += static_cast<std::size_t>(table.entry_count);
        view.tables.push_back(&table);
    }
    std::sort(view.tables.begin(), view.tables.end(),
        [](const IRMemoryPointerTable* left, const IRMemoryPointerTable* right)
        {
            return std::pair{left->address_space, left->base_address} <
                std::pair{right->address_space, right->base_address};
        });
    for (std::size_t index = 1U; index < view.tables.size(); ++index)
    {
        const auto& previous = *view.tables[index - 1U];
        const auto& current = *view.tables[index];
        if (previous.address_space == current.address_space)
        {
            const auto previous_end = previous.base_address +
                previous.entry_count * static_cast<std::uint64_t>(previous.entry_stride_bytes);
            if (previous_end > current.base_address)
                return std::unexpected(make_error("M14 pointer-table declarations overlap."));
        }
    }
    return {};
}

[[nodiscard]] const IRMemoryReference* find_load_reference(
    const FunctionInputView& input,
    IROperationId operation,
    bool& ambiguous) noexcept
{
    ambiguous = false;
    const auto it = std::lower_bound(input.load_references.begin(), input.load_references.end(),
        operation.value(),
        [](const IRMemoryReference* reference, std::uint32_t sought)
        {
            return reference->operation.value() < sought;
        });
    if (it == input.load_references.end() || (*it)->operation != operation)
        return nullptr;
    const auto next = std::next(it);
    if (next != input.load_references.end() && (*next)->operation == operation)
    {
        ambiguous = true;
        return nullptr;
    }
    return *it;
}

[[nodiscard]] IRResult<void> analyze_call_site(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const ImageView& image_view,
    const IRMemoryImage& image_data,
    const std::unordered_map<std::uint64_t, std::vector<IRFunctionId>>& functions_by_address,
    const InputMap& input_map,
    const IRMemoryPointsToOptions& options,
    IRIndirectCallSiteResult& site,
    IRMemoryPointsToResult& result,
    std::size_t& total_value_visits,
    std::size_t& total_memory_reads)
{
    const auto caller_input = input_map.find(site.caller.value());
    if (caller_input == input_map.end())
    {
        add_incomplete_reason(site, "No verified SSA/data-flow input was supplied for the caller.");
        site.candidate_set_complete = false;
        site.resolution = classify_resolution(site);
        return {};
    }
    if (!site.target_value.has_value())
    {
        add_incomplete_reason(site, "The indirect call has no verified target operand.");
        site.candidate_set_complete = false;
        site.resolution = classify_resolution(site);
        return {};
    }

    const auto& dataflow = *caller_input->second.dataflow;
    std::vector<TraceWorkItem> pending;
    pending.push_back(TraceWorkItem{*site.target_value, {}, 0U});
    std::unordered_set<std::uint32_t> visited;
    std::map<std::uint32_t, IRFunctionPointerCandidate> candidates;
    std::size_t scheduled_values = 1U;
    std::size_t site_memory_reads = 0U;

    while (!pending.empty())
    {
        auto item = std::move(pending.back());
        pending.pop_back();
        if (!item.value.valid() || !visited.insert(item.value.value()).second) continue;
        ++site.values_examined;
        ++total_value_visits;
        if (site.values_examined > options.indirect_call.maximum_value_visits_per_site ||
            total_value_visits > options.indirect_call.maximum_total_value_visits)
            return std::unexpected(make_error("M14 indirect-call value-visit budget exceeded."));
        if (item.depth > options.indirect_call.maximum_trace_depth)
            return std::unexpected(make_error("M14 indirect-call trace-depth budget exceeded."));

        if (const auto address = constant_value(module, dataflow, item.value);
            address.has_value())
        {
            const auto* value = module.find_value(item.value);
            const auto kind = value != nullptr && value->constant.has_value()
                ? IRIndirectCallEvidenceKind::module_constant
                : IRIndirectCallEvidenceKind::dataflow_constant;
            item.path.push_back(IRIndirectCallEvidenceStep{kind, item.value, std::nullopt});
            IRResult<void> budget_status;
            add_candidates_for_address(discovery, functions_by_address, item.value,
                std::nullopt, *address, item.path,
                options.indirect_call.maximum_candidate_functions_per_site, candidates, budget_status);
            if (!budget_status) return std::unexpected(budget_status.error());
            continue;
        }

        const auto* value = module.find_value(item.value);
        if (value == nullptr || !value->defining_operation.has_value())
        {
            add_incomplete_reason(site,
                "A target-value path reaches an input/unknown value without a proven constant address.");
            continue;
        }
        const auto* definition = module.find_operation(*value->defining_operation);
        if (definition == nullptr)
        {
            add_incomplete_reason(site, "A target-value definition is missing from the IR module.");
            continue;
        }

        auto enqueue_operand = [&](std::size_t operand_index,
                                   IRIndirectCallEvidenceKind evidence_kind) -> bool
        {
            if (operand_index >= definition->operands.size()) return false;
            if (scheduled_values >= options.indirect_call.maximum_value_visits_per_site)
                return false;
            ++scheduled_values;
            auto path = item.path;
            path.push_back(IRIndirectCallEvidenceStep{evidence_kind, item.value, definition->id});
            pending.push_back(TraceWorkItem{definition->operands[operand_index],
                std::move(path), item.depth + 1U});
            return true;
        };

        switch (definition->opcode)
        {
        case IROpcode::copy:
            if (definition->operands.size() != 1U ||
                !enqueue_operand(0U, IRIndirectCallEvidenceKind::copy))
                add_incomplete_reason(site, "A copy definition has an unsupported operand shape or exceeds the trace budget.");
            break;
        case IROpcode::bitcast:
            if (definition->operands.size() != 1U ||
                !enqueue_operand(0U, IRIndirectCallEvidenceKind::bitcast))
                add_incomplete_reason(site, "A bitcast definition has an unsupported operand shape or exceeds the trace budget.");
            break;
        case IROpcode::zero_extend:
            if (definition->operands.size() != 1U ||
                !enqueue_operand(0U, IRIndirectCallEvidenceKind::zero_extend))
                add_incomplete_reason(site, "A zero-extension definition has an unsupported operand shape or exceeds the trace budget.");
            break;
        case IROpcode::phi:
            if (definition->operands.empty())
            {
                add_incomplete_reason(site, "A phi target definition has no incoming values.");
                break;
            }
            for (std::size_t index = definition->operands.size(); index > 0U; --index)
            {
                if (!enqueue_operand(index - 1U, IRIndirectCallEvidenceKind::phi_input))
                    add_incomplete_reason(site, "A phi target trace exceeded the scheduled-value budget.");
            }
            break;
        case IROpcode::select:
            if (definition->operands.size() != 3U)
            {
                add_incomplete_reason(site, "A select target definition does not have three operands.");
                break;
            }
            if (!enqueue_operand(2U, IRIndirectCallEvidenceKind::select_false_value) ||
                !enqueue_operand(1U, IRIndirectCallEvidenceKind::select_true_value))
                add_incomplete_reason(site, "A select target trace exceeded the scheduled-value budget.");
            break;
        case IROpcode::add:
            if (definition->operands.size() == 2U &&
                is_zero_constant(module, dataflow, definition->operands[0]))
            {
                if (!enqueue_operand(1U, IRIndirectCallEvidenceKind::zero_offset_add))
                    add_incomplete_reason(site, "A zero-offset addition exceeded the scheduled-value budget.");
            }
            else if (definition->operands.size() == 2U &&
                is_zero_constant(module, dataflow, definition->operands[1]))
            {
                if (!enqueue_operand(0U, IRIndirectCallEvidenceKind::zero_offset_add))
                    add_incomplete_reason(site, "A zero-offset addition exceeded the scheduled-value budget.");
            }
            else
            {
                add_incomplete_reason(site,
                    "A non-zero or unproven pointer addition prevents exact function-entry resolution.");
            }
            break;
        case IROpcode::subtract:
            if (definition->operands.size() == 2U &&
                is_zero_constant(module, dataflow, definition->operands[1]))
            {
                if (!enqueue_operand(0U, IRIndirectCallEvidenceKind::zero_offset_subtract))
                    add_incomplete_reason(site, "A zero-offset subtraction exceeded the scheduled-value budget.");
            }
            else
            {
                add_incomplete_reason(site,
                    "A non-zero or unproven pointer subtraction prevents exact function-entry resolution.");
            }
            break;
        case IROpcode::load:
        {
            ++result.statistics.memory_loads_examined;
            bool ambiguous_reference = false;
            const auto* reference = find_load_reference(caller_input->second,
                definition->id, ambiguous_reference);
            if (ambiguous_reference || reference == nullptr)
            {
                add_incomplete_reason(site,
                    "The pointer load has no unique verified M9 memory-reference record.");
                break;
            }
            if (!definition->result.has_value() || *definition->result != item.value ||
                definition->operands.size() != 2U || definition->operands[1] != reference->pointer)
            {
                add_incomplete_reason(site,
                    "The pointer load's result or address operands do not match its M9 memory reference.");
                break;
            }
            const auto* result_value = module.find_value(item.value);
            const auto* result_type = result_value != nullptr ? module.find_type(result_value->type) : nullptr;
            const auto* pointer_value = module.find_value(reference->pointer);
            const auto* pointer_type = pointer_value != nullptr
                ? module.find_type(pointer_value->type) : nullptr;
            if (result_type == nullptr || pointer_type == nullptr ||
                (result_type->kind != IRTypeKind::pointer && result_type->kind != IRTypeKind::bit_vector) ||
                pointer_type->kind != IRTypeKind::pointer ||
                result_type->bit_width != options.pointer_width_bits ||
                pointer_type->bit_width != options.pointer_width_bits ||
                reference->access_width_bits != options.pointer_width_bits)
            {
                add_incomplete_reason(site,
                    "The loaded target does not have the configured pointer width and access size.");
                break;
            }

            const auto derived_interval = pointer_interval(module, dataflow, reference->pointer,
                options.maximum_address_expression_depth, options.pointer_width_bits);
            std::optional<AddressInterval> interval = derived_interval;
            if (reference->absolute_address_known)
            {
                if (derived_interval.has_value() &&
                    (derived_interval->minimum != reference->absolute_address ||
                     derived_interval->maximum != reference->absolute_address))
                {
                    add_incomplete_reason(site,
                        "The M9 absolute address conflicts with the recomputed pointer-address expression.");
                    break;
                }
                interval = AddressInterval{reference->absolute_address, reference->absolute_address};
            }
            if (!interval.has_value())
            {
                add_incomplete_reason(site,
                    "The pointer load address is not constant and has no bounded declared-table range.");
                break;
            }

            const auto table_match = find_table(image_view, reference->address_space,
                *interval, options.pointer_width_bits);
            if (interval->minimum != interval->maximum && !table_match.has_value())
            {
                add_incomplete_reason(site,
                    "A dynamic pointer load is not bounded by one declared pointer table.");
                break;
            }
            if (table_match.has_value() &&
                table_match->last_index - table_match->first_index + 1U >
                    options.maximum_table_entries_per_load)
            {
                return std::unexpected(make_error("M14 per-load pointer-table entry budget exceeded."));
            }

            const auto first_address = table_match.has_value()
                ? table_match->table->base_address +
                    table_match->first_index * table_match->table->entry_stride_bytes
                : interval->minimum;
            const auto last_address = table_match.has_value()
                ? table_match->table->base_address +
                    table_match->last_index * table_match->table->entry_stride_bytes
                : interval->maximum;
            const auto stride = table_match.has_value()
                ? static_cast<std::uint64_t>(table_match->table->entry_stride_bytes)
                : static_cast<std::uint64_t>(options.pointer_width_bits / 8U);

            for (std::uint64_t slot_address = first_address;;)
            {
                ++site_memory_reads;
                ++total_memory_reads;
                if (site_memory_reads > options.maximum_memory_reads_per_site ||
                    total_memory_reads > options.maximum_total_memory_reads)
                    return std::unexpected(make_error("M14 memory-read budget exceeded."));
                if (table_match.has_value()) ++result.statistics.pointer_table_entries_examined;

                auto read = read_pointer(image_data, image_view, reference->address_space,
                    slot_address, options.pointer_width_bits);
                if (!read.resolved)
                {
                    add_incomplete_reason(site, read.reason);
                }
                else
                {
                    IRMemoryLoadEvidence load_evidence;
                    load_evidence.call_edge = site.call_edge;
                    load_evidence.function = site.caller;
                    load_evidence.loaded_value = item.value;
                    load_evidence.load_operation = definition->id;
                    load_evidence.slot_address = slot_address;
                    load_evidence.pointer_value = read.value;
                    load_evidence.source = read.source;
                    load_evidence.relocation_index = read.relocation_index;
                    if (table_match.has_value())
                        load_evidence.table_entry_index =
                            table_match->first_index +
                            (slot_address - first_address) / stride;
                    result.memory_loads.push_back(load_evidence);
                    ++result.statistics.memory_slots_resolved;
                    if (read.source == IRMemoryPointerReadSource::resolved_relocation)
                        ++result.statistics.relocation_slots_resolved;
                    else if (read.source == IRMemoryPointerReadSource::zero_filled_image_tail)
                        ++result.statistics.zero_fill_slots_resolved;

                    auto evidence_path = item.path;
                    evidence_path.push_back(IRIndirectCallEvidenceStep{
                        IRIndirectCallEvidenceKind::memory_load, item.value, definition->id});
                    if (table_match.has_value())
                        evidence_path.push_back(IRIndirectCallEvidenceStep{
                            IRIndirectCallEvidenceKind::memory_pointer_table_entry,
                            item.value, definition->id});
                    IRIndirectCallEvidenceKind source_kind = IRIndirectCallEvidenceKind::memory_image_bytes;
                    if (read.source == IRMemoryPointerReadSource::zero_filled_image_tail)
                        source_kind = IRIndirectCallEvidenceKind::memory_image_zero_fill;
                    else if (read.source == IRMemoryPointerReadSource::resolved_relocation)
                        source_kind = IRIndirectCallEvidenceKind::memory_relocation;
                    evidence_path.push_back(IRIndirectCallEvidenceStep{
                        source_kind, item.value, definition->id});
                    IRResult<void> budget_status;
                    add_candidates_for_address(discovery, functions_by_address, item.value,
                        definition->id, read.value, evidence_path,
                        options.indirect_call.maximum_candidate_functions_per_site,
                        candidates, budget_status);
                    if (!budget_status) return std::unexpected(budget_status.error());
                }

                if (slot_address == last_address) break;
                if (add_overflows(slot_address, stride))
                    return std::unexpected(make_error("M14 table-slot address overflow."));
                slot_address += stride;
            }
            break;
        }
        default:
            add_incomplete_reason(site,
                "The target depends on an operation not modeled by M14.");
            break;
        }
    }

    for (auto& [function_id, candidate] : candidates)
    {
        static_cast<void>(function_id);
        site.candidates.push_back(std::move(candidate));
    }
    site.candidate_set_complete = site.incomplete_reasons.empty();
    site.resolution = classify_resolution(site);
    return {};
}

[[nodiscard]] IRResult<IRMemoryPointsToResult> compute_result(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const std::span<const IRIndirectCallFunctionInput> functions,
    const IRMemoryImage& image_data,
    const ImageView& image_view,
    const IRMemoryPointsToOptions& options,
    const IRIndirectCallResult& m13_result)
{
    IRMemoryPointsToResult result = base_result_from_m13(m13_result);
    std::unordered_map<std::uint32_t, FunctionInputView> input_map;
    for (const auto& input : functions)
    {
        FunctionInputView view;
        view.ssa = input.ssa;
        view.dataflow = input.dataflow;
        for (const auto& reference : input.dataflow->memory_references)
        {
            if (reference.kind == IRMemoryReferenceKind::load)
                view.load_references.push_back(&reference);
        }
        std::sort(view.load_references.begin(), view.load_references.end(),
            [](const IRMemoryReference* left, const IRMemoryReference* right)
            {
                return left->operation.value() < right->operation.value();
            });
        input_map.emplace(input.ssa->function.value(), std::move(view));
    }

    std::unordered_map<std::uint64_t, std::vector<IRFunctionId>> functions_by_address;
    for (const auto& function : discovery.functions)
    {
        if (function.entry_status == IRFunctionEntryStatus::resolved &&
            function.entry_block.has_value())
            functions_by_address[function.entry_address].push_back(function.id);
    }
    for (auto& [address, targets] : functions_by_address)
    {
        static_cast<void>(address);
        std::sort(targets.begin(), targets.end(),
            [](IRFunctionId left, IRFunctionId right)
            {
                return left.value() < right.value();
            });
    }

    std::size_t total_value_visits = 0U;
    std::size_t total_memory_reads = 0U;
    for (auto& site : result.indirect_calls.call_sites)
    {
        ++result.statistics.indirect_call_sites;
        auto analyzed = analyze_call_site(module, discovery, image_view, image_data,
            functions_by_address, input_map, options, site, result,
            total_value_visits, total_memory_reads);
        if (!analyzed) return std::unexpected(analyzed.error());
        result.statistics.values_examined += site.values_examined;
        result.statistics.candidate_functions += site.candidates.size();
        result.indirect_calls.statistics.indirect_call_sites += 1U;
        result.indirect_calls.statistics.values_examined += site.values_examined;
        result.indirect_calls.statistics.candidate_functions += site.candidates.size();
        for (const auto& reason : site.incomplete_reasons)
        {
            result.diagnostics.push_back(IRMemoryPointsToDiagnostic{
                reason, site.caller, site.call_edge, site.call_operation, site.target_value});
            result.indirect_calls.diagnostics.push_back(IRIndirectCallDiagnostic{
                reason, site.caller, site.call_edge, site.call_operation, site.target_value});
        }
        switch (site.resolution)
        {
        case IRIndirectCallResolution::unique_target:
            ++result.statistics.unique_targets;
            ++result.indirect_calls.statistics.unique_targets;
            if (site.candidates.size() == 1U)
                result.indirect_calls.uniquely_resolved_edges.emplace_back(
                    site.call_edge, site.candidates.front().function);
            break;
        case IRIndirectCallResolution::ambiguous_targets:
            ++result.statistics.ambiguous_sites;
            ++result.indirect_calls.statistics.ambiguous_sites;
            break;
        case IRIndirectCallResolution::no_function_candidate:
            ++result.statistics.sites_without_function_candidate;
            ++result.indirect_calls.statistics.sites_without_function_candidate;
            result.indirect_calls.diagnostics.push_back(IRIndirectCallDiagnostic{
                "The complete target set contains no resolved discovered function entry.",
                site.caller, site.call_edge, site.call_operation, site.target_value});
            break;
        case IRIndirectCallResolution::incomplete:
            ++result.statistics.incomplete_sites;
            ++result.indirect_calls.statistics.incomplete_sites;
            break;
        }
    }
    return result;
}

} // namespace

bool IRMemoryPointsToVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRResult<IRMemoryPointsToResult> IRMemoryPointsToAnalyzer::analyze(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRIndirectCallFunctionInput> functions,
    const IRMemoryImage& image,
    const IRMemoryPointsToOptions& options) const
{
    ImageView image_view;
    auto image_validation = validate_image(image, options, image_view);
    if (!image_validation) return std::unexpected(image_validation.error());

    // M13 validation verifies discovery, SSA, M9 data-flow, call-site linkage,
    // and the shared operation/value budgets before M14 consumes the inputs.
    const IRIndirectCallAnalyzer m13_analyzer;
    auto m13_result = m13_analyzer.analyze(module, discovery, functions, options.indirect_call);
    if (!m13_result) return std::unexpected(m13_result.error());
    return compute_result(module, discovery, functions, image, image_view, options, *m13_result);
}

IRMemoryPointsToVerificationReport IRMemoryPointsToVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRIndirectCallFunctionInput> functions,
    const IRMemoryImage& image,
    const IRMemoryPointsToResult& result,
    const IRMemoryPointsToOptions& options) const
{
    IRMemoryPointsToVerificationReport report;
    const IRMemoryPointsToAnalyzer analyzer;
    auto expected = analyzer.analyze(module, discovery, functions, image, options);
    if (!expected)
    {
        report.diagnostics.push_back(IRMemoryPointsToDiagnostic{
            "M14 input re-analysis failed: " + expected.error().message,
            std::nullopt, std::nullopt, std::nullopt, std::nullopt});
        return report;
    }
    if (*expected != result)
        report.diagnostics.push_back(IRMemoryPointsToDiagnostic{
            "M14 result differs from recomputed call targets, memory evidence, or statistics.",
            std::nullopt, std::nullopt, std::nullopt, std::nullopt});
    return report;
}

std::string_view to_string(IRMemoryImageByteOrder order) noexcept
{
    switch (order)
    {
    case IRMemoryImageByteOrder::little_endian: return "little_endian";
    case IRMemoryImageByteOrder::big_endian: return "big_endian";
    }
    return "unknown";
}

std::string_view to_string(IRMemoryRelocationStatus status) noexcept
{
    switch (status)
    {
    case IRMemoryRelocationStatus::resolved: return "resolved";
    case IRMemoryRelocationStatus::unresolved_symbol: return "unresolved_symbol";
    case IRMemoryRelocationStatus::unsupported: return "unsupported";
    }
    return "unknown";
}

std::string_view to_string(IRMemoryPointerReadSource source) noexcept
{
    switch (source)
    {
    case IRMemoryPointerReadSource::initialized_image_bytes: return "initialized_image_bytes";
    case IRMemoryPointerReadSource::zero_filled_image_tail: return "zero_filled_image_tail";
    case IRMemoryPointerReadSource::resolved_relocation: return "resolved_relocation";
    }
    return "unknown";
}

} // namespace e3fc::ir
