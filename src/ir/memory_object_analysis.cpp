#include "e3fc/ir/memory_object_analysis.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "e3fc/ir/ir_verifier.hpp"

namespace e3fc::ir
{
namespace
{

using FunctionInputMap = std::unordered_map<std::uint32_t, const IRMemoryObjectFunctionInput*>;
using OperationLocationMap = std::unordered_map<std::uint32_t, std::pair<IRBasicBlockId, std::size_t>>;
using AllocationObjectMap = std::unordered_map<std::uint32_t, IRMemoryObjectId>;

struct PointerOrigin
{
    IRMemoryObjectId object;
    std::int64_t offset = 0;

    bool operator==(const PointerOrigin&) const = default;
};

struct PointerOriginTrace
{
    std::map<std::uint32_t, PointerOrigin> origins;
    bool complete = true;
    bool has_non_heap_origin = false;
};

struct FunctionContext
{
    const IRMemoryObjectFunctionInput* input = nullptr;
    OperationLocationMap locations;
    std::unordered_map<std::uint32_t, std::vector<IRMemoryObjectId>> stack_objects_by_operation;
    AllocationObjectMap heap_objects_by_result;
    std::vector<std::pair<IROperationId, IRMemoryObjectId>> allocation_sites;
    std::vector<std::pair<IROperationId, IRMemoryObjectId>> deallocation_sites;
};

struct AnalysisContext
{
    const IRModule& module;
    const IRFunctionDiscoveryResult& discovery;
    const IRMemoryImage& image;
    std::span<const IRGlobalMemoryObjectSeed> global_seeds;
    std::span<const IRHeapAllocationSiteModel> allocation_models;
    std::span<const IRHeapDeallocationSiteModel> deallocation_models;
    const IRMemoryObjectAnalysisOptions& options;
    IRMemoryObjectAnalysisResult& result;
    FunctionInputMap inputs;
    std::unordered_map<std::uint32_t, FunctionContext> function_contexts;
    std::size_t total_pointer_origin_visits = 0U;
};

[[nodiscard]] IRError make_error(std::string message)
{
    return IRError{IRErrorCode::invalid_argument, std::move(message)};
}

void add_diagnostic(
    IRMemoryObjectAnalysisResult& result,
    std::string message,
    std::optional<IRFunctionId> function = std::nullopt,
    std::optional<IROperationId> operation = std::nullopt,
    std::optional<IRValueId> value = std::nullopt,
    std::optional<IRMemoryObjectId> object = std::nullopt)
{
    const auto found = std::find_if(result.diagnostics.begin(), result.diagnostics.end(),
        [&](const IRMemoryObjectDiagnostic& item)
        {
            return item.message == message && item.function == function && item.operation == operation &&
                item.value == value && item.object == object;
        });
    if (found == result.diagnostics.end())
        result.diagnostics.push_back(IRMemoryObjectDiagnostic{
            std::move(message), function, operation, value, object});
}

[[nodiscard]] std::optional<std::uint64_t> literal_u64(const BitVectorLiteral& literal) noexcept
{
    if (literal.bit_width == 0U || literal.bit_width > 64U ||
        !literal.has_canonical_storage() || literal.words.empty())
        return std::nullopt;
    return literal.words.front();
}

[[nodiscard]] std::optional<std::uint64_t> constant_u64(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value) noexcept
{
    const auto* record = module.find_value(value);
    if (record == nullptr) return std::nullopt;
    if (record->constant.has_value()) return literal_u64(*record->constant);
    const auto* fact = dataflow.find_fact(value);
    if (fact == nullptr || fact->lattice != IRValueLatticeKind::constant || !fact->constant.has_value())
        return std::nullopt;
    return literal_u64(*fact->constant);
}

[[nodiscard]] std::optional<std::int64_t> constant_s64(
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value) noexcept
{
    const auto* record = module.find_value(value);
    const BitVectorLiteral* literal = record != nullptr && record->constant.has_value()
        ? &*record->constant : nullptr;
    if (literal == nullptr)
    {
        const auto* fact = dataflow.find_fact(value);
        if (fact != nullptr && fact->lattice == IRValueLatticeKind::constant && fact->constant.has_value())
            literal = &*fact->constant;
    }
    if (literal == nullptr || literal->bit_width == 0U || literal->bit_width > 64U ||
        !literal->has_canonical_storage() || literal->words.empty())
        return std::nullopt;
    const auto bits = literal->words.front();
    if (literal->bit_width == 64U) return static_cast<std::int64_t>(bits);
    const auto sign = std::uint64_t{1} << (literal->bit_width - 1U);
    if ((bits & sign) == 0U) return static_cast<std::int64_t>(bits);
    const auto mask = (std::uint64_t{1} << literal->bit_width) - 1U;
    const auto extended = bits | ~mask;
    return static_cast<std::int64_t>(extended);
}

[[nodiscard]] bool add_signed(std::int64_t left, std::int64_t right, std::int64_t& output) noexcept
{
    if ((right > 0 && left > std::numeric_limits<std::int64_t>::max() - right) ||
        (right < 0 && left < std::numeric_limits<std::int64_t>::min() - right))
        return false;
    output = left + right;
    return true;
}

[[nodiscard]] bool add_unsigned(
    std::uint64_t left, std::uint64_t right, std::uint64_t& output) noexcept
{
    if (left > std::numeric_limits<std::uint64_t>::max() - right) return false;
    output = left + right;
    return true;
}

[[nodiscard]] std::optional<std::uint64_t> access_size_bytes(std::uint32_t width_bits) noexcept
{
    if (width_bits == 0U) return std::nullopt;
    return (static_cast<std::uint64_t>(width_bits) + 7U) / 8U;
}

[[nodiscard]] std::string format_signed_offset(std::int64_t offset)
{
    std::ostringstream stream;
    stream << "stack_storage@entry-rsp";
    if (offset < 0)
    {
        const auto magnitude = static_cast<std::uint64_t>(-(offset + 1)) + 1U;
        stream << "-0x" << std::hex << magnitude;
    }
    else if (offset > 0)
    {
        stream << "+0x" << std::hex << static_cast<std::uint64_t>(offset);
    }
    return stream.str();
}

[[nodiscard]] bool range_contains(
    std::uint64_t base,
    std::uint64_t size,
    std::uint64_t address,
    std::uint64_t access_size) noexcept
{
    std::uint64_t object_end = 0U;
    std::uint64_t access_end = 0U;
    if (!add_unsigned(base, size, object_end) || !add_unsigned(address, access_size, access_end))
        return false;
    return address >= base && access_end <= object_end;
}

[[nodiscard]] bool ranges_overlap(
    std::uint64_t left_base,
    std::uint64_t left_size,
    std::uint64_t right_base,
    std::uint64_t right_size) noexcept
{
    std::uint64_t left_end = 0U;
    std::uint64_t right_end = 0U;
    if (!add_unsigned(left_base, left_size, left_end) ||
        !add_unsigned(right_base, right_size, right_end))
        return true;
    return left_base < right_end && right_base < left_end;
}

[[nodiscard]] bool mapped_global_seed(
    const IRMemoryImage& image,
    const IRGlobalMemoryObjectSeed& seed) noexcept
{
    if (seed.size_bytes == 0U) return false;
    for (const auto& region : image.regions)
    {
        if (region.address_space != seed.address_space) continue;
        if (range_contains(region.virtual_address, region.memory_size,
                seed.virtual_address, seed.size_bytes))
            return true;
    }
    return false;
}

[[nodiscard]] bool block_dominates(
    const IRSSAFunctionResult& ssa,
    IRBasicBlockId dominator,
    IRBasicBlockId block) noexcept
{
    const auto* target = ssa.find_block(block);
    if (target == nullptr) return false;
    return std::find(target->dominators.begin(), target->dominators.end(), dominator) !=
        target->dominators.end();
}

[[nodiscard]] bool operation_precedes_or_dominates(
    const FunctionContext& context,
    IROperationId first,
    IROperationId second) noexcept
{
    const auto first_location = context.locations.find(first.value());
    const auto second_location = context.locations.find(second.value());
    if (first_location == context.locations.end() || second_location == context.locations.end()) return false;
    if (first_location->second.first == second_location->second.first)
        return first_location->second.second < second_location->second.second;
    return block_dominates(*context.input->ssa, first_location->second.first, second_location->second.first);
}

[[nodiscard]] bool block_has_normal_return(
    const IRModule& module,
    const IRSSABasicBlock& block)
{
    return std::any_of(block.operations.begin(), block.operations.end(),
        [&module](IROperationId id)
        {
            const auto* operation = module.find_operation(id);
            return operation != nullptr && operation->opcode == IROpcode::return_from_function;
        });
}

[[nodiscard]] bool release_dominates_all_normal_returns(
    const IRModule& module,
    const FunctionContext& context,
    IROperationId release)
{
    const auto release_location = context.locations.find(release.value());
    if (release_location == context.locations.end()) return false;
    bool found_return = false;
    for (const auto& block : context.input->ssa->blocks)
    {
        if (!block_has_normal_return(module, block)) continue;
        found_return = true;
        if (block.id == release_location->second.first)
        {
            if (release_location->second.second < block.phi_operations.size()) return false;
            const auto operation_index = release_location->second.second - block.phi_operations.size();
            bool release_before_return = false;
            for (std::size_t index = operation_index + 1U;
                index < block.operations.size(); ++index)
            {
                const auto* operation = module.find_operation(block.operations[index]);
                if (operation != nullptr && operation->opcode == IROpcode::return_from_function)
                {
                    release_before_return = true;
                    break;
                }
            }
            if (!release_before_return) return false;
        }
        else if (!block_dominates(*context.input->ssa, release_location->second.first, block.id))
        {
            return false;
        }
    }
    return found_return;
}

[[nodiscard]] bool is_pointer_or_integer_type(const IRModule& module, IRValueId value) noexcept
{
    const auto* record = module.find_value(value);
    const auto* type = record != nullptr ? module.find_type(record->type) : nullptr;
    return type != nullptr && (type->kind == IRTypeKind::pointer || type->kind == IRTypeKind::bit_vector);
}

[[nodiscard]] const IRType* value_type(const IRModule& module, IRValueId value) noexcept
{
    const auto* record = module.find_value(value);
    return record != nullptr ? module.find_type(record->type) : nullptr;
}

[[nodiscard]] bool pointer_preserving_cast(
    const IRModule& module,
    IROpcode opcode,
    IRValueId source,
    IRValueId destination) noexcept
{
    const auto* source_type = value_type(module, source);
    const auto* destination_type = value_type(module, destination);
    if (source_type == nullptr || destination_type == nullptr ||
        (source_type->kind != IRTypeKind::pointer && source_type->kind != IRTypeKind::bit_vector) ||
        (destination_type->kind != IRTypeKind::pointer && destination_type->kind != IRTypeKind::bit_vector) ||
        source_type->bit_width == 0U || destination_type->bit_width == 0U ||
        source_type->bit_width > 64U || destination_type->bit_width > 64U)
        return false;
    if (opcode == IROpcode::zero_extend)
        return destination_type->bit_width >= source_type->bit_width;
    return destination_type->bit_width == source_type->bit_width;
}

[[nodiscard]] PointerOriginTrace trace_pointer_origin(
    AnalysisContext& context,
    const IRModule& module,
    const IRDataFlowResult& dataflow,
    IRValueId value_id,
    const AllocationObjectMap& allocation_objects,
    std::unordered_set<std::uint32_t>& active,
    std::size_t depth,
    std::size_t& site_visits)
{
    PointerOriginTrace result;
    ++site_visits;
    ++context.total_pointer_origin_visits;
    ++context.result.statistics.pointer_origin_values_examined;
    if (site_visits > context.options.maximum_pointer_origin_visits_per_value ||
        context.total_pointer_origin_visits > context.options.maximum_total_pointer_origin_visits ||
        depth > context.options.maximum_pointer_trace_depth)
    {
        result.complete = false;
        return result;
    }

    const auto allocation = allocation_objects.find(value_id.value());
    if (allocation != allocation_objects.end())
    {
        result.origins.emplace(allocation->second.value(), PointerOrigin{allocation->second, 0});
        return result;
    }

    const auto* value = module.find_value(value_id);
    if (value == nullptr)
    {
        result.complete = false;
        return result;
    }
    if (value->constant.has_value() ||
        (dataflow.find_fact(value_id) != nullptr &&
         dataflow.find_fact(value_id)->lattice == IRValueLatticeKind::constant))
    {
        // A constant address may refer to global/image storage. It is a known
        // non-heap path; global associations are handled separately. Keeping
        // this distinction prevents a heap/global phi from looking complete.
        result.has_non_heap_origin = true;
        return result;
    }
    if (!value->defining_operation.has_value())
    {
        result.complete = false;
        return result;
    }

    if (!active.insert(value_id.value()).second)
    {
        result.complete = false;
        return result;
    }
    const auto finish = [&active, value_id](PointerOriginTrace trace)
    {
        active.erase(value_id.value());
        return trace;
    };

    const auto* operation = module.find_operation(*value->defining_operation);
    if (operation == nullptr)
    {
        result.complete = false;
        return finish(std::move(result));
    }

    const auto merge = [&result](PointerOriginTrace incoming)
    {
        result.complete = result.complete && incoming.complete;
        result.has_non_heap_origin = result.has_non_heap_origin || incoming.has_non_heap_origin;
        for (const auto& [key, origin] : incoming.origins)
        {
            const auto existing = result.origins.find(key);
            if (existing == result.origins.end()) result.origins.emplace(key, origin);
            else if (existing->second.offset != origin.offset) result.complete = false;
        }
    };

    if ((operation->opcode == IROpcode::copy || operation->opcode == IROpcode::bitcast ||
         operation->opcode == IROpcode::zero_extend) && operation->operands.size() == 1U)
    {
        if (!pointer_preserving_cast(module, operation->opcode,
                operation->operands.front(), value_id))
        {
            result.complete = false;
            return finish(std::move(result));
        }
        auto nested = trace_pointer_origin(context, module, dataflow, operation->operands.front(),
            allocation_objects, active, depth + 1U, site_visits);
        return finish(std::move(nested));
    }

    if ((operation->opcode == IROpcode::add || operation->opcode == IROpcode::subtract) &&
        operation->operands.size() == 2U)
    {
        std::optional<std::int64_t> offset = constant_s64(module, dataflow, operation->operands[1U]);
        IRValueId base = operation->operands[0U];
        if (!offset.has_value() && operation->opcode == IROpcode::add)
        {
            offset = constant_s64(module, dataflow, operation->operands[0U]);
            base = operation->operands[1U];
        }
        const auto* base_type = value_type(module, base);
        const auto* result_type = value_type(module, value_id);
        if (!offset.has_value() || (operation->opcode == IROpcode::subtract && base != operation->operands[0U]) ||
            base_type == nullptr || result_type == nullptr ||
            (base_type->kind != IRTypeKind::pointer && base_type->kind != IRTypeKind::bit_vector) ||
            (result_type->kind != IRTypeKind::pointer && result_type->kind != IRTypeKind::bit_vector) ||
            base_type->bit_width == 0U || base_type->bit_width != result_type->bit_width ||
            base_type->bit_width > 64U)
        {
            result.complete = false;
            return finish(std::move(result));
        }
        if (operation->opcode == IROpcode::subtract)
        {
            if (*offset == std::numeric_limits<std::int64_t>::min())
            {
                result.complete = false;
                return finish(std::move(result));
            }
            *offset = -*offset;
        }
        auto nested = trace_pointer_origin(context, module, dataflow, base,
            allocation_objects, active, depth + 1U, site_visits);
        for (auto& [key, origin] : nested.origins)
        {
            (void)key;
            std::int64_t combined = 0;
            if (!add_signed(origin.offset, *offset, combined)) nested.complete = false;
            else origin.offset = combined;
        }
        return finish(std::move(nested));
    }

    if (operation->opcode == IROpcode::select && operation->operands.size() == 3U)
    {
        const auto condition = constant_u64(module, dataflow, operation->operands[0U]);
        if (condition.has_value())
        {
            auto nested = trace_pointer_origin(context, module, dataflow,
                operation->operands[*condition != 0U ? 1U : 2U], allocation_objects,
                active, depth + 1U, site_visits);
            return finish(std::move(nested));
        }
        merge(trace_pointer_origin(context, module, dataflow, operation->operands[1U],
            allocation_objects, active, depth + 1U, site_visits));
        merge(trace_pointer_origin(context, module, dataflow, operation->operands[2U],
            allocation_objects, active, depth + 1U, site_visits));
        return finish(std::move(result));
    }

    if (operation->opcode == IROpcode::phi)
    {
        const auto* attributes = std::get_if<IRPhiAttributes>(&operation->attributes);
        if (attributes == nullptr || attributes->predecessor_block_ids.size() != operation->operands.size())
        {
            result.complete = false;
            return finish(std::move(result));
        }
        const auto* input = context.inputs.find(dataflow.function.value()) != context.inputs.end()
            ? context.inputs.at(dataflow.function.value()) : nullptr;
        (void)input;
        const auto function_context = context.function_contexts.find(dataflow.function.value());
        if (function_context == context.function_contexts.end())
        {
            result.complete = false;
            return finish(std::move(result));
        }
        const auto location = function_context->second.locations.find(value->defining_operation->value());
        if (location == function_context->second.locations.end())
        {
            result.complete = false;
            return finish(std::move(result));
        }
        std::size_t executable_inputs = 0U;
        for (std::size_t index = 0U; index < operation->operands.size(); ++index)
        {
            const auto predecessor = attributes->predecessor_block_ids[index];
            bool executable = predecessor == 0U;
            if (predecessor != 0U)
            {
                for (const auto edge_id : dataflow.executable_edges)
                {
                    const auto* edge = context.discovery.control_flow_graph.find_edge(edge_id);
                    if (edge != nullptr && edge->source.value() == predecessor &&
                        edge->destination == location->second.first)
                    {
                        executable = true;
                        break;
                    }
                }
            }
            if (!executable) continue;
            ++executable_inputs;
            merge(trace_pointer_origin(context, module, dataflow, operation->operands[index],
                allocation_objects, active, depth + 1U, site_visits));
        }
        if (executable_inputs == 0U) result.complete = false;
        return finish(std::move(result));
    }

    result.complete = false;
    return finish(std::move(result));
}

[[nodiscard]] bool operation_belongs_to_function(
    const FunctionContext& context,
    IROperationId operation) noexcept
{
    return context.locations.contains(operation.value());
}

[[nodiscard]] std::optional<IRMemoryObjectAccessKind> access_kind(IRMemoryReferenceKind kind) noexcept
{
    switch (kind)
    {
    case IRMemoryReferenceKind::load: return IRMemoryObjectAccessKind::read;
    case IRMemoryReferenceKind::store: return IRMemoryObjectAccessKind::write;
    case IRMemoryReferenceKind::conditional_store: return IRMemoryObjectAccessKind::conditional_write;
    case IRMemoryReferenceKind::atomic_read_modify_write:
        return IRMemoryObjectAccessKind::atomic_read_modify_write;
    }
    return std::nullopt;
}

void add_unique_operation(std::vector<IROperationId>& operations, IROperationId operation)
{
    if (std::find(operations.begin(), operations.end(), operation) == operations.end())
        operations.push_back(operation);
}

void add_object_evidence(
    IRMemoryObject& object,
    IRMemoryObjectEvidenceKind kind,
    std::optional<IRFunctionId> function,
    std::optional<IROperationId> operation,
    std::optional<IRValueId> value,
    std::string explanation)
{
    object.evidence.push_back(IRMemoryObjectEvidence{
        kind, function, operation, value, std::move(explanation)});
}

[[nodiscard]] IRMemoryObjectId append_object(
    IRMemoryObjectAnalysisResult& result,
    IRMemoryObject object,
    std::size_t maximum_objects)
{
    if (result.objects.size() >= maximum_objects) return {};
    object.id = IRMemoryObjectId(static_cast<std::uint32_t>(result.objects.size() + 1U));
    const auto id = object.id;
    result.objects.push_back(std::move(object));
    return id;
}

[[nodiscard]] bool is_local_stack_candidate(IRStackSlotRegion region) noexcept
{
    return region == IRStackSlotRegion::sysv_red_zone_candidate ||
        region == IRStackSlotRegion::local_frame_candidate ||
        region == IRStackSlotRegion::negative_stack_access_candidate;
}

[[nodiscard]] bool validate_image(
    const IRMemoryImage& image,
    const IRMemoryObjectAnalysisOptions& options,
    std::string& error)
{
    if (image.byte_order != IRMemoryImageByteOrder::little_endian &&
        image.byte_order != IRMemoryImageByteOrder::big_endian)
    {
        error = "M16 memory image has an unsupported byte order.";
        return false;
    }
    if (image.regions.size() > options.maximum_image_region_count)
    {
        error = "M16 memory-image region-count budget exceeded.";
        return false;
    }
    std::size_t initialized_bytes = 0U;
    std::vector<const IRMemoryImageRegion*> ordered_regions;
    ordered_regions.reserve(image.regions.size());
    for (const auto& region : image.regions)
    {
        if (region.memory_size == 0U || region.bytes.size() > region.memory_size)
        {
            error = "M16 memory-image region has an invalid mapped or initialized size.";
            return false;
        }
        std::uint64_t end = 0U;
        if (!add_unsigned(region.virtual_address, region.memory_size, end))
        {
            error = "M16 memory-image region address range overflows.";
            return false;
        }
        if (region.bytes.size() > options.maximum_image_initialized_bytes -
            std::min(initialized_bytes, options.maximum_image_initialized_bytes))
        {
            error = "M16 initialized image-byte budget exceeded.";
            return false;
        }
        initialized_bytes += region.bytes.size();
        ordered_regions.push_back(&region);
    }
    std::sort(ordered_regions.begin(), ordered_regions.end(),
        [](const IRMemoryImageRegion* left, const IRMemoryImageRegion* right)
        {
            return std::pair{left->address_space, left->virtual_address} <
                std::pair{right->address_space, right->virtual_address};
        });
    for (std::size_t index = 1U; index < ordered_regions.size(); ++index)
    {
        const auto& previous = *ordered_regions[index - 1U];
        const auto& current = *ordered_regions[index];
        std::uint64_t previous_end = 0U;
        if (!add_unsigned(previous.virtual_address, previous.memory_size, previous_end) ||
            (previous.address_space == current.address_space && previous_end > current.virtual_address))
        {
            error = "M16 memory regions overlap in the same address space or have an invalid range.";
            return false;
        }
    }
    return true;
}

[[nodiscard]] bool validate_inputs(
    AnalysisContext& context,
    std::string& error)
{
    const auto& options = context.options;
    if (options.maximum_function_count == 0U || options.maximum_object_count == 0U ||
        options.maximum_global_seed_count == 0U || options.maximum_allocation_model_count == 0U ||
        options.maximum_deallocation_model_count == 0U || options.maximum_memory_reference_count == 0U ||
        options.maximum_image_region_count == 0U || options.maximum_image_initialized_bytes == 0U ||
        options.maximum_pointer_origin_visits_per_value == 0U ||
        options.maximum_total_pointer_origin_visits == 0U || options.maximum_pointer_trace_depth == 0U ||
        options.maximum_accesses_per_object == 0U)
    {
        error = "M16 analysis budgets must be non-zero.";
        return false;
    }
    if (context.discovery.functions.size() > options.maximum_function_count ||
        context.global_seeds.size() > options.maximum_global_seed_count ||
        context.allocation_models.size() > options.maximum_allocation_model_count ||
        context.deallocation_models.size() > options.maximum_deallocation_model_count)
    {
        error = "M16 function, global-object, or allocation-model budget exceeded.";
        return false;
    }
    if (!IRCFGVerifier{}.verify(context.module, context.discovery).succeeded())
    {
        error = "M16 requires a verified function-discovery/control-flow result.";
        return false;
    }
    if (!validate_image(context.image, options, error)) return false;

    for (const auto& function : context.discovery.functions)
    {
        const auto found = context.inputs.find(function.id.value());
        if (found == context.inputs.end()) continue;
        const auto* input = found->second;
        if (input == nullptr || input->ssa == nullptr || input->dataflow == nullptr ||
            input->abi_recovery == nullptr || input->stack_frame == nullptr)
        {
            error = "Each supplied M16 function requires SSA, data-flow, ABI, and stack-frame results.";
            return false;
        }
        if (input->ssa->function != function.id || input->dataflow->function != function.id ||
            input->abi_recovery->function != function.id || input->stack_frame->function != function.id)
        {
            error = "M16 function-analysis inputs do not belong to the same discovered function.";
            return false;
        }
        if (!IRSSAVerifier{}.verify(context.module, *input->ssa).succeeded() ||
            !IRDataFlowVerifier{}.verify(context.module, context.discovery, *input->ssa, *input->dataflow).succeeded() ||
            !IRABIRecoveryVerifier{}.verify(context.module, context.discovery, *input->ssa,
                *input->dataflow, *input->abi_recovery).succeeded() ||
            !IRStackFrameVerifier{}.verify(context.module, context.discovery, *input->ssa,
                *input->dataflow, *input->abi_recovery, *input->stack_frame).succeeded())
        {
            error = "M16 requires independently verified SSA, M9 data-flow, M10 ABI, and M11 stack-frame inputs.";
            return false;
        }
        OperationLocationMap locations;
        for (const auto& block : input->ssa->blocks)
        {
            std::size_t position = 0U;
            for (const auto operation : block.phi_operations)
                locations.emplace(operation.value(), std::make_pair(block.id, position++));
            for (const auto operation : block.operations)
                locations.emplace(operation.value(), std::make_pair(block.id, position++));
        }
        FunctionContext function_context;
        function_context.input = input;
        function_context.locations = std::move(locations);
        context.function_contexts.emplace(function.id.value(), std::move(function_context));
        ++context.result.statistics.functions_examined;
    }

    for (const auto& [function_id, input] : context.inputs)
    {
        (void)input;
        if (context.function_contexts.find(function_id) == context.function_contexts.end())
        {
            error = "M16 received analysis input for a function absent from the discovery result.";
            return false;
        }
    }

    std::set<std::pair<std::uint64_t, std::uint32_t>> global_keys;
    for (const auto& seed : context.global_seeds)
    {
        std::uint64_t end = 0U;
        if (seed.size_bytes == 0U || !add_unsigned(seed.virtual_address, seed.size_bytes, end) ||
            !mapped_global_seed(context.image, seed))
        {
            error = "M16 global object seed is empty, overflows, or is not backed by one mapped image region.";
            return false;
        }
        if (!global_keys.emplace(seed.virtual_address, seed.address_space).second)
        {
            error = "M16 global object seeds contain a duplicate base address/address-space pair.";
            return false;
        }
    }

    std::set<std::pair<std::uint32_t, std::uint32_t>> allocation_operations;
    for (const auto& model : context.allocation_models)
    {
        const auto function = context.function_contexts.find(model.function.value());
        if (function == context.function_contexts.end() ||
            !operation_belongs_to_function(function->second, model.call_operation) ||
            !allocation_operations.emplace(model.function.value(), model.call_operation.value()).second)
        {
            error = "M16 allocation model references a missing function/operation or duplicates a call site.";
            return false;
        }
        const auto* operation = context.module.find_operation(model.call_operation);
        if (operation == nullptr || operation->opcode != IROpcode::call || !operation->result.has_value())
        {
            error = "M16 allocation model must identify a call operation with a pointer result.";
            return false;
        }
        const auto* result_value = context.module.find_value(*operation->result);
        const auto* result_type = result_value != nullptr ? context.module.find_type(result_value->type) : nullptr;
        if (result_type == nullptr || result_type->kind != IRTypeKind::pointer)
        {
            error = "M16 allocation model result must have an explicit pointer IR type.";
            return false;
        }
        if (model.size_operand_index.has_value() &&
            (*model.size_operand_index == 0U || *model.size_operand_index >= operation->operands.size()))
        {
            error = "M16 allocation size operand index is outside the call arguments.";
            return false;
        }
        if (model.size_operand_index.has_value() && model.fixed_size_bytes.has_value())
        {
            error = "M16 allocation model cannot specify both a dynamic size operand and a fixed size.";
            return false;
        }
    }

    std::set<std::pair<std::uint32_t, std::uint32_t>> deallocation_operations;
    for (const auto& model : context.deallocation_models)
    {
        const auto function = context.function_contexts.find(model.function.value());
        if (function == context.function_contexts.end() ||
            !operation_belongs_to_function(function->second, model.call_operation) ||
            !deallocation_operations.emplace(model.function.value(), model.call_operation.value()).second)
        {
            error = "M16 deallocation model references a missing function/operation or duplicates a call site.";
            return false;
        }
        const auto* operation = context.module.find_operation(model.call_operation);
        if (operation == nullptr || operation->opcode != IROpcode::call ||
            model.pointer_operand_index == 0U || model.pointer_operand_index >= operation->operands.size() ||
            !is_pointer_or_integer_type(context.module, operation->operands[model.pointer_operand_index]))
        {
            error = "M16 deallocation model must identify a pointer argument of a call operation.";
            return false;
        }
    }
    return true;
}

void add_access(
    AnalysisContext& context,
    IRMemoryObjectId object_id,
    const IRMemoryReference& reference,
    IRFunctionId function,
    IRMemoryObjectAccessKind kind,
    std::optional<std::int64_t> offset,
    bool complete,
    std::optional<std::uint64_t> size,
    const std::string& explanation)
{
    auto* object = const_cast<IRMemoryObject*>(context.result.find_object(object_id));
    if (object == nullptr) return;
    if (object->access_operations.size() >= context.options.maximum_accesses_per_object)
    {
        add_diagnostic(context.result, "M16 per-object access budget exceeded; further associations were omitted.",
            function, reference.operation, reference.pointer, object_id);
        return;
    }
    add_unique_operation(object->access_operations, reference.operation);
    object->evidence.push_back(IRMemoryObjectEvidence{
        IRMemoryObjectEvidenceKind::memory_reference, function, reference.operation,
        reference.pointer, explanation});
    auto existing = std::find_if(context.result.accesses.begin(), context.result.accesses.end(),
        [&](const IRMemoryObjectAccess& access) { return access.operation == reference.operation; });
    if (existing == context.result.accesses.end())
    {
        context.result.accesses.push_back(IRMemoryObjectAccess{
            reference.operation, function, kind, {object_id}, offset, size, complete, explanation});
    }
    else
    {
        if (std::find(existing->candidate_objects.begin(), existing->candidate_objects.end(), object_id) ==
            existing->candidate_objects.end())
            existing->candidate_objects.push_back(object_id);
        existing->association_complete = existing->association_complete && complete;
        if (existing->offset_from_object_base != offset) existing->offset_from_object_base.reset();
        if (existing->explanation != explanation) existing->explanation = "Multiple object candidates overlap this memory access.";
    }
}

[[nodiscard]] bool verify_memory_reference_count(
    const AnalysisContext& context,
    std::size_t& count,
    std::string& error)
{
    count = 0U;
    for (const auto& function : context.function_contexts)
    {
        const auto* input = function.second.input;
        if (input == nullptr || input->dataflow == nullptr) continue;
        if (input->dataflow->memory_references.size() >
            context.options.maximum_memory_reference_count - std::min(
                count, context.options.maximum_memory_reference_count))
        {
            error = "M16 memory-reference budget exceeded.";
            return false;
        }
        count += input->dataflow->memory_references.size();
    }
    return true;
}

[[nodiscard]] IRResult<IRMemoryObjectAnalysisResult> analyze_impl(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRMemoryObjectFunctionInput> functions,
    const IRMemoryImage& image,
    std::span<const IRGlobalMemoryObjectSeed> global_objects,
    std::span<const IRHeapAllocationSiteModel> allocation_models,
    std::span<const IRHeapDeallocationSiteModel> deallocation_models,
    const IRMemoryObjectAnalysisOptions& options)
{
    IRMemoryObjectAnalysisResult result;
    AnalysisContext context{module, discovery, image, global_objects, allocation_models,
        deallocation_models, options, result, {}, {}, 0U};
    for (const auto& function : functions)
    {
        if (function.ssa == nullptr) return std::unexpected(make_error("M16 received a null SSA input."));
        if (!context.inputs.emplace(function.ssa->function.value(), &function).second)
            return std::unexpected(make_error("M16 function inputs contain duplicate function IDs."));
    }
    std::string error;
    if (!validate_inputs(context, error)) return std::unexpected(make_error(std::move(error)));

    std::size_t memory_reference_count = 0U;
    if (!verify_memory_reference_count(context, memory_reference_count, error))
        return std::unexpected(make_error(std::move(error)));
    context.result.statistics.memory_references_examined = memory_reference_count;

    // Stack slots are emitted as storage candidates, never as recovered
    // source variables. ABI-owned areas and return-address slots are excluded.
    for (auto& [function_id, function_context] : context.function_contexts)
    {
        const auto function = IRFunctionId(function_id);
        const auto& frame = *function_context.input->stack_frame;
        for (const auto& slot : frame.slots)
        {
            if (!is_local_stack_candidate(slot.region) || slot.maximum_observed_access_size_bytes == 0U)
                continue;
            IRMemoryObject object;
            object.kind = IRMemoryObjectKind::stack_storage_candidate;
            object.function = function;
            object.label = format_signed_offset(slot.offset_from_entry_rsp);
            object.stack_offset_from_entry_rsp = slot.offset_from_entry_rsp;
            object.size_bytes = slot.maximum_observed_access_size_bytes;
            object.size_is_exact = false;
            object.boundary_is_exact = false;
            object.address_space = 0U;
            object.lifetime = IRMemoryObjectLifetimeKind::function_activation;
            object.escape = IRMemoryObjectEscapeKind::no_escape_observed;
            add_object_evidence(object, IRMemoryObjectEvidenceKind::stack_frame_slot,
                function, std::nullopt, std::nullopt,
                "M11 stack access slot; extent is the maximum observed access, not a proven object boundary.");
            const auto id = append_object(result, std::move(object), options.maximum_object_count);
            if (!id.valid()) return std::unexpected(make_error("M16 object-count budget exceeded."));
            ++result.statistics.stack_storage_candidates;
            for (const auto operation : slot.operations)
                function_context.stack_objects_by_operation[operation.value()].push_back(id);
        }

        if (frame.has_dynamic_stack_pointer_adjustment)
        {
            IRMemoryObject object;
            object.kind = IRMemoryObjectKind::dynamic_stack_region_candidate;
            object.function = function;
            object.label = "dynamic_stack_region";
            object.size_is_exact = false;
            object.boundary_is_exact = false;
            object.lifetime = IRMemoryObjectLifetimeKind::function_activation;
            object.escape = IRMemoryObjectEscapeKind::analysis_incomplete;
            add_object_evidence(object, IRMemoryObjectEvidenceKind::dynamic_stack_adjustment,
                function, std::nullopt, std::nullopt,
                "M11 observed a dynamic stack-pointer adjustment; its size and object boundaries are unknown.");
            const auto dynamic_id = append_object(result, std::move(object), options.maximum_object_count);
            if (!dynamic_id.valid())
                return std::unexpected(make_error("M16 object-count budget exceeded."));
            for (const auto operation : frame.unresolved_stack_memory_operations)
                function_context.stack_objects_by_operation[operation.value()].push_back(dynamic_id);
            ++result.statistics.dynamic_stack_candidates;
        }
    }

    // Explicit global object seeds are accepted only when fully backed by one
    // mapped image region. A PT_LOAD-like region is not itself an object.
    for (const auto& seed : global_objects)
    {
        IRMemoryObject object;
        object.kind = IRMemoryObjectKind::global_object;
        object.label = seed.name.empty() ? "global_object" : seed.name;
        object.image_virtual_address = seed.virtual_address;
        object.size_bytes = seed.size_bytes;
        object.address_space = seed.address_space;
        object.size_is_exact = seed.extent_is_exact;
        object.boundary_is_exact = seed.extent_is_exact;
        object.lifetime = IRMemoryObjectLifetimeKind::module_lifetime;
        object.escape = IRMemoryObjectEscapeKind::no_escape_observed;
        add_object_evidence(object, IRMemoryObjectEvidenceKind::explicit_global_seed,
            std::nullopt, std::nullopt, std::nullopt,
            seed.extent_is_exact
                ? "Explicit global-object extent supplied by authoritative metadata."
                : "Explicit global storage candidate; supplied extent is not authoritative.");
        if (!append_object(result, std::move(object), options.maximum_object_count).valid())
            return std::unexpected(make_error("M16 object-count budget exceeded."));
        ++result.statistics.global_objects;
    }

    // Heap objects require explicit allocator models tied to exact call sites.
    for (const auto& model : allocation_models)
    {
        auto& function_context = context.function_contexts.at(model.function.value());
        const auto* operation = module.find_operation(model.call_operation);
        if (operation == nullptr || !operation->result.has_value())
            return std::unexpected(make_error("M16 allocation model lost its call result after validation."));
        std::optional<std::uint64_t> size = model.fixed_size_bytes;
        if (!size.has_value() && model.size_operand_index.has_value())
            size = constant_u64(module, *function_context.input->dataflow,
                operation->operands[*model.size_operand_index]);
        IRMemoryObject object;
        object.kind = IRMemoryObjectKind::heap_allocation;
        object.function = model.function;
        object.label = model.model_name.empty() ? "heap_allocation" : model.model_name;
        object.creation_operation = model.call_operation;
        object.base_pointer = *operation->result;
        object.size_bytes = size;
        object.size_is_exact = size.has_value();
        object.boundary_is_exact = size.has_value();
        object.lifetime = IRMemoryObjectLifetimeKind::allocation_without_observed_release;
        object.escape = IRMemoryObjectEscapeKind::no_escape_observed;
        add_object_evidence(object, IRMemoryObjectEvidenceKind::allocation_call_model,
            model.function, model.call_operation, *operation->result,
            "Allocation semantics supplied by an explicit call-site model.");
        if (size.has_value())
            add_object_evidence(object, IRMemoryObjectEvidenceKind::constant_allocation_size,
                model.function, model.call_operation, *operation->result,
                "Allocation extent is a fixed model value or a constant M9 size argument.");
        else if (model.size_operand_index.has_value())
            add_diagnostic(result, "Allocation size argument is not a known constant; heap extent remains unknown.",
                model.function, model.call_operation, operation->operands[*model.size_operand_index]);
        const auto id = append_object(result, std::move(object), options.maximum_object_count);
        if (!id.valid()) return std::unexpected(make_error("M16 object-count budget exceeded."));
        function_context.heap_objects_by_result.emplace(operation->result->value(), id);
        function_context.allocation_sites.emplace_back(model.call_operation, id);
        ++result.statistics.heap_allocations;
    }

    // Mark overlapping stack candidates. The overlap is retained as ambiguity;
    // it is not resolved by arbitrarily preferring one start offset.
    for (auto& [function_id, function_context] : context.function_contexts)
    {
        (void)function_id;
        std::vector<IRMemoryObjectId> stack_ids;
        for (const auto& object : result.objects)
            if (object.kind == IRMemoryObjectKind::stack_storage_candidate &&
                object.function.has_value() && object.function == function_context.input->ssa->function)
                stack_ids.push_back(object.id);
        for (std::size_t left = 0U; left < stack_ids.size(); ++left)
        {
            auto& first = result.objects[stack_ids[left].value() - 1U];
            if (!first.stack_offset_from_entry_rsp.has_value() || !first.size_bytes.has_value()) continue;
            for (std::size_t right = left + 1U; right < stack_ids.size(); ++right)
            {
                auto& second = result.objects[stack_ids[right].value() - 1U];
                if (!second.stack_offset_from_entry_rsp.has_value() || !second.size_bytes.has_value()) continue;
                const auto first_start = *first.stack_offset_from_entry_rsp;
                const auto second_start = *second.stack_offset_from_entry_rsp;
                std::int64_t first_end = 0;
                std::int64_t second_end = 0;
                if (*first.size_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
                    *second.size_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
                    !add_signed(first_start, static_cast<std::int64_t>(*first.size_bytes), first_end) ||
                    !add_signed(second_start, static_cast<std::int64_t>(*second.size_bytes), second_end))
                {
                    first.may_overlap_another_candidate = true;
                    second.may_overlap_another_candidate = true;
                    continue;
                }
                if (first_start < second_end && second_start < first_end)
                {
                    first.may_overlap_another_candidate = true;
                    second.may_overlap_another_candidate = true;
                }
            }
        }
    }

    // Match global memory accesses only to explicit objects. Unknown address
    // ranges and partially overlapping object candidates remain incomplete.
    for (const auto& [function_id, function_context] : context.function_contexts)
    {
        const auto function = IRFunctionId(function_id);
        const auto& dataflow = *function_context.input->dataflow;
        for (const auto& reference : dataflow.memory_references)
        {
            const auto kind = access_kind(reference.kind);
            if (!kind.has_value()) continue;
            const auto size = access_size_bytes(reference.access_width_bits);
            bool associated = false;
            if (const auto stack = function_context.stack_objects_by_operation.find(reference.operation.value());
                stack != function_context.stack_objects_by_operation.end())
            {
                for (const auto object_id : stack->second)
                {
                    add_access(context, object_id, reference, function, *kind, std::int64_t{0},
                        true, size, "Matched to the M11 stack slot containing this memory operation.");
                    associated = true;
                }
            }

            std::vector<std::pair<IRMemoryObjectId, std::optional<std::int64_t>>> global_matches;
            bool global_partial_overlap = false;
            if (reference.absolute_address_known && size.has_value())
            {
                for (const auto& object : result.objects)
                {
                    if (object.kind != IRMemoryObjectKind::global_object ||
                        !object.image_virtual_address.has_value() || !object.size_bytes.has_value() ||
                        object.address_space != reference.address_space)
                        continue;
                    if (range_contains(*object.image_virtual_address, *object.size_bytes,
                            reference.absolute_address, *size))
                    {
                        const auto delta = reference.absolute_address - *object.image_virtual_address;
                        if (delta <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
                            global_matches.emplace_back(object.id, static_cast<std::int64_t>(delta));
                    }
                    else if (ranges_overlap(*object.image_virtual_address, *object.size_bytes,
                        reference.absolute_address, *size))
                    {
                        global_partial_overlap = true;
                        global_matches.emplace_back(object.id, std::nullopt);
                    }
                }
            }
            for (const auto& [object_id, offset] : global_matches)
            {
                const auto& matched_object = result.objects[object_id.value() - 1U];
                const bool complete = !global_partial_overlap && global_matches.size() == 1U &&
                    matched_object.boundary_is_exact;
                add_access(context, object_id, reference, function, *kind, offset,
                    complete, size, complete
                        ? "Access is fully contained in one explicit global-object seed."
                        : "Global-object ranges overlap or the access only partially intersects the seed.");
                associated = true;
            }
            if (global_matches.size() > 1U || global_partial_overlap)
            {
                ++result.statistics.ambiguous_accesses;
                add_diagnostic(result, "Memory access overlaps multiple or partial global-object candidates.",
                    function, reference.operation, reference.pointer);
            }

            std::size_t origin_visits = 0U;
            std::unordered_set<std::uint32_t> active;
            auto origins = trace_pointer_origin(context, module, dataflow, reference.pointer,
                function_context.heap_objects_by_result, active, 0U, origin_visits);
            if (!origins.origins.empty())
            {
                for (const auto& [key, origin] : origins.origins)
                {
                    (void)key;
                    const auto& object = result.objects[origin.object.value() - 1U];
                    bool in_bounds = true;
                    if (object.size_is_exact && object.size_bytes.has_value() && size.has_value())
                    {
                        if (origin.offset < 0) in_bounds = false;
                        else
                        {
                            const auto offset = static_cast<std::uint64_t>(origin.offset);
                            in_bounds = offset <= *object.size_bytes && *size <= *object.size_bytes - offset;
                        }
                    }
                    add_access(context, origin.object, reference, function, *kind,
                        origin.offset, origins.complete && !origins.has_non_heap_origin && in_bounds, size,
                        in_bounds
                            ? "Pointer expression is derived from an explicitly modeled heap allocation result."
                            : "Pointer-derived access may exceed the exact modeled allocation extent.");
                    if (!in_bounds)
                        add_diagnostic(result, "Heap-derived memory access is outside the exact allocation extent.",
                            function, reference.operation, reference.pointer, origin.object);
                }
                associated = true;
                if (!origins.complete || origins.has_non_heap_origin)
                {
                    ++result.statistics.ambiguous_accesses;
                    add_diagnostic(result, "Heap pointer origin has unresolved, cyclic, or non-heap alternative paths.",
                        function, reference.operation, reference.pointer);
                }
            }
            if (!associated)
            {
                ++result.statistics.unknown_accesses;
                if (!origins.complete || !reference.absolute_address_known)
                    add_diagnostic(result, "Memory access could not be assigned to a bounded stack, global, or modeled heap object.",
                        function, reference.operation, reference.pointer);
            }
        }
    }

    // Match explicitly modeled release calls to allocation-result origins.
    for (const auto& model : deallocation_models)
    {
        auto& function_context = context.function_contexts.at(model.function.value());
        const auto* operation = module.find_operation(model.call_operation);
        if (operation == nullptr) continue;
        const auto pointer = operation->operands[model.pointer_operand_index];
        std::size_t visits = 0U;
        std::unordered_set<std::uint32_t> active;
        auto origins = trace_pointer_origin(context, module, *function_context.input->dataflow,
            pointer, function_context.heap_objects_by_result, active, 0U, visits);
        if (!origins.complete || origins.has_non_heap_origin || origins.origins.size() != 1U)
        {
            add_diagnostic(result, "Deallocation pointer does not resolve to exactly one modeled allocation.",
                model.function, model.call_operation, pointer);
            continue;
        }
        const auto& origin = origins.origins.begin()->second;
        if (origin.offset != 0)
        {
            add_diagnostic(result, "Deallocation model receives an interior pointer; no object release was inferred.",
                model.function, model.call_operation, pointer, origin.object);
            continue;
        }
        const auto allocation = std::find_if(function_context.allocation_sites.begin(),
            function_context.allocation_sites.end(),
            [&](const auto& item) { return item.second == origin.object; });
        if (allocation == function_context.allocation_sites.end() ||
            !operation_precedes_or_dominates(function_context, allocation->first, model.call_operation))
        {
            add_diagnostic(result, "Modeled deallocation is not dominated by its allocation site.",
                model.function, model.call_operation, pointer, origin.object);
            continue;
        }
        auto& object = result.objects[origin.object.value() - 1U];
        add_unique_operation(object.deallocation_operations, model.call_operation);
        add_object_evidence(object, IRMemoryObjectEvidenceKind::deallocation_call_model,
            model.function, model.call_operation, pointer,
            model.model_name.empty() ? "Explicit deallocation call-site model matched the allocation result."
                : "Explicit deallocation model matched: " + model.model_name);
        function_context.deallocation_sites.emplace_back(model.call_operation, origin.object);
        ++result.statistics.deallocation_sites_matched;
    }

    // Escape analysis is deliberately conservative. An allocation-derived
    // pointer passed to an unmodeled call, stored through memory, or returned
    // is considered escaped; absence of such evidence is not a proof of no escape.
    for (auto& [function_id, function_context] : context.function_contexts)
    {
        const auto function = IRFunctionId(function_id);
        std::unordered_set<std::uint32_t> modeled_release_operations;
        for (const auto& model : deallocation_models)
            if (model.function == function) modeled_release_operations.insert(model.call_operation.value());
        for (const auto& block : function_context.input->ssa->blocks)
        {
            for (const auto operation_id : block.operations)
            {
                const auto* operation = module.find_operation(operation_id);
                if (operation == nullptr || (operation->opcode == IROpcode::call &&
                    modeled_release_operations.contains(operation_id.value())))
                    continue;
                std::vector<std::pair<IRValueId, IRMemoryObjectEscapeKind>> escaped_values;
                if (operation->opcode == IROpcode::return_from_function && !operation->operands.empty())
                    escaped_values.emplace_back(operation->operands.front(), IRMemoryObjectEscapeKind::returned_from_function);
                else if (operation->opcode == IROpcode::call)
                {
                    for (std::size_t index = 1U; index < operation->operands.size(); ++index)
                        escaped_values.emplace_back(operation->operands[index], IRMemoryObjectEscapeKind::passed_to_call);
                }
                else if ((operation->opcode == IROpcode::store ||
                          operation->opcode == IROpcode::conditional_store) && operation->operands.size() >= 3U)
                {
                    escaped_values.emplace_back(operation->operands[2U], IRMemoryObjectEscapeKind::stored_through_memory);
                }
                for (const auto& [escaped_value, escape_kind] : escaped_values)
                {
                    std::size_t visits = 0U;
                    std::unordered_set<std::uint32_t> active;
                    auto origins = trace_pointer_origin(context, module, *function_context.input->dataflow,
                        escaped_value, function_context.heap_objects_by_result, active, 0U, visits);
                    for (const auto& [key, origin] : origins.origins)
                    {
                        (void)key;
                        auto& object = result.objects[origin.object.value() - 1U];
                        add_unique_operation(object.escape_operations, operation_id);
                        add_object_evidence(object, IRMemoryObjectEvidenceKind::escape_operation,
                            function, operation_id, escaped_value,
                            "Allocation-derived pointer is exposed beyond the local SSA value chain.");
                        if (object.escape == IRMemoryObjectEscapeKind::no_escape_observed)
                            object.escape = escape_kind;
                        else if (object.escape != escape_kind)
                            object.escape = IRMemoryObjectEscapeKind::multiple_escape_paths;
                        if (escape_kind != IRMemoryObjectEscapeKind::stored_through_memory)
                        {
                            object.may_outlive_function = true;
                        }
                        else
                        {
                            const bool stored_into_local_stack =
                                function_context.stack_objects_by_operation.contains(operation_id.value());
                            if (!stored_into_local_stack) object.may_outlive_function = true;
                        }
                    }
                    if (!origins.complete || origins.has_non_heap_origin)
                    {
                        for (const auto& [key, origin] : origins.origins)
                        {
                            (void)key;
                            auto& object = result.objects[origin.object.value() - 1U];
                            if (object.escape == IRMemoryObjectEscapeKind::no_escape_observed)
                                object.escape = IRMemoryObjectEscapeKind::analysis_incomplete;
                            object.may_outlive_function = true;
                        }
                    }
                }
            }
        }
    }

    // Summarize heap lifetimes and flag only ordering patterns supported by
    // dominance and within-block instruction order.
    for (auto& [function_id, function_context] : context.function_contexts)
    {
        (void)function_id;
        for (const auto& [allocation_operation, object_id] : function_context.allocation_sites)
        {
            auto& object = result.objects[object_id.value() - 1U];
            if (object.deallocation_operations.empty())
            {
                object.lifetime = IRMemoryObjectLifetimeKind::allocation_without_observed_release;
                continue;
            }
            bool release_on_all_exits = false;
            for (const auto release : object.deallocation_operations)
                release_on_all_exits = release_on_all_exits ||
                    release_dominates_all_normal_returns(module, function_context, release);
            object.lifetime = release_on_all_exits
                ? IRMemoryObjectLifetimeKind::release_observed_on_all_normal_exits
                : IRMemoryObjectLifetimeKind::release_observed_on_some_paths;

            for (std::size_t first = 0U; first < object.deallocation_operations.size(); ++first)
            {
                for (std::size_t second = first + 1U; second < object.deallocation_operations.size(); ++second)
                {
                    const auto left = object.deallocation_operations[first];
                    const auto right = object.deallocation_operations[second];
                    if (operation_precedes_or_dominates(function_context, left, right) ||
                        operation_precedes_or_dominates(function_context, right, left))
                    {
                        const auto later = operation_precedes_or_dominates(function_context, left, right)
                            ? right : left;
                        add_unique_operation(object.possible_double_release_operations, later);
                        ++result.statistics.possible_double_release;
                    }
                }
            }

            for (const auto access_operation : object.access_operations)
            {
                for (const auto release : object.deallocation_operations)
                {
                    if (operation_precedes_or_dominates(function_context, release, access_operation))
                    {
                        add_unique_operation(object.possible_use_after_release_operations, access_operation);
                        ++result.statistics.possible_use_after_release;
                        break;
                    }
                }
            }
            (void)allocation_operation;
        }
    }

    for (auto& object : result.objects)
    {
        if (object.may_outlive_function)
            ++result.statistics.escaped_objects;
        if (object.kind == IRMemoryObjectKind::stack_storage_candidate)
        {
            // A stack slot is a storage interval candidate, not a source object.
            // It may contain multiple lifetimes and may be reused by the compiler.
            object.may_outlive_function = false;
        }
    }

    for (auto& access : result.accesses)
    {
        std::sort(access.candidate_objects.begin(), access.candidate_objects.end());
        access.candidate_objects.erase(std::unique(access.candidate_objects.begin(),
            access.candidate_objects.end()), access.candidate_objects.end());
        if (access.candidate_objects.size() > 1U)
            ++result.statistics.ambiguous_accesses;
        ++result.statistics.accesses_associated;
    }
    return result;
}

} // namespace

const IRMemoryObject* IRMemoryObjectAnalysisResult::find_object(IRMemoryObjectId id) const noexcept
{
    if (!id.valid() || id.value() > objects.size()) return nullptr;
    const auto& object = objects[id.value() - 1U];
    return object.id == id ? &object : nullptr;
}

bool IRMemoryObjectVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRResult<IRMemoryObjectAnalysisResult> IRMemoryObjectAnalyzer::analyze(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRMemoryObjectFunctionInput> functions,
    const IRMemoryImage& image,
    std::span<const IRGlobalMemoryObjectSeed> global_objects,
    std::span<const IRHeapAllocationSiteModel> allocation_models,
    std::span<const IRHeapDeallocationSiteModel> deallocation_models,
    const IRMemoryObjectAnalysisOptions& options) const
{
    return analyze_impl(module, discovery, functions, image, global_objects,
        allocation_models, deallocation_models, options);
}

IRMemoryObjectVerificationReport IRMemoryObjectVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRMemoryObjectFunctionInput> functions,
    const IRMemoryImage& image,
    std::span<const IRGlobalMemoryObjectSeed> global_objects,
    std::span<const IRHeapAllocationSiteModel> allocation_models,
    std::span<const IRHeapDeallocationSiteModel> deallocation_models,
    const IRMemoryObjectAnalysisResult& result,
    const IRMemoryObjectAnalysisOptions& options) const
{
    IRMemoryObjectVerificationReport report;
    const auto expected = analyze_impl(module, discovery, functions, image, global_objects,
        allocation_models, deallocation_models, options);
    if (!expected)
    {
        report.diagnostics.push_back(IRMemoryObjectDiagnostic{
            "M16 verifier could not recompute the analysis: " + expected.error().message,
            std::nullopt, std::nullopt, std::nullopt, std::nullopt});
        return report;
    }
    if (*expected != result)
        report.diagnostics.push_back(IRMemoryObjectDiagnostic{
            "M16 result differs from the independently recomputed object/access/lifetime result.",
            std::nullopt, std::nullopt, std::nullopt, std::nullopt});
    return report;
}

std::string_view to_string(IRMemoryObjectKind kind) noexcept
{
    switch (kind)
    {
    case IRMemoryObjectKind::stack_storage_candidate: return "stack_storage_candidate";
    case IRMemoryObjectKind::dynamic_stack_region_candidate: return "dynamic_stack_region_candidate";
    case IRMemoryObjectKind::global_object: return "global_object";
    case IRMemoryObjectKind::heap_allocation: return "heap_allocation";
    }
    return "unknown";
}

std::string_view to_string(IRMemoryObjectLifetimeKind kind) noexcept
{
    switch (kind)
    {
    case IRMemoryObjectLifetimeKind::function_activation: return "function_activation";
    case IRMemoryObjectLifetimeKind::module_lifetime: return "module_lifetime";
    case IRMemoryObjectLifetimeKind::allocation_without_observed_release:
        return "allocation_without_observed_release";
    case IRMemoryObjectLifetimeKind::release_observed_on_all_normal_exits:
        return "release_observed_on_all_normal_exits";
    case IRMemoryObjectLifetimeKind::release_observed_on_some_paths:
        return "release_observed_on_some_paths";
    case IRMemoryObjectLifetimeKind::unknown: return "unknown";
    }
    return "unknown";
}

std::string_view to_string(IRMemoryObjectEscapeKind kind) noexcept
{
    switch (kind)
    {
    case IRMemoryObjectEscapeKind::no_escape_observed: return "no_escape_observed";
    case IRMemoryObjectEscapeKind::passed_to_call: return "passed_to_call";
    case IRMemoryObjectEscapeKind::stored_through_memory: return "stored_through_memory";
    case IRMemoryObjectEscapeKind::returned_from_function: return "returned_from_function";
    case IRMemoryObjectEscapeKind::multiple_escape_paths: return "multiple_escape_paths";
    case IRMemoryObjectEscapeKind::analysis_incomplete: return "analysis_incomplete";
    }
    return "unknown";
}

} // namespace e3fc::ir
