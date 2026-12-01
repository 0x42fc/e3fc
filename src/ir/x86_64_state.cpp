#include "e3fc/ir/x86_64_state.hpp"

#include <array>
#include <limits>
#include <string>
#include <utility>

namespace e3fc::ir::x86_64
{

namespace
{

[[nodiscard]] IRError make_error(IRErrorCode code, std::string message)
{
    return IRError{code, std::move(message)};
}

[[nodiscard]] constexpr std::uint32_t bank_width(X86StateBank bank) noexcept
{
    switch (bank)
    {
    case X86StateBank::gpr:                     return 16U * 64U;
    case X86StateBank::instruction_pointer:     return 64U;
    case X86StateBank::rflags:                  return 64U;
    case X86StateBank::segment_selector:        return 6U * 16U;
    case X86StateBank::segment_base:            return 6U * 64U;
    case X86StateBank::x87_physical:             return 8U * 80U;
    case X86StateBank::x87_control:              return 16U;
    case X86StateBank::x87_status:               return 16U;
    case X86StateBank::x87_tag:                  return 16U;
    case X86StateBank::x87_instruction_pointer: return 64U;
    case X86StateBank::x87_data_pointer:         return 64U;
    case X86StateBank::x87_opcode:               return 16U;
    case X86StateBank::mxcsr:                    return 32U;
    case X86StateBank::vector:                   return 32U * 512U;
    case X86StateBank::opmask:                   return 8U * 64U;
    case X86StateBank::control_register:         return 16U * 64U;
    case X86StateBank::debug_register:           return 8U * 64U;
    case X86StateBank::descriptor_table:         return 2U * 80U;
    case X86StateBank::task_register_selector:   return 2U * 16U;
    case X86StateBank::xcr:                      return 64U;
    }
    return 0;
}

[[nodiscard]] constexpr std::uint32_t segment_index(X86Segment segment) noexcept
{
    return static_cast<std::uint32_t>(segment);
}

[[nodiscard]] X86StateSlice make_slice(
    X86StateBank bank,
    std::uint32_t offset,
    std::uint32_t width,
    std::uint32_t storage_width,
    X86WriteBehavior behavior = X86WriteBehavior::preserve_unwritten_bits) noexcept
{
    return X86StateSlice{bank, offset, width, storage_width, behavior};
}

[[nodiscard]] IRResult<void> validate_slice(const X86StateSlice& slice)
{
    const auto total_width = bank_width(slice.bank);
    const auto offset_within_storage = slice.storage_width != 0U
        ? slice.bit_offset % slice.storage_width
        : 0U;
    const bool valid_write_behavior =
        slice.write_behavior == X86WriteBehavior::preserve_unwritten_bits ||
        slice.write_behavior == X86WriteBehavior::zero_extend_to_storage_width;
    if (slice.bit_width == 0 || slice.storage_width == 0 || total_width == 0 ||
        slice.storage_width > total_width ||
        slice.bit_offset > total_width || slice.bit_width > total_width - slice.bit_offset ||
        slice.bit_width > slice.storage_width ||
        offset_within_storage + slice.bit_width > slice.storage_width ||
        !valid_write_behavior)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "x86-64 state slice is empty or outside its architectural state bank."));
    }
    return {};
}

[[nodiscard]] IRResult<IROperationId> append_u64_state_write(
    IRModule& module,
    X86StateBank bank,
    std::uint32_t offset,
    std::uint32_t width,
    std::uint64_t constant,
    std::string debug_name,
    const IRProvenance& provenance,
    std::uint32_t storage_width = 0U)
{
    auto type_result = module.intern_type(IRTypeSpec::bits(width));
    if (!type_result)
    {
        return std::unexpected(type_result.error());
    }
    auto literal_result = BitVectorLiteral::from_u64(width, constant);
    if (!literal_result)
    {
        return std::unexpected(literal_result.error());
    }
    auto value_result = module.add_constant_value(
        *type_result, std::move(*literal_result), std::move(debug_name), provenance);
    if (!value_result)
    {
        return std::unexpected(value_result.error());
    }
    return append_write_state(
        module,
        make_slice(bank, offset, width, storage_width == 0U ? width : storage_width),
        *value_result,
        provenance);
}

[[nodiscard]] IRResult<IROperationId> append_zero_state_write(
    IRModule& module,
    X86StateBank bank,
    std::uint32_t offset,
    std::uint32_t width,
    const IRProvenance& provenance,
    std::uint32_t storage_width = 0U)
{
    return append_u64_state_write(
        module, bank, offset, width, 0, "x86.zero", provenance, storage_width);
}

[[nodiscard]] bool is_valid_vector_width(std::uint16_t width) noexcept
{
    return width == 128U || width == 256U || width == 512U;
}

[[nodiscard]] bool is_well_formed_vector_view(const X86VectorView& view) noexcept
{
    return view.storage.bank == X86StateBank::vector &&
        view.physical_index < 32U && is_valid_vector_width(view.vector_width) &&
        view.storage.bit_offset == static_cast<std::uint32_t>(view.physical_index) * 512U &&
        view.storage.bit_width == view.vector_width && view.storage.storage_width == 512U &&
        view.storage.write_behavior == X86WriteBehavior::preserve_unwritten_bits;
}

[[nodiscard]] bool is_well_formed_opmask_view(const X86OpmaskView& view) noexcept
{
    return view.storage.bank == X86StateBank::opmask && view.physical_index < 8U &&
        (view.active_width == 8U || view.active_width == 16U ||
         view.active_width == 32U || view.active_width == 64U) &&
        view.storage.bit_offset == static_cast<std::uint32_t>(view.physical_index) * 64U &&
        view.storage.bit_width == view.active_width && view.storage.storage_width == 64U &&
        view.storage.write_behavior == X86WriteBehavior::preserve_unwritten_bits;
}

} // namespace

std::string_view to_string(X86StateBank bank) noexcept
{
    switch (bank)
    {
    case X86StateBank::gpr:                     return "x86_64.gpr";
    case X86StateBank::instruction_pointer:     return "x86_64.rip";
    case X86StateBank::rflags:                  return "x86_64.rflags";
    case X86StateBank::segment_selector:        return "x86_64.segment_selector";
    case X86StateBank::segment_base:            return "x86_64.segment_base";
    case X86StateBank::x87_physical:             return "x86_64.x87.physical";
    case X86StateBank::x87_control:              return "x86_64.x87.control";
    case X86StateBank::x87_status:               return "x86_64.x87.status";
    case X86StateBank::x87_tag:                  return "x86_64.x87.tag";
    case X86StateBank::x87_instruction_pointer: return "x86_64.x87.instruction_pointer";
    case X86StateBank::x87_data_pointer:         return "x86_64.x87.data_pointer";
    case X86StateBank::x87_opcode:               return "x86_64.x87.opcode";
    case X86StateBank::mxcsr:                    return "x86_64.mxcsr";
    case X86StateBank::vector:                   return "x86_64.vector";
    case X86StateBank::opmask:                   return "x86_64.opmask";
    case X86StateBank::control_register:         return "x86_64.control_register";
    case X86StateBank::debug_register:           return "x86_64.debug_register";
    case X86StateBank::descriptor_table:         return "x86_64.descriptor_table";
    case X86StateBank::task_register_selector:   return "x86_64.task_register_selector";
    case X86StateBank::xcr:                      return "x86_64.xcr";
    }
    return "x86_64.invalid_state_bank";
}

std::string_view to_string(X86Gpr reg) noexcept
{
    static constexpr std::array<std::string_view, 71> names{
        "rax", "eax", "ax", "al", "ah",
        "rbx", "ebx", "bx", "bl", "bh",
        "rcx", "ecx", "cx", "cl", "ch",
        "rdx", "edx", "dx", "dl", "dh",
        "rsp", "esp", "sp", "spl",
        "rbp", "ebp", "bp", "bpl",
        "rsi", "esi", "si", "sil",
        "rdi", "edi", "di", "dil",
        "r8", "r8d", "r8w", "r8b",
        "r9", "r9d", "r9w", "r9b",
        "r10", "r10d", "r10w", "r10b",
        "r11", "r11d", "r11w", "r11b",
        "r12", "r12d", "r12w", "r12b",
        "r13", "r13d", "r13w", "r13b",
        "r14", "r14d", "r14w", "r14b",
        "r15", "r15d", "r15w", "r15b",
        "rip", "eip", "ip",
    };
    const auto index = static_cast<std::size_t>(reg);
    return index < names.size() ? names[index] : "invalid_gpr";
}

IRResult<X86GprView> describe_gpr(X86Gpr reg)
{
    const auto ordinal = static_cast<std::uint8_t>(reg);
    constexpr std::uint8_t first_four_groups = 20;
    constexpr std::uint8_t legacy_stack_groups_end = 36;
    constexpr std::uint8_t extended_groups_end = 68;

    if (ordinal < first_four_groups)
    {
        const auto physical = static_cast<std::uint8_t>(ordinal / 5U);
        const auto view = static_cast<std::uint8_t>(ordinal % 5U);
        constexpr std::array<std::uint16_t, 5> widths{64, 32, 16, 8, 8};
        constexpr std::array<std::uint16_t, 5> offsets{0, 0, 0, 0, 8};
        const auto width = widths[view];
        const auto offset = offsets[view];
        const auto behavior = width == 32U
            ? X86WriteBehavior::zero_extend_to_storage_width
            : X86WriteBehavior::preserve_unwritten_bits;
        return X86GprView{
            make_slice(X86StateBank::gpr,
                       static_cast<std::uint32_t>(physical) * 64U + offset,
                       width, 64U, behavior),
            physical,
            view == 4U,
            false};
    }

    if (ordinal < legacy_stack_groups_end)
    {
        const auto relative = static_cast<std::uint8_t>(ordinal - first_four_groups);
        const auto physical = static_cast<std::uint8_t>(4U + relative / 4U);
        const auto view = static_cast<std::uint8_t>(relative % 4U);
        constexpr std::array<std::uint16_t, 4> widths{64, 32, 16, 8};
        const auto width = widths[view];
        const bool requires_rex = view == 3U;
        const auto behavior = width == 32U
            ? X86WriteBehavior::zero_extend_to_storage_width
            : X86WriteBehavior::preserve_unwritten_bits;
        return X86GprView{
            make_slice(X86StateBank::gpr,
                       static_cast<std::uint32_t>(physical) * 64U,
                       width, 64U, behavior),
            physical, false, requires_rex};
    }

    if (ordinal < extended_groups_end)
    {
        const auto relative = static_cast<std::uint8_t>(ordinal - legacy_stack_groups_end);
        const auto physical = static_cast<std::uint8_t>(8U + relative / 4U);
        const auto view = static_cast<std::uint8_t>(relative % 4U);
        constexpr std::array<std::uint16_t, 4> widths{64, 32, 16, 8};
        const auto width = widths[view];
        const auto behavior = width == 32U
            ? X86WriteBehavior::zero_extend_to_storage_width
            : X86WriteBehavior::preserve_unwritten_bits;
        return X86GprView{
            make_slice(X86StateBank::gpr,
                       static_cast<std::uint32_t>(physical) * 64U,
                       width, 64U, behavior),
            physical, false, true};
    }

    if (ordinal <= static_cast<std::uint8_t>(X86Gpr::ip))
    {
        const auto view = static_cast<std::uint8_t>(ordinal - extended_groups_end);
        constexpr std::array<std::uint16_t, 3> widths{64, 32, 16};
        const auto width = widths[view];
        const auto behavior = width == 32U
            ? X86WriteBehavior::zero_extend_to_storage_width
            : X86WriteBehavior::preserve_unwritten_bits;
        return X86GprView{
            make_slice(X86StateBank::instruction_pointer, 0, width, 64U, behavior),
            0, false, false};
    }

    return std::unexpected(make_error(IRErrorCode::invalid_argument, "Unknown x86-64 GPR view."));
}

IRResult<void> validate_register_encoding(X86Gpr reg, X86RegisterEncodingContext context)
{
    auto view_result = describe_gpr(reg);
    if (!view_result)
    {
        return std::unexpected(view_result.error());
    }
    if (view_result->high_byte_register && (context.rex_present || context.vex_present))
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "AH/BH/CH/DH cannot be encoded when a REX or VEX prefix is present."));
    }
    if (view_result->requires_rex && !context.rex_present && !context.vex_present)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "SPL/BPL/SIL/DIL and R8B-R15B require a REX or VEX extension prefix."));
    }
    return {};
}

IRResult<X86StateReadResult> append_read_state(
    IRModule& module,
    const X86StateSlice& slice,
    IRProvenance provenance,
    std::string debug_name)
{
    auto slice_result = validate_slice(slice);
    if (!slice_result)
    {
        return std::unexpected(slice_result.error());
    }
    auto type_result = module.intern_type(IRTypeSpec::bits(slice.bit_width));
    if (!type_result)
    {
        return std::unexpected(type_result.error());
    }

    IROperationSpec spec;
    spec.opcode = IROpcode::read_state;
    spec.result_type = *type_result;
    spec.effects = IREffect::read_architectural_state;
    spec.attributes = IRStateAccessAttributes{
        std::string(to_string(slice.bank)), slice.bit_offset, slice.bit_width};
    spec.provenance = std::move(provenance);
    spec.result_debug_name = std::move(debug_name);
    auto operation_result = module.append_operation(std::move(spec));
    if (!operation_result)
    {
        return std::unexpected(operation_result.error());
    }
    if (!operation_result->result)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_operation,
            "Read-state operation unexpectedly produced no result."));
    }
    return X86StateReadResult{*operation_result->result, operation_result->operation};
}

IRResult<IROperationId> append_write_state(
    IRModule& module,
    const X86StateSlice& slice,
    IRValueId value,
    IRProvenance provenance)
{
    if (slice.write_behavior != X86WriteBehavior::preserve_unwritten_bits)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "This state view requires an architecture-aware write helper to apply its upper-bit behavior."));
    }
    auto slice_result = validate_slice(slice);
    if (!slice_result)
    {
        return std::unexpected(slice_result.error());
    }
    const auto* ir_value = module.find_value(value);
    if (ir_value == nullptr)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_value, "State write references an unknown IR value."));
    }
    const auto* value_type = module.find_type(ir_value->type);
    if (value_type == nullptr || value_type->bit_width != slice.bit_width)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_type,
            "State write value width must exactly match the architectural state slice."));
    }

    IROperationSpec spec;
    spec.opcode = IROpcode::write_state;
    spec.operands = {value};
    spec.effects = IREffect::write_architectural_state;
    spec.attributes = IRStateAccessAttributes{
        std::string(to_string(slice.bank)), slice.bit_offset, slice.bit_width};
    spec.provenance = std::move(provenance);
    auto operation_result = module.append_operation(std::move(spec));
    if (!operation_result)
    {
        return std::unexpected(operation_result.error());
    }
    return operation_result->operation;
}

IRResult<X86StateReadResult> append_read_gpr(
    IRModule& module,
    X86Gpr reg,
    IRProvenance provenance)
{
    auto view_result = describe_gpr(reg);
    if (!view_result)
    {
        return std::unexpected(view_result.error());
    }
    return append_read_state(module, view_result->storage, std::move(provenance), std::string(to_string(reg)));
}

IRResult<std::vector<IROperationId>> append_write_gpr(
    IRModule& module,
    X86Gpr reg,
    IRValueId value,
    IRProvenance provenance)
{
    auto view_result = describe_gpr(reg);
    if (!view_result)
    {
        return std::unexpected(view_result.error());
    }
    const auto* ir_value = module.find_value(value);
    const auto* value_type = ir_value != nullptr ? module.find_type(ir_value->type) : nullptr;
    if (value_type == nullptr || value_type->bit_width != view_result->storage.bit_width)
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_type,
            "GPR write value width does not match the selected register view."));
    }

    std::vector<IROperationId> operations;
    operations.reserve(view_result->storage.write_behavior == X86WriteBehavior::zero_extend_to_storage_width ? 2U : 1U);
    auto low_slice = view_result->storage;
    low_slice.write_behavior = X86WriteBehavior::preserve_unwritten_bits;
    auto low_write = append_write_state(module, low_slice, value, provenance);
    if (!low_write)
    {
        return std::unexpected(low_write.error());
    }
    operations.push_back(*low_write);

    if (view_result->storage.write_behavior == X86WriteBehavior::zero_extend_to_storage_width)
    {
        const auto high_width = view_result->storage.storage_width - view_result->storage.bit_width;
        if (high_width != 0U)
        {
            auto high_write = append_zero_state_write(
                module,
                view_result->storage.bank,
                view_result->storage.bit_offset + view_result->storage.bit_width,
                high_width,
                provenance,
                view_result->storage.storage_width);
            if (!high_write)
            {
                return std::unexpected(high_write.error());
            }
            operations.push_back(*high_write);
        }
    }
    return operations;
}

X86StateSlice describe_flag(X86Flag flag)
{
    switch (flag)
    {
    case X86Flag::cf:               return make_slice(X86StateBank::rflags, 0, 1, 64);
    case X86Flag::pf:               return make_slice(X86StateBank::rflags, 2, 1, 64);
    case X86Flag::af:               return make_slice(X86StateBank::rflags, 4, 1, 64);
    case X86Flag::zf:               return make_slice(X86StateBank::rflags, 6, 1, 64);
    case X86Flag::sf:               return make_slice(X86StateBank::rflags, 7, 1, 64);
    case X86Flag::tf:               return make_slice(X86StateBank::rflags, 8, 1, 64);
    case X86Flag::interrupt_enable:return make_slice(X86StateBank::rflags, 9, 1, 64);
    case X86Flag::direction:        return make_slice(X86StateBank::rflags, 10, 1, 64);
    case X86Flag::of:               return make_slice(X86StateBank::rflags, 11, 1, 64);
    case X86Flag::iopl:             return make_slice(X86StateBank::rflags, 12, 2, 64);
    case X86Flag::nt:               return make_slice(X86StateBank::rflags, 14, 1, 64);
    case X86Flag::rf:               return make_slice(X86StateBank::rflags, 16, 1, 64);
    case X86Flag::vm:               return make_slice(X86StateBank::rflags, 17, 1, 64);
    case X86Flag::ac:               return make_slice(X86StateBank::rflags, 18, 1, 64);
    case X86Flag::vif:              return make_slice(X86StateBank::rflags, 19, 1, 64);
    case X86Flag::vip:              return make_slice(X86StateBank::rflags, 20, 1, 64);
    case X86Flag::id:               return make_slice(X86StateBank::rflags, 21, 1, 64);
    }
    return {};
}

X86StateSlice describe_eflags() noexcept
{
    return make_slice(X86StateBank::rflags, 0U, 32U, 64U);
}

X86StateSlice describe_rflags() noexcept
{
    return make_slice(X86StateBank::rflags, 0U, 64U, 64U);
}

std::string_view to_string(X86Flag flag) noexcept
{
    switch (flag)
    {
    case X86Flag::cf: return "CF";
    case X86Flag::pf: return "PF";
    case X86Flag::af: return "AF";
    case X86Flag::zf: return "ZF";
    case X86Flag::sf: return "SF";
    case X86Flag::tf: return "TF";
    case X86Flag::interrupt_enable: return "IF";
    case X86Flag::direction: return "DF";
    case X86Flag::of: return "OF";
    case X86Flag::iopl: return "IOPL";
    case X86Flag::nt: return "NT";
    case X86Flag::rf: return "RF";
    case X86Flag::vm: return "VM";
    case X86Flag::ac: return "AC";
    case X86Flag::vif: return "VIF";
    case X86Flag::vip: return "VIP";
    case X86Flag::id: return "ID";
    }
    return "invalid_flag";
}

IRResult<X86StateReadResult> append_read_flag(
    IRModule& module,
    X86Flag flag,
    IRProvenance provenance)
{
    return append_read_state(module, describe_flag(flag), std::move(provenance), std::string(to_string(flag)));
}

IRResult<IROperationId> append_write_flag(
    IRModule& module,
    X86Flag flag,
    IRValueId value,
    IRProvenance provenance)
{
    return append_write_state(module, describe_flag(flag), value, std::move(provenance));
}

X86StateSlice describe_segment_selector(X86Segment segment)
{
    return make_slice(X86StateBank::segment_selector, segment_index(segment) * 16U, 16U, 16U);
}

X86StateSlice describe_segment_base(X86Segment segment)
{
    return make_slice(X86StateBank::segment_base, segment_index(segment) * 64U, 64U, 64U);
}

std::string_view to_string(X86Segment segment) noexcept
{
    switch (segment)
    {
    case X86Segment::es: return "ES";
    case X86Segment::cs: return "CS";
    case X86Segment::ss: return "SS";
    case X86Segment::ds: return "DS";
    case X86Segment::fs: return "FS";
    case X86Segment::gs: return "GS";
    }
    return "invalid_segment";
}

IRResult<std::uint64_t> calculate_effective_address(const X86EffectiveAddress& address)
{
    if ((address.address_size_bits != 32U && address.address_size_bits != 64U) ||
        (address.scale != 1U && address.scale != 2U && address.scale != 4U && address.scale != 8U))
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "x86-64 effective address requires 32/64-bit address size and scale 1, 2, 4 or 8."));
    }
    const auto segment_value = static_cast<std::uint8_t>(address.segment);
    if (segment_value > static_cast<std::uint8_t>(X86Segment::gs))
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Unknown x86 segment selector."));
    }
    if (address.instruction_pointer_relative &&
        (address.base.has_value() || address.index.has_value() || address.scale != 1U))
    {
        return std::unexpected(make_error(
            IRErrorCode::invalid_argument,
            "RIP/EIP-relative addressing cannot also specify an explicit base or index scale."));
    }

    std::uint64_t offset = 0;
    if (address.instruction_pointer_relative)
    {
        offset = address.next_instruction_pointer + static_cast<std::uint64_t>(address.displacement);
    }
    else
    {
        offset = address.base.value_or(0U);
        if (address.index)
        {
            offset += *address.index * static_cast<std::uint64_t>(address.scale);
        }
        offset += static_cast<std::uint64_t>(address.displacement);
    }

    if (address.address_size_bits == 32U)
    {
        offset = static_cast<std::uint32_t>(offset);
    }

    if (address.segment == X86Segment::fs)
    {
        offset += address.fs_base;
    }
    else if (address.segment == X86Segment::gs)
    {
        offset += address.gs_base;
    }
    return offset;
}

bool is_canonical_linear_address(std::uint64_t address, std::uint8_t virtual_address_bits) noexcept
{
    if (virtual_address_bits != 48U && virtual_address_bits != 57U)
    {
        return false;
    }
    const auto low_mask = (std::uint64_t{1} << virtual_address_bits) - 1U;
    const auto sign_bit = std::uint64_t{1} << (virtual_address_bits - 1U);
    const auto expected_upper = (address & sign_bit) != 0U ? ~low_mask : 0U;
    return (address & ~low_mask) == expected_upper;
}

IRResult<X86VectorView> describe_vector_register(
    std::uint8_t index,
    std::uint16_t width_bits,
    const X86TargetFeatures& features)
{
    if (index >= 32U || !is_valid_vector_width(width_bits))
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Invalid XMM/YMM/ZMM register index or width."));
    }
    if (index >= 16U && !features.avx512f)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Vector registers 16-31 require AVX-512 register state."));
    }
    if (index >= 16U && width_bits < 512U && !features.avx512vl)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "XMM/YMM registers 16-31 require AVX-512VL."));
    }
    if ((width_bits == 128U && !features.sse) ||
        (width_bits == 256U && !features.avx) ||
        (width_bits == 512U && !features.avx512f))
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Requested vector width is not enabled by the target feature profile."));
    }
    return X86VectorView{
        make_slice(X86StateBank::vector, static_cast<std::uint32_t>(index) * 512U,
                   width_bits, 512U),
        index,
        width_bits};
}

IRResult<void> validate_vector_encoding(
    const X86VectorView& view,
    X86VectorEncoding encoding,
    const X86TargetFeatures& features)
{
    if (!is_well_formed_vector_view(view))
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Malformed vector register view."));
    }
    switch (encoding)
    {
    case X86VectorEncoding::legacy:
        if (view.vector_width != 128U || !features.sse || view.physical_index >= 16U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument, "Legacy SSE encoding requires an XMM0-XMM15 destination."));
        }
        return {};
    case X86VectorEncoding::vex:
        if (view.vector_width > 256U || !features.avx || view.physical_index >= 16U)
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument, "VEX encoding supports XMM/YMM0-YMM15 only."));
        }
        return {};
    case X86VectorEncoding::evex:
        if (!features.avx512f || (view.vector_width < 512U && !features.avx512vl))
        {
            return std::unexpected(make_error(IRErrorCode::invalid_argument, "EVEX encoding requires AVX-512F and AVX-512VL for 128/256-bit forms."));
        }
        return {};
    }
    return std::unexpected(make_error(IRErrorCode::invalid_argument, "Unknown vector encoding."));
}

IRResult<X86StateReadResult> append_read_vector(
    IRModule& module,
    const X86VectorView& view,
    IRProvenance provenance,
    std::string debug_name)
{
    if (!is_well_formed_vector_view(view))
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Malformed vector register view."));
    }
    return append_read_state(module, view.storage, std::move(provenance), std::move(debug_name));
}

IRResult<std::vector<IROperationId>> append_write_vector(
    IRModule& module,
    const X86VectorView& view,
    IRValueId value,
    X86VectorEncoding encoding,
    const X86TargetFeatures& features,
    IRProvenance provenance)
{
    if (!is_well_formed_vector_view(view))
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Malformed vector register view."));
    }
    auto encoding_result = validate_vector_encoding(view, encoding, features);
    if (!encoding_result)
    {
        return std::unexpected(encoding_result.error());
    }
    const std::uint16_t maximum_vector_width = features.avx512f
        ? 512U
        : (features.avx ? 256U : 128U);
    if (view.vector_width > maximum_vector_width ||
        (encoding == X86VectorEncoding::legacy && view.vector_width != 128U) ||
        (encoding == X86VectorEncoding::vex && view.vector_width == 512U) ||
        (encoding == X86VectorEncoding::evex && maximum_vector_width != 512U))
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Vector width is inconsistent with its encoding or target state width."));
    }
    const auto* ir_value = module.find_value(value);
    const auto* value_type = ir_value != nullptr ? module.find_type(ir_value->type) : nullptr;
    if (value_type == nullptr || value_type->bit_width != view.vector_width)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_type, "Vector write value width must match the vector view."));
    }

    std::vector<IROperationId> operations;
    auto data_write = append_write_state(module, view.storage, value, provenance);
    if (!data_write)
    {
        return std::unexpected(data_write.error());
    }
    operations.push_back(*data_write);

    if (encoding != X86VectorEncoding::legacy && view.vector_width < maximum_vector_width)
    {
        const auto upper_width = static_cast<std::uint32_t>(maximum_vector_width - view.vector_width);
        auto upper_write = append_zero_state_write(
            module,
            X86StateBank::vector,
            static_cast<std::uint32_t>(view.physical_index) * 512U + view.vector_width,
            upper_width,
            provenance,
            512U);
        if (!upper_write)
        {
            return std::unexpected(upper_write.error());
        }
        operations.push_back(*upper_write);
    }
    return operations;
}

IRResult<X86OpmaskView> describe_opmask_register(
    std::uint8_t index,
    std::uint8_t active_width,
    const X86TargetFeatures& features)
{
    if (!features.avx512f || index >= 8U ||
        (active_width != 8U && active_width != 16U && active_width != 32U && active_width != 64U))
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Invalid or unavailable K-register view."));
    }
    return X86OpmaskView{
        make_slice(X86StateBank::opmask, static_cast<std::uint32_t>(index) * 64U,
                   active_width, 64U),
        index,
        active_width};
}

IRResult<std::vector<IROperationId>> append_write_opmask(
    IRModule& module,
    const X86OpmaskView& view,
    IRValueId value,
    X86OpmaskWritePolicy policy,
    IRProvenance provenance)
{
    if (!is_well_formed_opmask_view(view) ||
        (policy != X86OpmaskWritePolicy::preserve_upper_bits &&
         policy != X86OpmaskWritePolicy::zero_extend_upper_bits))
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Malformed K-register view."));
    }
    const auto* ir_value = module.find_value(value);
    const auto* value_type = ir_value != nullptr ? module.find_type(ir_value->type) : nullptr;
    if (value_type == nullptr || value_type->bit_width != view.active_width)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_type, "K-register write value width must match the active mask width."));
    }

    auto low_write = append_write_state(module, view.storage, value, provenance);
    if (!low_write)
    {
        return std::unexpected(low_write.error());
    }
    std::vector<IROperationId> operations{*low_write};
    if (policy == X86OpmaskWritePolicy::zero_extend_upper_bits && view.active_width < 64U)
    {
        auto high_write = append_zero_state_write(
            module,
            X86StateBank::opmask,
            static_cast<std::uint32_t>(view.physical_index) * 64U + view.active_width,
            64U - view.active_width,
            provenance,
            64U);
        if (!high_write)
        {
            return std::unexpected(high_write.error());
        }
        operations.push_back(*high_write);
    }
    return operations;
}

IRResult<X86X87View> describe_x87_physical_register(std::uint8_t index)
{
    if (index >= 8U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "x87 physical register index must be 0-7."));
    }
    return X86X87View{
        make_slice(X86StateBank::x87_physical, static_cast<std::uint32_t>(index) * 80U, 80U, 80U),
        index, false, false};
}

IRResult<X86X87View> describe_x87_stack_register(std::uint8_t logical_index, std::uint8_t top)
{
    if (logical_index >= 8U || top >= 8U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "x87 logical index and TOP must be 0-7."));
    }
    const auto physical = static_cast<std::uint8_t>((top + logical_index) & 7U);
    auto view = describe_x87_physical_register(physical);
    if (!view)
    {
        return std::unexpected(view.error());
    }
    view->logical_stack_view = true;
    return *view;
}

IRResult<X86X87View> describe_mmx_register(std::uint8_t index, const X86TargetFeatures& features)
{
    if (!features.mmx || index >= 8U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "Invalid or unavailable MMX register."));
    }
    return X86X87View{
        make_slice(X86StateBank::x87_physical, static_cast<std::uint32_t>(index) * 80U, 64U, 80U),
        index, false, true};
}

IRResult<X86StateReadResult> append_read_mmx_register(
    IRModule& module,
    std::uint8_t index,
    const X86TargetFeatures& features,
    IRProvenance provenance)
{
    auto view = describe_mmx_register(index, features);
    if (!view)
    {
        return std::unexpected(view.error());
    }
    return append_read_state(
        module, view->storage, std::move(provenance),
        "mm" + std::to_string(index));
}

IRResult<std::vector<IROperationId>> append_enter_mmx_state(
    IRModule& module,
    IRProvenance provenance)
{
    std::vector<IROperationId> operations;
    operations.reserve(2U);
    auto top_write = append_zero_state_write(
        module, X86StateBank::x87_status, 11U, 3U, provenance, 16U);
    if (!top_write)
    {
        return std::unexpected(top_write.error());
    }
    operations.push_back(*top_write);
    auto tag_write = append_zero_state_write(
        module, X86StateBank::x87_tag, 0U, 16U, provenance);
    if (!tag_write)
    {
        return std::unexpected(tag_write.error());
    }
    operations.push_back(*tag_write);
    return operations;
}

IRResult<std::vector<IROperationId>> append_write_mmx_register(
    IRModule& module,
    std::uint8_t index,
    IRValueId value,
    const X86TargetFeatures& features,
    IRProvenance provenance)
{
    auto view_result = describe_mmx_register(index, features);
    if (!view_result)
    {
        return std::unexpected(view_result.error());
    }
    const auto* ir_value = module.find_value(value);
    const auto* value_type = ir_value != nullptr ? module.find_type(ir_value->type) : nullptr;
    if (value_type == nullptr || value_type->bit_width != 64U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_type, "MMX destination value must be exactly 64 bits."));
    }
    auto low_write = append_write_state(module, view_result->storage, value, provenance);
    if (!low_write)
    {
        return std::unexpected(low_write.error());
    }
    auto exponent_write = append_u64_state_write(
        module,
        X86StateBank::x87_physical,
        static_cast<std::uint32_t>(index) * 80U + 64U,
        16U,
        0xFFFFU,
        "mmx.exponent.ones",
        provenance,
        80U);
    if (!exponent_write)
    {
        return std::unexpected(exponent_write.error());
    }
    return std::vector<IROperationId>{*low_write, *exponent_write};
}

IRResult<IROperationId> append_emms_state(
    IRModule& module,
    IRProvenance provenance)
{
    return append_u64_state_write(
        module,
        X86StateBank::x87_tag,
        0U,
        16U,
        0xFFFFU,
        "x87.tags.empty",
        provenance);
}

X86StateSlice describe_x87_control_word() noexcept
{
    return make_slice(X86StateBank::x87_control, 0, 16, 16);
}

X86StateSlice describe_x87_status_word() noexcept
{
    return make_slice(X86StateBank::x87_status, 0, 16, 16);
}

X86StateSlice describe_x87_tag_word() noexcept
{
    return make_slice(X86StateBank::x87_tag, 0, 16, 16);
}

X86StateSlice describe_x87_top_field() noexcept
{
    return make_slice(X86StateBank::x87_status, 11, 3, 16);
}

IRResult<X86StateSlice> describe_x87_tag_entry(std::uint8_t physical_index)
{
    if (physical_index >= 8U)
    {
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "x87 tag entry index must be 0-7."));
    }
    return make_slice(X86StateBank::x87_tag, static_cast<std::uint32_t>(physical_index) * 2U, 2U, 16U);
}

X86StateSlice describe_mxcsr() noexcept
{
    return make_slice(X86StateBank::mxcsr, 0, 32, 32);
}

X86StateSlice describe_x87_instruction_pointer() noexcept
{
    return make_slice(X86StateBank::x87_instruction_pointer, 0U, 64U, 64U);
}

X86StateSlice describe_x87_data_pointer() noexcept
{
    return make_slice(X86StateBank::x87_data_pointer, 0U, 64U, 64U);
}

X86StateSlice describe_x87_opcode() noexcept
{
    return make_slice(X86StateBank::x87_opcode, 0U, 16U, 16U);
}

X86StateSlice describe_descriptor_table_register(X86DescriptorTableRegister reg) noexcept
{
    const auto index = static_cast<std::uint32_t>(reg);
    return make_slice(X86StateBank::descriptor_table, index * 80U, 80U, 80U);
}

X86StateSlice describe_task_register_selector(X86TaskRegisterSelector reg) noexcept
{
    const auto index = static_cast<std::uint32_t>(reg);
    return make_slice(X86StateBank::task_register_selector, index * 16U, 16U, 16U);
}

X86StateSlice describe_xcr0() noexcept
{
    return make_slice(X86StateBank::xcr, 0U, 64U, 64U);
}

IRResult<X86StateSlice> describe_control_register(std::uint8_t index)
{
    switch (index)
    {
    case 0:
    case 2:
    case 3:
    case 4:
    case 8:
        return make_slice(X86StateBank::control_register,
                          static_cast<std::uint32_t>(index) * 64U, 64U, 64U);
    default:
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "CR index is reserved or unsupported in this model."));
    }
}

IRResult<X86StateSlice> describe_debug_register(std::uint8_t index)
{
    switch (index)
    {
    case 0:
    case 1:
    case 2:
    case 3:
    case 6:
    case 7:
        return make_slice(X86StateBank::debug_register,
                          static_cast<std::uint32_t>(index) * 64U, 64U, 64U);
    default:
        return std::unexpected(make_error(IRErrorCode::invalid_argument, "DR index is reserved or unsupported in this model."));
    }
}

} // namespace e3fc::ir::x86_64
