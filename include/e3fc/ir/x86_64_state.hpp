#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "e3fc/ir/ir.hpp"

namespace e3fc::ir::x86_64
{

enum class X86StateBank : std::uint8_t
{
    gpr,
    instruction_pointer,
    rflags,
    segment_selector,
    segment_base,
    x87_physical,
    x87_control,
    x87_status,
    x87_tag,
    x87_instruction_pointer,
    x87_data_pointer,
    x87_opcode,
    mxcsr,
    vector,
    opmask,
    control_register,
    debug_register,
    descriptor_table,
    task_register_selector,
    xcr,
};

enum class X86WriteBehavior : std::uint8_t
{
    preserve_unwritten_bits,
    zero_extend_to_storage_width,
};

struct X86StateSlice
{
    X86StateBank bank = X86StateBank::gpr;
    std::uint32_t bit_offset = 0;
    std::uint32_t bit_width = 0;
    std::uint32_t storage_width = 0;
    X86WriteBehavior write_behavior = X86WriteBehavior::preserve_unwritten_bits;
};

enum class X86Gpr : std::uint8_t
{
    rax, eax, ax, al, ah,
    rbx, ebx, bx, bl, bh,
    rcx, ecx, cx, cl, ch,
    rdx, edx, dx, dl, dh,
    rsp, esp, sp, spl,
    rbp, ebp, bp, bpl,
    rsi, esi, si, sil,
    rdi, edi, di, dil,
    r8, r8d, r8w, r8b,
    r9, r9d, r9w, r9b,
    r10, r10d, r10w, r10b,
    r11, r11d, r11w, r11b,
    r12, r12d, r12w, r12b,
    r13, r13d, r13w, r13b,
    r14, r14d, r14w, r14b,
    r15, r15d, r15w, r15b,
    rip, eip, ip,
};

struct X86GprView
{
    X86StateSlice storage;
    std::uint8_t physical_index = 0;
    bool high_byte_register = false;
    bool requires_rex = false;
};

struct X86RegisterEncodingContext
{
    bool rex_present = false;
    bool vex_present = false;
};

[[nodiscard]] IRResult<X86GprView> describe_gpr(X86Gpr reg);
[[nodiscard]] IRResult<void> validate_register_encoding(
    X86Gpr reg,
    X86RegisterEncodingContext context);

[[nodiscard]] std::string_view to_string(X86StateBank bank) noexcept;
[[nodiscard]] std::string_view to_string(X86Gpr reg) noexcept;

struct X86StateReadResult
{
    IRValueId value;
    IROperationId operation;
};

[[nodiscard]] IRResult<X86StateReadResult> append_read_state(
    IRModule& module,
    const X86StateSlice& slice,
    IRProvenance provenance = {},
    std::string debug_name = {});

[[nodiscard]] IRResult<IROperationId> append_write_state(
    IRModule& module,
    const X86StateSlice& slice,
    IRValueId value,
    IRProvenance provenance = {});

[[nodiscard]] IRResult<X86StateReadResult> append_read_gpr(
    IRModule& module,
    X86Gpr reg,
    IRProvenance provenance = {});

[[nodiscard]] IRResult<std::vector<IROperationId>> append_write_gpr(
    IRModule& module,
    X86Gpr reg,
    IRValueId value,
    IRProvenance provenance = {});

enum class X86Flag : std::uint8_t
{
    cf, pf, af, zf, sf, tf, interrupt_enable, direction, of,
    iopl, nt, rf, vm, ac, vif, vip, id,
};

[[nodiscard]] X86StateSlice describe_flag(X86Flag flag);
[[nodiscard]] X86StateSlice describe_eflags() noexcept;
[[nodiscard]] X86StateSlice describe_rflags() noexcept;
[[nodiscard]] std::string_view to_string(X86Flag flag) noexcept;
[[nodiscard]] IRResult<X86StateReadResult> append_read_flag(
    IRModule& module,
    X86Flag flag,
    IRProvenance provenance = {});
[[nodiscard]] IRResult<IROperationId> append_write_flag(
    IRModule& module,
    X86Flag flag,
    IRValueId value,
    IRProvenance provenance = {});

// Segment selectors and bases are separate architectural state. In 64-bit
// mode only FS and GS base values participate in ordinary linear address
// formation; the other legacy segment bases are treated as zero.
enum class X86Segment : std::uint8_t { es, cs, ss, ds, fs, gs };

[[nodiscard]] X86StateSlice describe_segment_selector(X86Segment segment);
[[nodiscard]] X86StateSlice describe_segment_base(X86Segment segment);
[[nodiscard]] std::string_view to_string(X86Segment segment) noexcept;

struct X86EffectiveAddress
{
    std::uint8_t address_size_bits = 64;
    std::optional<std::uint64_t> base;
    std::optional<std::uint64_t> index;
    std::uint8_t scale = 1;
    std::int64_t displacement = 0;
    bool instruction_pointer_relative = false;
    std::uint64_t next_instruction_pointer = 0;
    X86Segment segment = X86Segment::ds;
    std::uint64_t fs_base = 0;
    std::uint64_t gs_base = 0;
};

[[nodiscard]] IRResult<std::uint64_t> calculate_effective_address(
    const X86EffectiveAddress& address);
[[nodiscard]] bool is_canonical_linear_address(
    std::uint64_t address,
    std::uint8_t virtual_address_bits = 48) noexcept;

struct X86TargetFeatures
{
    bool mmx = false;
    bool sse = false;
    bool avx = false;
    bool avx512f = false;
    bool avx512vl = false;
    // Legacy extension profile. Fields are appended to preserve existing
    // five-field aggregate initializers from M2-M5.
    bool sse2 = false;
    bool sse3 = false;
    bool ssse3 = false;
    bool sse41 = false;
    bool sse42 = false;
    // AVX-family feature bits are appended to preserve earlier aggregate
    // initializers. They describe processor capability, not OS XSTATE enablement.
    bool avx2 = false;
    bool avx512bw = false;
    bool avx512dq = false;
    bool avx512cd = false;
};

enum class X86VectorEncoding : std::uint8_t
{
    legacy,
    vex,
    evex,
};

struct X86VectorView
{
    X86StateSlice storage;
    std::uint8_t physical_index = 0;
    std::uint16_t vector_width = 0;
};

[[nodiscard]] IRResult<X86VectorView> describe_vector_register(
    std::uint8_t index,
    std::uint16_t width_bits,
    const X86TargetFeatures& features);
[[nodiscard]] IRResult<void> validate_vector_encoding(
    const X86VectorView& view,
    X86VectorEncoding encoding,
    const X86TargetFeatures& features);

[[nodiscard]] IRResult<X86StateReadResult> append_read_vector(
    IRModule& module,
    const X86VectorView& view,
    IRProvenance provenance = {},
    std::string debug_name = {});

// Legacy SSE writes preserve bits above XMM. VEX/EVEX writes clear all bits
// above VL through the configured maximum architectural vector width. EVEX
// opmask merge/zero behavior is a separate lane-selection operation performed
// by the instruction lifter before this state write.
[[nodiscard]] IRResult<std::vector<IROperationId>> append_write_vector(
    IRModule& module,
    const X86VectorView& view,
    IRValueId value,
    X86VectorEncoding encoding,
    const X86TargetFeatures& features,
    IRProvenance provenance = {});

struct X86OpmaskView
{
    X86StateSlice storage;
    std::uint8_t physical_index = 0;
    std::uint8_t active_width = 64;
};

enum class X86OpmaskWritePolicy : std::uint8_t
{
    preserve_upper_bits,
    zero_extend_upper_bits,
};

[[nodiscard]] IRResult<std::vector<IROperationId>> append_write_opmask(
    IRModule& module,
    const X86OpmaskView& view,
    IRValueId value,
    X86OpmaskWritePolicy policy,
    IRProvenance provenance = {});

[[nodiscard]] IRResult<X86OpmaskView> describe_opmask_register(
    std::uint8_t index,
    std::uint8_t active_width,
    const X86TargetFeatures& features);

struct X86X87View
{
    X86StateSlice storage;
    std::uint8_t physical_index = 0;
    bool logical_stack_view = false;
    bool mmx_alias = false;
};

[[nodiscard]] IRResult<X86X87View> describe_x87_physical_register(std::uint8_t index);
[[nodiscard]] IRResult<X86X87View> describe_x87_stack_register(
    std::uint8_t logical_index,
    std::uint8_t top);
[[nodiscard]] IRResult<X86X87View> describe_mmx_register(
    std::uint8_t index,
    const X86TargetFeatures& features);
[[nodiscard]] IRResult<X86StateReadResult> append_read_mmx_register(
    IRModule& module,
    std::uint8_t index,
    const X86TargetFeatures& features,
    IRProvenance provenance = {});
// Every MMX instruction except EMMS sets x87 TOP to zero and marks all eight
// x87 tag fields valid. A destination-writing MMX instruction additionally
// writes ones to bits 79:64 of the corresponding physical x87 register.
[[nodiscard]] IRResult<std::vector<IROperationId>> append_enter_mmx_state(
    IRModule& module,
    IRProvenance provenance = {});
[[nodiscard]] IRResult<std::vector<IROperationId>> append_write_mmx_register(
    IRModule& module,
    std::uint8_t index,
    IRValueId value,
    const X86TargetFeatures& features,
    IRProvenance provenance = {});
[[nodiscard]] IRResult<IROperationId> append_emms_state(
    IRModule& module,
    IRProvenance provenance = {});
[[nodiscard]] X86StateSlice describe_x87_control_word() noexcept;
[[nodiscard]] X86StateSlice describe_x87_status_word() noexcept;
[[nodiscard]] X86StateSlice describe_x87_tag_word() noexcept;
[[nodiscard]] X86StateSlice describe_x87_top_field() noexcept;
[[nodiscard]] IRResult<X86StateSlice> describe_x87_tag_entry(std::uint8_t physical_index);
[[nodiscard]] X86StateSlice describe_x87_instruction_pointer() noexcept;
[[nodiscard]] X86StateSlice describe_x87_data_pointer() noexcept;
[[nodiscard]] X86StateSlice describe_x87_opcode() noexcept;
[[nodiscard]] X86StateSlice describe_mxcsr() noexcept;

enum class X86DescriptorTableRegister : std::uint8_t { gdtr, idtr };
enum class X86TaskRegisterSelector : std::uint8_t { ldtr, tr };
[[nodiscard]] X86StateSlice describe_descriptor_table_register(
    X86DescriptorTableRegister reg) noexcept;
[[nodiscard]] X86StateSlice describe_task_register_selector(
    X86TaskRegisterSelector reg) noexcept;
[[nodiscard]] X86StateSlice describe_xcr0() noexcept;

[[nodiscard]] IRResult<X86StateSlice> describe_control_register(std::uint8_t index);
[[nodiscard]] IRResult<X86StateSlice> describe_debug_register(std::uint8_t index);

} // namespace e3fc::ir::x86_64
