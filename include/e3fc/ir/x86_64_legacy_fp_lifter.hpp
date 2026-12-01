#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "e3fc/ir/ir.hpp"
#include "e3fc/ir/x86_64_lifter.hpp"

namespace e3fc::ir::x86_64
{

enum class X86FpRegisterClass : std::uint8_t
{
    x87_stack,
    mmx,
    xmm,
};

struct X86FpRegisterOperand
{
    X86FpRegisterClass register_class = X86FpRegisterClass::xmm;
    std::uint8_t index = 0;
};

// The decoder adapter resolves an effective address to a pointer-valued IR
// value. Address calculation itself remains owned by the decoder/analysis
// adapter; the lifter owns the memory token, access width and access effects.
struct X86LegacyFpMemoryOperand
{
    IRValueId address;
    std::uint16_t width_bits = 0;
    std::uint32_t alignment = 0;
    bool is_volatile = false;
};

using X86LegacyFpOperand = std::variant<
    X86FpRegisterOperand,
    X86LegacyFpMemoryOperand>;

enum class X86LegacyFpOpcode : std::uint8_t
{
    // x87 register-stack subset.
    x87_fld,
    x87_fst,
    x87_fstp,
    x87_fxch,
    x87_fld1,
    x87_fldz,
    x87_fadd,
    x87_fsub,
    x87_fsubr,
    x87_fmul,
    x87_fdiv,
    x87_fdivr,
    x87_faddp,
    x87_fsubp,
    x87_fsubrp,
    x87_fmulp,
    x87_fdivp,
    x87_fdivrp,

    // MMX moves, packed wrapping add/subtract, and packed logical operations.
    mmx_movq,
    mmx_paddb,
    mmx_paddw,
    mmx_paddd,
    mmx_psubb,
    mmx_psubw,
    mmx_psubd,
    mmx_pand,
    mmx_pandn,
    mmx_por,
    mmx_pxor,
    mmx_emms,

    // Legacy 128-bit SSE/SSE2 data movement.
    sse_movaps,
    sse_movups,
    sse_movapd,
    sse_movupd,
    sse_movdqa,
    sse_movdqu,

    // Packed and scalar-lane floating-point arithmetic.
    sse_addps,
    sse_subps,
    sse_mulps,
    sse_divps,
    sse_addpd,
    sse_subpd,
    sse_mulpd,
    sse_divpd,
    sse_addss,
    sse_subss,
    sse_mulss,
    sse_divss,
    sse_addsd,
    sse_subsd,
    sse_mulsd,
    sse_divsd,

    // Legacy SSE/SSE2 bitwise operations.
    sse_andps,
    sse_andnps,
    sse_orps,
    sse_xorps,
    sse_andpd,
    sse_andnpd,
    sse_orpd,
    sse_xorpd,
};

struct X86LegacyFpInstruction
{
    IRSourceInstructionId source_instruction;
    std::uint64_t address = 0;
    std::uint64_t next_instruction_address = 0;
    X86LegacyFpOpcode opcode = X86LegacyFpOpcode::sse_movups;
    X86MandatoryPrefix mandatory_prefix = X86MandatoryPrefix::none;
    bool lock_prefix = false;
    bool vex_or_evex_encoded = false;
    std::vector<X86LegacyFpOperand> operands;
};

struct X86LegacyFpLiftContext
{
    IRValueId memory_state;
    X86TargetFeatures features;
};

struct X86LegacyFpLiftResult
{
    std::vector<IROperationId> operations;
    std::optional<IRValueId> value;
    IRValueId memory_state;
    IRSemanticStatus semantic_status = IRSemanticStatus::exact;
};

class X86LegacyFpInstructionLifter
{
public:
    // M6 accepts legacy x87, MMX and 128-bit SSE/SSE2 forms only. It is
    // transactional: rejected adapter records leave the module and memory
    // token unchanged.
    [[nodiscard]] IRResult<X86LegacyFpLiftResult> lift(
        IRModule& module,
        const X86LegacyFpInstruction& instruction,
        X86LegacyFpLiftContext& context) const;
};

[[nodiscard]] std::string_view to_string(X86LegacyFpOpcode opcode) noexcept;

} // namespace e3fc::ir::x86_64
