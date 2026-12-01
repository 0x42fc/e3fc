#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "e3fc/ir/ir.hpp"
#include "e3fc/ir/x86_64_state.hpp"

namespace e3fc::ir::x86_64
{

enum class X86AVXVectorOpcode : std::uint8_t
{
    // AVX floating-point arithmetic.
    add_ps,
    add_pd,
    subtract_ps,
    subtract_pd,
    multiply_ps,
    multiply_pd,
    divide_ps,
    divide_pd,

    // AVX2 / AVX-512 packed integer wrapping arithmetic.
    add_i8,
    add_i16,
    add_i32,
    add_i64,
    subtract_i8,
    subtract_i16,
    subtract_i32,
    subtract_i64,

    // AVX / AVX2 / AVX-512 bitwise operations.
    bit_and,
    bit_and_not,
    bit_or,
    bit_xor,
};

struct X86AVXVectorRegisterOperand
{
    std::uint8_t index = 0;
};

// The decoder adapter supplies a pointer-valued IR address. The lifter
// validates access width and carries memory ordering/volatility metadata.
struct X86AVXVectorMemoryOperand
{
    IRValueId address;
    std::uint16_t width_bits = 0;
    std::uint32_t alignment = 0;
    bool is_volatile = false;
};

using X86AVXVectorOperand = std::variant<
    X86AVXVectorRegisterOperand,
    X86AVXVectorMemoryOperand>;

struct X86AVXVectorInstruction
{
    IRSourceInstructionId source_instruction;
    std::uint64_t address = 0;
    std::uint64_t next_instruction_address = 0;
    X86AVXVectorOpcode opcode = X86AVXVectorOpcode::add_ps;
    X86VectorEncoding encoding = X86VectorEncoding::vex;
    // Width recorded by the decoder adapter after interpreting VEX.L or
    // EVEX.L'L. The lifter validates that it is legal for the encoding.
    std::uint16_t vector_width_bits = 128;
    std::uint16_t encoded_vector_width_bits = 128;
    bool lock_prefix = false;
    // EVEX.b has distinct meanings. Exactly one may be selected: broadcast
    // for a memory source, or embedded rounding/SAE for supported FP forms.
    bool embedded_broadcast = false;
    bool embedded_rounding = false;
    bool suppress_all_exceptions = false;
    std::uint8_t rounding_mode = 0;
    std::optional<std::uint8_t> opmask_register;
    bool zeroing_mask = false;
    // VEX has no predicate mask, broadcast, or embedded rounding fields.
    std::vector<X86AVXVectorOperand> operands;
};

// CPU CPUID capability is not enough to execute AVX-family instructions.
// These fields describe the OSXSAVE/XCR0 execution state supplied by the
// analysis environment. They are deliberately separate from CPUID features.
struct X86AVXExecutionState
{
    bool xsave_supported = false;
    bool osxsave_enabled = false;
    bool osxmmexcpt_enabled = false;
    bool xmm_state_enabled = false;       // XCR0 bit 1
    bool ymm_state_enabled = false;       // XCR0 bit 2
    bool opmask_state_enabled = false;    // XCR0 bit 5
    bool zmm_hi256_state_enabled = false; // XCR0 bit 6
    bool hi16_zmm_state_enabled = false;  // XCR0 bit 7
};

struct X86AVXLiftContext
{
    IRValueId memory_state;
    X86TargetFeatures features;
    X86AVXExecutionState execution_state;
};

struct X86AVXLiftResult
{
    std::vector<IROperationId> operations;
    std::optional<IRValueId> value;
    IRValueId memory_state;
    IRSemanticStatus semantic_status = IRSemanticStatus::exact;
};

class X86AVXInstructionLifter
{
public:
    // M7 implements the documented AVX/AVX2/AVX-512 subset. It is
    // transactional: rejected records leave module and memory state intact.
    [[nodiscard]] IRResult<X86AVXLiftResult> lift(
        IRModule& module,
        const X86AVXVectorInstruction& instruction,
        X86AVXLiftContext& context) const;
};

[[nodiscard]] std::string_view to_string(X86AVXVectorOpcode opcode) noexcept;

} // namespace e3fc::ir::x86_64
