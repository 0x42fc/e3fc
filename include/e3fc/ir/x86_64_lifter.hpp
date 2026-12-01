#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

#include "e3fc/ir/ir.hpp"
#include "e3fc/ir/x86_64_state.hpp"

namespace e3fc::ir::x86_64
{

enum class X86ScalarOpcode : std::uint8_t
{
    nop,
    mov,
    movzx,
    movsx,
    movsxd,
    lea,
    add,
    adc,
    sub,
    sbb,
    cmp,
    test,
    bit_and,
    bit_or,
    bit_xor,
    increment,
    decrement,
    negate,
    bit_not,
    exchange,
    multiply_unsigned,
    multiply_signed,
    divide_unsigned,
    divide_signed,
    shift_left,
    shift_right_logical,
    shift_right_arithmetic,
    rotate_left,
    rotate_right,
    rotate_carry_left,
    rotate_carry_right,
    double_shift_left,
    double_shift_right,
    bit_test,
    bit_test_set,
    bit_test_reset,
    bit_test_complement,
    bit_scan_forward,
    bit_scan_reverse,
    count_leading_zeros,
    count_trailing_zeros,
    population_count,
    xadd,
    compare_exchange,
    conditional_move,
    set_condition,
    push,
    pop,
    call,
    jump,
    conditional_jump,
    ret,
    unknown,
    // Appended to preserve the numeric values of the original M4 opcodes.
    bit_and_not,
    bit_field_extract,
    bit_low_set_isolate,
    bit_low_set_mask,
    bit_low_set_reset,
    bit_zero_high,
    parallel_bit_deposit,
    parallel_bit_extract,
    multiply_unsigned_double,
    rotate_right_no_flags,
    shift_left_no_flags,
    shift_right_logical_no_flags,
    shift_right_arithmetic_no_flags,
    byte_swap,
    add_with_carry_flag,
    add_with_overflow_flag,
};

// Preserve the original M4 scalar-opcode values for adapters and serialized
// development artifacts. M5 BMI opcodes are appended after the M4 range.
static_assert(static_cast<std::uint8_t>(X86ScalarOpcode::unknown) == 52U);

enum class X86ConditionCode : std::uint8_t
{
    overflow,
    not_overflow,
    below,
    above_or_equal,
    equal,
    not_equal,
    below_or_equal,
    above,
    sign,
    not_sign,
    parity,
    not_parity,
    less,
    greater_or_equal,
    less_or_equal,
    greater,
};

enum class X86MandatoryPrefix : std::uint8_t
{
    none,
    operand_size_66,
    repne_f2,
    rep_f3,
};

enum class X86ImmediateExtension : std::uint8_t
{
    none,
    zero_extend,
    sign_extend,
};

struct X86ScalarRegisterOperand
{
    X86Gpr reg = X86Gpr::rax;
};

struct X86ScalarImmediateOperand
{
    std::uint64_t raw_value = 0;
    std::uint8_t encoded_width_bits = 0;
    X86ImmediateExtension extension = X86ImmediateExtension::none;
};

struct X86ScalarRelativeOperand
{
    std::uint64_t target_address = 0;
};

struct X86ScalarMemoryOperand
{
    std::uint16_t width_bits = 0;
    std::optional<X86Gpr> base;
    std::optional<X86Gpr> index;
    std::uint8_t scale = 1;
    std::int64_t displacement = 0;
    std::uint8_t address_size_bits = 64;
    bool instruction_pointer_relative = false;
    std::uint64_t next_instruction_pointer = 0;
    X86Segment segment = X86Segment::ds;
    std::uint32_t alignment = 0;
    bool is_volatile = false;
};

using X86ScalarOperand = std::variant<
    X86ScalarRegisterOperand,
    X86ScalarImmediateOperand,
    X86ScalarRelativeOperand,
    X86ScalarMemoryOperand>;

// This is the stable adapter contract between the decoder and the lifter.
// A future decoder adapter should map a decoded instruction into this form
// without changing the decoder's public representation.
struct X86ScalarInstruction
{
    IRSourceInstructionId source_instruction;
    std::uint64_t address = 0;
    std::uint64_t next_instruction_address = 0;
    X86ScalarOpcode opcode = X86ScalarOpcode::unknown;
    std::uint16_t operand_width_bits = 0;
    std::uint8_t address_size_bits = 64;
    X86ConditionCode condition = X86ConditionCode::equal;
    std::uint16_t stack_adjustment_bytes = 0;
    bool lock_prefix = false;
    bool rex_prefix_present = false;
    bool rex_w = false;
    // BMI1/BMI2 instructions use VEX-encoded GPR forms. These are not vector
    // instructions; the VEX.L bit is architecturally required to be zero.
    bool vex_encoded = false;
    bool vex_l = false;
    bool vex_w = false;
    // Mandatory legacy prefix selected by the decoder's prefix classifier.
    // This is distinct from operand_width_bits: 66 is a mandatory opcode
    // prefix for ADCX, not a request for a 16-bit ADCX operand.
    X86MandatoryPrefix mandatory_prefix = X86MandatoryPrefix::none;
    // Shift/rotate counts are explicit adapter operands: imm8 or CL.
    std::vector<X86ScalarOperand> operands;
};

struct X86ScalarLiftContext
{
    // A valid memory_state value is mandatory. Every load consumes it; every
    // store or conservative memory clobber replaces it with a new token.
    IRValueId memory_state;
};

struct X86ScalarLiftResult
{
    std::vector<IROperationId> operations;
    // Present only when the instruction has one canonical scalar result.
    // Multi-destination instructions (for example MULX or DIV/IDIV) leave it empty;
    // all architectural register and memory effects remain in `operations`.
    std::optional<IRValueId> value;
    IRValueId memory_state;
    IRSemanticStatus semantic_status = IRSemanticStatus::exact;
};

[[nodiscard]] IRResult<IRValueId> create_memory_state_input(
    IRModule& module,
    std::string debug_name = "memory.entry");

class X86ScalarInstructionLifter
{
public:
    // Each instruction is lifted transactionally. On failure, the module and
    // context are rolled back to their exact pre-call state.
    [[nodiscard]] IRResult<X86ScalarLiftResult> lift(
        IRModule& module,
        const X86ScalarInstruction& instruction,
        X86ScalarLiftContext& context) const;
};

[[nodiscard]] std::string_view to_string(X86ScalarOpcode opcode) noexcept;
[[nodiscard]] std::string_view to_string(X86ConditionCode condition) noexcept;

} // namespace e3fc::ir::x86_64
