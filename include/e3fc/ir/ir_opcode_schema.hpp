#pragma once

#include <cstddef>
#include <limits>
#include <cstdint>

#include "e3fc/ir/ir.hpp"

namespace e3fc::ir
{

enum class IROperationResultPolicy : std::uint8_t
{
    required,
    forbidden,
    optional,
};

struct IROpcodeSchema
{
    std::size_t minimum_operands = 0;
    std::size_t maximum_operands = 0;
    IROperationResultPolicy result_policy = IROperationResultPolicy::optional;
    bool additional_results_allowed = false;
};

// Shared by the IR builder and verifier. Keeping the opcode shape in one
// constexpr table prevents acceptance rules from drifting away from verifier
// rules as new operations are added.
[[nodiscard]] constexpr IROpcodeSchema ir_opcode_schema(IROpcode opcode) noexcept
{
    using Policy = IROperationResultPolicy;
    constexpr std::size_t many = std::numeric_limits<std::size_t>::max();

    switch (opcode)
    {
    case IROpcode::nop: return {0, 0, Policy::forbidden};
    case IROpcode::copy:
    case IROpcode::bit_not:
    case IROpcode::negate:
    case IROpcode::population_count:
    case IROpcode::count_leading_zeros:
    case IROpcode::count_trailing_zeros:
    case IROpcode::byte_swap:
    case IROpcode::zero_extend:
    case IROpcode::sign_extend:
    case IROpcode::truncate:
    case IROpcode::bitcast:
    case IROpcode::extract_bits:
        return {1, 1, Policy::required};
    case IROpcode::load: return {2, 2, Policy::required};
    case IROpcode::read_state: return {0, 0, Policy::required};
    case IROpcode::add:
    case IROpcode::subtract:
    case IROpcode::multiply:
    case IROpcode::unsigned_divide:
    case IROpcode::signed_divide:
    case IROpcode::unsigned_remainder:
    case IROpcode::signed_remainder:
    case IROpcode::bit_and:
    case IROpcode::bit_or:
    case IROpcode::bit_xor:
    case IROpcode::bit_and_not:
    case IROpcode::bit_field_extract:
    case IROpcode::zero_high_bits:
    case IROpcode::parallel_bit_deposit:
    case IROpcode::parallel_bit_extract:
    case IROpcode::shift_left:
    case IROpcode::logical_shift_right:
    case IROpcode::arithmetic_shift_right:
    case IROpcode::rotate_left:
    case IROpcode::rotate_right:
    case IROpcode::concat:
    case IROpcode::equal:
    case IROpcode::not_equal:
    case IROpcode::unsigned_less_than:
    case IROpcode::unsigned_less_equal:
    case IROpcode::signed_less_than:
    case IROpcode::signed_less_equal:
    case IROpcode::floating_add:
    case IROpcode::floating_subtract:
    case IROpcode::floating_multiply:
    case IROpcode::floating_divide:
    case IROpcode::insert_bits:
        return {2, 2, Policy::required};
    case IROpcode::rotate_carry_left:
    case IROpcode::rotate_carry_right:
        return {3, 3, Policy::required, true};
    case IROpcode::select: return {3, 3, Policy::required};
    case IROpcode::store: return {3, 3, Policy::required};
    case IROpcode::conditional_store: return {4, 4, Policy::required};
    case IROpcode::atomic_rmw:
        // Unary memory RMWs consume only memory-state and address. Binary
        // and compare-exchange forms additionally consume data operands.
        return {2, 4, Policy::required, true};
    case IROpcode::write_state: return {1, 1, Policy::forbidden};
    case IROpcode::call: return {1, many, Policy::optional};
    case IROpcode::jump: return {0, 1, Policy::forbidden};
    case IROpcode::conditional_branch: return {1, 1, Policy::forbidden};
    case IROpcode::return_from_function: return {0, 1, Policy::forbidden};
    case IROpcode::intrinsic: return {0, many, Policy::optional, true};
    case IROpcode::phi: return {0, many, Policy::required};
    case IROpcode::unknown_effect: return {0, many, Policy::forbidden};
    }

    return {0, many, Policy::optional};
}

} // namespace e3fc::ir
