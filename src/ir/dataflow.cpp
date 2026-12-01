#include "e3fc/ir/dataflow.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace e3fc::ir
{
namespace
{

[[nodiscard]] IRError make_error(IRErrorCode code, std::string message)
{
    return IRError{code, std::move(message)};
}

[[nodiscard]] std::size_t word_count(std::uint32_t width) noexcept
{
    return (static_cast<std::size_t>(width) + 63U) / 64U;
}

[[nodiscard]] std::uint64_t final_word_mask(std::uint32_t width) noexcept
{
    const auto remainder = width % 64U;
    return remainder == 0U ? std::numeric_limits<std::uint64_t>::max()
                           : (std::uint64_t{1} << remainder) - 1U;
}

void normalize_words(std::vector<std::uint64_t>& words, std::uint32_t width)
{
    words.resize(word_count(width), 0U);
    if (!words.empty()) words.back() &= final_word_mask(width);
}

[[nodiscard]] BitVectorLiteral make_literal(
    std::uint32_t width,
    std::vector<std::uint64_t> words)
{
    normalize_words(words, width);
    return BitVectorLiteral{width, std::move(words)};
}

[[nodiscard]] bool get_bit(const BitVectorLiteral& value, std::uint32_t index) noexcept
{
    const auto word = static_cast<std::size_t>(index / 64U);
    const auto offset = index % 64U;
    return word < value.words.size() && ((value.words[word] >> offset) & 1U) != 0U;
}

void set_bit(std::vector<std::uint64_t>& words, std::uint32_t index, bool bit)
{
    const auto word = static_cast<std::size_t>(index / 64U);
    const auto mask = std::uint64_t{1} << (index % 64U);
    if (bit) words[word] |= mask;
    else words[word] &= ~mask;
}

[[nodiscard]] bool is_zero(const BitVectorLiteral& value) noexcept
{
    return std::all_of(value.words.begin(), value.words.end(),
        [](std::uint64_t word) { return word == 0U; });
}

[[nodiscard]] bool same_literal(
    const BitVectorLiteral& left,
    const BitVectorLiteral& right) noexcept
{
    return left.bit_width == right.bit_width && left.words == right.words;
}

[[nodiscard]] std::optional<std::uint64_t> as_u64(const BitVectorLiteral& value) noexcept
{
    if (value.bit_width == 0U || value.bit_width > 64U || value.words.empty()) return std::nullopt;
    return value.words.front() & (value.bit_width == 64U
        ? std::numeric_limits<std::uint64_t>::max()
        : (std::uint64_t{1} << value.bit_width) - 1U);
}

[[nodiscard]] std::optional<std::int64_t> as_s64(const BitVectorLiteral& value) noexcept
{
    const auto raw = as_u64(value);
    if (!raw.has_value()) return std::nullopt;
    std::uint64_t extended = *raw;
    if (value.bit_width < 64U && get_bit(value, value.bit_width - 1U))
        extended |= ~((std::uint64_t{1} << value.bit_width) - 1U);
    return std::bit_cast<std::int64_t>(extended);
}

[[nodiscard]] int compare_unsigned(
    const BitVectorLiteral& left,
    const BitVectorLiteral& right) noexcept
{
    for (std::size_t index = left.words.size(); index > 0U; --index)
    {
        const auto a = left.words[index - 1U];
        const auto b = right.words[index - 1U];
        if (a < b) return -1;
        if (a > b) return 1;
    }
    return 0;
}

[[nodiscard]] BitVectorLiteral add_bits(
    const BitVectorLiteral& left,
    const BitVectorLiteral& right)
{
    std::vector<std::uint64_t> words(word_count(left.bit_width), 0U);
    std::uint64_t carry = 0U;
    for (std::size_t index = 0; index < words.size(); ++index)
    {
        const auto a = left.words[index];
        const auto b = right.words[index];
        const auto first = a + b;
        const bool carry_first = first < a;
        const auto second = first + carry;
        const bool carry_second = second < first;
        words[index] = second;
        carry = (carry_first || carry_second) ? 1U : 0U;
    }
    return make_literal(left.bit_width, std::move(words));
}

[[nodiscard]] BitVectorLiteral subtract_bits(
    const BitVectorLiteral& left,
    const BitVectorLiteral& right)
{
    std::vector<std::uint64_t> words(word_count(left.bit_width), 0U);
    std::uint64_t borrow = 0U;
    for (std::size_t index = 0; index < words.size(); ++index)
    {
        const auto a = left.words[index];
        const auto b = right.words[index];
        const auto first = a - b;
        const bool borrow_first = a < b;
        const auto second = first - borrow;
        const bool borrow_second = first < borrow;
        words[index] = second;
        borrow = (borrow_first || borrow_second) ? 1U : 0U;
    }
    return make_literal(left.bit_width, std::move(words));
}

[[nodiscard]] BitVectorLiteral bitwise_binary(
    const BitVectorLiteral& left,
    const BitVectorLiteral& right,
    IROpcode opcode)
{
    std::vector<std::uint64_t> words(word_count(left.bit_width), 0U);
    for (std::size_t index = 0; index < words.size(); ++index)
    {
        if (opcode == IROpcode::bit_and) words[index] = left.words[index] & right.words[index];
        else if (opcode == IROpcode::bit_or) words[index] = left.words[index] | right.words[index];
        else if (opcode == IROpcode::bit_xor) words[index] = left.words[index] ^ right.words[index];
        else if (opcode == IROpcode::bit_and_not) words[index] = ~left.words[index] & right.words[index];
    }
    return make_literal(left.bit_width, std::move(words));
}

[[nodiscard]] BitVectorLiteral bitwise_not(const BitVectorLiteral& input)
{
    auto words = input.words;
    for (auto& word : words) word = ~word;
    return make_literal(input.bit_width, std::move(words));
}

[[nodiscard]] BitVectorLiteral shift_bits(
    const BitVectorLiteral& input,
    std::uint64_t count,
    IROpcode opcode)
{
    const auto width = input.bit_width;
    std::vector<std::uint64_t> words(word_count(width), 0U);
    if (count >= width)
    {
        if (opcode == IROpcode::arithmetic_shift_right && get_bit(input, width - 1U))
            std::fill(words.begin(), words.end(), std::numeric_limits<std::uint64_t>::max());
        return make_literal(width, std::move(words));
    }

    const auto shift = static_cast<std::uint32_t>(count);
    for (std::uint32_t destination = 0; destination < width; ++destination)
    {
        bool bit = false;
        if (opcode == IROpcode::shift_left)
        {
            if (destination >= shift) bit = get_bit(input, destination - shift);
        }
        else
        {
            const auto source_index = static_cast<std::uint64_t>(destination) + count;
            if (source_index < width) bit = get_bit(input, static_cast<std::uint32_t>(source_index));
            else if (opcode == IROpcode::arithmetic_shift_right) bit = get_bit(input, width - 1U);
        }
        set_bit(words, destination, bit);
    }
    return make_literal(width, std::move(words));
}

[[nodiscard]] BitVectorLiteral rotate_bits(
    const BitVectorLiteral& input,
    std::uint64_t count,
    IROpcode opcode)
{
    const auto width = input.bit_width;
    std::vector<std::uint64_t> words(word_count(width), 0U);
    const auto amount = static_cast<std::uint32_t>(count % width);
    for (std::uint32_t destination = 0; destination < width; ++destination)
    {
        const auto source = opcode == IROpcode::rotate_left
            ? (destination + width - amount) % width
            : (destination + amount) % width;
        set_bit(words, destination, get_bit(input, source));
    }
    return make_literal(width, std::move(words));
}

[[nodiscard]] BitVectorLiteral concat_bits(
    const BitVectorLiteral& low,
    const BitVectorLiteral& high)
{
    const auto total_width = low.bit_width + high.bit_width;
    std::vector<std::uint64_t> words(word_count(total_width), 0U);
    for (std::uint32_t index = 0; index < low.bit_width; ++index)
        set_bit(words, index, get_bit(low, index));
    for (std::uint32_t index = 0; index < high.bit_width; ++index)
        set_bit(words, low.bit_width + index, get_bit(high, index));
    return make_literal(total_width, std::move(words));
}

[[nodiscard]] BitVectorLiteral extract_bits(
    const BitVectorLiteral& input,
    std::uint32_t offset,
    std::uint32_t width)
{
    std::vector<std::uint64_t> words(word_count(width), 0U);
    for (std::uint32_t index = 0; index < width; ++index)
        set_bit(words, index, get_bit(input, offset + index));
    return make_literal(width, std::move(words));
}

[[nodiscard]] BitVectorLiteral extend_bits(
    const BitVectorLiteral& input,
    std::uint32_t width,
    bool sign_extend)
{
    std::vector<std::uint64_t> words(word_count(width), 0U);
    for (std::uint32_t index = 0; index < input.bit_width; ++index)
        set_bit(words, index, get_bit(input, index));
    if (sign_extend && get_bit(input, input.bit_width - 1U))
    {
        for (std::uint32_t index = input.bit_width; index < width; ++index)
            set_bit(words, index, true);
    }
    return make_literal(width, std::move(words));
}

[[nodiscard]] std::optional<BitVectorLiteral> evaluate_constant_operation(
    const IRModule& module,
    const IROperation& operation,
    const std::vector<IRValueDataFlowFact>& facts)
{
    if (!operation.result.has_value()) return std::nullopt;
    const auto* result_value = module.find_value(*operation.result);
    const auto* result_type = result_value != nullptr ? module.find_type(result_value->type) : nullptr;
    if (result_type == nullptr || (result_type->kind != IRTypeKind::bit_vector &&
        result_type->kind != IRTypeKind::mask && result_type->kind != IRTypeKind::pointer))
        return std::nullopt;
    const auto width = result_type->bit_width;

    std::vector<const BitVectorLiteral*> operands;
    operands.reserve(operation.operands.size());
    for (const auto operand_id : operation.operands)
    {
        if (!operand_id.valid()) return std::nullopt;
        const auto index = static_cast<std::size_t>(operand_id.value() - 1U);
        if (index >= facts.size() || facts[index].value != operand_id ||
            facts[index].lattice != IRValueLatticeKind::constant || !facts[index].constant.has_value())
            return std::nullopt;
        operands.push_back(&*facts[index].constant);
    }
    const auto operand = [&operands](std::size_t index) -> const BitVectorLiteral&
    {
        return *operands[index];
    };

    switch (operation.opcode)
    {
    case IROpcode::copy:
    case IROpcode::bitcast:
        if (operands.size() == 1U && operand(0).bit_width == width) return operand(0);
        return std::nullopt;
    case IROpcode::add:
        if (operands.size() == 2U && operand(0).bit_width == width && operand(1).bit_width == width)
            return add_bits(operand(0), operand(1));
        return std::nullopt;
    case IROpcode::subtract:
        if (operands.size() == 2U && operand(0).bit_width == width && operand(1).bit_width == width)
            return subtract_bits(operand(0), operand(1));
        return std::nullopt;
    case IROpcode::multiply:
        if (operands.size() == 2U && width <= 64U)
        {
            const auto a = as_u64(operand(0));
            const auto b = as_u64(operand(1));
            if (a && b) return BitVectorLiteral::from_u64(width, *a * *b).value();
        }
        return std::nullopt;
    case IROpcode::unsigned_divide:
    case IROpcode::unsigned_remainder:
    case IROpcode::signed_divide:
    case IROpcode::signed_remainder:
        if (operands.size() == 2U && width <= 64U)
        {
            const auto divisor_unsigned = as_u64(operand(1));
            if (!divisor_unsigned || *divisor_unsigned == 0U) return std::nullopt;
            std::uint64_t result = 0U;
            if (operation.opcode == IROpcode::unsigned_divide)
            {
                const auto dividend = as_u64(operand(0));
                if (!dividend) return std::nullopt;
                result = *dividend / *divisor_unsigned;
            }
            else if (operation.opcode == IROpcode::unsigned_remainder)
            {
                const auto dividend = as_u64(operand(0));
                if (!dividend) return std::nullopt;
                result = *dividend % *divisor_unsigned;
            }
            else
            {
                const auto dividend = as_s64(operand(0));
                const auto divisor = as_s64(operand(1));
                if (!dividend || !divisor || *divisor == 0 ||
                    (*dividend == std::numeric_limits<std::int64_t>::min() && *divisor == -1))
                    return std::nullopt;
                const auto signed_result = operation.opcode == IROpcode::signed_divide
                    ? *dividend / *divisor : *dividend % *divisor;
                result = std::bit_cast<std::uint64_t>(signed_result);
            }
            return BitVectorLiteral::from_u64(width, result).value();
        }
        return std::nullopt;
    case IROpcode::bit_and:
    case IROpcode::bit_or:
    case IROpcode::bit_xor:
    case IROpcode::bit_and_not:
        if (operands.size() == 2U && operand(0).bit_width == width && operand(1).bit_width == width)
            return bitwise_binary(operand(0), operand(1), operation.opcode);
        return std::nullopt;
    case IROpcode::bit_not:
        if (operands.size() == 1U && operand(0).bit_width == width) return bitwise_not(operand(0));
        return std::nullopt;
    case IROpcode::negate:
        if (operands.size() == 1U && operand(0).bit_width == width)
        {
            auto zero = BitVectorLiteral::from_u64(width, 0U);
            if (zero) return subtract_bits(*zero, operand(0));
        }
        return std::nullopt;
    case IROpcode::shift_left:
    case IROpcode::logical_shift_right:
    case IROpcode::arithmetic_shift_right:
        if (operands.size() == 2U && operand(0).bit_width == width)
        {
            const auto count = as_u64(operand(1));
            if (count) return shift_bits(operand(0), *count, operation.opcode);
        }
        return std::nullopt;
    case IROpcode::rotate_left:
    case IROpcode::rotate_right:
        if (operands.size() == 2U && operand(0).bit_width == width)
        {
            const auto count = as_u64(operand(1));
            if (count) return rotate_bits(operand(0), *count, operation.opcode);
        }
        return std::nullopt;
    case IROpcode::concat:
        if (operands.size() == 2U && operand(0).bit_width + operand(1).bit_width == width)
            return concat_bits(operand(0), operand(1));
        return std::nullopt;
    case IROpcode::extract_bits:
        if (operands.size() == 1U)
        {
            const auto* attributes = std::get_if<IRBitSliceAttributes>(&operation.attributes);
            if (attributes != nullptr && attributes->bit_offset <= operand(0).bit_width &&
                width <= operand(0).bit_width - attributes->bit_offset)
                return extract_bits(operand(0), attributes->bit_offset, width);
        }
        return std::nullopt;
    case IROpcode::zero_extend:
    case IROpcode::sign_extend:
        if (operands.size() == 1U && operand(0).bit_width <= width)
            return extend_bits(operand(0), width, operation.opcode == IROpcode::sign_extend);
        return std::nullopt;
    case IROpcode::truncate:
        if (operands.size() == 1U && operand(0).bit_width >= width)
            return extract_bits(operand(0), 0U, width);
        return std::nullopt;
    case IROpcode::insert_bits:
        if (operands.size() == 2U)
        {
            const auto* attributes = std::get_if<IRBitSliceAttributes>(&operation.attributes);
            if (attributes == nullptr || operand(0).bit_width != width ||
                attributes->bit_offset > width || operand(1).bit_width > width - attributes->bit_offset)
                return std::nullopt;
            auto words = operand(0).words;
            for (std::uint32_t index = 0; index < operand(1).bit_width; ++index)
                set_bit(words, attributes->bit_offset + index, get_bit(operand(1), index));
            return make_literal(width, std::move(words));
        }
        return std::nullopt;
    case IROpcode::equal:
    case IROpcode::not_equal:
    case IROpcode::unsigned_less_than:
    case IROpcode::unsigned_less_equal:
    case IROpcode::signed_less_than:
    case IROpcode::signed_less_equal:
        if (operands.size() == 2U && width == 1U && operand(0).bit_width == operand(1).bit_width)
        {
            bool result = false;
            const auto comparison = compare_unsigned(operand(0), operand(1));
            if (operation.opcode == IROpcode::equal) result = comparison == 0;
            else if (operation.opcode == IROpcode::not_equal) result = comparison != 0;
            else if (operation.opcode == IROpcode::unsigned_less_than) result = comparison < 0;
            else if (operation.opcode == IROpcode::unsigned_less_equal) result = comparison <= 0;
            else
            {
                const bool sign_a = get_bit(operand(0), operand(0).bit_width - 1U);
                const bool sign_b = get_bit(operand(1), operand(1).bit_width - 1U);
                const auto signed_comparison = sign_a != sign_b ? (sign_a ? -1 : 1) : comparison;
                result = operation.opcode == IROpcode::signed_less_than
                    ? signed_comparison < 0 : signed_comparison <= 0;
            }
            return BitVectorLiteral::from_u64(1U, result ? 1U : 0U).value();
        }
        return std::nullopt;
    case IROpcode::select:
        if (operands.size() == 3U && operand(1).bit_width == width && operand(2).bit_width == width)
        {
            return is_zero(operand(0)) ? operand(2) : operand(1);
        }
        return std::nullopt;
    case IROpcode::population_count:
        if (operands.size() == 1U && width <= 64U)
        {
            std::uint64_t count = 0U;
            for (const auto word : operand(0).words) count += static_cast<std::uint64_t>(std::popcount(word));
            return BitVectorLiteral::from_u64(width, count).value();
        }
        return std::nullopt;
    case IROpcode::count_leading_zeros:
        if (operands.size() == 1U && width <= 64U)
        {
            std::uint64_t count = 0U;
            for (std::uint32_t index = operand(0).bit_width; index > 0U; --index)
            {
                if (get_bit(operand(0), index - 1U)) break;
                ++count;
            }
            return BitVectorLiteral::from_u64(width, count).value();
        }
        return std::nullopt;
    case IROpcode::count_trailing_zeros:
        if (operands.size() == 1U && width <= 64U)
        {
            std::uint64_t count = 0U;
            for (std::uint32_t index = 0; index < operand(0).bit_width; ++index)
            {
                if (get_bit(operand(0), index)) break;
                ++count;
            }
            return BitVectorLiteral::from_u64(width, count).value();
        }
        return std::nullopt;
    case IROpcode::byte_swap:
        if (operands.size() == 1U && width == operand(0).bit_width && width % 8U == 0U)
        {
            std::vector<std::uint64_t> words(word_count(width), 0U);
            const auto bytes = width / 8U;
            for (std::uint32_t destination = 0; destination < bytes; ++destination)
            {
                const auto source = bytes - destination - 1U;
                for (std::uint32_t bit = 0; bit < 8U; ++bit)
                    set_bit(words, destination * 8U + bit, get_bit(operand(0), source * 8U + bit));
            }
            return make_literal(width, std::move(words));
        }
        return std::nullopt;
    default:
        break;
    }
    return std::nullopt;
}

[[nodiscard]] IRValueLatticeKind merge_lattice(
    IRValueLatticeKind current,
    IRValueLatticeKind incoming) noexcept
{
    if (incoming == IRValueLatticeKind::uninitialized) return current;
    if (current == IRValueLatticeKind::uninitialized) return incoming;
    if (current == IRValueLatticeKind::overdefined || incoming == IRValueLatticeKind::overdefined)
        return IRValueLatticeKind::overdefined;
    return current;
}

[[nodiscard]] IRValueDataFlowFact merge_fact(
    const IRValueDataFlowFact& current,
    const IRValueDataFlowFact& incoming)
{
    IRValueDataFlowFact result = current;
    if (incoming.lattice == IRValueLatticeKind::uninitialized) return result;
    if (current.lattice == IRValueLatticeKind::uninitialized)
    {
        result = incoming;
        return result;
    }
    if (current.lattice == IRValueLatticeKind::constant &&
        incoming.lattice == IRValueLatticeKind::constant &&
        current.constant.has_value() && incoming.constant.has_value())
    {
        if (same_literal(*current.constant, *incoming.constant)) return result;
        result.lattice = IRValueLatticeKind::overdefined;
        result.constant.reset();
        return result;
    }
    result.lattice = merge_lattice(current.lattice, incoming.lattice);
    if (result.lattice == IRValueLatticeKind::overdefined) result.constant.reset();
    return result;
}

[[nodiscard]] std::size_t fact_index(IRValueId value) noexcept
{
    return static_cast<std::size_t>(value.value() - 1U);
}

[[nodiscard]] const IRValueDataFlowFact* get_fact(
    const std::vector<IRValueDataFlowFact>& facts,
    IRValueId value) noexcept
{
    if (!value.valid() || fact_index(value) >= facts.size()) return nullptr;
    return &facts[fact_index(value)];
}

[[nodiscard]] std::optional<IRValueId> branch_condition(
    const IRModule& module,
    const IRSSABasicBlock& block)
{
    for (auto it = block.operations.rbegin(); it != block.operations.rend(); ++it)
    {
        const auto* operation = module.find_operation(*it);
        if (operation != nullptr && operation->opcode == IROpcode::conditional_branch &&
            !operation->operands.empty()) return operation->operands.front();
    }
    return std::nullopt;
}

[[nodiscard]] IRValueDataFlowFact evaluate_operation_lattice(
    const IRModule& module,
    const IROperation& operation,
    const std::vector<IRValueDataFlowFact>& facts,
    const std::unordered_set<std::uint32_t>& executable_predecessors,
    IRBasicBlockId block)
{
    IRValueDataFlowFact result;
    result.value = operation.result.value_or(IRValueId{});
    if (!operation.result.has_value()) return result;
    const auto* value = module.find_value(*operation.result);
    const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
    if (type != nullptr) result.known_bits.bit_width = type->bit_width;
    if (operation.opcode == IROpcode::phi)
    {
        const auto* attributes = std::get_if<IRPhiAttributes>(&operation.attributes);
        if (attributes == nullptr || attributes->predecessor_block_ids.size() != operation.operands.size())
        {
            result.lattice = IRValueLatticeKind::overdefined;
            return result;
        }
        bool saw_value = false;
        IRValueDataFlowFact merged;
        for (std::size_t index = 0; index < operation.operands.size(); ++index)
        {
            const auto predecessor = attributes->predecessor_block_ids[index];
            if (!executable_predecessors.contains(predecessor)) continue;
            const auto* incoming = get_fact(facts, operation.operands[index]);
            if (incoming == nullptr) continue;
            if (incoming->lattice == IRValueLatticeKind::uninitialized) continue;
            if (!saw_value)
            {
                merged = *incoming;
                saw_value = true;
            }
            else merged = merge_fact(merged, *incoming);
        }
        if (saw_value)
        {
            merged.value = result.value;
            return merged;
        }
        return result;
    }

    if (operation.opcode == IROpcode::select && operation.operands.size() == 3U)
    {
        const auto* condition = get_fact(facts, operation.operands[0]);
        const auto* when_true = get_fact(facts, operation.operands[1]);
        const auto* when_false = get_fact(facts, operation.operands[2]);
        if (condition != nullptr && condition->lattice == IRValueLatticeKind::constant &&
            condition->constant.has_value())
        {
            const auto* selected = is_zero(*condition->constant) ? when_false : when_true;
            if (selected != nullptr)
            {
                result.lattice = selected->lattice;
                result.constant = selected->constant;
                result.known_bits = selected->known_bits;
                result.unsigned_range = selected->unsigned_range;
                result.signed_range = selected->signed_range;
                return result;
            }
        }
        if (when_true != nullptr && when_false != nullptr &&
            when_true->lattice == IRValueLatticeKind::constant &&
            when_false->lattice == IRValueLatticeKind::constant &&
            when_true->constant.has_value() && when_false->constant.has_value() &&
            same_literal(*when_true->constant, *when_false->constant))
        {
            result.lattice = when_true->lattice;
            result.constant = when_true->constant;
            result.known_bits = when_true->known_bits;
            result.unsigned_range = when_true->unsigned_range;
            result.signed_range = when_true->signed_range;
            return result;
        }
    }

    bool any_uninitialized = false;
    bool all_constant = true;
    for (const auto operand_id : operation.operands)
    {
        const auto* operand_fact = get_fact(facts, operand_id);
        if (operand_fact == nullptr || operand_fact->lattice == IRValueLatticeKind::uninitialized)
            any_uninitialized = true;
        if (operand_fact == nullptr || operand_fact->lattice != IRValueLatticeKind::constant)
            all_constant = false;
    }
    if (any_uninitialized)
    {
        result.lattice = IRValueLatticeKind::uninitialized;
        return result;
    }
    if (all_constant && operation.semantic_status == IRSemanticStatus::exact &&
        operation.opcode != IROpcode::load && operation.opcode != IROpcode::call &&
        operation.opcode != IROpcode::intrinsic)
    {
        auto constant = evaluate_constant_operation(module, operation, facts);
        if (constant.has_value())
        {
            result.lattice = IRValueLatticeKind::constant;
            result.constant = std::move(constant);
            return result;
        }
    }
    result.lattice = IRValueLatticeKind::overdefined;
    (void)executable_predecessors;
    (void)block;
    return result;
}

[[nodiscard]] IRKnownBits unknown_known_bits(std::uint32_t width)
{
    const auto words = word_count(width);
    return IRKnownBits{width, std::vector<std::uint64_t>(words, 0U),
                       std::vector<std::uint64_t>(words, 0U)};
}

[[nodiscard]] IRKnownBits constant_known_bits(const BitVectorLiteral& constant)
{
    auto result = unknown_known_bits(constant.bit_width);
    result.known_one_bits = constant.words;
    result.known_zero_bits.resize(constant.words.size(), 0U);
    for (std::size_t index = 0; index < constant.words.size(); ++index)
        result.known_zero_bits[index] = ~constant.words[index];
    if (!result.known_zero_bits.empty())
        result.known_zero_bits.back() &= final_word_mask(constant.bit_width);
    return result;
}

[[nodiscard]] bool bit_known_zero(const IRKnownBits& bits, std::uint32_t index) noexcept
{
    const auto word = static_cast<std::size_t>(index / 64U);
    return word < bits.known_zero_bits.size() &&
        ((bits.known_zero_bits[word] >> (index % 64U)) & 1U) != 0U;
}

[[nodiscard]] bool bit_known_one(const IRKnownBits& bits, std::uint32_t index) noexcept
{
    const auto word = static_cast<std::size_t>(index / 64U);
    return word < bits.known_one_bits.size() &&
        ((bits.known_one_bits[word] >> (index % 64U)) & 1U) != 0U;
}

void set_known_bit(IRKnownBits& bits, std::uint32_t index, bool value)
{
    auto& words = value ? bits.known_one_bits : bits.known_zero_bits;
    words[index / 64U] |= std::uint64_t{1} << (index % 64U);
}

[[nodiscard]] std::uint8_t possible_bit_values(
    const IRKnownBits& bits,
    std::uint32_t index) noexcept
{
    if (bit_known_zero(bits, index)) return 1U;
    if (bit_known_one(bits, index)) return 2U;
    return 3U;
}

[[nodiscard]] IRKnownBits merge_known_bits(
    const IRKnownBits& left,
    const IRKnownBits& right)
{
    if (left.bit_width == 0U) return right;
    if (right.bit_width == 0U || left.bit_width != right.bit_width) return unknown_known_bits(left.bit_width);
    IRKnownBits result = unknown_known_bits(left.bit_width);
    for (std::size_t index = 0; index < result.known_zero_bits.size(); ++index)
    {
        result.known_zero_bits[index] = left.known_zero_bits[index] & right.known_zero_bits[index];
        result.known_one_bits[index] = left.known_one_bits[index] & right.known_one_bits[index];
    }
    return result;
}

[[nodiscard]] IRKnownBits transfer_known_bits(
    const IRModule& module,
    const IROperation& operation,
    const std::vector<IRValueDataFlowFact>& facts,
    const std::unordered_set<std::uint32_t>& executable_predecessors)
{
    if (!operation.result.has_value()) return {};
    const auto* result_value = module.find_value(*operation.result);
    const auto* result_type = result_value != nullptr ? module.find_type(result_value->type) : nullptr;
    if (result_type == nullptr || result_type->bit_width == 0U) return {};
    const auto width = result_type->bit_width;
    auto unknown = unknown_known_bits(width);
    if (const auto* result_fact = get_fact(facts, *operation.result);
        result_fact != nullptr && result_fact->lattice == IRValueLatticeKind::constant &&
        result_fact->constant.has_value())
        return constant_known_bits(*result_fact->constant);

    const auto operand_bits = [&module, &facts](IRValueId id) -> IRKnownBits
    {
        const auto* value = module.find_value(id);
        const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
        const auto* fact = get_fact(facts, id);
        if (fact != nullptr && fact->lattice == IRValueLatticeKind::constant && fact->constant.has_value())
            return constant_known_bits(*fact->constant);
        if (fact != nullptr && fact->known_bits.bit_width != 0U) return fact->known_bits;
        return unknown_known_bits(type != nullptr ? type->bit_width : 0U);
    };

    if (operation.opcode == IROpcode::phi)
    {
        const auto* attributes = std::get_if<IRPhiAttributes>(&operation.attributes);
        if (attributes == nullptr || attributes->predecessor_block_ids.size() != operation.operands.size())
            return unknown;
        std::optional<IRKnownBits> merged;
        for (std::size_t index = 0; index < operation.operands.size(); ++index)
        {
            if (!executable_predecessors.contains(attributes->predecessor_block_ids[index])) continue;
            auto incoming = operand_bits(operation.operands[index]);
            if (incoming.bit_width != width) continue;
            merged = merged.has_value() ? merge_known_bits(*merged, incoming) : std::move(incoming);
        }
        return merged.value_or(std::move(unknown));
    }

    if (operation.operands.empty()) return unknown;
    const auto first = operand_bits(operation.operands[0]);
    if (first.bit_width == 0U) return unknown;
    switch (operation.opcode)
    {
    case IROpcode::copy:
    case IROpcode::bitcast:
        return first.bit_width == width ? first : unknown;
    case IROpcode::bit_not:
        if (first.bit_width != width) return unknown;
        return IRKnownBits{width, first.known_one_bits, first.known_zero_bits};
    case IROpcode::zero_extend:
    case IROpcode::sign_extend:
        if (first.bit_width > width) return unknown;
        for (std::uint32_t index = first.bit_width; index < width; ++index)
        {
            if (operation.opcode == IROpcode::zero_extend) set_known_bit(unknown, index, false);
            else if (bit_known_zero(first, first.bit_width - 1U)) set_known_bit(unknown, index, false);
            else if (bit_known_one(first, first.bit_width - 1U)) set_known_bit(unknown, index, true);
        }
        for (std::uint32_t index = 0; index < first.bit_width; ++index)
        {
            if (bit_known_zero(first, index)) set_known_bit(unknown, index, false);
            else if (bit_known_one(first, index)) set_known_bit(unknown, index, true);
        }
        return unknown;
    case IROpcode::truncate:
        if (first.bit_width < width) return unknown;
        for (std::uint32_t index = 0; index < width; ++index)
        {
            if (bit_known_zero(first, index)) set_known_bit(unknown, index, false);
            else if (bit_known_one(first, index)) set_known_bit(unknown, index, true);
        }
        return unknown;
    case IROpcode::extract_bits:
        if (const auto* attributes = std::get_if<IRBitSliceAttributes>(&operation.attributes);
            attributes != nullptr && attributes->bit_offset <= first.bit_width &&
            width <= first.bit_width - attributes->bit_offset)
        {
            for (std::uint32_t index = 0; index < width; ++index)
            {
                if (bit_known_zero(first, attributes->bit_offset + index)) set_known_bit(unknown, index, false);
                else if (bit_known_one(first, attributes->bit_offset + index)) set_known_bit(unknown, index, true);
            }
        }
        return unknown;
    case IROpcode::bit_and:
    case IROpcode::bit_or:
    case IROpcode::bit_xor:
    case IROpcode::bit_and_not:
        if (operation.operands.size() != 2U) return unknown;
        {
            const auto second = operand_bits(operation.operands[1]);
            if (first.bit_width != width || second.bit_width != width) return unknown;
            for (std::uint32_t index = 0; index < width; ++index)
            {
                const auto a = possible_bit_values(first, index);
                const auto b = possible_bit_values(second, index);
                std::uint8_t outputs = 0U;
                for (std::uint8_t av = 0; av <= 1U; ++av)
                {
                    if ((a & static_cast<std::uint8_t>(1U << av)) == 0U) continue;
                    for (std::uint8_t bv = 0; bv <= 1U; ++bv)
                    {
                        if ((b & static_cast<std::uint8_t>(1U << bv)) == 0U) continue;
                        bool output = false;
                        if (operation.opcode == IROpcode::bit_and) output = (av != 0U) && (bv != 0U);
                        else if (operation.opcode == IROpcode::bit_or) output = (av != 0U) || (bv != 0U);
                        else if (operation.opcode == IROpcode::bit_xor) output = av != bv;
                        else output = (av == 0U) && (bv != 0U);
                        outputs |= static_cast<std::uint8_t>(1U << (output ? 1U : 0U));
                    }
                }
                if (outputs == 1U) set_known_bit(unknown, index, false);
                else if (outputs == 2U) set_known_bit(unknown, index, true);
            }
        }
        return unknown;
    case IROpcode::add:
    case IROpcode::subtract:
        if (operation.operands.size() != 2U || first.bit_width != width) return unknown;
        {
            const auto second = operand_bits(operation.operands[1]);
            if (second.bit_width != width) return unknown;
            std::uint8_t carry_set = 1U; // Bit 0 means carry/borrow is zero.
            for (std::uint32_t index = 0; index < width; ++index)
            {
                const auto a = possible_bit_values(first, index);
                const auto b = possible_bit_values(second, index);
                std::uint8_t outputs = 0U;
                std::uint8_t next_carry_set = 0U;
                for (std::uint8_t av = 0; av <= 1U; ++av)
                {
                    if ((a & static_cast<std::uint8_t>(1U << av)) == 0U) continue;
                    for (std::uint8_t bv = 0; bv <= 1U; ++bv)
                    {
                        if ((b & static_cast<std::uint8_t>(1U << bv)) == 0U) continue;
                        for (std::uint8_t cv = 0; cv <= 1U; ++cv)
                        {
                            if ((carry_set & static_cast<std::uint8_t>(1U << cv)) == 0U) continue;
                            std::uint8_t output = 0U;
                            std::uint8_t next = 0U;
                            if (operation.opcode == IROpcode::add)
                            {
                                const auto sum = static_cast<unsigned>(av) + static_cast<unsigned>(bv) +
                                    static_cast<unsigned>(cv);
                                output = static_cast<std::uint8_t>(sum & 1U);
                                next = static_cast<std::uint8_t>((sum >> 1U) & 1U);
                            }
                            else
                            {
                                const auto difference = static_cast<int>(av) - static_cast<int>(bv) -
                                    static_cast<int>(cv);
                                output = static_cast<std::uint8_t>((difference % 2) != 0 ? 1U : 0U);
                                next = static_cast<std::uint8_t>(difference < 0 ? 1 : 0);
                            }
                            outputs |= static_cast<std::uint8_t>(1U << output);
                            next_carry_set |= static_cast<std::uint8_t>(1U << next);
                        }
                    }
                }
                if (outputs == 1U) set_known_bit(unknown, index, false);
                else if (outputs == 2U) set_known_bit(unknown, index, true);
                carry_set = next_carry_set;
            }
        }
        return unknown;
    case IROpcode::select:
        if (operation.operands.size() == 3U)
        {
            const auto yes = operand_bits(operation.operands[1]);
            const auto no = operand_bits(operation.operands[2]);
            if (yes.bit_width == width && no.bit_width == width)
                return merge_known_bits(yes, no);
        }
        return unknown;
    default:
        break;
    }
    return unknown;
}

void merge_monotonic_known_bits(IRKnownBits& destination, const IRKnownBits& incoming)
{
    if (destination.bit_width == 0U)
    {
        destination = incoming;
        return;
    }
    if (incoming.bit_width != destination.bit_width) return;
    for (std::size_t index = 0; index < destination.known_zero_bits.size(); ++index)
    {
        destination.known_zero_bits[index] |= incoming.known_zero_bits[index];
        destination.known_one_bits[index] |= incoming.known_one_bits[index];
    }
}

[[nodiscard]] std::uint64_t width_mask(std::uint32_t width) noexcept
{
    return width >= 64U ? std::numeric_limits<std::uint64_t>::max()
                        : (std::uint64_t{1} << width) - 1U;
}

[[nodiscard]] IRUnsignedIntegerRange derive_unsigned_range(const IRKnownBits& known)
{
    IRUnsignedIntegerRange result;
    if (known.bit_width == 0U || known.bit_width > 64U) return result;
    std::uint64_t minimum = 0U;
    std::uint64_t maximum = 0U;
    for (std::uint32_t index = 0; index < known.bit_width; ++index)
    {
        if (bit_known_one(known, index))
        {
            minimum |= std::uint64_t{1} << index;
            maximum |= std::uint64_t{1} << index;
        }
        else if (!bit_known_zero(known, index)) maximum |= std::uint64_t{1} << index;
    }
    result.known = true;
    result.minimum = minimum;
    result.maximum = maximum & width_mask(known.bit_width);
    return result;
}

[[nodiscard]] IRSignedIntegerRange derive_signed_range(
    const IRKnownBits& known,
    const IRUnsignedIntegerRange& unsigned_range)
{
    IRSignedIntegerRange result;
    if (!unsigned_range.known || known.bit_width == 0U || known.bit_width > 64U) return result;
    const auto sign_bit = known.bit_width - 1U;
    if (!bit_known_zero(known, sign_bit) && !bit_known_one(known, sign_bit)) return result;
    if (bit_known_zero(known, sign_bit))
    {
        if (unsigned_range.maximum > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            return result;
        result.minimum = static_cast<std::int64_t>(unsigned_range.minimum);
        result.maximum = static_cast<std::int64_t>(unsigned_range.maximum);
    }
    else
    {
        auto convert = [known](std::uint64_t value) -> std::int64_t
        {
            if (known.bit_width < 64U)
                value |= ~width_mask(known.bit_width);
            return std::bit_cast<std::int64_t>(value);
        };
        // With the sign bit fixed to one, the unsigned ordering of the
        // represented bit patterns is still ascending within the negative
        // half, and so is the signed ordering after two's-complement decode.
        result.minimum = convert(unsigned_range.minimum);
        result.maximum = convert(unsigned_range.maximum);
    }
    result.known = true;
    return result;
}

[[nodiscard]] IRUnsignedIntegerRange transfer_unsigned_range(
    const IRModule& module,
    const IROperation& operation,
    const std::vector<IRValueDataFlowFact>& facts,
    const std::unordered_set<std::uint32_t>& executable_predecessors)
{
    if (!operation.result.has_value()) return {};
    const auto* result_value = module.find_value(*operation.result);
    const auto* result_type = result_value != nullptr ? module.find_type(result_value->type) : nullptr;
    if (result_type == nullptr || result_type->bit_width == 0U || result_type->bit_width > 64U) return {};
    const auto width = result_type->bit_width;
    if (const auto* fact = get_fact(facts, *operation.result);
        fact != nullptr && fact->lattice == IRValueLatticeKind::constant && fact->constant.has_value())
    {
        const auto value = as_u64(*fact->constant);
        if (value.has_value()) return IRUnsignedIntegerRange{true, *value, *value};
    }

    const auto operand_range = [&facts](IRValueId id) -> IRUnsignedIntegerRange
    {
        const auto* fact = get_fact(facts, id);
        return fact != nullptr ? fact->unsigned_range : IRUnsignedIntegerRange{};
    };
    if (operation.opcode == IROpcode::phi)
    {
        const auto* attributes = std::get_if<IRPhiAttributes>(&operation.attributes);
        if (attributes == nullptr || attributes->predecessor_block_ids.size() != operation.operands.size()) return {};
        IRUnsignedIntegerRange result;
        for (std::size_t index = 0; index < operation.operands.size(); ++index)
        {
            if (!executable_predecessors.contains(attributes->predecessor_block_ids[index])) continue;
            const auto incoming = operand_range(operation.operands[index]);
            if (!incoming.known) return {};
            if (!result.known) result = incoming;
            else
            {
                result.minimum = std::min(result.minimum, incoming.minimum);
                result.maximum = std::max(result.maximum, incoming.maximum);
            }
        }
        return result;
    }
    if (operation.operands.empty()) return {};
    const auto first = operand_range(operation.operands.front());
    if (operation.opcode == IROpcode::copy || operation.opcode == IROpcode::bitcast)
        return first;
    if (operation.opcode == IROpcode::zero_extend) return first;
    if (operation.opcode == IROpcode::truncate && first.known &&
        first.maximum <= width_mask(width)) return first;
    if (operation.opcode == IROpcode::bit_and && operation.operands.size() == 2U)
    {
        const auto* left = module.find_value(operation.operands[0]);
        const auto* right = module.find_value(operation.operands[1]);
        const auto constant_value = [left, right]() -> std::optional<std::uint64_t>
        {
            if (left != nullptr && left->kind == IRValueKind::constant && left->constant.has_value())
                return as_u64(*left->constant);
            if (right != nullptr && right->kind == IRValueKind::constant && right->constant.has_value())
                return as_u64(*right->constant);
            return std::nullopt;
        }();
        if (constant_value.has_value()) return IRUnsignedIntegerRange{true, 0U, *constant_value & width_mask(width)};
    }
    if (operation.operands.size() != 2U || !first.known) return {};
    const auto second = operand_range(operation.operands[1]);
    if (!second.known) return {};
    const auto maximum = width_mask(width);
    if (operation.opcode == IROpcode::add && first.maximum <= maximum - second.maximum)
        return IRUnsignedIntegerRange{true, first.minimum + second.minimum,
                                      first.maximum + second.maximum};
    if (operation.opcode == IROpcode::subtract && first.minimum >= second.maximum)
        return IRUnsignedIntegerRange{true, first.minimum - second.maximum,
                                      first.maximum - second.minimum};
    return {};
}

[[nodiscard]] IRSignedIntegerRange transfer_signed_range(
    const IRModule& module,
    const IROperation& operation,
    const std::vector<IRValueDataFlowFact>& facts,
    const std::unordered_set<std::uint32_t>& executable_predecessors)
{
    if (!operation.result.has_value()) return {};
    const auto* result_value = module.find_value(*operation.result);
    const auto* result_type = result_value != nullptr ? module.find_type(result_value->type) : nullptr;
    if (result_type == nullptr || result_type->bit_width == 0U || result_type->bit_width > 64U) return {};
    if (const auto* fact = get_fact(facts, *operation.result);
        fact != nullptr && fact->lattice == IRValueLatticeKind::constant && fact->constant.has_value())
    {
        const auto value = as_s64(*fact->constant);
        if (value.has_value()) return IRSignedIntegerRange{true, *value, *value};
    }
    const auto operand_range = [&facts](IRValueId id) -> IRSignedIntegerRange
    {
        const auto* fact = get_fact(facts, id);
        return fact != nullptr ? fact->signed_range : IRSignedIntegerRange{};
    };
    if (operation.opcode == IROpcode::phi)
    {
        const auto* attributes = std::get_if<IRPhiAttributes>(&operation.attributes);
        if (attributes == nullptr || attributes->predecessor_block_ids.size() != operation.operands.size()) return {};
        IRSignedIntegerRange result;
        for (std::size_t index = 0; index < operation.operands.size(); ++index)
        {
            if (!executable_predecessors.contains(attributes->predecessor_block_ids[index])) continue;
            const auto incoming = operand_range(operation.operands[index]);
            if (!incoming.known) return {};
            if (!result.known) result = incoming;
            else
            {
                result.minimum = std::min(result.minimum, incoming.minimum);
                result.maximum = std::max(result.maximum, incoming.maximum);
            }
        }
        return result;
    }
    if (operation.operands.empty()) return {};
    const auto first = operand_range(operation.operands.front());
    if (operation.opcode == IROpcode::copy || operation.opcode == IROpcode::bitcast)
        return first;
    if (operation.opcode == IROpcode::sign_extend) return first;
    if (operation.opcode == IROpcode::zero_extend && first.known && first.minimum >= 0)
        return first;
    if (operation.operands.size() != 2U || !first.known) return {};
    const auto second = operand_range(operation.operands[1]);
    if (!second.known) return {};
    if (operation.opcode == IROpcode::add)
    {
        if (second.maximum > 0 && first.maximum > std::numeric_limits<std::int64_t>::max() - second.maximum)
            return {};
        if (second.minimum < 0 && first.minimum < std::numeric_limits<std::int64_t>::min() - second.minimum)
            return {};
        const auto minimum = first.minimum + second.minimum;
        const auto maximum = first.maximum + second.maximum;
        const auto signed_minimum = result_type->bit_width == 64U
            ? std::numeric_limits<std::int64_t>::min()
            : -(std::int64_t{1} << (result_type->bit_width - 1U));
        const auto signed_maximum = result_type->bit_width == 64U
            ? std::numeric_limits<std::int64_t>::max()
            : (std::int64_t{1} << (result_type->bit_width - 1U)) - 1;
        if (minimum < signed_minimum || maximum > signed_maximum) return {};
        return IRSignedIntegerRange{true, minimum, maximum};
    }
    if (operation.opcode == IROpcode::subtract)
    {
        if (second.minimum < 0 && first.maximum > std::numeric_limits<std::int64_t>::max() + second.minimum)
            return {};
        if (second.maximum > 0 && first.minimum < std::numeric_limits<std::int64_t>::min() + second.maximum)
            return {};
        const auto minimum = first.minimum - second.maximum;
        const auto maximum = first.maximum - second.minimum;
        const auto signed_minimum = result_type->bit_width == 64U
            ? std::numeric_limits<std::int64_t>::min()
            : -(std::int64_t{1} << (result_type->bit_width - 1U));
        const auto signed_maximum = result_type->bit_width == 64U
            ? std::numeric_limits<std::int64_t>::max()
            : (std::int64_t{1} << (result_type->bit_width - 1U)) - 1;
        if (minimum < signed_minimum || maximum > signed_maximum) return {};
        return IRSignedIntegerRange{true, minimum, maximum};
    }
    return {};
}

struct AddressExpression
{
    IRValueId base;
    std::int64_t offset = 0;
    bool known = false;
    bool absolute = false;
    std::uint64_t absolute_value = 0;
};

[[nodiscard]] bool add_signed_offset(std::int64_t left, std::int64_t right, std::int64_t& result) noexcept
{
    if (right > 0 && left > std::numeric_limits<std::int64_t>::max() - right) return false;
    if (right < 0 && left < std::numeric_limits<std::int64_t>::min() - right) return false;
    result = left + right;
    return true;
}

[[nodiscard]] AddressExpression canonical_address(
    const IRModule& module,
    IRValueId value_id,
    const std::vector<IRValueDataFlowFact>& facts,
    std::size_t maximum_depth,
    std::set<IRValueId>& visited)
{
    AddressExpression result;
    if (maximum_depth == 0U || !visited.insert(value_id).second)
    {
        result.base = value_id;
        result.known = true;
        return result;
    }
    const auto* value = module.find_value(value_id);
    if (value == nullptr)
    {
        result.base = value_id;
        result.known = true;
        return result;
    }
    const BitVectorLiteral* literal = value->kind == IRValueKind::constant && value->constant.has_value()
        ? &*value->constant : nullptr;
    if (literal == nullptr)
    {
        const auto* fact = get_fact(facts, value_id);
        if (fact != nullptr && fact->lattice == IRValueLatticeKind::constant && fact->constant.has_value())
            literal = &*fact->constant;
    }
    if (literal != nullptr)
    {
        const auto absolute = as_u64(*literal);
        if (absolute.has_value())
        {
            result.known = true;
            result.absolute = true;
            result.absolute_value = *absolute;
            return result;
        }
    }
    if (value->defining_operation.has_value())
    {
        const auto* operation = module.find_operation(*value->defining_operation);
        if (operation != nullptr && operation->operands.size() == 1U &&
            (operation->opcode == IROpcode::copy || operation->opcode == IROpcode::bitcast ||
             operation->opcode == IROpcode::zero_extend || operation->opcode == IROpcode::truncate))
            return canonical_address(module, operation->operands.front(), facts, maximum_depth - 1U, visited);
        if (operation != nullptr && operation->operands.size() == 2U &&
            (operation->opcode == IROpcode::add || operation->opcode == IROpcode::subtract))
        {
            const auto get_constant_offset = [&module, &facts](IRValueId operand_id) -> std::optional<std::int64_t>
            {
                const auto* operand_value = module.find_value(operand_id);
                const BitVectorLiteral* bits = operand_value != nullptr &&
                    operand_value->kind == IRValueKind::constant && operand_value->constant.has_value()
                    ? &*operand_value->constant : nullptr;
                if (bits == nullptr)
                {
                    const auto* fact = get_fact(facts, operand_id);
                    if (fact != nullptr && fact->lattice == IRValueLatticeKind::constant && fact->constant.has_value())
                        bits = &*fact->constant;
                }
                if (bits == nullptr) return std::nullopt;
                const auto signed_value = as_s64(*bits);
                return signed_value;
            };
            auto offset = get_constant_offset(operation->operands[1]);
            IRValueId base_value = operation->operands[0];
            if (!offset.has_value())
            {
                offset = get_constant_offset(operation->operands[0]);
                base_value = operation->operands[1];
            }
            if (offset.has_value() &&
                (operation->opcode == IROpcode::add || base_value == operation->operands[0]))
            {
                if (operation->opcode == IROpcode::subtract)
                {
                    if (*offset == std::numeric_limits<std::int64_t>::min()) return result;
                    *offset = -*offset;
                }
                auto nested = canonical_address(module, base_value, facts, maximum_depth - 1U, visited);
                if (nested.known)
                {
                    if (nested.absolute)
                    {
                        if (*offset >= 0)
                        {
                            const auto delta = static_cast<std::uint64_t>(*offset);
                            if (nested.absolute_value > std::numeric_limits<std::uint64_t>::max() - delta)
                                return {};
                            nested.absolute_value += delta;
                        }
                        else
                        {
                            const auto magnitude = static_cast<std::uint64_t>(-(*offset + 1)) + 1U;
                            if (nested.absolute_value < magnitude) return {};
                            nested.absolute_value -= magnitude;
                        }
                        return nested;
                    }
                    std::int64_t combined = 0;
                    if (add_signed_offset(nested.offset, *offset, combined))
                    {
                        nested.offset = combined;
                        return nested;
                    }
                }
            }
        }
    }
    result.base = value_id;
    result.known = true;
    return result;
}

[[nodiscard]] std::optional<std::uint32_t> access_width(
    const IRModule& module,
    const IROperation& operation)
{
    if (const auto* memory = std::get_if<IRMemoryAccessAttributes>(&operation.attributes);
        memory != nullptr && memory->access_width_bits != 0U) return memory->access_width_bits;
    if (const auto* atomic = std::get_if<IRAtomicRmwAttributes>(&operation.attributes);
        atomic != nullptr && atomic->access_width_bits != 0U) return atomic->access_width_bits;
    if (operation.opcode == IROpcode::load && operation.result.has_value())
    {
        const auto* value = module.find_value(*operation.result);
        const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
        if (type != nullptr && type->bit_width != 0U) return type->bit_width;
    }
    if ((operation.opcode == IROpcode::store || operation.opcode == IROpcode::conditional_store) &&
        !operation.operands.empty())
    {
        const auto data_index = operation.opcode == IROpcode::store ? 2U : 3U;
        if (data_index < operation.operands.size())
        {
            const auto* value = module.find_value(operation.operands[data_index]);
            const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
            if (type != nullptr && type->bit_width != 0U) return type->bit_width;
        }
    }
    return std::nullopt;
}

[[nodiscard]] std::optional<IRMemoryReference> make_memory_reference(
    const IRModule& module,
    const IROperation& operation,
    const std::vector<IRValueDataFlowFact>& facts,
    std::size_t pointer_depth)
{
    IRMemoryReference result;
    result.operation = operation.id;
    std::size_t pointer_index = 1U;
    if (operation.opcode == IROpcode::load) result.kind = IRMemoryReferenceKind::load;
    else if (operation.opcode == IROpcode::store) result.kind = IRMemoryReferenceKind::store;
    else if (operation.opcode == IROpcode::conditional_store) result.kind = IRMemoryReferenceKind::conditional_store;
    else if (operation.opcode == IROpcode::atomic_rmw)
        result.kind = IRMemoryReferenceKind::atomic_read_modify_write;
    else return std::nullopt;
    if (operation.operands.size() <= pointer_index) return std::nullopt;
    result.pointer = operation.operands[pointer_index];
    const auto* pointer_value = module.find_value(result.pointer);
    const auto* pointer_type = pointer_value != nullptr ? module.find_type(pointer_value->type) : nullptr;
    if (pointer_type == nullptr || pointer_type->kind != IRTypeKind::pointer) return std::nullopt;
    result.address_space = pointer_type->address_space;
    if (const auto* memory = std::get_if<IRMemoryAccessAttributes>(&operation.attributes))
        result.address_space = memory->address_space;
    else if (const auto* atomic = std::get_if<IRAtomicRmwAttributes>(&operation.attributes))
        result.address_space = atomic->address_space;
    const auto width = access_width(module, operation);
    if (!width.has_value()) return std::nullopt;
    result.access_width_bits = *width;
    std::set<IRValueId> visited;
    const auto address = canonical_address(module, result.pointer, facts, pointer_depth, visited);
    result.canonical_base = address.base;
    result.canonical_offset = address.offset;
    result.canonical_address_known = address.known;
    result.absolute_address_known = address.absolute;
    result.absolute_address = address.absolute_value;
    return result;
}

[[nodiscard]] IRAliasKind classify_alias(
    const IRMemoryReference& left,
    const IRMemoryReference& right) noexcept
{
    if (left.address_space != right.address_space) return IRAliasKind::may_alias;
    const auto left_size = (static_cast<std::uint64_t>(left.access_width_bits) + 7U) / 8U;
    const auto right_size = (static_cast<std::uint64_t>(right.access_width_bits) + 7U) / 8U;
    if (left_size == 0U || right_size == 0U) return IRAliasKind::may_alias;
    if (left.absolute_address_known && right.absolute_address_known)
    {
        if (left.absolute_address > std::numeric_limits<std::uint64_t>::max() - left_size ||
            right.absolute_address > std::numeric_limits<std::uint64_t>::max() - right_size)
            return IRAliasKind::may_alias;
        const auto left_end = left.absolute_address + left_size;
        const auto right_end = right.absolute_address + right_size;
        if (left_end <= right.absolute_address || right_end <= left.absolute_address)
            return IRAliasKind::no_alias;
        if (left.absolute_address == right.absolute_address && left_size == right_size)
            return IRAliasKind::must_alias;
        return IRAliasKind::partial_alias;
    }
    if (!left.canonical_address_known || !right.canonical_address_known ||
        !left.canonical_base.valid() || left.canonical_base != right.canonical_base)
        return left.pointer == right.pointer && left_size == right_size
            ? IRAliasKind::must_alias : IRAliasKind::may_alias;
    if (left.canonical_offset == right.canonical_offset && left_size == right_size)
        return IRAliasKind::must_alias;

    // Offsets are finite-width pointer displacements. Compare byte intervals
    // on the circular address space so offsets near INT64_MIN/INT64_MAX do not
    // create a false no-alias result after address arithmetic wraps.
    struct CircularRange
    {
        std::uint64_t first = 0U;
        std::uint64_t last = 0U;
    };
    struct CircularRangeSet
    {
        std::array<CircularRange, 2> ranges{};
        std::size_t count = 0U;
    };
    const auto make_circular_range = [](std::int64_t offset, std::uint64_t size)
    {
        CircularRangeSet result;
        const auto start = static_cast<std::uint64_t>(offset);
        const auto maximum = std::numeric_limits<std::uint64_t>::max();
        if (start <= maximum - (size - 1U))
        {
            result.ranges[0] = CircularRange{start, start + size - 1U};
            result.count = 1U;
        }
        else
        {
            const auto bytes_to_end = maximum - start + 1U;
            const auto wrapped = size - bytes_to_end;
            result.ranges[0] = CircularRange{start, std::numeric_limits<std::uint64_t>::max()};
            result.ranges[1] = CircularRange{0U, wrapped - 1U};
            result.count = 2U;
        }
        return result;
    };
    const auto left_ranges = make_circular_range(left.canonical_offset, left_size);
    const auto right_ranges = make_circular_range(right.canonical_offset, right_size);
    for (std::size_t left_index = 0; left_index < left_ranges.count; ++left_index)
    {
        for (std::size_t right_index = 0; right_index < right_ranges.count; ++right_index)
        {
            const auto& left_range = left_ranges.ranges[left_index];
            const auto& right_range = right_ranges.ranges[right_index];
            if (left_range.first <= right_range.last && right_range.first <= left_range.last)
                return IRAliasKind::partial_alias;
        }
    }
    return IRAliasKind::no_alias;
}

using ValueSet = std::set<IRValueId>;

struct LivenessWork
{
    ValueSet use;
    ValueSet definition;
    ValueSet live_in;
    ValueSet live_out;
};

[[nodiscard]] IRResult<std::vector<LivenessWork>> compute_liveness(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRSSAFunctionResult& ssa,
    const std::set<IRControlFlowEdgeId>& executable_edges,
    std::size_t maximum_iterations)
{
    const auto block_count = ssa.blocks.size();
    std::map<IRBasicBlockId, std::size_t> block_indices;
    for (std::size_t index = 0; index < block_count; ++index)
        block_indices.emplace(ssa.blocks[index].id, index);
    std::vector<LivenessWork> work(block_count);
    std::set<std::pair<std::size_t, std::size_t>> executable_block_edges;
    for (const auto edge_id : executable_edges)
    {
        const auto* edge = discovery.control_flow_graph.find_edge(edge_id);
        if (edge == nullptr || !edge->destination.has_value()) continue;
        const auto source = block_indices.find(edge->source);
        const auto destination = block_indices.find(*edge->destination);
        if (source != block_indices.end() && destination != block_indices.end())
            executable_block_edges.insert({source->second, destination->second});
    }
    std::map<std::pair<std::size_t, std::size_t>, ValueSet> phi_edge_uses;

    for (std::size_t block_index = 0; block_index < block_count; ++block_index)
    {
        const auto& block = ssa.blocks[block_index];
        auto& local = work[block_index];
        std::set<IROperationId> seen_phis;
        for (const auto phi_id : block.phi_operations) seen_phis.insert(phi_id);
        for (const auto operation_id : block.operations)
        {
            const auto* operation = module.find_operation(operation_id);
            if (operation == nullptr) return std::unexpected(make_error(
                IRErrorCode::invalid_operation, "Liveness encountered an invalid SSA operation."));
            if (operation->opcode == IROpcode::phi || seen_phis.contains(operation_id))
            {
                if (!operation->result.has_value()) continue;
                local.definition.insert(*operation->result);
                const auto* attributes = std::get_if<IRPhiAttributes>(&operation->attributes);
                if (attributes == nullptr || attributes->predecessor_block_ids.size() != operation->operands.size())
                    return std::unexpected(make_error(IRErrorCode::invalid_operation,
                        "Liveness encountered a phi without matching predecessor metadata."));
                for (std::size_t operand_index = 0; operand_index < operation->operands.size(); ++operand_index)
                {
                    const auto predecessor_id = attributes->predecessor_block_ids[operand_index];
                    if (predecessor_id == 0U) continue;
                    const auto predecessor = block_indices.find(IRBasicBlockId(predecessor_id));
                    if (predecessor == block_indices.end())
                        return std::unexpected(make_error(IRErrorCode::invalid_argument,
                            "Liveness phi operand references a predecessor outside the SSA function."));
                    if (executable_block_edges.contains({predecessor->second, block_index}))
                        phi_edge_uses[{predecessor->second, block_index}].insert(operation->operands[operand_index]);
                }
                continue;
            }
            for (const auto operand_id : operation->operands)
            {
                if (!local.definition.contains(operand_id)) local.use.insert(operand_id);
            }
            if (operation->result.has_value()) local.definition.insert(*operation->result);
            for (const auto additional : operation->additional_results) local.definition.insert(additional);
        }
    }

    // Phi operands are edge uses. The block-level predecessor/successor lists
    // are the authoritative CFG for SSA; only retained SCCP edges participate.
    bool changed = true;
    std::size_t iteration = 0;
    while (changed)
    {
        if (++iteration > maximum_iterations)
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "Liveness analysis exceeded its configured fixed-point iteration budget."));
        changed = false;
        for (std::size_t reverse = block_count; reverse > 0U; --reverse)
        {
            const auto index = reverse - 1U;
            if (work[index].live_in.empty() && work[index].live_out.empty() &&
                std::find(ssa.blocks[index].predecessors.begin(), ssa.blocks[index].predecessors.end(),
                          ssa.blocks[index].id) == ssa.blocks[index].predecessors.end())
            {
                // Reachability is applied by the analyzer after this helper;
                // empty liveness is a valid fixed point for disconnected blocks.
            }
            ValueSet live_out;
            for (const auto successor_id : ssa.blocks[index].successors)
            {
                const auto successor = block_indices.find(successor_id);
                if (successor == block_indices.end() ||
                    !executable_block_edges.contains({index, successor->second})) continue;
                live_out.insert(work[successor->second].live_in.begin(), work[successor->second].live_in.end());
                const auto edge_uses = phi_edge_uses.find({index, successor->second});
                if (edge_uses != phi_edge_uses.end())
                    live_out.insert(edge_uses->second.begin(), edge_uses->second.end());
            }
            ValueSet live_in = work[index].use;
            for (const auto value : live_out)
            {
                if (!work[index].definition.contains(value)) live_in.insert(value);
            }
            if (live_out != work[index].live_out || live_in != work[index].live_in)
            {
                work[index].live_out = std::move(live_out);
                work[index].live_in = std::move(live_in);
                changed = true;
            }
        }
    }
    return work;
}

[[nodiscard]] std::vector<IROperationId> find_dead_operations(
    const IRModule& module,
    const IRSSAFunctionResult& ssa,
    const std::unordered_set<std::size_t>& executable_blocks)
{
    std::set<IROperationId> function_operations;
    std::map<IRValueId, IROperationId> definitions;
    for (std::size_t block_index = 0; block_index < ssa.blocks.size(); ++block_index)
    {
        if (!executable_blocks.contains(block_index)) continue;
        for (const auto operation_id : ssa.blocks[block_index].operations)
        {
            function_operations.insert(operation_id);
            const auto* operation = module.find_operation(operation_id);
            if (operation == nullptr) continue;
            if (operation->result.has_value()) definitions.emplace(*operation->result, operation_id);
            for (const auto value : operation->additional_results) definitions.emplace(value, operation_id);
        }
    }
    std::set<IRValueId> live_values;
    std::deque<IRValueId> pending;
    const auto mark_live = [&live_values, &pending](IRValueId value)
    {
        if (live_values.insert(value).second) pending.push_back(value);
    };

    for (const auto operation_id : function_operations)
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation == nullptr) continue;
        const bool root = !operation->effects.empty() ||
            operation->semantic_status != IRSemanticStatus::exact ||
            operation->opcode == IROpcode::conditional_branch ||
            operation->opcode == IROpcode::jump ||
            operation->opcode == IROpcode::return_from_function ||
            operation->opcode == IROpcode::call ||
            operation->opcode == IROpcode::unknown_effect;
        if (root)
            for (const auto operand : operation->operands) mark_live(operand);
    }

    // A value consumed outside this function is externally observable here.
    for (const auto& operation : module.operations())
    {
        if (function_operations.contains(operation.id)) continue;
        for (const auto operand : operation.operands)
        {
            const auto definition = definitions.find(operand);
            if (definition != definitions.end()) mark_live(operand);
        }
    }

    while (!pending.empty())
    {
        const auto value = pending.front();
        pending.pop_front();
        const auto definition = definitions.find(value);
        if (definition == definitions.end()) continue;
        const auto* operation = module.find_operation(definition->second);
        if (operation == nullptr) continue;
        for (const auto operand : operation->operands) mark_live(operand);
    }

    std::vector<IROperationId> dead;
    for (const auto operation_id : function_operations)
    {
        const auto* operation = module.find_operation(operation_id);
        if (operation == nullptr || operation->effects.bits() != 0U ||
            operation->semantic_status != IRSemanticStatus::exact) continue;
        if (!operation->result.has_value() && operation->additional_results.empty()) continue;
        bool any_live = operation->result.has_value() && live_values.contains(*operation->result);
        for (const auto additional : operation->additional_results)
            any_live = any_live || live_values.contains(additional);
        if (!any_live) dead.push_back(operation_id);
    }
    std::sort(dead.begin(), dead.end());
    return dead;
}

[[nodiscard]] bool vector_sorted_unique(const std::vector<IRValueId>& values)
{
    return std::adjacent_find(values.begin(), values.end(),
        [](IRValueId left, IRValueId right) { return left >= right; }) == values.end();
}

} // namespace

const IRValueDataFlowFact* IRDataFlowResult::find_fact(IRValueId value) const noexcept
{
    if (!value.valid()) return nullptr;
    const auto index = fact_index(value);
    return index < value_facts.size() && value_facts[index].value == value
        ? &value_facts[index] : nullptr;
}

const IRDataFlowBlockFacts* IRDataFlowResult::find_block(IRBasicBlockId block) const noexcept
{
    const auto found = std::find_if(blocks.begin(), blocks.end(),
        [block](const IRDataFlowBlockFacts& item) { return item.block == block; });
    return found != blocks.end() ? &*found : nullptr;
}

const IRAliasRelation* IRDataFlowResult::find_alias(
    IROperationId first,
    IROperationId second) const noexcept
{
    const auto found = std::find_if(alias_relations.begin(), alias_relations.end(),
        [first, second](const IRAliasRelation& item)
        {
            return (item.first_operation == first && item.second_operation == second) ||
                   (item.first_operation == second && item.second_operation == first);
        });
    return found != alias_relations.end() ? &*found : nullptr;
}

bool IRDataFlowVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRResult<IRDataFlowResult> IRDataFlowAnalyzer::analyze(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRSSAFunctionResult& ssa,
    const IRDataFlowOptions& options) const
{
    if (options.maximum_iterations == 0U || options.maximum_value_count == 0U ||
        options.maximum_liveness_iterations == 0U || options.pointer_expression_depth == 0U)
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "Data-flow analysis budgets and pointer-expression depth must be non-zero."));
    if (module.values().size() > options.maximum_value_count)
        return std::unexpected(make_error(IRErrorCode::unsupported_operation,
            "Data-flow analysis value count exceeds its configured budget."));
    const auto* function_record = discovery.find_function(ssa.function);
    if (function_record == nullptr || !ssa.entry_block.valid() || ssa.blocks.empty())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "Data-flow analysis requires a valid discovered function and SSA function."));
    const auto cfg_report = IRCFGVerifier{}.verify(module, discovery);
    if (!cfg_report.succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "Data-flow analysis rejected an invalid control-flow graph."));
    const auto ssa_report = IRSSAVerifier{}.verify(module, ssa);
    if (!ssa_report.succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_argument,
            "Data-flow analysis requires verified SSA input."));

    IRDataFlowResult result;
    result.function = ssa.function;
    result.pointer_expression_depth = options.pointer_expression_depth;
    result.maximum_liveness_iterations = options.maximum_liveness_iterations;
    result.value_facts.resize(module.values().size());
    std::set<IROperationId> function_operations;
    std::map<IROperationId, std::size_t> operation_blocks;
    std::map<IRBasicBlockId, std::size_t> block_indices;
    std::unordered_set<std::uint32_t> function_block_ids;
    for (std::size_t index = 0; index < ssa.blocks.size(); ++index)
    {
        block_indices.emplace(ssa.blocks[index].id, index);
        function_block_ids.insert(ssa.blocks[index].id.value());
        for (const auto operation : ssa.blocks[index].operations)
        {
            function_operations.insert(operation);
            operation_blocks.emplace(operation, index);
        }
    }

    for (const auto& value : module.values())
    {
        auto& fact = result.value_facts[fact_index(value.id)];
        fact.value = value.id;
        const auto* type = module.find_type(value.type);
        fact.known_bits = unknown_known_bits(type != nullptr ? type->bit_width : 0U);
        if (value.kind == IRValueKind::constant && value.constant.has_value())
        {
            fact.lattice = IRValueLatticeKind::constant;
            fact.constant = value.constant;
        }
        else if (value.kind == IRValueKind::input || value.kind == IRValueKind::unknown)
            fact.lattice = IRValueLatticeKind::overdefined;
        else if (value.defining_operation.has_value() &&
            !function_operations.contains(*value.defining_operation))
            fact.lattice = IRValueLatticeKind::overdefined;
    }

    std::set<IRBasicBlockId> executable_blocks;
    std::set<IRControlFlowEdgeId> executable_edges;
    executable_blocks.insert(ssa.entry_block);
    bool changed = true;
    std::size_t iteration = 0;
    while (changed)
    {
        if (++iteration > options.maximum_iterations)
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "Sparse conditional constant propagation exceeded its iteration budget."));
        changed = false;
        for (const auto& block : ssa.blocks)
        {
            if (!executable_blocks.contains(block.id)) continue;
            std::unordered_set<std::uint32_t> executable_predecessors;
            if (block.id == ssa.entry_block) executable_predecessors.insert(0U);
            for (const auto predecessor : block.predecessors)
            {
                for (const auto& edge : discovery.control_flow_graph.edges)
                {
                    if (edge.source == predecessor && edge.destination == block.id &&
                        executable_edges.contains(edge.id))
                        executable_predecessors.insert(predecessor.value());
                }
            }
            for (const auto operation_id : block.operations)
            {
                const auto* operation = module.find_operation(operation_id);
                if (operation == nullptr || !operation->result.has_value()) continue;
                IRValueDataFlowFact candidate;
                if (operation->opcode == IROpcode::phi)
                    candidate = evaluate_operation_lattice(module, *operation, result.value_facts,
                        executable_predecessors, block.id);
                else candidate = evaluate_operation_lattice(module, *operation, result.value_facts,
                    executable_predecessors, block.id);
                if (!candidate.value.valid()) candidate.value = *operation->result;
                if (candidate.lattice == IRValueLatticeKind::uninitialized) continue;
                auto& current = result.value_facts[fact_index(*operation->result)];
                const auto merged = merge_fact(current, candidate);
                if (merged.lattice != current.lattice ||
                    (merged.constant.has_value() != current.constant.has_value()) ||
                    (merged.constant.has_value() && current.constant.has_value() &&
                     !same_literal(*merged.constant, *current.constant)))
                {
                    current = merged;
                    changed = true;
                }
                for (const auto additional : operation->additional_results)
                {
                    auto& additional_fact = result.value_facts[fact_index(additional)];
                    IRValueDataFlowFact overdefined;
                    overdefined.value = additional;
                    overdefined.lattice = IRValueLatticeKind::overdefined;
                    const auto next = merge_fact(additional_fact, overdefined);
                    if (next.lattice != additional_fact.lattice)
                    {
                        additional_fact = next;
                        changed = true;
                    }
                }
            }

            const auto branch = branch_condition(module, block);
            const auto* cfg_block = discovery.control_flow_graph.find_block(block.id);
            if (cfg_block == nullptr) continue;
            bool condition_known = false;
            bool take_branch = false;
            if (branch.has_value())
            {
                const auto* condition_fact = get_fact(result.value_facts, *branch);
                if (condition_fact != nullptr && condition_fact->lattice == IRValueLatticeKind::constant &&
                    condition_fact->constant.has_value())
                {
                    condition_known = true;
                    take_branch = !is_zero(*condition_fact->constant);
                }
                else if (condition_fact != nullptr &&
                    condition_fact->lattice == IRValueLatticeKind::uninitialized)
                    continue;
            }
            for (const auto& edge : discovery.control_flow_graph.edges)
            {
                if (edge.source != block.id) continue;
                bool selected = true;
                if (branch.has_value() && condition_known)
                {
                    if (edge.kind == IRControlFlowEdgeKind::conditional_taken) selected = take_branch;
                    else if (edge.kind == IRControlFlowEdgeKind::fallthrough) selected = !take_branch;
                }
                if (!selected) continue;
                if (executable_edges.insert(edge.id).second) changed = true;
                if (edge.destination.has_value() && function_block_ids.contains(edge.destination->value()) &&
                    executable_blocks.insert(*edge.destination).second) changed = true;
            }
        }
    }
    result.statistics.fixed_point_iterations = iteration;
    result.executable_edges.assign(executable_edges.begin(), executable_edges.end());
    std::sort(result.executable_edges.begin(), result.executable_edges.end());

    // Known-bits analysis runs after SCCP has stabilized the executable-edge
    // set. This avoids losing facts when a phi gains a newly executable input.
    for (auto& fact : result.value_facts)
    {
        const auto* value = module.find_value(fact.value);
        const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
        fact.known_bits = unknown_known_bits(type != nullptr ? type->bit_width : 0U);
        if (fact.lattice == IRValueLatticeKind::constant && fact.constant.has_value())
            fact.known_bits = constant_known_bits(*fact.constant);
    }
    bool known_changed = true;
    std::size_t known_iterations = 0;
    while (known_changed)
    {
        if (++known_iterations > options.maximum_iterations)
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "Known-bits analysis exceeded its fixed-point iteration budget."));
        known_changed = false;
        for (const auto& block : ssa.blocks)
        {
            if (!executable_blocks.contains(block.id)) continue;
            std::unordered_set<std::uint32_t> executable_predecessors;
            if (block.id == ssa.entry_block) executable_predecessors.insert(0U);
            for (const auto predecessor : block.predecessors)
            {
                for (const auto& edge : discovery.control_flow_graph.edges)
                    if (edge.source == predecessor && edge.destination == block.id && executable_edges.contains(edge.id))
                        executable_predecessors.insert(predecessor.value());
            }
            for (const auto operation_id : block.operations)
            {
                const auto* operation = module.find_operation(operation_id);
                if (operation == nullptr || !operation->result.has_value()) continue;
                auto candidate = transfer_known_bits(module, *operation, result.value_facts, executable_predecessors);
                auto& current = result.value_facts[fact_index(*operation->result)].known_bits;
                if (candidate.bit_width == 0U) continue;
                auto merged = current;
                merge_monotonic_known_bits(merged, candidate);
                if (merged.known_zero_bits != current.known_zero_bits || merged.known_one_bits != current.known_one_bits)
                {
                    current = std::move(merged);
                    known_changed = true;
                }
            }
        }
    }

    // Range facts are intervals only when the analysis can prove no modular
    // wraparound. Otherwise the range is deliberately left unknown.
    for (auto& fact : result.value_facts)
    {
        const auto* value = module.find_value(fact.value);
        const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
        if (type != nullptr && type->bit_width != 0U && type->bit_width <= 64U)
        {
            const bool has_known_bits =
                std::any_of(fact.known_bits.known_zero_bits.begin(), fact.known_bits.known_zero_bits.end(),
                    [](std::uint64_t word) { return word != 0U; }) ||
                std::any_of(fact.known_bits.known_one_bits.begin(), fact.known_bits.known_one_bits.end(),
                    [](std::uint64_t word) { return word != 0U; });
            if (has_known_bits)
            {
                fact.unsigned_range = derive_unsigned_range(fact.known_bits);
                fact.signed_range = derive_signed_range(fact.known_bits, fact.unsigned_range);
            }
        }
    }
    bool range_changed = true;
    std::size_t range_iterations = 0;
    // Widen expanding loop-carried intervals after a small number of changes.
    // The full finite-width interval is conservative and is a fixed point for
    // subsequent joins, preventing induction variables from consuming the
    // entire analysis iteration budget.
    constexpr std::size_t range_widening_threshold = 8U;
    std::vector<std::size_t> unsigned_range_expansions(result.value_facts.size(), 0U);
    std::vector<std::size_t> signed_range_expansions(result.value_facts.size(), 0U);
    while (range_changed)
    {
        if (++range_iterations > options.maximum_iterations)
            return std::unexpected(make_error(IRErrorCode::unsupported_operation,
                "Integer-range analysis exceeded its fixed-point iteration budget."));
        range_changed = false;
        for (const auto& block : ssa.blocks)
        {
            if (!executable_blocks.contains(block.id)) continue;
            std::unordered_set<std::uint32_t> executable_predecessors;
            if (block.id == ssa.entry_block) executable_predecessors.insert(0U);
            for (const auto predecessor : block.predecessors)
                for (const auto& edge : discovery.control_flow_graph.edges)
                    if (edge.source == predecessor && edge.destination == block.id && executable_edges.contains(edge.id))
                        executable_predecessors.insert(predecessor.value());
            for (const auto operation_id : block.operations)
            {
                const auto* operation = module.find_operation(operation_id);
                if (operation == nullptr || !operation->result.has_value()) continue;
                auto& current = result.value_facts[fact_index(*operation->result)];
                const auto unsigned_candidate = transfer_unsigned_range(
                    module, *operation, result.value_facts, executable_predecessors);
                const auto signed_candidate = transfer_signed_range(
                    module, *operation, result.value_facts, executable_predecessors);
                if (!current.unsigned_range.known && unsigned_candidate.known)
                {
                    current.unsigned_range = unsigned_candidate;
                    range_changed = true;
                }
                else if (current.unsigned_range.known && unsigned_candidate.known)
                {
                    const auto merged_min = std::min(current.unsigned_range.minimum, unsigned_candidate.minimum);
                    const auto merged_max = std::max(current.unsigned_range.maximum, unsigned_candidate.maximum);
                    if (merged_min != current.unsigned_range.minimum || merged_max != current.unsigned_range.maximum)
                    {
                        const auto value_index = fact_index(current.value);
                        if (++unsigned_range_expansions[value_index] >= range_widening_threshold)
                        {
                            const auto* value = module.find_value(current.value);
                            const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
                            if (type != nullptr && type->bit_width > 0U && type->bit_width <= 64U)
                                current.unsigned_range = IRUnsignedIntegerRange{
                                    true, 0U, width_mask(type->bit_width)};
                            else current.unsigned_range = {};
                        }
                        else
                        {
                            current.unsigned_range.minimum = merged_min;
                            current.unsigned_range.maximum = merged_max;
                        }
                        range_changed = true;
                    }
                }
                if (!current.signed_range.known && signed_candidate.known)
                {
                    current.signed_range = signed_candidate;
                    range_changed = true;
                }
                else if (current.signed_range.known && signed_candidate.known)
                {
                    const auto merged_min = std::min(current.signed_range.minimum, signed_candidate.minimum);
                    const auto merged_max = std::max(current.signed_range.maximum, signed_candidate.maximum);
                    if (merged_min != current.signed_range.minimum || merged_max != current.signed_range.maximum)
                    {
                        const auto value_index = fact_index(current.value);
                        if (++signed_range_expansions[value_index] >= range_widening_threshold)
                        {
                            const auto* value = module.find_value(current.value);
                            const auto* type = value != nullptr ? module.find_type(value->type) : nullptr;
                            if (type != nullptr && type->bit_width > 0U && type->bit_width <= 64U)
                            {
                                const auto width = type->bit_width;
                                const auto minimum = width == 64U
                                    ? std::numeric_limits<std::int64_t>::min()
                                    : -(std::int64_t{1} << (width - 1U));
                                const auto maximum = width == 64U
                                    ? std::numeric_limits<std::int64_t>::max()
                                    : (std::int64_t{1} << (width - 1U)) - 1;
                                current.signed_range = IRSignedIntegerRange{true, minimum, maximum};
                            }
                            else current.signed_range = {};
                        }
                        else
                        {
                            current.signed_range.minimum = merged_min;
                            current.signed_range.maximum = merged_max;
                        }
                        range_changed = true;
                    }
                }
            }
        }
    }

    // Standard backwards liveness over executable SSA blocks. Phi inputs are
    // associated with their predecessor edge, not treated as local uses.
    auto liveness = compute_liveness(module, discovery, ssa, executable_edges, options.maximum_liveness_iterations);
    if (!liveness) return std::unexpected(liveness.error());
    result.blocks.reserve(ssa.blocks.size());
    for (std::size_t index = 0; index < ssa.blocks.size(); ++index)
    {
        IRDataFlowBlockFacts block_facts;
        block_facts.block = ssa.blocks[index].id;
        block_facts.executable = executable_blocks.contains(block_facts.block);
        if (block_facts.executable)
        {
            block_facts.live_in.assign((*liveness)[index].live_in.begin(), (*liveness)[index].live_in.end());
            block_facts.live_out.assign((*liveness)[index].live_out.begin(), (*liveness)[index].live_out.end());
        }
        result.blocks.push_back(std::move(block_facts));
    }

    std::unordered_set<std::size_t> executable_indices;
    for (std::size_t index = 0; index < ssa.blocks.size(); ++index)
        if (executable_blocks.contains(ssa.blocks[index].id)) executable_indices.insert(index);
    result.dead_operations = find_dead_operations(module, ssa, executable_indices);

    for (const auto& block : ssa.blocks)
    {
        if (!executable_blocks.contains(block.id)) continue;
        for (const auto operation_id : block.operations)
        {
            const auto* operation = module.find_operation(operation_id);
            if (operation == nullptr) continue;
            const auto reference = make_memory_reference(
                module, *operation, result.value_facts, options.pointer_expression_depth);
            if (reference.has_value()) result.memory_references.push_back(*reference);
        }
    }
    if (result.memory_references.size() > options.maximum_memory_references)
        return std::unexpected(make_error(IRErrorCode::unsupported_operation,
            "Memory-reference count exceeds its configured analysis budget."));
    const auto reference_count = result.memory_references.size();
    if (reference_count > 1U && reference_count > options.maximum_alias_pairs / (reference_count - 1U) * 2U)
        return std::unexpected(make_error(IRErrorCode::unsupported_operation,
            "Memory alias-pair count may exceed its configured budget."));
    const auto pair_count = reference_count * (reference_count - 1U) / 2U;
    if (pair_count > options.maximum_alias_pairs)
        return std::unexpected(make_error(IRErrorCode::unsupported_operation,
            "Memory alias-pair count exceeds its configured budget."));
    for (std::size_t first = 0; first < reference_count; ++first)
    {
        for (std::size_t second = first + 1U; second < reference_count; ++second)
        {
            result.alias_relations.push_back(IRAliasRelation{
                result.memory_references[first].operation,
                result.memory_references[second].operation,
                classify_alias(result.memory_references[first], result.memory_references[second])});
        }
    }

    for (const auto& fact : result.value_facts)
    {
        if (fact.lattice == IRValueLatticeKind::constant) ++result.statistics.constant_values;
        else if (fact.lattice == IRValueLatticeKind::overdefined) ++result.statistics.overdefined_values;
        if (fact.known_bits.bit_width != 0U &&
            (std::any_of(fact.known_bits.known_zero_bits.begin(), fact.known_bits.known_zero_bits.end(),
                         [](std::uint64_t word) { return word != 0U; }) ||
             std::any_of(fact.known_bits.known_one_bits.begin(), fact.known_bits.known_one_bits.end(),
                         [](std::uint64_t word) { return word != 0U; })))
            ++result.statistics.values_with_known_bits;
        if (fact.unsigned_range.known) ++result.statistics.values_with_unsigned_ranges;
        if (fact.signed_range.known) ++result.statistics.values_with_signed_ranges;
    }
    result.statistics.executable_blocks = executable_blocks.size();
    result.statistics.executable_edges = executable_edges.size();
    result.statistics.dead_operations = result.dead_operations.size();
    result.statistics.memory_references = result.memory_references.size();
    result.statistics.alias_pairs = result.alias_relations.size();
    result.statistics.fixed_point_iterations += known_iterations + range_iterations;

    const auto report = IRDataFlowVerifier{}.verify(module, discovery, ssa, result);
    if (!report.succeeded())
        return std::unexpected(make_error(IRErrorCode::invalid_operation,
            "Data-flow result failed independent verification: " + report.diagnostics.front().message));
    return result;
}

IRDataFlowVerificationReport IRDataFlowVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRSSAFunctionResult& ssa,
    const IRDataFlowResult& result) const
{
    IRDataFlowVerificationReport report;
    const auto add = [&report](std::string message,
        std::optional<IRBasicBlockId> block = std::nullopt,
        std::optional<IROperationId> operation = std::nullopt,
        std::optional<IRValueId> value = std::nullopt)
    {
        report.diagnostics.push_back(IRDataFlowDiagnostic{
            std::move(message), block, operation, value});
    };
    if (result.function != ssa.function || ssa.function != result.function)
        add("Data-flow result function ID does not match the SSA function.");
    if (result.value_facts.size() != module.values().size())
        add("Data-flow fact table does not cover every module value exactly once.");
    else
    {
        for (std::size_t index = 0; index < result.value_facts.size(); ++index)
        {
            const auto& fact = result.value_facts[index];
            const auto& value = module.values()[index];
            const auto* type = module.find_type(value.type);
            if (fact.value != value.id) add("Data-flow value facts are not in dense value-ID order at index " +
                std::to_string(index) + ": expected value " + std::to_string(value.id.value()) +
                ", found " + std::to_string(fact.value.value()) + ".",
                std::nullopt, std::nullopt, value.id);
            if (fact.lattice == IRValueLatticeKind::constant)
            {
                if (!fact.constant.has_value() || !fact.constant->has_canonical_storage() ||
                    type == nullptr || fact.constant->bit_width != type->bit_width)
                    add("Constant data-flow fact has a non-canonical value or mismatched type width.",
                        std::nullopt, std::nullopt, value.id);
                else
                {
                    if (value.kind == IRValueKind::constant && value.constant.has_value() &&
                        !same_literal(*fact.constant, *value.constant))
                        add("Constant fact disagrees with the underlying IR constant.",
                            std::nullopt, std::nullopt, value.id);
                    for (std::uint32_t bit = 0; bit < fact.constant->bit_width; ++bit)
                    {
                        const bool actual = get_bit(*fact.constant, bit);
                        if ((bit_known_zero(fact.known_bits, bit) && actual) ||
                            (bit_known_one(fact.known_bits, bit) && !actual))
                            add("Known-bit fact contradicts the propagated constant.",
                                std::nullopt, std::nullopt, value.id);
                    }
                    const auto constant_unsigned = as_u64(*fact.constant);
                    if (fact.unsigned_range.known && constant_unsigned.has_value() &&
                        (*constant_unsigned < fact.unsigned_range.minimum ||
                         *constant_unsigned > fact.unsigned_range.maximum))
                        add("Unsigned range excludes the propagated constant.",
                            std::nullopt, std::nullopt, value.id);
                    const auto constant_signed = as_s64(*fact.constant);
                    if (fact.signed_range.known && constant_signed.has_value() &&
                        (*constant_signed < fact.signed_range.minimum ||
                         *constant_signed > fact.signed_range.maximum))
                        add("Signed range excludes the propagated constant.",
                            std::nullopt, std::nullopt, value.id);
                }
            }
            else if (fact.constant.has_value())
                add("Non-constant lattice value must not carry a constant literal.",
                    std::nullopt, std::nullopt, value.id);
            if ((value.kind == IRValueKind::input || value.kind == IRValueKind::unknown) &&
                fact.lattice != IRValueLatticeKind::overdefined)
                add("Input and explicitly unknown values must be overdefined.",
                    std::nullopt, std::nullopt, value.id);
            if (fact.lattice == IRValueLatticeKind::constant &&
                value.kind == IRValueKind::operation_result && fact.constant.has_value())
            {
                const IROperation* defining_operation = nullptr;
                const IRSSABasicBlock* defining_block = nullptr;
                if (value.defining_operation.has_value())
                {
                    defining_operation = module.find_operation(*value.defining_operation);
                    for (const auto& block : ssa.blocks)
                    {
                        if (std::find(block.operations.begin(), block.operations.end(),
                                      *value.defining_operation) != block.operations.end())
                        {
                            defining_block = &block;
                            break;
                        }
                    }
                }
                bool justified = defining_operation != nullptr && defining_block != nullptr &&
                    defining_operation->semantic_status == IRSemanticStatus::exact &&
                    defining_operation->result == std::optional<IRValueId>(value.id);
                if (justified && defining_operation->opcode == IROpcode::phi)
                {
                    const auto* attributes = std::get_if<IRPhiAttributes>(&defining_operation->attributes);
                    if (attributes == nullptr ||
                        attributes->predecessor_block_ids.size() != defining_operation->operands.size())
                        justified = false;
                    else
                    {
                        bool saw_incoming = false;
                        for (std::size_t operand_index = 0;
                             operand_index < defining_operation->operands.size(); ++operand_index)
                        {
                            const auto predecessor_id = attributes->predecessor_block_ids[operand_index];
                            bool executable_predecessor = predecessor_id == 0U &&
                                defining_block->id == ssa.entry_block;
                            if (predecessor_id != 0U)
                            {
                                const auto predecessor = IRBasicBlockId(predecessor_id);
                                executable_predecessor = std::any_of(
                                    result.executable_edges.begin(), result.executable_edges.end(),
                                    [&discovery, predecessor, defining_block](IRControlFlowEdgeId edge_id)
                                    {
                                        const auto* edge = discovery.control_flow_graph.find_edge(edge_id);
                                        return edge != nullptr && edge->source == predecessor &&
                                            edge->destination == defining_block->id;
                                    });
                            }
                            if (!executable_predecessor) continue;
                            saw_incoming = true;
                            const auto* incoming = get_fact(result.value_facts,
                                defining_operation->operands[operand_index]);
                            if (incoming == nullptr || incoming->lattice != IRValueLatticeKind::constant ||
                                !incoming->constant.has_value() || !same_literal(*incoming->constant, *fact.constant))
                            {
                                justified = false;
                                break;
                            }
                        }
                        justified = justified && saw_incoming;
                    }
                }
                else if (justified && defining_operation->opcode == IROpcode::select &&
                    defining_operation->operands.size() == 3U)
                {
                    const auto* condition = get_fact(result.value_facts, defining_operation->operands[0]);
                    const auto* when_true = get_fact(result.value_facts, defining_operation->operands[1]);
                    const auto* when_false = get_fact(result.value_facts, defining_operation->operands[2]);
                    const IRValueDataFlowFact* selected = nullptr;
                    if (condition != nullptr && condition->lattice == IRValueLatticeKind::constant &&
                        condition->constant.has_value())
                        selected = is_zero(*condition->constant) ? when_false : when_true;
                    else if (when_true != nullptr && when_false != nullptr &&
                        when_true->lattice == IRValueLatticeKind::constant &&
                        when_false->lattice == IRValueLatticeKind::constant &&
                        when_true->constant.has_value() && when_false->constant.has_value() &&
                        same_literal(*when_true->constant, *when_false->constant))
                        selected = when_true;
                    justified = selected != nullptr && selected->lattice == IRValueLatticeKind::constant &&
                        selected->constant.has_value() && same_literal(*selected->constant, *fact.constant);
                }
                else if (justified)
                {
                    const auto recomputed = evaluate_constant_operation(
                        module, *defining_operation, result.value_facts);
                    justified = recomputed.has_value() && same_literal(*recomputed, *fact.constant);
                }
                if (!justified)
                    add("Constant fact is not justified by its exact defining operation and executable inputs.",
                        defining_block != nullptr ? std::optional<IRBasicBlockId>(defining_block->id) : std::nullopt,
                        value.defining_operation, value.id);
            }
            if (fact.known_bits.bit_width != (type != nullptr ? type->bit_width : 0U))
                add("Known-bits width does not match the value type.", std::nullopt, std::nullopt, value.id);
            if (fact.known_bits.known_zero_bits.size() != word_count(fact.known_bits.bit_width) ||
                fact.known_bits.known_one_bits.size() != word_count(fact.known_bits.bit_width))
                add("Known-bits storage does not match its bit width.", std::nullopt, std::nullopt, value.id);
            else if (!fact.known_bits.known_zero_bits.empty())
            {
                const auto padding_mask = ~final_word_mask(fact.known_bits.bit_width);
                if ((fact.known_bits.known_zero_bits.back() & padding_mask) != 0U ||
                    (fact.known_bits.known_one_bits.back() & padding_mask) != 0U)
                    add("Known-bit storage sets bits outside the declared value width.",
                        std::nullopt, std::nullopt, value.id);
            }
            if (fact.unsigned_range.known && type != nullptr && type->bit_width > 0U &&
                type->bit_width <= 64U && fact.unsigned_range.maximum > width_mask(type->bit_width))
                add("Unsigned range exceeds the value's finite bit width.", std::nullopt, std::nullopt, value.id);
            if (fact.signed_range.known && type != nullptr && type->bit_width > 0U && type->bit_width < 64U)
            {
                const auto minimum = -(std::int64_t{1} << (type->bit_width - 1U));
                const auto maximum = (std::int64_t{1} << (type->bit_width - 1U)) - 1;
                if (fact.signed_range.minimum < minimum || fact.signed_range.maximum > maximum)
                    add("Signed range exceeds the value's finite bit width.", std::nullopt, std::nullopt, value.id);
            }
            const auto limit = std::min(fact.known_bits.known_zero_bits.size(),
                                        fact.known_bits.known_one_bits.size());
            for (std::size_t word = 0; word < limit; ++word)
                if ((fact.known_bits.known_zero_bits[word] & fact.known_bits.known_one_bits[word]) != 0U)
                    add("A bit cannot be simultaneously known zero and known one.",
                        std::nullopt, std::nullopt, value.id);
            if (fact.unsigned_range.known && fact.unsigned_range.minimum > fact.unsigned_range.maximum)
                add("Unsigned integer range has minimum greater than maximum.", std::nullopt, std::nullopt, value.id);
            if (fact.signed_range.known && fact.signed_range.minimum > fact.signed_range.maximum)
                add("Signed integer range has minimum greater than maximum.", std::nullopt, std::nullopt, value.id);
        }
    }

    std::set<IRBasicBlockId> block_ids;
    std::map<IRBasicBlockId, const IRDataFlowBlockFacts*> blocks;
    for (const auto& block : result.blocks)
    {
        if (!block_ids.insert(block.block).second) add("Data-flow result contains duplicate block records.", block.block);
        blocks.emplace(block.block, &block);
        if (!vector_sorted_unique(block.live_in) || !vector_sorted_unique(block.live_out))
            add("Liveness sets must be strictly sorted and unique.", block.block);
        if (!block.executable && (!block.live_in.empty() || !block.live_out.empty()))
            add("Non-executable block must not contribute live-in or live-out facts.", block.block);
        for (const auto value : block.live_in)
            if (module.find_value(value) == nullptr) add("Live-in set references an invalid value.", block.block, std::nullopt, value);
        for (const auto value : block.live_out)
            if (module.find_value(value) == nullptr) add("Live-out set references an invalid value.", block.block, std::nullopt, value);
    }
    if (result.blocks.size() != ssa.blocks.size()) add("Data-flow block facts do not cover the SSA blocks.");
    for (const auto& block : ssa.blocks)
        if (!blocks.contains(block.id)) add("SSA block is missing a data-flow block record.", block.id);

    std::set<IRControlFlowEdgeId> executable_edges;
    for (const auto edge_id : result.executable_edges)
    {
        if (!executable_edges.insert(edge_id).second) add("Executable edge list contains a duplicate edge.");
        const auto* edge = discovery.control_flow_graph.find_edge(edge_id);
        if (edge == nullptr) add("Executable edge references an unknown CFG edge.");
        else
        {
            const auto source = blocks.find(edge->source);
            if (source == blocks.end() || !source->second->executable)
                add("Executable edge originates from a non-executable block.", edge->source);
            if (edge->destination.has_value())
            {
                const auto destination = blocks.find(*edge->destination);
                if (destination != blocks.end() && !destination->second->executable)
                    add("Executable edge destination is not marked executable.", *edge->destination);
            }
        }
    }
    const auto entry = blocks.find(ssa.entry_block);
    if (entry == blocks.end() || !entry->second->executable)
        add("SSA entry block must be executable.", ssa.entry_block);

    // Independently check that every executable block is reachable over the
    // reported executable edges, and every reachable successor is included.
    std::set<IRBasicBlockId> reachable;
    if (entry != blocks.end() && entry->second->executable)
    {
        std::deque<IRBasicBlockId> queue{ssa.entry_block};
        reachable.insert(ssa.entry_block);
        while (!queue.empty())
        {
            const auto current = queue.front();
            queue.pop_front();
            for (const auto edge_id : executable_edges)
            {
                const auto* edge = discovery.control_flow_graph.find_edge(edge_id);
                if (edge == nullptr || edge->source != current || !edge->destination.has_value()) continue;
                if (blocks.contains(*edge->destination) && reachable.insert(*edge->destination).second)
                    queue.push_back(*edge->destination);
            }
        }
    }
    for (const auto& block : result.blocks)
        if (block.executable != reachable.contains(block.block))
            add("Executable-block set is inconsistent with executable-edge reachability.", block.block);

    // Independently reconstruct the selected outgoing edges from the reported
    // lattice facts and each block's conditional terminator. This prevents a
    // corrupted result from hiding a reachable successor by simply omitting an edge.
    std::set<IRControlFlowEdgeId> expected_executable_edges;
    for (const auto& block : ssa.blocks)
    {
        const auto block_fact = blocks.find(block.id);
        if (block_fact == blocks.end() || !block_fact->second->executable) continue;
        const auto branch = branch_condition(module, block);
        bool condition_known = false;
        bool take_branch = false;
        bool condition_uninitialized = false;
        if (branch.has_value())
        {
            const auto* condition_fact = get_fact(result.value_facts, *branch);
            if (condition_fact != nullptr && condition_fact->lattice == IRValueLatticeKind::constant &&
                condition_fact->constant.has_value())
            {
                condition_known = true;
                take_branch = !is_zero(*condition_fact->constant);
            }
            else if (condition_fact != nullptr &&
                condition_fact->lattice == IRValueLatticeKind::uninitialized)
                condition_uninitialized = true;
        }
        if (condition_uninitialized) continue;
        for (const auto& edge : discovery.control_flow_graph.edges)
        {
            if (edge.source != block.id) continue;
            bool selected = true;
            if (branch.has_value() && condition_known)
            {
                if (edge.kind == IRControlFlowEdgeKind::conditional_taken) selected = take_branch;
                else if (edge.kind == IRControlFlowEdgeKind::fallthrough) selected = !take_branch;
            }
            if (selected) expected_executable_edges.insert(edge.id);
        }
    }
    if (expected_executable_edges != executable_edges)
        add("Executable edges do not match the branch decisions represented by the data-flow facts.");

    // Recompute liveness from the independently supplied SSA layout. This also
    // checks that phi uses are predecessor-edge uses, not ordinary block uses.
    if (result.maximum_liveness_iterations == 0U || result.pointer_expression_depth == 0U)
        add("Data-flow analysis result has invalid recorded analysis budgets.");
    auto liveness = compute_liveness(module, discovery, ssa, executable_edges,
        result.maximum_liveness_iterations);
    if (!liveness) add("Could not independently recompute liveness: " + liveness.error().message);
    else
    {
        for (std::size_t index = 0; index < ssa.blocks.size(); ++index)
        {
            const auto found = blocks.find(ssa.blocks[index].id);
            if (found == blocks.end() || !found->second->executable) continue;
            const std::vector<IRValueId> expected_in((*liveness)[index].live_in.begin(), (*liveness)[index].live_in.end());
            const std::vector<IRValueId> expected_out((*liveness)[index].live_out.begin(), (*liveness)[index].live_out.end());
            if (found->second->live_in != expected_in || found->second->live_out != expected_out)
                add("Reported live-in/live-out sets do not satisfy the SSA liveness equations.", ssa.blocks[index].id);
        }
    }

    std::set<IROperationId> function_operations;
    for (std::size_t index = 0; index < ssa.blocks.size(); ++index)
        if (blocks.contains(ssa.blocks[index].id) && blocks.at(ssa.blocks[index].id)->executable)
            function_operations.insert(ssa.blocks[index].operations.begin(), ssa.blocks[index].operations.end());
    std::set<IROperationId> dead_seen;
    for (const auto operation_id : result.dead_operations)
    {
        if (!dead_seen.insert(operation_id).second) add("Dead-operation list contains a duplicate operation.", std::nullopt, operation_id);
        if (!function_operations.contains(operation_id))
        {
            add("Dead operation is not in an executable SSA block.", std::nullopt, operation_id);
            continue;
        }
        const auto* operation = module.find_operation(operation_id);
        if (operation == nullptr || !operation->effects.empty() ||
            operation->semantic_status != IRSemanticStatus::exact ||
            (!operation->result.has_value() && operation->additional_results.empty()))
            add("Dead-operation candidate is effectful, conservative, or has no result.", std::nullopt, operation_id);
    }

    std::unordered_set<std::size_t> executable_block_indices;
    for (std::size_t index = 0; index < ssa.blocks.size(); ++index)
    {
        const auto found = blocks.find(ssa.blocks[index].id);
        if (found != blocks.end() && found->second->executable)
            executable_block_indices.insert(index);
    }
    const auto expected_dead_operations = find_dead_operations(module, ssa, executable_block_indices);
    if (expected_dead_operations != result.dead_operations)
        add("Dead-operation candidates do not match a fresh backwards use/effect analysis.");

    std::set<IROperationId> memory_operation_ids;
    for (const auto& reference : result.memory_references)
    {
        if (!memory_operation_ids.insert(reference.operation).second)
            add("Memory-reference list contains duplicate operation IDs.", std::nullopt, reference.operation);
        const auto* operation = module.find_operation(reference.operation);
        if (operation == nullptr || !function_operations.contains(reference.operation) ||
            module.find_value(reference.pointer) == nullptr || reference.access_width_bits == 0U)
            add("Memory reference has invalid operation, pointer, or width metadata.", std::nullopt, reference.operation);
        if (reference.canonical_address_known && !reference.canonical_base.valid() &&
            !reference.absolute_address_known)
            add("Canonical memory address has neither a base value nor an absolute address.", std::nullopt, reference.operation);
    }
    std::vector<IRMemoryReference> expected_memory_references;
    for (const auto& block : ssa.blocks)
    {
        const auto block_fact = blocks.find(block.id);
        if (block_fact == blocks.end() || !block_fact->second->executable) continue;
        for (const auto operation_id : block.operations)
        {
            const auto* operation = module.find_operation(operation_id);
            if (operation == nullptr) continue;
            const auto reference = make_memory_reference(
                module, *operation, result.value_facts, result.pointer_expression_depth);
            if (reference.has_value()) expected_memory_references.push_back(*reference);
        }
    }
    const auto same_memory_reference = [](const IRMemoryReference& left, const IRMemoryReference& right)
    {
        return left.operation == right.operation && left.kind == right.kind && left.pointer == right.pointer &&
            left.address_space == right.address_space && left.access_width_bits == right.access_width_bits &&
            left.canonical_base == right.canonical_base && left.canonical_offset == right.canonical_offset &&
            left.canonical_address_known == right.canonical_address_known &&
            left.absolute_address_known == right.absolute_address_known &&
            left.absolute_address == right.absolute_address;
    };
    if (expected_memory_references.size() != result.memory_references.size() ||
        !std::equal(expected_memory_references.begin(), expected_memory_references.end(),
            result.memory_references.begin(), result.memory_references.end(), same_memory_reference))
        add("Memory-reference records do not match the source memory operations and pointer expressions.");

    std::set<std::pair<IROperationId, IROperationId>> alias_keys;
    for (const auto& relation : result.alias_relations)
    {
        auto first = relation.first_operation;
        auto second = relation.second_operation;
        if (second < first) std::swap(first, second);
        if (!alias_keys.insert({first, second}).second)
            add("Alias relation list contains a duplicate operation pair.");
        const auto first_ref = std::find_if(result.memory_references.begin(), result.memory_references.end(),
            [first](const IRMemoryReference& item) { return item.operation == first; });
        const auto second_ref = std::find_if(result.memory_references.begin(), result.memory_references.end(),
            [second](const IRMemoryReference& item) { return item.operation == second; });
        if (first_ref == result.memory_references.end() || second_ref == result.memory_references.end())
            add("Alias relation does not reference two recorded memory operations.");
        else if (classify_alias(*first_ref, *second_ref) != relation.kind)
            add("Alias relation is inconsistent with its memory-reference intervals.");
    }
    const auto expected_pairs = result.memory_references.size() *
        (result.memory_references.empty() ? 0U : result.memory_references.size() - 1U) / 2U;
    if (result.alias_relations.size() != expected_pairs)
        add("Alias relation table does not contain every pair of memory references.");

    return report;
}

std::string_view to_string(IRValueLatticeKind kind) noexcept
{
    switch (kind)
    {
    case IRValueLatticeKind::uninitialized: return "uninitialized";
    case IRValueLatticeKind::constant: return "constant";
    case IRValueLatticeKind::overdefined: return "overdefined";
    }
    return "unknown";
}

std::string_view to_string(IRAliasKind kind) noexcept
{
    switch (kind)
    {
    case IRAliasKind::no_alias: return "no_alias";
    case IRAliasKind::must_alias: return "must_alias";
    case IRAliasKind::partial_alias: return "partial_alias";
    case IRAliasKind::may_alias: return "may_alias";
    }
    return "unknown";
}

} // namespace e3fc::ir
