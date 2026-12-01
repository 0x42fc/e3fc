#pragma once

#include <compare>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <vector>

namespace e3fc::ir
{

template <typename Tag>
class StableId
{
public:
    constexpr StableId() noexcept = default;
    explicit constexpr StableId(std::uint32_t value) noexcept : value_(value) {}

    [[nodiscard]] constexpr std::uint32_t value() const noexcept
    {
        return value_;
    }

    [[nodiscard]] constexpr bool valid() const noexcept
    {
        return value_ != 0;
    }

    explicit constexpr operator bool() const noexcept
    {
        return valid();
    }

    auto operator<=>(const StableId&) const = default;

private:
    std::uint32_t value_ = 0;
};

struct TypeIdTag;
struct ValueIdTag;
struct OperationIdTag;
struct SourceInstructionIdTag;

using IRTypeId = StableId<TypeIdTag>;
using IRValueId = StableId<ValueIdTag>;
using IROperationId = StableId<OperationIdTag>;
using IRSourceInstructionId = StableId<SourceInstructionIdTag>;

enum class IRErrorCode : std::uint16_t
{
    invalid_argument,
    invalid_type,
    invalid_value,
    invalid_operation,
    invalid_provenance,
    invalid_constant,
    id_space_exhausted,
    duplicate_definition,
    unsupported_operation,
};

struct IRError
{
    IRErrorCode code = IRErrorCode::invalid_argument;
    std::string message;
};

template <typename T>
using IRResult = std::expected<T, IRError>;

enum class IRTypeKind : std::uint8_t
{
    void_type,
    bit_vector,
    floating_point,
    pointer,
    vector,
    mask,
    memory_state,
};

enum class IntegerSignedness : std::uint8_t
{
    signless,
    signed_integer,
    unsigned_integer,
};

enum class FloatingPointFormat : std::uint8_t
{
    none,
    ieee_binary16,
    bfloat16,
    ieee_binary32,
    ieee_binary64,
    x87_extended80,
    ieee_binary128,
    custom,
};

inline constexpr std::uint32_t maximum_ir_bit_width = 65536;

struct IRTypeSpec
{
    IRTypeKind kind = IRTypeKind::void_type;
    std::uint32_t bit_width = 0;
    IntegerSignedness signedness = IntegerSignedness::signless;
    FloatingPointFormat floating_format = FloatingPointFormat::none;
    IRTypeId element_type;
    std::uint32_t element_count = 0;
    std::uint32_t address_space = 0;

    [[nodiscard]] static constexpr IRTypeSpec void_type() noexcept
    {
        return {};
    }

    [[nodiscard]] static constexpr IRTypeSpec bits(
        std::uint32_t width,
        IntegerSignedness signedness = IntegerSignedness::signless) noexcept
    {
        IRTypeSpec result;
        result.kind = IRTypeKind::bit_vector;
        result.bit_width = width;
        result.signedness = signedness;
        return result;
    }

    [[nodiscard]] static constexpr IRTypeSpec floating(
        FloatingPointFormat format,
        std::uint32_t custom_width = 0) noexcept
    {
        IRTypeSpec result;
        result.kind = IRTypeKind::floating_point;
        result.floating_format = format;
        result.bit_width = custom_width;
        return result;
    }

    [[nodiscard]] static constexpr IRTypeSpec pointer(
        std::uint32_t width,
        std::uint32_t address_space = 0) noexcept
    {
        IRTypeSpec result;
        result.kind = IRTypeKind::pointer;
        result.bit_width = width;
        result.address_space = address_space;
        return result;
    }

    [[nodiscard]] static constexpr IRTypeSpec vector(
        IRTypeId element,
        std::uint32_t count) noexcept
    {
        IRTypeSpec result;
        result.kind = IRTypeKind::vector;
        result.element_type = element;
        result.element_count = count;
        return result;
    }

    [[nodiscard]] static constexpr IRTypeSpec mask(std::uint32_t width) noexcept
    {
        IRTypeSpec result;
        result.kind = IRTypeKind::mask;
        result.bit_width = width;
        return result;
    }

    [[nodiscard]] static constexpr IRTypeSpec memory_state() noexcept
    {
        IRTypeSpec result;
        result.kind = IRTypeKind::memory_state;
        return result;
    }
};

struct IRType
{
    IRTypeId id;
    IRTypeKind kind = IRTypeKind::void_type;
    std::uint32_t bit_width = 0;
    IntegerSignedness signedness = IntegerSignedness::signless;
    FloatingPointFormat floating_format = FloatingPointFormat::none;
    IRTypeId element_type;
    std::uint32_t element_count = 0;
    std::uint32_t address_space = 0;

    auto operator<=>(const IRType&) const = default;
};

// Words are stored least-significant first. Unused high bits in the final word
// must be zero; this gives each finite-width bit pattern one canonical form.
struct BitVectorLiteral
{
    std::uint32_t bit_width = 0;
    std::vector<std::uint64_t> words;

    [[nodiscard]] static IRResult<BitVectorLiteral> from_u64(
        std::uint32_t bit_width,
        std::uint64_t value);

    [[nodiscard]] bool has_canonical_storage() const noexcept;
};

[[nodiscard]] std::string_view to_string(IRTypeKind kind) noexcept;
[[nodiscard]] std::string_view to_string(IRErrorCode code) noexcept;

} // namespace e3fc::ir
