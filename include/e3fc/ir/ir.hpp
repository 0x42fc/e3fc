#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

#include "e3fc/ir/ir_provenance.hpp"
#include "e3fc/ir/ir_types.hpp"

namespace e3fc::ir
{

enum class IRValueKind : std::uint8_t
{
    constant,
    input,
    operation_result,
    unknown,
};

struct IRValue
{
    IRValueId id;
    IRTypeId type;
    IRValueKind kind = IRValueKind::input;
    std::optional<BitVectorLiteral> constant;
    std::optional<IROperationId> defining_operation;
    std::string debug_name;
    std::string unknown_reason;
    IRProvenance provenance;
};

enum class IROpcode : std::uint16_t
{
    nop,
    copy,
    add,
    subtract,
    multiply,
    unsigned_divide,
    signed_divide,
    unsigned_remainder,
    signed_remainder,
    bit_and,
    bit_or,
    bit_xor,
    bit_not,
    negate,
    shift_left,
    logical_shift_right,
    arithmetic_shift_right,
    rotate_left,
    rotate_right,
    rotate_carry_left,
    rotate_carry_right,
    population_count,
    count_leading_zeros,
    count_trailing_zeros,
    concat,
    equal,
    not_equal,
    unsigned_less_than,
    unsigned_less_equal,
    signed_less_than,
    signed_less_equal,
    floating_add,
    floating_subtract,
    floating_multiply,
    floating_divide,
    zero_extend,
    sign_extend,
    truncate,
    bitcast,
    select,
    extract_bits,
    insert_bits,
    load,
    store,
    conditional_store,
    atomic_rmw,
    read_state,
    write_state,
    call,
    jump,
    conditional_branch,
    return_from_function,
    phi,
    intrinsic,
    unknown_effect,
    // Appended to preserve the numeric values of the original M1-M4 opcodes.
    bit_and_not,
    bit_field_extract,
    zero_high_bits,
    parallel_bit_deposit,
    parallel_bit_extract,
    byte_swap,
};

// Existing M1-M4 opcode values are preserved. New M5 semantic opcodes are
// appended so stable IDs from earlier checkpoints do not silently change.
static_assert(static_cast<std::uint16_t>(IROpcode::concat) == 24U);
static_assert(static_cast<std::uint16_t>(IROpcode::unknown_effect) == 54U);

enum class IRSemanticStatus : std::uint8_t
{
    exact,
    conservative,
    unknown,
    architecturally_undefined,
    environment_dependent,
};

enum class IREffect : std::uint16_t
{
    none = 0,
    read_memory = 1U << 0U,
    write_memory = 1U << 1U,
    read_architectural_state = 1U << 2U,
    write_architectural_state = 1U << 3U,
    control_flow = 1U << 4U,
    atomic = 1U << 5U,
    volatile_access = 1U << 6U,
    may_trap = 1U << 7U,
    unknown = 1U << 8U,
};

class IREffectSet
{
public:
    constexpr IREffectSet() noexcept = default;
    constexpr IREffectSet(IREffect effect) noexcept
        : bits_(static_cast<std::uint16_t>(effect))
    {
    }

    explicit constexpr IREffectSet(std::uint16_t bits) noexcept : bits_(bits) {}

    [[nodiscard]] constexpr std::uint16_t bits() const noexcept { return bits_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return bits_ == 0; }
    [[nodiscard]] constexpr bool contains(IREffect effect) const noexcept
    {
        const auto mask = static_cast<std::uint16_t>(effect);
        return (bits_ & mask) == mask;
    }

    constexpr IREffectSet& operator|=(IREffect effect) noexcept
    {
        bits_ |= static_cast<std::uint16_t>(effect);
        return *this;
    }

    constexpr IREffectSet& operator|=(IREffectSet other) noexcept
    {
        bits_ |= other.bits_;
        return *this;
    }

    auto operator<=>(const IREffectSet&) const = default;

private:
    std::uint16_t bits_ = 0;
};

[[nodiscard]] constexpr IREffectSet operator|(IREffect left, IREffect right) noexcept
{
    return IREffectSet(static_cast<std::uint16_t>(left) |
                       static_cast<std::uint16_t>(right));
}

[[nodiscard]] constexpr IREffectSet operator|(IREffectSet left, IREffect right) noexcept
{
    left |= right;
    return left;
}

enum class IRAtomicRmwKind : std::uint8_t
{
    exchange,
    add,
    add_with_carry,
    subtract,
    subtract_with_borrow,
    bit_and,
    bit_or,
    bit_xor,
    bit_not,
    negate,
    increment,
    decrement,
    compare_exchange,
    bit_set,
    bit_reset,
    bit_complement,
};

enum class IRMemoryOrdering : std::uint8_t
{
    not_applicable,
    relaxed,
    acquire,
    release,
    acquire_release,
    sequentially_consistent,
};

struct IRBitSliceAttributes
{
    std::uint32_t bit_offset = 0;
};

struct IRMemoryAccessAttributes
{
    // Loads consume a memory-state token and an address. Stores consume the
    // prior token, address and data, then produce the next memory-state token.
    // Zero means that the access width is inferred from the data/result type.
    std::uint32_t access_width_bits = 0;
    // Zero means unknown alignment; otherwise this must be a power of two.
    std::uint32_t alignment = 0;
    std::uint32_t address_space = 0;
    IRMemoryOrdering ordering = IRMemoryOrdering::not_applicable;
    bool is_volatile = false;
    // Minimum alignment required by the instruction encoding. Unlike
    // `alignment` (an observed/proven property), this can cause #GP when the
    // actual address does not satisfy the requirement. Appended for aggregate
    // initializer compatibility with M1-M5.
    std::uint32_t required_alignment = 0;
};

struct IRAtomicRmwAttributes
{
    IRAtomicRmwKind kind = IRAtomicRmwKind::exchange;
    std::uint32_t access_width_bits = 0;
    IRMemoryOrdering ordering = IRMemoryOrdering::sequentially_consistent;
    std::uint32_t alignment = 0;
    std::uint32_t address_space = 0;
    bool is_locked = false;
    bool is_implicitly_atomic = false;
    bool is_volatile = false;
};

struct IRStateAccessAttributes
{
    // Architecture-neutral until IR-M2 defines concrete state banks and slices.
    std::string state_space;
    std::uint32_t bit_offset = 0;
    std::uint32_t bit_width = 0;
};

struct IRCallAttributes
{
    std::string calling_convention;
    bool may_unwind = true;
};

struct IRControlFlowAttributes
{
    // Direct control transfers carry a statically known address. Indirect
    // transfers carry the target as an operand instead.
    std::optional<std::uint64_t> target_address;
    bool is_indirect = false;
    // RET imm16 adjusts the stack after consuming the return address.
    std::uint16_t stack_adjustment_bytes = 0;
};

enum class IRFPRoundingModeSource : std::uint8_t
{
    unspecified,
    x87_control_word,
    mxcsr,
};

struct IRFloatingPointAttributes
{
    IRFPRoundingModeSource rounding_mode_source = IRFPRoundingModeSource::unspecified;
    bool uses_precision_control = false;
    bool updates_exception_status = false;
    bool may_trap_if_unmasked = false;
};

struct IRIntrinsicAttributes
{
    std::string intrinsic_name;
};

enum class IRX87StackAction : std::uint8_t
{
    read_stack_register,
    write_stack_register,
    push,
    pop,
};

struct IRX87StackAttributes
{
    IRX87StackAction action = IRX87StackAction::read_stack_register;
    bool uses_runtime_top = true;
    bool updates_top = false;
    bool updates_tag_word = false;
    bool may_raise_stack_fault = false;
};

// Semantic contract for a packed or scalar-lane vector intrinsic. The result
// type remains a first-class IR vector type; these fields make lane shape and
// MXCSR dependencies verifier-visible rather than hiding them in a name.
struct IRVectorOperationAttributes
{
    std::string intrinsic_name;
    std::uint32_t lane_width_bits = 0;
    std::uint32_t lane_count = 0;
    bool scalar_lane_only = false;
    bool preserves_inactive_lanes = false;
    bool reads_mxcsr = false;
    bool updates_mxcsr_status = false;
};

enum class IRAVXEncoding : std::uint8_t
{
    vex,
    evex,
};

enum class IRVectorMaskMode : std::uint8_t
{
    none,
    merge,
    zero,
};

// Explicit contract for AVX/AVX2/AVX-512 vector operations. Operand indices
// avoid relying on a fixed operand order when merge masking and MXCSR apply.
struct IRAVXVectorOperationAttributes
{
    std::string intrinsic_name;
    std::uint32_t vector_width_bits = 0;
    std::uint32_t lane_width_bits = 0;
    std::uint32_t lane_count = 0;
    IRAVXEncoding encoding = IRAVXEncoding::vex;
    bool floating_point = false;
    IRVectorMaskMode mask_mode = IRVectorMaskMode::none;
    std::uint8_t opmask_register = 0;
    std::uint8_t source1_operand_index = 0;
    std::uint8_t source2_operand_index = 1;
    std::optional<std::uint8_t> merge_source_operand_index;
    std::optional<std::uint8_t> mask_operand_index;
    std::optional<std::uint8_t> mxcsr_operand_index;
    bool updates_mxcsr_status = false;
    bool broadcasted_memory_source = false;
    std::uint32_t broadcast_element_width_bits = 0;
    bool embedded_rounding = false;
    std::uint8_t rounding_mode = 0;
    bool suppress_all_exceptions = false;
};

// Incoming predecessor IDs are parallel to phi operands. A zero predecessor
// denotes the synthetic function-entry edge and is used only when the entry
// block itself participates in a back-edge cycle.
struct IRPhiAttributes
{
    std::vector<std::uint32_t> predecessor_block_ids;
};

struct IRUnknownEffectAttributes
{
    std::string reason;
    bool may_read_memory = true;
    bool may_write_memory = true;
    bool may_read_architectural_state = true;
    bool may_write_architectural_state = true;
    bool may_transfer_control = true;
    bool may_trap = true;
};

using IROperationAttributes = std::variant<
    std::monostate,
    IRBitSliceAttributes,
    IRMemoryAccessAttributes,
    IRAtomicRmwAttributes,
    IRStateAccessAttributes,
    IRCallAttributes,
    IRControlFlowAttributes,
    IRFloatingPointAttributes,
    IRIntrinsicAttributes,
    IRX87StackAttributes,
    IRVectorOperationAttributes,
    IRAVXVectorOperationAttributes,
    IRPhiAttributes,
    IRUnknownEffectAttributes>;

struct IROperation
{
    IROperationId id;
    IROpcode opcode = IROpcode::nop;
    std::vector<IRValueId> operands;
    std::optional<IRValueId> result;
    std::vector<IRValueId> additional_results;
    IREffectSet effects;
    IRSemanticStatus semantic_status = IRSemanticStatus::exact;
    IROperationAttributes attributes;
    IRProvenance provenance;
};

struct IROperationSpec
{
    IROpcode opcode = IROpcode::nop;
    std::vector<IRValueId> operands;
    std::optional<IRTypeId> result_type;
    std::vector<IRTypeId> additional_result_types;
    IREffectSet effects;
    IRSemanticStatus semantic_status = IRSemanticStatus::exact;
    IROperationAttributes attributes;
    IRProvenance provenance;
    std::string result_debug_name;
};

struct IROperationBuildResult
{
    IROperationId operation;
    std::optional<IRValueId> result;
    std::vector<IRValueId> additional_results;
};

struct IRModuleCheckpoint
{
    const void* owner = nullptr;
    std::size_t type_count = 0;
    std::size_t source_instruction_count = 0;
    std::size_t value_count = 0;
    std::size_t operation_count = 0;
};

class IRModule
{
public:
    explicit IRModule(IRModuleMetadata metadata = {});

    // Checkpoints support transactional builders. A rollback removes only
    // objects appended after the checkpoint; IDs from the retained prefix
    // remain stable. Do not publish IDs created after a checkpoint until the
    // transaction commits.
    [[nodiscard]] IRModuleCheckpoint checkpoint() const noexcept;
    [[nodiscard]] IRResult<void> rollback(const IRModuleCheckpoint& checkpoint);

    [[nodiscard]] const IRModuleMetadata& metadata() const noexcept;
    [[nodiscard]] const std::vector<IRType>& types() const noexcept;
    [[nodiscard]] const std::vector<IRSourceInstruction>& source_instructions() const noexcept;
    [[nodiscard]] const std::vector<IRValue>& values() const noexcept;
    [[nodiscard]] const std::vector<IROperation>& operations() const noexcept;

    [[nodiscard]] const IRType* find_type(IRTypeId id) const noexcept;
    [[nodiscard]] const IRSourceInstruction* find_source_instruction(
        IRSourceInstructionId id) const noexcept;
    [[nodiscard]] const IRValue* find_value(IRValueId id) const noexcept;
    [[nodiscard]] const IROperation* find_operation(IROperationId id) const noexcept;

    [[nodiscard]] IRResult<IRTypeId> intern_type(const IRTypeSpec& spec);
    [[nodiscard]] IRResult<IRSourceInstructionId> add_source_instruction(
        std::uint64_t virtual_address,
        std::span<const std::uint8_t> bytes,
        std::optional<std::uint64_t> decoder_instruction_id = std::nullopt,
        std::string section_name = {});

    [[nodiscard]] IRResult<IRValueId> add_input_value(
        IRTypeId type,
        std::string debug_name = {},
        IRProvenance provenance = {});
    [[nodiscard]] IRResult<IRValueId> add_constant_value(
        IRTypeId type,
        BitVectorLiteral literal,
        std::string debug_name = {},
        IRProvenance provenance = {});
    [[nodiscard]] IRResult<IRValueId> add_unknown_value(
        IRTypeId type,
        std::string reason,
        std::string debug_name = {},
        IRProvenance provenance = {});

    [[nodiscard]] IRResult<IROperationBuildResult> append_operation(
        IROperationSpec spec);
    // Phi nodes may be created before loop back-edge values exist. Bind their
    // incoming values after the corresponding definitions have been created.
    [[nodiscard]] IRResult<void> set_phi_inputs(
        IROperationId phi_operation,
        std::span<const IRValueId> incoming_values);
    // SSA construction uses these two controlled rewrites while building on
    // a private module copy. Operand replacement preserves the original type.
    [[nodiscard]] IRResult<void> replace_operation_operand(
        IROperationId operation,
        std::size_t operand_index,
        IRValueId replacement);
    [[nodiscard]] IRResult<void> rewrite_state_read_as_copy(
        IROperationId read_operation,
        IRValueId reaching_definition);

private:
    [[nodiscard]] IRResult<void> validate_provenance(const IRProvenance& provenance) const;
    [[nodiscard]] IRResult<IRValueId> allocate_value_id() const;
    [[nodiscard]] IRResult<IROperationId> allocate_operation_id() const;
    [[nodiscard]] IRResult<IRSourceInstructionId> allocate_source_instruction_id() const;

    IRModuleMetadata metadata_;
    std::vector<IRType> types_;
    std::vector<IRSourceInstruction> source_instructions_;
    std::vector<IRValue> values_;
    std::vector<IROperation> operations_;
};

[[nodiscard]] std::string_view to_string(IROpcode opcode) noexcept;
[[nodiscard]] std::string_view to_string(IRSemanticStatus status) noexcept;

} // namespace e3fc::ir
