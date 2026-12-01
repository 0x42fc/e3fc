// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#include "e3fc/architecture/x86_64/decoder.hpp"

#include <bit>
#include <limits>
#include <optional>
#include <utility>

#include "e3fc/core/byte_reader.hpp"

namespace e3fc::architecture::x86_64
{

namespace
{

// Encoding form used by the current instruction.

enum class X86EncodingFamily : std::uint8_t
{
    legacy,
    rex,
    vex2,
    vex3,
    evex
};

// Encoding information collected while decoding one instruction.
// Kept separate from the final public X86Instruction.

struct X86EncodingState
{
    X86EncodingFamily family{X86EncodingFamily::legacy};
    X86Prefixes prefixes{};
    X86OpcodeMap opcode_map{X86OpcodeMap::primary};
    std::uint8_t opcode{};

    bool vector_r{};
    bool vector_x{};
    bool vector_b{};
    bool vector_r2{};
    bool vector_x2{};
    bool vector_b2{};
    bool vector_w{};
    std::uint8_t vector_pp{};
    std::uint8_t vector_map{};
    std::uint16_t vector_length_bits{};
    std::uint8_t vector_vvvv{};
    std::uint8_t evex_disp8_scale{};
};

class InstructionDecoder
{
public:
    InstructionDecoder(
        std::span<const std::byte> code,
        std::uint64_t address)
        : code_(code),
          reader_(code),
          address_(address)
    {
        instruction_.address = address;
    }

    [[nodiscard]]
    Result<X86Instruction> decode()
    {
        auto prefix_result = parse_prefixes();

        if (!prefix_result) {
            return std::unexpected(prefix_result.error());
        }

        auto opcode_result = read_u8();

        if (!opcode_result) {
            return std::unexpected(opcode_result.error());
        }

        const std::uint8_t first_opcode = *opcode_result;
        encoding_.opcode = first_opcode;

        Result<void> decode_result = {};
        if (first_opcode == 0xC4 || first_opcode == 0xC5 ||
            first_opcode == 0x62) {
            decode_result = decode_vector_prefix(first_opcode);
        } else {
            decode_result = decode_primary_opcode(first_opcode);
        }

        if (!decode_result) {
            return std::unexpected(decode_result.error());
        }

        if (encoding_.prefixes.lock) {
            auto lock_result = validate_lock_prefix();

            if (!lock_result) {
                return std::unexpected(lock_result.error());
            }
        }

        const std::size_t length = reader_.position();

        instruction_.length = static_cast<std::uint8_t>(length);
        instruction_.prefixes = encoding_.prefixes;
        instruction_.opcode_map = encoding_.opcode_map;
        instruction_.opcode = encoding_.opcode;

        for (std::size_t index = 0; index < length; ++index) {
            instruction_.bytes[index] = code_[index];
        }

        return instruction_;
    }

private:

    // Intel 64 LOCK rules, only read modify write ORM instructions in this
    // allowlist accept an explicit LOCK prefix, and operand 0 must be memory.
    // XCHG with memory is implicitly locked, but an explicit LOCK prefix is
    // also valid for that memory destination form.

    [[nodiscard]]
    Result<void> validate_lock_prefix() const
    {
        bool lockable_instruction = false;

        switch (instruction_.mnemonic) {
        case X86Mnemonic::add:
        case X86Mnemonic::adc:
        case X86Mnemonic::bit_and:
        case X86Mnemonic::bit_or:
        case X86Mnemonic::bit_xor:
        case X86Mnemonic::sub:
        case X86Mnemonic::sbb:
        case X86Mnemonic::inc:
        case X86Mnemonic::dec:
        case X86Mnemonic::bit_not:
        case X86Mnemonic::neg:
        case X86Mnemonic::cmpxchg:
        case X86Mnemonic::cmpxchg8b:
        case X86Mnemonic::cmpxchg16b:
        case X86Mnemonic::xadd:
        case X86Mnemonic::bts:
        case X86Mnemonic::btr:
        case X86Mnemonic::btc:
        case X86Mnemonic::xchg:
            lockable_instruction = true;
            break;

        default:
            break;
        }

        if (!lockable_instruction) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "LOCK prefix is not valid for this instruction."
            );
        }

        if (instruction_.operand_count == 0 ||
            instruction_.operands[0].kind !=
                X86OperandKind::memory_operand) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "LOCK prefix requires a memory destination operand."
            );
        }

        return {};
    }

    struct ModRMResult
    {
        std::uint8_t raw = 0;
        std::uint8_t group = 0;

        X86Operand reg_operand{};
        X86Operand rm_operand{};
    };

    enum class RegisterClass : std::uint8_t
    {
        general,
        xmm,
        ymm,
        zmm,
        mask,
        mmx,
        x87,
        control,
        debug
    };

    // Register construction

    [[nodiscard]]
    static X86Register make_register(
        unsigned code,
        RegisterClass register_class) noexcept
    {
        switch (register_class) {

        case RegisterClass::general:
            if (code <= 15) {
                return static_cast<X86Register>(code);
            }
            break;

        case RegisterClass::xmm:
            if (code <= 31) {
                return static_cast<X86Register>(17U + code);
            }
            break;

        case RegisterClass::ymm:
            if (code <= 31) {
                return static_cast<X86Register>(49U + code);
            }
            break;

        case RegisterClass::zmm:
            if (code <= 31) {
                return static_cast<X86Register>(81U + code);
            }
            break;

        case RegisterClass::mask:
            if (code <= 7) {
                return static_cast<X86Register>(129U + code);
            }
            break;

        case RegisterClass::mmx:
            if (code <= 7) {
                return static_cast<X86Register>(113U + code);
            }
            break;

        case RegisterClass::x87:
            if (code <= 7) {
                return static_cast<X86Register>(121U + code);
            }
            break;

        case RegisterClass::control:
            if (code <= 15) {
                return static_cast<X86Register>(137U + code);
            }
            break;

        case RegisterClass::debug:
            if (code <= 15) {
                return static_cast<X86Register>(153U + code);
            }
            break;
        }

        return X86Register::none;
    }

    // Basic reading and instruction length validation

    [[nodiscard]]
    Result<void> ensure_instruction_room(std::size_t size) const
    {
        const std::size_t position = reader_.position();

        if (position > maximum_instruction_size ||
            size > maximum_instruction_size - position) {

            return make_error<void>(
                ErrorCode::malformed_binary,
                "x86-64 instruction exceeds the 15-byte limit."
            );
        }

        return {};
    }

    [[nodiscard]]
    std::optional<std::uint8_t> peek_u8() const noexcept
    {
        const std::size_t position = reader_.position();

        if (position >= code_.size()) {
            return std::nullopt;
        }

        return std::to_integer<std::uint8_t>(code_[position]);
    }

    [[nodiscard]]
    Result<std::uint8_t> read_u8()
    {
        auto room = ensure_instruction_room(1);

        if (!room) {
            return std::unexpected(room.error());
        }

        return reader_.read_u8();
    }

    [[nodiscard]]
    Result<std::uint16_t> read_u16()
    {
        auto room = ensure_instruction_room(2);

        if (!room) {
            return std::unexpected(room.error());
        }

        return reader_.read_u16_le();
    }

    [[nodiscard]]
    Result<std::uint32_t> read_u32()
    {
        auto room = ensure_instruction_room(4);

        if (!room) {
            return std::unexpected(room.error());
        }

        return reader_.read_u32_le();
    }

    [[nodiscard]]
    Result<std::uint64_t> read_u64()
    {
        auto room = ensure_instruction_room(8);

        if (!room) {
            return std::unexpected(room.error());
        }

        return reader_.read_u64_le();
    }

    [[nodiscard]]
    Result<std::int8_t> read_i8()
    {
        auto value = read_u8();

        if (!value) {
            return std::unexpected(value.error());
        }

        return std::bit_cast<std::int8_t>(*value);
    }

    [[nodiscard]]
    Result<std::int32_t> read_i32()
    {
        auto value = read_u32();

        if (!value) {
            return std::unexpected(value.error());
        }

        return std::bit_cast<std::int32_t>(*value);
    }

    // Prefix decoding

    [[nodiscard]]
    static bool is_legacy_prefix(std::uint8_t value) noexcept
    {
        switch (value) {
        case 0xF0:
        case 0xF2:
        case 0xF3:

        case 0x2E:
        case 0x36:
        case 0x3E:
        case 0x26:
        case 0x64:
        case 0x65:

        case 0x66:
        case 0x67:
            return true;

        default:
            return false;
        }
    }

    void apply_legacy_prefix(std::uint8_t value) noexcept
    {
        switch (value) {
        case 0xF0:
            encoding_.prefixes.lock = true;
            break;

        case 0xF2:
            encoding_.prefixes.repeat_not_equal = true;
            encoding_.prefixes.repeat = false;
            break;

        case 0xF3:
            encoding_.prefixes.repeat = true;
            encoding_.prefixes.repeat_not_equal = false;
            break;

        case 0x66:
            encoding_.prefixes.operand_size_override = true;
            break;

        case 0x67:
            encoding_.prefixes.address_size_override = true;
            break;

        case 0x26:
            encoding_.prefixes.segment = X86SegmentRegister::es;
            break;

        case 0x2E:
            encoding_.prefixes.segment = X86SegmentRegister::cs;
            break;

        case 0x36:
            encoding_.prefixes.segment = X86SegmentRegister::ss;
            break;

        case 0x3E:
            encoding_.prefixes.segment = X86SegmentRegister::ds;
            break;

        case 0x64:
            encoding_.prefixes.segment = X86SegmentRegister::fs;
            break;

        case 0x65:
            encoding_.prefixes.segment = X86SegmentRegister::gs;
            break;

        default:
            break;
        }
    }

    [[nodiscard]]
    Result<void> parse_prefixes()
    {
        while (auto value = peek_u8()) {

            if (is_legacy_prefix(*value)) {

                auto consumed = read_u8();

                if (!consumed) {
                    return std::unexpected(consumed.error());
                }

                // A legacy prefix after REX makes the previous
                // REX prefix ineffective.
                encoding_.prefixes.rex_present = false;
                encoding_.prefixes.rex = 0;
                encoding_.family = X86EncodingFamily::legacy;

                apply_legacy_prefix(*value);
                continue;
            }

            // REX prefixes are recognized in 64-bit mode.
            if (*value >= 0x40 && *value <= 0x4F) {

                auto consumed = read_u8();

                if (!consumed) {
                    return std::unexpected(consumed.error());
                }

                // The last effective REX prefix is retained.
                encoding_.prefixes.rex_present = true;
                encoding_.prefixes.rex = *value;
                encoding_.family = X86EncodingFamily::rex;

                continue;
            }

            break;
        }

        return {};
    }

    [[nodiscard]]
    unsigned operand_size() const noexcept
    {
        if (rex_w()) {
            return 64;
        }

        if (encoding_.prefixes.operand_size_override) {
            return 16;
        }

        return 32;
    }

    [[nodiscard]]
    unsigned stack_operand_size() const noexcept
    {
        return encoding_.prefixes.operand_size_override ? 16 : 64;
    }

    [[nodiscard]]
    unsigned address_size() const noexcept
    {
        return encoding_.prefixes.address_size_override ? 32 : 64;
    }

    [[nodiscard]]
    bool rex_w() const noexcept
    {
        if (encoding_.family == X86EncodingFamily::vex2 ||
            encoding_.family == X86EncodingFamily::vex3 ||
            encoding_.family == X86EncodingFamily::evex) {
            return encoding_.vector_w;
        }
        return encoding_.prefixes.rex_present &&
               (encoding_.prefixes.rex & 0x08) != 0;
    }

    [[nodiscard]]
    bool rex_r() const noexcept
    {
        if (encoding_.family == X86EncodingFamily::vex2 ||
            encoding_.family == X86EncodingFamily::vex3 ||
            encoding_.family == X86EncodingFamily::evex) {
            return encoding_.vector_r;
        }
        return encoding_.prefixes.rex_present &&
               (encoding_.prefixes.rex & 0x04) != 0;
    }

    [[nodiscard]]
    bool rex_x() const noexcept
    {
        if (encoding_.family == X86EncodingFamily::vex3 ||
            encoding_.family == X86EncodingFamily::evex) {
            return encoding_.vector_x;
        }
        return encoding_.prefixes.rex_present &&
               (encoding_.prefixes.rex & 0x02) != 0;
    }

    [[nodiscard]]
    bool rex_b() const noexcept
    {
        if (encoding_.family == X86EncodingFamily::vex3 ||
            encoding_.family == X86EncodingFamily::evex) {
            return encoding_.vector_b;
        }
        return encoding_.prefixes.rex_present &&
               (encoding_.prefixes.rex & 0x01) != 0;
    }

    [[nodiscard]]
    static bool is_vector_register_class(RegisterClass register_class) noexcept
    {
        return register_class == RegisterClass::xmm ||
               register_class == RegisterClass::ymm ||
               register_class == RegisterClass::zmm;
    }

    // Operand construction

    [[nodiscard]]
    X86Operand make_register_operand(
        unsigned code,
        unsigned size_bits,
        RegisterClass register_class = RegisterClass::general) const
    {
        X86Operand operand{};

        operand.kind = X86OperandKind::register_operand;
        operand.size_bits = static_cast<std::uint16_t>(size_bits);
        operand.reg = make_register(code, register_class);

        operand.high_byte_register =
            register_class == RegisterClass::general &&
            size_bits == 8 &&
            !encoding_.prefixes.rex_present &&
            code >= 4 &&
            code <= 7;

        return operand;
    }

    [[nodiscard]]
    X86Operand make_memory_operand(
        unsigned size_bits) const
    {
        X86Operand operand{};

        operand.kind = X86OperandKind::memory_operand;
        operand.size_bits = static_cast<std::uint16_t>(size_bits);

        operand.memory.address_size =
            static_cast<std::uint8_t>(address_size());

        operand.memory.segment = encoding_.prefixes.segment;

        return operand;
    }

    [[nodiscard]]
    X86Operand make_immediate_operand(
        std::uint64_t raw_value,
        unsigned encoded_bits,
        unsigned operand_bits,
        bool is_signed) const
    {
        X86Operand operand{};

        operand.kind = X86OperandKind::immediate;

        operand.size_bits =
            static_cast<std::uint8_t>(operand_bits);

        operand.encoded_size_bits =
            static_cast<std::uint8_t>(encoded_bits);

        operand.immediate_is_signed = is_signed;

        if (is_signed) {
            std::int64_t signed_value = 0;

            switch (encoded_bits) {
            case 8:
                signed_value = std::bit_cast<std::int8_t>(
                    static_cast<std::uint8_t>(raw_value));
                break;

            case 16:
                signed_value = std::bit_cast<std::int16_t>(
                    static_cast<std::uint16_t>(raw_value));
                break;

            case 32:
                signed_value = std::bit_cast<std::int32_t>(
                    static_cast<std::uint32_t>(raw_value));
                break;

            case 64:
                signed_value = std::bit_cast<std::int64_t>(raw_value);
                break;

            default:
                break;
            }

            operand.signed_immediate = signed_value;
            operand.immediate =
                static_cast<std::uint64_t>(signed_value);
        } else {
            operand.immediate = raw_value;
        }

        return operand;
    }

    [[nodiscard]]
    X86Operand make_relative_operand(
        std::int64_t displacement,
        unsigned encoded_bits) const
    {
        X86Operand operand{};

        operand.kind = X86OperandKind::relative;
        operand.size_bits = 64;
        operand.encoded_size_bits =
            static_cast<std::uint8_t>(encoded_bits);

        operand.immediate_is_signed = true;
        operand.signed_immediate = displacement;

        // Relative branches are measured from the next instruction.
        // Unsigned arithmetic provides the expected 64-bit wraparound.
        operand.relative_target =
            address_ +
            static_cast<std::uint64_t>(reader_.position()) +
            static_cast<std::uint64_t>(displacement);

        operand.immediate = operand.relative_target;

        return operand;
    }

    void set_operand(const X86Operand& operand)
    {
        instruction_.operands[0] = operand;
        instruction_.operand_count = 1;
    }

    void set_operands(
        const X86Operand& first,
        const X86Operand& second)
    {
        instruction_.operands[0] = first;
        instruction_.operands[1] = second;
        instruction_.operand_count = 2;
    }

    void set_operands(
        const X86Operand& first,
        const X86Operand& second,
        const X86Operand& third)
    {
        instruction_.operands[0] = first;
        instruction_.operands[1] = second;
        instruction_.operands[2] = third;
        instruction_.operand_count = 3;
    }

    void set_operands(
        const X86Operand& first,
        const X86Operand& second,
        const X86Operand& third,
        const X86Operand& fourth)
    {
        instruction_.operands[0] = first;
        instruction_.operands[1] = second;
        instruction_.operands[2] = third;
        instruction_.operands[3] = fourth;
        instruction_.operand_count = 4;
    }

    // Immediate reading

    [[nodiscard]]
    Result<std::uint64_t> read_immediate(unsigned bits)
    {
        switch (bits) {
        case 8: {
            auto value = read_u8();
            if (!value) return std::unexpected(value.error());
            return *value;
        }

        case 16: {
            auto value = read_u16();
            if (!value) return std::unexpected(value.error());
            return *value;
        }

        case 32: {
            auto value = read_u32();
            if (!value) return std::unexpected(value.error());
            return *value;
        }

        case 64:
            return read_u64();

        default:
            return make_error<std::uint64_t>(
                ErrorCode::internal_error,
                "Unsupported immediate width."
            );
        }
    }

    // ModRM and SIB decoding

    [[nodiscard]]
    Result<ModRMResult> parse_modrm(
        unsigned reg_bits,
        unsigned rm_bits,
        RegisterClass reg_class = RegisterClass::general,
        RegisterClass rm_class = RegisterClass::general)
    {
        auto raw_result = read_u8();

        if (!raw_result) {
            return std::unexpected(raw_result.error());
        }

        const std::uint8_t raw = *raw_result;

        const std::uint8_t mod = raw >> 6;
        const std::uint8_t reg_low = (raw >> 3) & 7;
        const std::uint8_t rm_low = raw & 7;

        // REX/VEX/EVEX extension bits apply only to register files whose
        // encodings define them. EVEX.R' supplies the fifth vector register bit.
        const bool reg_class_is_unextended =
            reg_class == RegisterClass::mmx ||
            reg_class == RegisterClass::x87 ||
            reg_class == RegisterClass::mask;
        const unsigned reg_code = reg_low +
            (reg_class_is_unextended || !rex_r() ? 0U : 8U) +
            (is_vector_register_class(reg_class) && encoding_.vector_r2 ? 16U : 0U);

        ModRMResult result{};

        result.raw = raw;
        result.group = reg_low;
        result.reg_operand =
            make_register_operand(reg_code, reg_bits, reg_class);

        instruction_.has_modrm = true;
        instruction_.modrm = raw;

        if (mod == 3) {
            // EVEX.B' extends ModRM.r/m vector registers to 16..31.
            // ..MMX, x87 and mask-register files retain three-bit indexing.
            const bool rm_class_is_unextended =
                rm_class == RegisterClass::mmx ||
                rm_class == RegisterClass::x87 ||
                rm_class == RegisterClass::mask;
            const unsigned rm_code = rm_low +
                (rm_class_is_unextended || !rex_b() ? 0U : 8U) +
                (is_vector_register_class(rm_class) && encoding_.vector_x2 ? 16U : 0U);

            result.rm_operand =
                make_register_operand(rm_code, rm_bits, rm_class);

            return result;
        }

        result.rm_operand = make_memory_operand(rm_bits);

        auto& memory = result.rm_operand.memory;

        if (rm_low == 4) {
            auto sib_result = read_u8();

            if (!sib_result) {
                return std::unexpected(sib_result.error());
            }

            const std::uint8_t sib = *sib_result;

            instruction_.has_sib = true;
            instruction_.sib = sib;

            const std::uint8_t scale_bits = sib >> 6;
            const std::uint8_t index_low = (sib >> 3) & 7;
            const std::uint8_t base_low = sib & 7;

            memory.scale =
                static_cast<std::uint8_t>(1U << scale_bits);

            if (index_low != 4 || rex_x()) {
                const unsigned index_code =
                    index_low + (rex_x() ? 8U : 0U);

                memory.index =
                    static_cast<X86Register>(index_code);
            }

            // mod=00 and base=101 means no base register. With an index,
            // the effective address is index*scale + disp32, not an absolute
            // address. Without an index, disp32 is an absolute address.
            if (mod == 0 && base_low == 5) {
                memory.has_displacement = true;
                memory.has_absolute_address = !memory.index.has_value();
            } else {
                const unsigned base_code =
                    base_low + (rex_b() ? 8U : 0U);

                memory.base =
                    static_cast<X86Register>(base_code);
            }
        } else if (mod == 0 && rm_low == 5) {

            memory.has_displacement = true;

            // X86Register::rip is the instruction pointer pseudo register 
            // x86_register_name(rip, address_size) renders it as RIP or EIP.
            memory.base = X86Register::rip;
            if (address_size() == 64) {
                memory.rip_relative = true;
            } else {
                // In 64-bit mode, 67h does not turn this encoding into an
                // absolute disp32 address. It remains instruction pointer (PC)
                // relative, but the computed effective offset is truncated
                // to 32 bits and then zero extended. This is EIP relative
                // addressing (equivalent to uint32_t(EIP + disp32)).
                memory.eip_relative = true;
            }
        } else {
            const unsigned base_code =
                rm_low + (rex_b() ? 8U : 0U);

            memory.base =
                static_cast<X86Register>(base_code);
        }

        // Read displacement according to the ModRM mode.
        if (mod == 1) {
            auto displacement = read_i8();

            if (!displacement) {
                return std::unexpected(displacement.error());
            }

            memory.displacement = *displacement;
            memory.has_displacement = true;
            if (encoding_.family == X86EncodingFamily::evex &&
                encoding_.evex_disp8_scale > 1U) {
                memory.displacement *= encoding_.evex_disp8_scale;
            }
        } else if (mod == 2) {
            auto displacement = read_i32();

            if (!displacement) {
                return std::unexpected(displacement.error());
            }

            memory.displacement = *displacement;
            memory.has_displacement = true;
        } else if (mod == 0 && memory.has_displacement) {

            auto displacement = read_i32();

            if (!displacement) {
                return std::unexpected(displacement.error());
            }

            if (memory.has_absolute_address &&
                !memory.rip_relative) {

                // A base less, index-less SIB address and the 32-bit
                // ModRM absolute form are absolute addresses, not a second
                // displacement field. Addr size 32 zero extends disp32 
                // addr-size 64 sign extends it.
                if (address_size() == 32) {
                    memory.absolute_address =
                        static_cast<std::uint32_t>(*displacement);
                } else {
                    memory.absolute_address =
                        static_cast<std::uint64_t>(
                            static_cast<std::int64_t>(*displacement));
                }

                memory.has_displacement = false;
            } else if (instruction_.has_sib &&
                       !memory.base.has_value() &&
                       memory.index.has_value() &&
                       address_size() == 32) {
                // In 32-bit address mode the address calculation wraps at
                // 32 bits. Preserve disp32 as an unsigned 32-bit value here.
                memory.displacement = static_cast<std::uint32_t>(*displacement);
            } else {
                // RIP relative and 64-bit indexed displacements are signed.
                memory.displacement = *displacement;
            }
        }

        return result;
    }

    // Common instruction helpers

    [[nodiscard]]
    static X86Mnemonic arithmetic_mnemonic(
        std::uint8_t group) noexcept
    {
        switch (group) {
        case 0: return X86Mnemonic::add;
        case 1: return X86Mnemonic::bit_or;
        case 2: return X86Mnemonic::adc;
        case 3: return X86Mnemonic::sbb;
        case 4: return X86Mnemonic::bit_and;
        case 5: return X86Mnemonic::sub;
        case 6: return X86Mnemonic::bit_xor;
        case 7: return X86Mnemonic::cmp;
        default: return X86Mnemonic::invalid;
        }
    }

    [[nodiscard]]
    static X86Mnemonic condition_mnemonic(
        std::uint8_t condition) noexcept
    {
        switch (condition & 0x0F) {
        case 0x0: return X86Mnemonic::jo;
        case 0x1: return X86Mnemonic::jno;
        case 0x2: return X86Mnemonic::jb;
        case 0x3: return X86Mnemonic::jae;
        case 0x4: return X86Mnemonic::je;
        case 0x5: return X86Mnemonic::jne;
        case 0x6: return X86Mnemonic::jbe;
        case 0x7: return X86Mnemonic::ja;
        case 0x8: return X86Mnemonic::js;
        case 0x9: return X86Mnemonic::jns;
        case 0xA: return X86Mnemonic::jp;
        case 0xB: return X86Mnemonic::jnp;
        case 0xC: return X86Mnemonic::jl;
        case 0xD: return X86Mnemonic::jge;
        case 0xE: return X86Mnemonic::jle;
        case 0xF: return X86Mnemonic::jg;
        default: return X86Mnemonic::invalid;
        }
    }

    [[nodiscard]]
    static X86Mnemonic conditional_move_mnemonic(
        std::uint8_t condition) noexcept
    {
        switch (condition & 0x0F) {
        case 0x0: return X86Mnemonic::cmovo;
        case 0x1: return X86Mnemonic::cmovno;
        case 0x2: return X86Mnemonic::cmovb;
        case 0x3: return X86Mnemonic::cmovae;
        case 0x4: return X86Mnemonic::cmove;
        case 0x5: return X86Mnemonic::cmovne;
        case 0x6: return X86Mnemonic::cmovbe;
        case 0x7: return X86Mnemonic::cmova;
        case 0x8: return X86Mnemonic::cmovs;
        case 0x9: return X86Mnemonic::cmovns;
        case 0xA: return X86Mnemonic::cmovp;
        case 0xB: return X86Mnemonic::cmovnp;
        case 0xC: return X86Mnemonic::cmovl;
        case 0xD: return X86Mnemonic::cmovge;
        case 0xE: return X86Mnemonic::cmovle;
        case 0xF: return X86Mnemonic::cmovg;
        default: return X86Mnemonic::invalid;
        }
    }

    [[nodiscard]]
    static X86Mnemonic setcc_mnemonic(
        std::uint8_t condition) noexcept
    {
        switch (condition & 0x0F) {
        case 0x0: return X86Mnemonic::seto;
        case 0x1: return X86Mnemonic::setno;
        case 0x2: return X86Mnemonic::setb;
        case 0x3: return X86Mnemonic::setae;
        case 0x4: return X86Mnemonic::sete;
        case 0x5: return X86Mnemonic::setne;
        case 0x6: return X86Mnemonic::setbe;
        case 0x7: return X86Mnemonic::seta;
        case 0x8: return X86Mnemonic::sets;
        case 0x9: return X86Mnemonic::setns;
        case 0xA: return X86Mnemonic::setp;
        case 0xB: return X86Mnemonic::setnp;
        case 0xC: return X86Mnemonic::setl;
        case 0xD: return X86Mnemonic::setge;
        case 0xE: return X86Mnemonic::setle;
        case 0xF: return X86Mnemonic::setg;
        default: return X86Mnemonic::invalid;
        }
    }

    [[nodiscard]]
    Result<void> decode_vector_binary(
        X86Mnemonic mnemonic,
        unsigned register_width,
        unsigned memory_width,
        RegisterClass register_class,
        bool direction)
    {
        auto modrm_result = parse_modrm(
            register_width,
            memory_width,
            register_class,
            register_class
        );

        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        // A register source is still an XMM/MMX register. The narrower
        // memory width applies only when the r/m operand is memory.
        if (modrm_result->rm_operand.kind ==
            X86OperandKind::register_operand) {
            modrm_result->rm_operand.size_bits =
                static_cast<std::uint16_t>(register_width);
        }

        instruction_.mnemonic = mnemonic;

        if (direction) {
            set_operands(
                modrm_result->reg_operand,
                modrm_result->rm_operand
            );
        } else {
            set_operands(
                modrm_result->rm_operand,
                modrm_result->reg_operand
            );
        }

        return {};
    }

    [[nodiscard]]
    Result<void> decode_modrm_binary(
        X86Mnemonic mnemonic,
        unsigned width,
        bool direction)
    {
        auto modrm_result = parse_modrm(width, width);

        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        instruction_.mnemonic = mnemonic;

        if (direction) {
            set_operands(
                modrm_result->reg_operand,
                modrm_result->rm_operand
            );
        } else {
            set_operands(
                modrm_result->rm_operand,
                modrm_result->reg_operand
            );
        }

        return {};
    }

    [[nodiscard]]
    Result<void> decode_relative_branch(
        X86Mnemonic mnemonic,
        unsigned displacement_bits)
    {
        auto raw_result = read_immediate(displacement_bits);

        if (!raw_result) {
            return std::unexpected(raw_result.error());
        }

        auto temporary = make_immediate_operand(
            *raw_result,
            displacement_bits,
            displacement_bits,
            true
        );

        instruction_.mnemonic = mnemonic;

        set_operand(
            make_relative_operand(
                temporary.signed_immediate,
                displacement_bits
            )
        );

        return {};
    }

    [[nodiscard]]
    Result<void> decode_push_pop_register(
        std::uint8_t opcode)
    {
        const unsigned width = stack_operand_size();

        const bool is_pop = opcode >= 0x58;

        const unsigned register_code =
            (opcode & 7) + (rex_b() ? 8U : 0U);

        instruction_.mnemonic =
            is_pop ? X86Mnemonic::pop : X86Mnemonic::push;

        set_operand(
            make_register_operand(register_code, width)
        );

        return {};
    }

    [[nodiscard]]
    Result<void> decode_mov_immediate_register(
        std::uint8_t opcode)
    {
        const bool byte_operation = opcode <= 0xB7;

        const unsigned width =
            byte_operation ? 8 : operand_size();

        const unsigned register_code =
            (opcode & 7) + (rex_b() ? 8U : 0U);

        const unsigned encoded_bits =
            width == 64 ? 64 : width;

        auto immediate_result =
            read_immediate(encoded_bits);

        if (!immediate_result) {
            return std::unexpected(immediate_result.error());
        }

        instruction_.mnemonic = X86Mnemonic::mov;

        set_operands(
            make_register_operand(register_code, width),
            make_immediate_operand(
                *immediate_result,
                encoded_bits,
                width,
                false
            )
        );

        return {};
    }

    [[nodiscard]]
    Result<void> decode_group_one(
        std::uint8_t opcode)
    {
        const unsigned width =
            opcode == 0x80 ? 8 : operand_size();

        auto modrm_result =
            parse_modrm(width, width);

        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        const X86Mnemonic mnemonic =
            arithmetic_mnemonic(modrm_result->group);

        unsigned immediate_bits = 0;
        bool sign_extend = false;

        if (opcode == 0x80) {
            immediate_bits = 8;
        } else if (opcode == 0x81) {
            immediate_bits = width == 16 ? 16 : 32;
            sign_extend = width == 64;
        } else {
            // Opcode 83 always sign-extends its imm8.
            immediate_bits = 8;
            sign_extend = true;
        }

        auto immediate_result =
            read_immediate(immediate_bits);

        if (!immediate_result) {
            return std::unexpected(immediate_result.error());
        }

        instruction_.mnemonic = mnemonic;

        set_operands(
            modrm_result->rm_operand,
            make_immediate_operand(
                *immediate_result,
                immediate_bits,
                width,
                sign_extend
            )
        );

        return {};
    }

    [[nodiscard]]
    Result<void> decode_shift_group(std::uint8_t opcode)
    {
        const bool byte_operation =
            opcode == 0xC0 || opcode == 0xD0 || opcode == 0xD2;

        const unsigned width =
            byte_operation ? 8 : operand_size();

        auto modrm_result = parse_modrm(width, width);
        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        X86Mnemonic mnemonic = X86Mnemonic::invalid;
        switch (modrm_result->group) {
        case 0: mnemonic = X86Mnemonic::rol; break;
        case 1: mnemonic = X86Mnemonic::ror; break;
        case 2: mnemonic = X86Mnemonic::rcl; break;
        case 3: mnemonic = X86Mnemonic::rcr; break;
        case 4:
        case 6: mnemonic = X86Mnemonic::shl; break; // SAL aliases SHL.
        case 5: mnemonic = X86Mnemonic::shr; break;
        case 7: mnemonic = X86Mnemonic::sar; break;
        default:
            return make_error<void>(
                ErrorCode::internal_error,
                "Invalid group-2 opcode extension."
            );
        }

        X86Operand count_operand{};
        if (opcode == 0xC0 || opcode == 0xC1) {
            auto immediate = read_u8();
            if (!immediate) {
                return std::unexpected(immediate.error());
            }
            count_operand = make_immediate_operand(*immediate, 8, 8, false);
        } else if (opcode == 0xD0 || opcode == 0xD1) {
            count_operand = make_immediate_operand(1, 8, 8, false);
        } else {
            count_operand = make_register_operand(1, 8); // CL.
        }

        instruction_.mnemonic = mnemonic;
        set_operands(modrm_result->rm_operand, count_operand);
        return {};
    }

    [[nodiscard]]
    Result<void> decode_bit_register(std::uint8_t opcode)
    {
        const unsigned width = operand_size();
        auto modrm_result = parse_modrm(width, width);
        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        switch (opcode) {
        case 0xA3: instruction_.mnemonic = X86Mnemonic::bt; break;
        case 0xAB: instruction_.mnemonic = X86Mnemonic::bts; break;
        case 0xB3: instruction_.mnemonic = X86Mnemonic::btr; break;
        case 0xBB: instruction_.mnemonic = X86Mnemonic::btc; break;
        default:
            return make_error<void>(
                ErrorCode::internal_error,
                "Invalid register-indexed bit instruction opcode."
            );
        }

        set_operands(modrm_result->rm_operand, modrm_result->reg_operand);
        return {};
    }

    [[nodiscard]]
    Result<void> decode_bit_immediate()
    {
        auto modrm_result = parse_modrm(operand_size(), operand_size());
        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        X86Mnemonic mnemonic = X86Mnemonic::invalid;
        switch (modrm_result->group) {
        case 4: mnemonic = X86Mnemonic::bt; break;
        case 5: mnemonic = X86Mnemonic::bts; break;
        case 6: mnemonic = X86Mnemonic::btr; break;
        case 7: mnemonic = X86Mnemonic::btc; break;
        default:
            return make_error<void>(
                ErrorCode::malformed_binary,
                "Invalid 0F BA bit-instruction opcode extension."
            );
        }

        auto immediate = read_u8();
        if (!immediate) {
            return std::unexpected(immediate.error());
        }

        instruction_.mnemonic = mnemonic;
        set_operands(
            modrm_result->rm_operand,
            make_immediate_operand(*immediate, 8, 8, false)
        );
        return {};
    }

    [[nodiscard]]
    Result<void> decode_double_shift(std::uint8_t opcode)
    {
        const unsigned width = operand_size();
        auto modrm_result = parse_modrm(width, width);
        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        X86Operand count_operand{};
        if (opcode == 0xA4 || opcode == 0xAC) {
            auto immediate = read_u8();
            if (!immediate) {
                return std::unexpected(immediate.error());
            }
            count_operand = make_immediate_operand(*immediate, 8, 8, false);
        } else {
            count_operand = make_register_operand(1, 8); // CL.
        }

        instruction_.mnemonic =
            (opcode == 0xA4 || opcode == 0xA5)
                ? X86Mnemonic::shld
                : X86Mnemonic::shrd;
        set_operands(
            modrm_result->rm_operand,
            modrm_result->reg_operand,
            count_operand
        );
        return {};
    }

    [[nodiscard]]
    Result<void> decode_port_io(std::uint8_t opcode)
    {
        const bool byte_operation = (opcode & 1U) == 0;
        const bool output =
            opcode == 0xE6 || opcode == 0xE7 ||
            opcode == 0xEE || opcode == 0xEF;
        const bool immediate_port = opcode <= 0xE7;
        const unsigned width = byte_operation
            ? 8U
            : (encoding_.prefixes.operand_size_override ? 16U : 32U);

        X86Operand port_operand{};
        if (immediate_port) {
            auto port = read_u8();
            if (!port) {
                return std::unexpected(port.error());
            }
            port_operand = make_immediate_operand(*port, 8, 8, false);
        } else {
            port_operand = make_register_operand(2, 16); // DX.
        }

        const X86Operand accumulator = make_register_operand(0, width);
        instruction_.mnemonic = output ? X86Mnemonic::out : X86Mnemonic::in;
        if (output) {
            set_operands(port_operand, accumulator);
        } else {
            set_operands(accumulator, port_operand);
        }
        return {};
    }

    [[nodiscard]]
    Result<void> decode_string_instruction(std::uint8_t opcode)
    {
        const bool byte_operation =
            opcode == 0xA4 || opcode == 0xA6 || opcode == 0xAA ||
            opcode == 0xAC || opcode == 0xAE;
        const unsigned width = byte_operation ? 8U : operand_size();

        switch (opcode) {
        case 0xA4:
            instruction_.mnemonic = X86Mnemonic::movsb;
            return {};
        case 0xA5:
            instruction_.mnemonic = width == 16 ? X86Mnemonic::movsw
                : width == 64 ? X86Mnemonic::movsq
                              : X86Mnemonic::movsd_string;
            return {};
        case 0xA6:
            instruction_.mnemonic = X86Mnemonic::cmpsb;
            return {};
        case 0xA7:
            instruction_.mnemonic = width == 16 ? X86Mnemonic::cmpsw
                : width == 64 ? X86Mnemonic::cmpsq
                              : X86Mnemonic::cmpsd;
            return {};
        case 0xAA:
            instruction_.mnemonic = X86Mnemonic::stosb;
            return {};
        case 0xAB:
            instruction_.mnemonic = width == 16 ? X86Mnemonic::stosw
                : width == 64 ? X86Mnemonic::stosq
                              : X86Mnemonic::stosd;
            return {};
        case 0xAC:
            instruction_.mnemonic = X86Mnemonic::lodsb;
            return {};
        case 0xAD:
            instruction_.mnemonic = width == 16 ? X86Mnemonic::lodsw
                : width == 64 ? X86Mnemonic::lodsq
                              : X86Mnemonic::lodsd;
            return {};
        case 0xAE:
            instruction_.mnemonic = X86Mnemonic::scasb;
            return {};
        case 0xAF:
            instruction_.mnemonic = width == 16 ? X86Mnemonic::scasw
                : width == 64 ? X86Mnemonic::scasq
                              : X86Mnemonic::scasd;
            return {};
        default:
            return make_error<void>(
                ErrorCode::internal_error,
                "Invalid string-instruction opcode."
            );
        }
    }

    [[nodiscard]]
    Result<void> decode_system_group_00()
    {
        if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported mandatory prefix for 0F 00 system group."
            );
        }

        auto modrm_result = parse_modrm(16, 16);
        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        switch (modrm_result->group) {
        case 0: instruction_.mnemonic = X86Mnemonic::sldt; break;
        case 1: instruction_.mnemonic = X86Mnemonic::str; break;
        case 2: instruction_.mnemonic = X86Mnemonic::lldt; break;
        case 3: instruction_.mnemonic = X86Mnemonic::ltr; break;
        case 4: instruction_.mnemonic = X86Mnemonic::verr; break;
        case 5: instruction_.mnemonic = X86Mnemonic::verw; break;
        default:
            return make_error<void>(
                ErrorCode::malformed_binary,
                "Reserved 0F 00 opcode extension."
            );
        }

        if ((modrm_result->group == 0 || modrm_result->group == 1) &&
            modrm_result->rm_operand.kind == X86OperandKind::register_operand) {
            modrm_result->rm_operand.size_bits =
                static_cast<std::uint16_t>(operand_size());
        }
        set_operand(modrm_result->rm_operand);
        return {};
    }

    [[nodiscard]]
    Result<void> decode_system_group_01()
    {
        if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported mandatory prefix for 0F 01 system group."
            );
        }

        if (auto next = peek_u8(); next &&
            (*next == 0xD0 || *next == 0xD1 ||
             *next == 0xF8 || *next == 0xF9)) {
            auto special = read_u8();
            if (!special) {
                return std::unexpected(special.error());
            }
            instruction_.has_modrm = true;
            instruction_.modrm = *special;
            switch (*special) {
            case 0xD0: instruction_.mnemonic = X86Mnemonic::xgetbv; return {};
            case 0xD1: instruction_.mnemonic = X86Mnemonic::xsetbv; return {};
            case 0xF8: instruction_.mnemonic = X86Mnemonic::swapgs; return {};
            case 0xF9: instruction_.mnemonic = X86Mnemonic::rdtscp; return {};
            default: break;
            }
        }

        auto modrm_result = parse_modrm(80, 80);
        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        const bool memory_operand =
            modrm_result->rm_operand.kind == X86OperandKind::memory_operand;
        switch (modrm_result->group) {
        case 0: instruction_.mnemonic = X86Mnemonic::sgdt; break;
        case 1: instruction_.mnemonic = X86Mnemonic::sidt; break;
        case 2: instruction_.mnemonic = X86Mnemonic::lgdt; break;
        case 3: instruction_.mnemonic = X86Mnemonic::lidt; break;
        case 4:
            instruction_.mnemonic = X86Mnemonic::smsw;
            modrm_result->rm_operand.size_bits = static_cast<std::uint16_t>(
                memory_operand ? 16U : operand_size());
            break;
        case 6:
            instruction_.mnemonic = X86Mnemonic::lmsw;
            modrm_result->rm_operand.size_bits = 16;
            break;
        case 7:
            instruction_.mnemonic = X86Mnemonic::invlpg;
            modrm_result->rm_operand.size_bits = 8;
            break;
        default:
            return make_error<void>(
                ErrorCode::malformed_binary,
                "Reserved 0F 01 opcode extension."
            );
        }

        if ((modrm_result->group <= 3 || modrm_result->group == 7) &&
            !memory_operand) {
            return make_error<void>(
                ErrorCode::malformed_binary,
                "This 0F 01 instruction requires a memory operand."
            );
        }
        set_operand(modrm_result->rm_operand);
        return {};
    }

    [[nodiscard]]
    Result<void> decode_control_debug_move(std::uint8_t opcode)
    {
        const bool control = opcode == 0x20 || opcode == 0x22;
        const bool to_general = opcode == 0x20 || opcode == 0x21;
        const RegisterClass special_class = control
            ? RegisterClass::control : RegisterClass::debug;

        auto modrm_result = parse_modrm(
            64, 64, special_class, RegisterClass::general);
        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        if (modrm_result->rm_operand.kind != X86OperandKind::register_operand) {
            return make_error<void>(
                ErrorCode::malformed_binary,
                "Control/debug register moves require ModRM.mod = 3."
            );
        }

        const unsigned special_id = (modrm_result->raw >> 3) & 7U;
        const unsigned special_code = special_id + (rex_r() ? 8U : 0U);
        if (control) {
            if (special_code > 8) {
                return make_error<void>(
                    ErrorCode::malformed_binary,
                    "Reserved control-register encoding."
                );
            }
        } else if (!(special_code <= 3 || special_code == 6 || special_code == 7)) {
            return make_error<void>(
                ErrorCode::malformed_binary,
                "Reserved debug-register encoding."
            );
        }

        instruction_.mnemonic = X86Mnemonic::mov;
        if (to_general) {
            set_operands(modrm_result->rm_operand, modrm_result->reg_operand);
        } else {
            set_operands(modrm_result->reg_operand, modrm_result->rm_operand);
        }
        return {};
    }

    [[nodiscard]]
    Result<void> decode_group_f6_f7(
        std::uint8_t opcode)
    {
        const unsigned width =
            opcode == 0xF6 ? 8 : operand_size();

        auto modrm_result =
            parse_modrm(width, width);

        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        const std::uint8_t group =
            modrm_result->group;

        switch (group) {
        case 0: {
            const unsigned immediate_bits =
                width == 8 ? 8 : (width == 16 ? 16 : 32);

            auto immediate_result =
                read_immediate(immediate_bits);

            if (!immediate_result) {
                return std::unexpected(immediate_result.error());
            }

            instruction_.mnemonic = X86Mnemonic::test;

            set_operands(
                modrm_result->rm_operand,
                make_immediate_operand(
                    *immediate_result,
                    immediate_bits,
                    width,
                    width == 64
                )
            );

            return {};
        }

        case 2:
            instruction_.mnemonic = X86Mnemonic::bit_not;
            set_operand(modrm_result->rm_operand);
            return {};

        case 3:
            instruction_.mnemonic = X86Mnemonic::neg;
            set_operand(modrm_result->rm_operand);
            return {};

        case 4:
            instruction_.mnemonic = X86Mnemonic::mul;
            set_operand(modrm_result->rm_operand);
            return {};

        case 5:
            instruction_.mnemonic = X86Mnemonic::imul;
            set_operand(modrm_result->rm_operand);
            return {};

        case 6:
            instruction_.mnemonic = X86Mnemonic::div;
            set_operand(modrm_result->rm_operand);
            return {};

        case 7:
            instruction_.mnemonic = X86Mnemonic::idiv;
            set_operand(modrm_result->rm_operand);
            return {};

        default:
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported F6/F7 opcode group."
            );
        }
    }

    [[nodiscard]]
    Result<void> decode_group_ff()
    {
        const unsigned arithmetic_width = operand_size();
        const unsigned stack_width = stack_operand_size();
        constexpr unsigned near_branch_width = 64;

        auto modrm_result =
            parse_modrm(arithmetic_width, arithmetic_width);

        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        switch (modrm_result->group) {
        case 0:
            instruction_.mnemonic = X86Mnemonic::inc;
            set_operand(modrm_result->rm_operand);
            return {};

        case 1:
            instruction_.mnemonic = X86Mnemonic::dec;
            set_operand(modrm_result->rm_operand);
            return {};

        case 2:
            instruction_.mnemonic = X86Mnemonic::call;
            // In Intel 64 mode, near indirect CALL uses a 64-bit target.
            // The 66h prefix does not turn FF /2 into CALL r/m16.
            modrm_result->rm_operand.size_bits =
                static_cast<std::uint16_t>(near_branch_width);

            if (encoding_.prefixes.segment == X86SegmentRegister::ds) {
                encoding_.prefixes.notrack = true;
                if (modrm_result->rm_operand.kind ==
                    X86OperandKind::memory_operand) {
                    modrm_result->rm_operand.memory.segment.reset();
                }
            }

            set_operand(modrm_result->rm_operand);
            return {};

        case 3: {
            if (modrm_result->rm_operand.kind != X86OperandKind::memory_operand) {
                return make_error<void>(
                    ErrorCode::malformed_binary,
                    "Far indirect CALL requires a memory far pointer."
                );
            }
            instruction_.mnemonic = X86Mnemonic::call_far;
            modrm_result->rm_operand.size_bits =
                static_cast<std::uint16_t>(16U + arithmetic_width);
            set_operand(modrm_result->rm_operand);
            return {};
        }

        case 4:
            instruction_.mnemonic = X86Mnemonic::jmp;
            // In Intel 64 mode, near indirect JMP uses a 64-bit target.
            // The 66h prefix does not turn FF /4 into JMP r/m16.
            modrm_result->rm_operand.size_bits =
                static_cast<std::uint16_t>(near_branch_width);

            if (encoding_.prefixes.segment == X86SegmentRegister::ds) {
                encoding_.prefixes.notrack = true;
                if (modrm_result->rm_operand.kind ==
                    X86OperandKind::memory_operand) {
                    modrm_result->rm_operand.memory.segment.reset();
                }
            }

            set_operand(modrm_result->rm_operand);
            return {};

        case 5: {
            if (modrm_result->rm_operand.kind != X86OperandKind::memory_operand) {
                return make_error<void>(
                    ErrorCode::malformed_binary,
                    "Far indirect JMP requires a memory far pointer."
                );
            }
            instruction_.mnemonic = X86Mnemonic::jmp_far;
            modrm_result->rm_operand.size_bits =
                static_cast<std::uint16_t>(16U + arithmetic_width);
            set_operand(modrm_result->rm_operand);
            return {};
        }

        case 6:
            instruction_.mnemonic = X86Mnemonic::push;
            modrm_result->rm_operand.size_bits =
                static_cast<std::uint8_t>(stack_width);
            set_operand(modrm_result->rm_operand);
            return {};

        default:
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported FF opcode group."
            );
        }
    }

    [[nodiscard]]
    Result<void> decode_group_fe()
    {
        auto modrm_result = parse_modrm(8, 8);

        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        switch (modrm_result->group) {
        case 0:
            instruction_.mnemonic = X86Mnemonic::inc;
            break;

        case 1:
            instruction_.mnemonic = X86Mnemonic::dec;
            break;

        default:
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported FE opcode group."
            );
        }

        set_operand(modrm_result->rm_operand);
        return {};
    }

    [[nodiscard]]
    Result<void> decode_mov_rm_immediate(
        std::uint8_t opcode)
    {
        const unsigned width =
            opcode == 0xC6 ? 8 : operand_size();

        auto modrm_result =
            parse_modrm(width, width);

        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        if (modrm_result->group != 0) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported C6/C7 opcode group."
            );
        }

        const unsigned immediate_bits =
            width == 8 ? 8 : (width == 16 ? 16 : 32);

        auto immediate_result =
            read_immediate(immediate_bits);

        if (!immediate_result) {
            return std::unexpected(immediate_result.error());
        }

        instruction_.mnemonic = X86Mnemonic::mov;

        set_operands(
            modrm_result->rm_operand,
            make_immediate_operand(
                *immediate_result,
                immediate_bits,
                width,
                width == 64
            )
        );

        return {};
    }

    [[nodiscard]]
    Result<void> decode_imul_immediate(
        std::uint8_t opcode)
    {
        const unsigned width = operand_size();

        auto modrm_result =
            parse_modrm(width, width);

        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        const unsigned immediate_bits =
            opcode == 0x6B ? 8 : (width == 16 ? 16 : 32);

        auto immediate_result =
            read_immediate(immediate_bits);

        if (!immediate_result) {
            return std::unexpected(immediate_result.error());
        }

        instruction_.mnemonic = X86Mnemonic::imul;

        set_operands(
            modrm_result->reg_operand,
            modrm_result->rm_operand,
            make_immediate_operand(
                *immediate_result,
                immediate_bits,
                width,
                true
            )
        );

        return {};
    }

    [[nodiscard]]
    Result<void> decode_moffs(
        std::uint8_t opcode)
    {
        const bool byte_operation =
            opcode == 0xA0 || opcode == 0xA2;

        const unsigned width =
            byte_operation ? 8 : operand_size();

        const unsigned address_width = address_size();

        auto address_result =
            read_immediate(address_width);

        if (!address_result) {
            return std::unexpected(address_result.error());
        }

        X86Operand memory_operand =
            make_memory_operand(width);

        memory_operand.memory.has_absolute_address = true;
        memory_operand.memory.absolute_address = *address_result;

        X86Operand accumulator =
            make_register_operand(0, width);

        instruction_.mnemonic = X86Mnemonic::mov;

        if (opcode == 0xA0 || opcode == 0xA1) {
            set_operands(accumulator, memory_operand);
        } else {
            set_operands(memory_operand, accumulator);
        }

        return {};
    }

    [[nodiscard]]
    Result<void> decode_accumulator_immediate(
        X86Mnemonic mnemonic,
        unsigned width,
        unsigned encoded_bits)
    {
        auto immediate_result =
            read_immediate(encoded_bits);

        if (!immediate_result) {
            return std::unexpected(immediate_result.error());
        }

        instruction_.mnemonic = mnemonic;

        set_operands(
            make_register_operand(0, width),
            make_immediate_operand(
                *immediate_result,
                encoded_bits,
                width,
                width == 64 && encoded_bits == 32
            )
        );

        return {};
    }

    // x87 escape opcode families (D8h-DFh)

    [[nodiscard]]
    Result<void> decode_x87_opcode(std::uint8_t opcode)
    {
        // Every x87 escape opcode is followed by ModRM. The ModRM.reg field
        // selects a memory operation when mod != 3, while the complete byte
        // selects register-form operations when mod == 3.
        auto modrm_result = parse_modrm(
            80,
            80,
            RegisterClass::x87,
            RegisterClass::x87
        );

        if (!modrm_result) {
            return std::unexpected(modrm_result.error());
        }

        const std::uint8_t raw = modrm_result->raw;
        const std::uint8_t mod = raw >> 6;
        const std::uint8_t group = modrm_result->group;
        const std::uint8_t index = raw & 7;
        const bool register_form = mod == 3;

        const auto st = [this](unsigned register_index) {
            return make_register_operand(
                register_index,
                80,
                RegisterClass::x87
            );
        };

        const auto reject = []() -> Result<void> {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Invalid or reserved x87 opcode/ModRM combination."
            );
        };

        const auto set_one = [this](X86Mnemonic mnemonic,
                                    const X86Operand& operand) {
            instruction_.mnemonic = mnemonic;
            set_operand(operand);
        };

        const auto set_two = [this](X86Mnemonic mnemonic,
                                    const X86Operand& destination,
                                    const X86Operand& source) {
            instruction_.mnemonic = mnemonic;
            set_operands(destination, source);
        };

        // The operand size for these environment images follows the legacy
        // operand-size attribute: 14/28-byte environment and 94/108-byte
        // save image in 16-/32-bit formats. In long mode the default format
        // is the 32-bit image; 66h selects the 16-bit image.
        const unsigned environment_bits =
            encoding_.prefixes.operand_size_override ? 112U : 224U;
        const unsigned save_image_bits =
            encoding_.prefixes.operand_size_override ? 752U : 864U;

        if (!register_form) {
            unsigned memory_width = 0;
            X86Mnemonic mnemonic = X86Mnemonic::invalid;

            switch (opcode) {
            case 0xD8: {
                static constexpr X86Mnemonic operations[] = {
                    X86Mnemonic::fadd, X86Mnemonic::fmul,
                    X86Mnemonic::fcom, X86Mnemonic::fcomp,
                    X86Mnemonic::fsub, X86Mnemonic::fsubr,
                    X86Mnemonic::fdiv, X86Mnemonic::fdivr
                };
                mnemonic = operations[group];
                memory_width = 32;
                break;
            }

            case 0xD9:
                switch (group) {
                case 0: mnemonic = X86Mnemonic::fld; memory_width = 32; break;
                case 2: mnemonic = X86Mnemonic::fst; memory_width = 32; break;
                case 3: mnemonic = X86Mnemonic::fstp; memory_width = 32; break;
                case 4: mnemonic = X86Mnemonic::fldenv; memory_width = environment_bits; break;
                case 5: mnemonic = X86Mnemonic::fldcw; memory_width = 16; break;
                case 6: mnemonic = X86Mnemonic::fnstenv; memory_width = environment_bits; break;
                case 7: mnemonic = X86Mnemonic::fnstcw; memory_width = 16; break;
                default: return reject();
                }
                break;

            case 0xDA: {
                static constexpr X86Mnemonic operations[] = {
                    X86Mnemonic::fiadd, X86Mnemonic::fimul,
                    X86Mnemonic::ficom, X86Mnemonic::ficomp,
                    X86Mnemonic::fisub, X86Mnemonic::fisubr,
                    X86Mnemonic::fidiv, X86Mnemonic::fidivr
                };
                mnemonic = operations[group];
                memory_width = 32;
                break;
            }

            case 0xDB:
                switch (group) {
                case 0: mnemonic = X86Mnemonic::fild; memory_width = 32; break;
                case 1: mnemonic = X86Mnemonic::fisttp; memory_width = 32; break;
                case 2: mnemonic = X86Mnemonic::fist; memory_width = 32; break;
                case 3: mnemonic = X86Mnemonic::fistp; memory_width = 32; break;
                case 5: mnemonic = X86Mnemonic::fld; memory_width = 80; break;
                case 7: mnemonic = X86Mnemonic::fstp; memory_width = 80; break;
                default: return reject();
                }
                break;

            case 0xDC: {
                static constexpr X86Mnemonic operations[] = {
                    X86Mnemonic::fadd, X86Mnemonic::fmul,
                    X86Mnemonic::fcom, X86Mnemonic::fcomp,
                    X86Mnemonic::fsub, X86Mnemonic::fsubr,
                    X86Mnemonic::fdiv, X86Mnemonic::fdivr
                };
                mnemonic = operations[group];
                memory_width = 64;
                break;
            }

            case 0xDD:
                switch (group) {
                case 0: mnemonic = X86Mnemonic::fld; memory_width = 64; break;
                case 1: mnemonic = X86Mnemonic::fisttp; memory_width = 64; break;
                case 2: mnemonic = X86Mnemonic::fst; memory_width = 64; break;
                case 3: mnemonic = X86Mnemonic::fstp; memory_width = 64; break;
                case 4: mnemonic = X86Mnemonic::frstor; memory_width = save_image_bits; break;
                case 6: mnemonic = X86Mnemonic::fnsave; memory_width = save_image_bits; break;
                case 7: mnemonic = X86Mnemonic::fnstsw; memory_width = 16; break;
                default: return reject();
                }
                break;

            case 0xDE: {
                static constexpr X86Mnemonic operations[] = {
                    X86Mnemonic::fiadd, X86Mnemonic::fimul,
                    X86Mnemonic::ficom, X86Mnemonic::ficomp,
                    X86Mnemonic::fisub, X86Mnemonic::fisubr,
                    X86Mnemonic::fidiv, X86Mnemonic::fidivr
                };
                mnemonic = operations[group];
                memory_width = 16;
                break;
            }

            case 0xDF:
                switch (group) {
                case 0: mnemonic = X86Mnemonic::fild; memory_width = 16; break;
                case 1: mnemonic = X86Mnemonic::fisttp; memory_width = 16; break;
                case 2: mnemonic = X86Mnemonic::fist; memory_width = 16; break;
                case 3: mnemonic = X86Mnemonic::fistp; memory_width = 16; break;
                case 4: mnemonic = X86Mnemonic::fbld; memory_width = 80; break;
                case 5: mnemonic = X86Mnemonic::fild; memory_width = 64; break;
                case 6: mnemonic = X86Mnemonic::fbstp; memory_width = 80; break;
                case 7: mnemonic = X86Mnemonic::fistp; memory_width = 64; break;
                default: return reject();
                }
                break;

            default:
                return reject();
            }

            modrm_result->rm_operand.size_bits =
                static_cast<std::uint16_t>(memory_width);
            set_one(mnemonic, modrm_result->rm_operand);
            return {};
        }

        // Register forms. The x87 register number is always the three-bit
        // ModRM.r/m field; REX extensions do not enlarge the x87 stack.
        const X86Operand source = st(index);
        const X86Operand top = st(0);

        switch (opcode) {
        case 0xD8:
            switch (group) {
            case 0: set_two(X86Mnemonic::fadd, top, source); return {};
            case 1: set_two(X86Mnemonic::fmul, top, source); return {};
            case 2: set_one(X86Mnemonic::fcom, source); return {};
            case 3: set_one(X86Mnemonic::fcomp, source); return {};
            case 4: set_two(X86Mnemonic::fsub, top, source); return {};
            case 5: set_two(X86Mnemonic::fsubr, top, source); return {};
            case 6: set_two(X86Mnemonic::fdiv, top, source); return {};
            case 7: set_two(X86Mnemonic::fdivr, top, source); return {};
            default: return reject();
            }

        case 0xD9:
            if (raw >= 0xC0 && raw <= 0xC7) {
                set_one(X86Mnemonic::fld, source);
                return {};
            }
            if (raw >= 0xC8 && raw <= 0xCF) {
                set_one(X86Mnemonic::fxch, source);
                return {};
            }
            if (raw == 0xD0) {
                instruction_.mnemonic = X86Mnemonic::fnop;
                return {};
            }
            switch (raw) {
            case 0xE0: instruction_.mnemonic = X86Mnemonic::fchs; return {};
            case 0xE1: instruction_.mnemonic = X86Mnemonic::fabs; return {};
            case 0xE4: instruction_.mnemonic = X86Mnemonic::ftst; return {};
            case 0xE5: instruction_.mnemonic = X86Mnemonic::fxam; return {};
            case 0xE8: instruction_.mnemonic = X86Mnemonic::fld1; return {};
            case 0xE9: instruction_.mnemonic = X86Mnemonic::fldl2t; return {};
            case 0xEA: instruction_.mnemonic = X86Mnemonic::fldl2e; return {};
            case 0xEB: instruction_.mnemonic = X86Mnemonic::fldpi; return {};
            case 0xEC: instruction_.mnemonic = X86Mnemonic::fldlg2; return {};
            case 0xED: instruction_.mnemonic = X86Mnemonic::fldln2; return {};
            case 0xEE: instruction_.mnemonic = X86Mnemonic::fldz; return {};
            case 0xF0: instruction_.mnemonic = X86Mnemonic::f2xm1; return {};
            case 0xF1: instruction_.mnemonic = X86Mnemonic::fyl2x; return {};
            case 0xF2: instruction_.mnemonic = X86Mnemonic::fptan; return {};
            case 0xF3: instruction_.mnemonic = X86Mnemonic::fpatan; return {};
            case 0xF4: instruction_.mnemonic = X86Mnemonic::fxtract; return {};
            case 0xF5: instruction_.mnemonic = X86Mnemonic::fprem1; return {};
            case 0xF6: instruction_.mnemonic = X86Mnemonic::fdecstp; return {};
            case 0xF7: instruction_.mnemonic = X86Mnemonic::fincstp; return {};
            case 0xF8: instruction_.mnemonic = X86Mnemonic::fprem; return {};
            case 0xF9: instruction_.mnemonic = X86Mnemonic::fyl2xp1; return {};
            case 0xFA: instruction_.mnemonic = X86Mnemonic::fsqrt; return {};
            case 0xFB: instruction_.mnemonic = X86Mnemonic::fsincos; return {};
            case 0xFC: instruction_.mnemonic = X86Mnemonic::frndint; return {};
            case 0xFD: instruction_.mnemonic = X86Mnemonic::fscale; return {};
            case 0xFE: instruction_.mnemonic = X86Mnemonic::fsin; return {};
            case 0xFF: instruction_.mnemonic = X86Mnemonic::fcos; return {};
            default: return reject();
            }

        case 0xDA:
            if (raw == 0xE9) {
                instruction_.mnemonic = X86Mnemonic::fucompp;
                return {};
            }
            if (raw >= 0xC0 && raw <= 0xDF) {
                const std::uint8_t condition = (raw >> 3) & 3;
                static constexpr X86Mnemonic conditional[] = {
                    X86Mnemonic::fcmovb,
                    X86Mnemonic::fcmove,
                    X86Mnemonic::fcmovbe,
                    X86Mnemonic::fcmovu
                };
                set_two(conditional[condition], top, source);
                return {};
            }
            return reject();

        case 0xDB:
            if (raw >= 0xC0 && raw <= 0xDF) {
                const std::uint8_t condition = (raw >> 3) & 3;
                static constexpr X86Mnemonic conditional[] = {
                    X86Mnemonic::fcmovnb,
                    X86Mnemonic::fcmovne,
                    X86Mnemonic::fcmovnbe,
                    X86Mnemonic::fcmovnu
                };
                set_two(conditional[condition], top, source);
                return {};
            }
            if (raw == 0xE2) {
                instruction_.mnemonic = X86Mnemonic::fnclex;
                return {};
            }
            if (raw == 0xE3) {
                instruction_.mnemonic = X86Mnemonic::fninit;
                return {};
            }
            if (raw >= 0xE8 && raw <= 0xEF) {
                set_two(X86Mnemonic::fucomi, top, source);
                return {};
            }
            if (raw >= 0xF0 && raw <= 0xF7) {
                set_two(X86Mnemonic::fcomi, top, source);
                return {};
            }
            return reject();

        case 0xDC:
            switch (group) {
            case 0: set_two(X86Mnemonic::fadd, source, top); return {};
            case 1: set_two(X86Mnemonic::fmul, source, top); return {};
            case 4: set_two(X86Mnemonic::fsubr, source, top); return {};
            case 5: set_two(X86Mnemonic::fsub, source, top); return {};
            case 6: set_two(X86Mnemonic::fdivr, source, top); return {};
            case 7: set_two(X86Mnemonic::fdiv, source, top); return {};
            default: return reject();
            }

        case 0xDD:
            if (raw >= 0xC0 && raw <= 0xC7) {
                set_one(X86Mnemonic::ffree, source);
                return {};
            }
            if (raw >= 0xD0 && raw <= 0xD7) {
                set_one(X86Mnemonic::fst, source);
                return {};
            }
            if (raw >= 0xD8 && raw <= 0xDF) {
                set_one(X86Mnemonic::fstp, source);
                return {};
            }
            if (raw >= 0xE0 && raw <= 0xE7) {
                set_one(X86Mnemonic::fucom, source);
                return {};
            }
            if (raw >= 0xE8 && raw <= 0xEF) {
                set_one(X86Mnemonic::fucomp, source);
                return {};
            }
            return reject();

        case 0xDE:
            if (raw == 0xD9) {
                instruction_.mnemonic = X86Mnemonic::fcompp;
                return {};
            }
            switch (group) {
            case 0: set_two(X86Mnemonic::faddp, source, top); return {};
            case 1: set_two(X86Mnemonic::fmulp, source, top); return {};
            case 4: set_two(X86Mnemonic::fsubrp, source, top); return {};
            case 5: set_two(X86Mnemonic::fsubp, source, top); return {};
            case 6: set_two(X86Mnemonic::fdivrp, source, top); return {};
            case 7: set_two(X86Mnemonic::fdivp, source, top); return {};
            default: return reject();
            }

        case 0xDF:
            if (raw == 0xE0) {
                instruction_.mnemonic = X86Mnemonic::fnstsw;
                set_operand(make_register_operand(0, 16));
                return {};
            }
            if (raw >= 0xE8 && raw <= 0xEF) {
                set_two(X86Mnemonic::fucomip, top, source);
                return {};
            }
            if (raw >= 0xF0 && raw <= 0xF7) {
                set_two(X86Mnemonic::fcomip, top, source);
                return {};
            }
            return reject();

        default:
            return reject();
        }
    }

    // VEX / EVEX prefix parsing and vector instruction decoding

    [[nodiscard]]
    Result<void> decode_vector_prefix(std::uint8_t lead)
    {
        if (encoding_.prefixes.rex_present || encoding_.prefixes.lock ||
            encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal ||
            encoding_.prefixes.operand_size_override) {
            return make_error<void>(ErrorCode::unsupported_format,
                "Legacy LOCK/REP/66/REX prefixes cannot precede this VEX/EVEX encoding.");
        }

        std::uint8_t map = 0;
        std::uint8_t pp = 0;
        std::uint16_t vector_length_bits = 128;
        std::uint8_t vvvv = 0;
        bool w = false;

        if (lead == 0xC5) {
            encoding_.family = X86EncodingFamily::vex2;
            encoding_.prefixes.vex_present = true;
            auto p1_result = read_u8();
            if (!p1_result) return std::unexpected(p1_result.error());
            const std::uint8_t p1 = *p1_result;
            map = 1;
            encoding_.vector_r = (p1 & 0x80U) == 0;
            encoding_.vector_x = false;
            encoding_.vector_b = false;
            vvvv = static_cast<std::uint8_t>((~(p1 >> 3U)) & 0x0FU);
            vector_length_bits = (p1 & 0x04U) != 0 ? 256U : 128U;
            pp = static_cast<std::uint8_t>(p1 & 0x03U);
        } else if (lead == 0xC4) {
            encoding_.family = X86EncodingFamily::vex3;
            encoding_.prefixes.vex_present = true;
            auto p0_result = read_u8();
            if (!p0_result) return std::unexpected(p0_result.error());
            auto p1_result = read_u8();
            if (!p1_result) return std::unexpected(p1_result.error());
            const std::uint8_t p0 = *p0_result;
            const std::uint8_t p1 = *p1_result;
            map = static_cast<std::uint8_t>(p0 & 0x1FU);
            if (map < 1U || map > 3U) {
                return make_error<void>(ErrorCode::unsupported_format,
                    "Reserved VEX opcode map.");
            }
            encoding_.vector_r = (p0 & 0x80U) == 0;
            encoding_.vector_x = (p0 & 0x40U) == 0;
            encoding_.vector_b = (p0 & 0x20U) == 0;
            w = (p1 & 0x80U) != 0;
            vvvv = static_cast<std::uint8_t>((~(p1 >> 3U)) & 0x0FU);
            vector_length_bits = (p1 & 0x04U) != 0 ? 256U : 128U;
            pp = static_cast<std::uint8_t>(p1 & 0x03U);
        } else if (lead == 0x62) {
            encoding_.family = X86EncodingFamily::evex;
            encoding_.prefixes.evex_present = true;
            auto p0_result = read_u8();
            if (!p0_result) return std::unexpected(p0_result.error());
            auto p1_result = read_u8();
            if (!p1_result) return std::unexpected(p1_result.error());
            auto p2_result = read_u8();
            if (!p2_result) return std::unexpected(p2_result.error());
            const std::uint8_t p0 = *p0_result;
            const std::uint8_t p1 = *p1_result;
            const std::uint8_t p2 = *p2_result;

            if ((p0 & 0x08U) != 0 || (p1 & 0x04U) == 0) {
                return make_error<void>(ErrorCode::malformed_binary,
                    "EVEX reserved bits or fixed bit have invalid values.");
            }
            map = static_cast<std::uint8_t>(p0 & 0x07U);
            if (map == 0U || map == 4U || map == 7U) {
                return make_error<void>(ErrorCode::unsupported_format,
                    "Reserved EVEX opcode map.");
            }
            encoding_.vector_r = (p0 & 0x80U) == 0;
            encoding_.vector_x = (p0 & 0x40U) == 0;
            encoding_.vector_b = (p0 & 0x20U) == 0;
            encoding_.vector_r2 = (p0 & 0x10U) == 0;
            encoding_.vector_x2 = encoding_.vector_x;
            w = (p1 & 0x80U) != 0;
            pp = static_cast<std::uint8_t>(p1 & 0x03U);
            const std::uint8_t vvvv_low =
                static_cast<std::uint8_t>((~(p1 >> 3U)) & 0x0FU);
            const bool vvvv_high = (p2 & 0x08U) == 0;
            vvvv = static_cast<std::uint8_t>(vvvv_low | (vvvv_high ? 0x10U : 0U));
            const std::uint8_t ll = static_cast<std::uint8_t>((p2 >> 5U) & 0x03U);
            if (ll == 3U) {
                return make_error<void>(ErrorCode::unsupported_format,
                    "EVEX.L'L=3 embedded rounding is not supported by this decoder subset.");
            }
            vector_length_bits = static_cast<std::uint16_t>(128U << ll);
            encoding_.prefixes.opmask = static_cast<std::uint8_t>(p2 & 0x07U);
            encoding_.prefixes.zeroing_mask = (p2 & 0x80U) != 0;
            encoding_.prefixes.broadcast_or_rounding = (p2 & 0x10U) != 0;
            if (encoding_.prefixes.zeroing_mask && encoding_.prefixes.opmask == 0U) {
                return make_error<void>(ErrorCode::malformed_binary,
                    "EVEX zeroing requires a nonzero opmask register.");
            }
        } else {
            return make_error<void>(ErrorCode::internal_error,
                "Invalid vector-prefix lead byte.");
        }

        auto opcode_result = read_u8();
        if (!opcode_result) return std::unexpected(opcode_result.error());

        encoding_.vector_map = map;
        encoding_.vector_pp = pp;
        encoding_.vector_w = w;
        encoding_.vector_length_bits = vector_length_bits;
        encoding_.vector_vvvv = vvvv;
        encoding_.prefixes.vector_map = map;
        encoding_.prefixes.vector_pp = pp;
        encoding_.prefixes.vector_w = w;
        encoding_.prefixes.vector_length_bits = vector_length_bits;
        encoding_.prefixes.vector_vvvv = vvvv;
        encoding_.opcode = *opcode_result;
        encoding_.opcode_map = map == 1U ? X86OpcodeMap::map_0f
            : map == 2U ? X86OpcodeMap::map_0f38 : X86OpcodeMap::map_0f3a;

        return decode_vector_opcode(*opcode_result);
    }

    [[nodiscard]]
    RegisterClass vector_register_class() const noexcept
    {
        if (encoding_.vector_length_bits == 512U) return RegisterClass::zmm;
        if (encoding_.vector_length_bits == 256U) return RegisterClass::ymm;
        return RegisterClass::xmm;
    }

    [[nodiscard]]
    X86Operand vector_vvvv_operand() const
    {
        return make_register_operand(
            encoding_.vector_vvvv,
            encoding_.vector_length_bits,
            vector_register_class());
    }

    [[nodiscard]]
    Result<void> require_vector_vvvv_reserved() const
    {
        // The VEX/EVEX source field is stored here after inversion. An
        // encoded all-ones reserved field therefore decodes to register index 0.
        if (encoding_.vector_vvvv != 0U) {
            return make_error<void>(ErrorCode::malformed_binary,
                "This vector instruction requires the VEX/EVEX.vvvv field to be all ones.");
        }
        return {};
    }

    [[nodiscard]]
    Result<void> decode_vector_binary_nds(
        X86Mnemonic mnemonic,
        unsigned memory_width_bits,
        bool uses_vvvv = true,
        bool has_immediate = false,
        unsigned broadcast_element_bits = 0U)
    {
        const unsigned vector_width = encoding_.vector_length_bits;
        const RegisterClass cls = vector_register_class();
        if (encoding_.family == X86EncodingFamily::evex) {
            if (encoding_.prefixes.broadcast_or_rounding && broadcast_element_bits == 0U) {
                return make_error<void>(ErrorCode::unsupported_format,
                    "EVEX.b broadcast/rounding is not supported for this opcode form.");
            }
            encoding_.evex_disp8_scale = static_cast<std::uint8_t>(
                encoding_.prefixes.broadcast_or_rounding
                    ? broadcast_element_bits / 8U : vector_width / 8U);
            if (encoding_.prefixes.broadcast_or_rounding) {
                memory_width_bits = broadcast_element_bits;
            }
        }
        if (!uses_vvvv) {
            auto reserved = require_vector_vvvv_reserved();
            if (!reserved) return reserved;
        }
        auto modrm = parse_modrm(vector_width, memory_width_bits, cls, cls);
        if (!modrm) return std::unexpected(modrm.error());
        if (encoding_.family == X86EncodingFamily::evex &&
            encoding_.prefixes.broadcast_or_rounding &&
            modrm->rm_operand.kind != X86OperandKind::memory_operand) {
            return make_error<void>(ErrorCode::unsupported_format,
                "EVEX embedded rounding/SAE forms are outside the current supported subset.");
        }
        if (modrm->rm_operand.kind == X86OperandKind::register_operand) {
            modrm->rm_operand.size_bits = static_cast<std::uint16_t>(vector_width);
        }
        instruction_.mnemonic = mnemonic;
        if (uses_vvvv) {
            const X86Operand source1 = vector_vvvv_operand();
            if (has_immediate) {
                auto imm = read_u8();
                if (!imm) return std::unexpected(imm.error());
                set_operands(modrm->reg_operand, source1, modrm->rm_operand,
                    make_immediate_operand(*imm, 8, 8, false));
            } else {
                set_operands(modrm->reg_operand, source1, modrm->rm_operand);
            }
        } else if (has_immediate) {
            auto imm = read_u8();
            if (!imm) return std::unexpected(imm.error());
            set_operands(modrm->reg_operand, modrm->rm_operand,
                make_immediate_operand(*imm, 8, 8, false));
        } else {
            set_operands(modrm->reg_operand, modrm->rm_operand);
        }
        return {};
    }

    [[nodiscard]]
    Result<void> decode_vector_move(
        X86Mnemonic mnemonic,
        bool store,
        unsigned memory_width_bits,
        bool scalar_merge = false)
    {
        const unsigned width = encoding_.vector_length_bits;
        if (memory_width_bits < width && width != 128U) {
            return make_error<void>(ErrorCode::unsupported_format,
                "Scalar VEX/EVEX moves require a 128-bit vector length.");
        }
        if (!scalar_merge) {
            auto reserved = require_vector_vvvv_reserved();
            if (!reserved) return reserved;
        }
        const RegisterClass cls = vector_register_class();
        if (encoding_.family == X86EncodingFamily::evex) {
            if (encoding_.prefixes.broadcast_or_rounding) {
                return make_error<void>(ErrorCode::malformed_binary,
                    "EVEX.b is not supported for this vector move.");
            }
            encoding_.evex_disp8_scale = static_cast<std::uint8_t>(width / 8U);
        }
        auto modrm = parse_modrm(width, memory_width_bits, cls, cls);
        if (!modrm) return std::unexpected(modrm.error());
        if (modrm->rm_operand.kind == X86OperandKind::register_operand) {
            modrm->rm_operand.size_bits = static_cast<std::uint16_t>(width);
        }
        instruction_.mnemonic = mnemonic;
        if (store) {
            set_operands(modrm->rm_operand, modrm->reg_operand);
        } else if (scalar_merge) {
            set_operands(modrm->reg_operand, vector_vvvv_operand(), modrm->rm_operand);
        } else {
            set_operands(modrm->reg_operand, modrm->rm_operand);
        }
        return {};
    }

    [[nodiscard]]
    static X86Mnemonic vectorized_packed_mnemonic(X86Mnemonic mnemonic) noexcept
    {
        switch (mnemonic) {
        case X86Mnemonic::unpcklbw: return X86Mnemonic::vpunpcklbw;
        case X86Mnemonic::unpcklwd: return X86Mnemonic::vpunpcklwd;
        case X86Mnemonic::punpckldq: return X86Mnemonic::vpunpckldq;
        case X86Mnemonic::unpckhbw: return X86Mnemonic::vpunpckhbw;
        case X86Mnemonic::unpckhwd: return X86Mnemonic::vpunpckhwd;
        case X86Mnemonic::unpckhdq: return X86Mnemonic::vpunpckhdq;
        case X86Mnemonic::packsswb: return X86Mnemonic::vpacksswb;
        case X86Mnemonic::packuswb: return X86Mnemonic::vpackuswb;
        case X86Mnemonic::packssdw: return X86Mnemonic::vpackssdw;
        case X86Mnemonic::pcmpgtw: return X86Mnemonic::vpcmpgtw;
        case X86Mnemonic::pcmpgtd: return X86Mnemonic::vpcmpgtd;
        case X86Mnemonic::paddb: return X86Mnemonic::vpaddb;
        case X86Mnemonic::paddw: return X86Mnemonic::vpaddw;
        case X86Mnemonic::paddd: return X86Mnemonic::vpaddd;
        case X86Mnemonic::paddq: return X86Mnemonic::vpaddq;
        case X86Mnemonic::psubb: return X86Mnemonic::vpsubb;
        case X86Mnemonic::psubw: return X86Mnemonic::vpsubw;
        case X86Mnemonic::psubd: return X86Mnemonic::vpsubd;
        case X86Mnemonic::psubq: return X86Mnemonic::vpsubq;
        case X86Mnemonic::pand: return X86Mnemonic::vpand;
        case X86Mnemonic::pandn: return X86Mnemonic::vpandn;
        case X86Mnemonic::por: return X86Mnemonic::vpor;
        case X86Mnemonic::pxor: return X86Mnemonic::vpxor;
        case X86Mnemonic::psubusb: return X86Mnemonic::vpsubusb;
        case X86Mnemonic::psubusw: return X86Mnemonic::vpsubusw;
        case X86Mnemonic::paddusb: return X86Mnemonic::vpaddusb;
        case X86Mnemonic::paddusw: return X86Mnemonic::vpaddusw;
        case X86Mnemonic::psubsb: return X86Mnemonic::vpsubsb;
        case X86Mnemonic::psubsw: return X86Mnemonic::vpsubsw;
        case X86Mnemonic::paddsb: return X86Mnemonic::vpaddsb;
        case X86Mnemonic::paddsw: return X86Mnemonic::vpaddsw;
        case X86Mnemonic::pavgb: return X86Mnemonic::vpavgb;
        case X86Mnemonic::pavgw: return X86Mnemonic::vpavgw;
        case X86Mnemonic::pmaxsw: return X86Mnemonic::vpmaxsw;
        case X86Mnemonic::pmaxub: return X86Mnemonic::vpmaxub;
        case X86Mnemonic::pminsw: return X86Mnemonic::vpminsw;
        case X86Mnemonic::pminub: return X86Mnemonic::vpminub;
        case X86Mnemonic::pmulhw: return X86Mnemonic::vpmulhw;
        case X86Mnemonic::pmulhuw: return X86Mnemonic::vpmulhuw;
        case X86Mnemonic::pmuludq: return X86Mnemonic::vpmuludq;
        case X86Mnemonic::pmaddwd: return X86Mnemonic::vpmaddwd;
        case X86Mnemonic::psadbw: return X86Mnemonic::vpsadbw;
        case X86Mnemonic::pcmpeqb: return X86Mnemonic::vpcmpeqb;
        case X86Mnemonic::pcmpeqw: return X86Mnemonic::vpcmpeqw;
        case X86Mnemonic::pcmpeqd: return X86Mnemonic::vpcmpeqd;
        case X86Mnemonic::pcmpgtb: return X86Mnemonic::vpcmpgtb;
        case X86Mnemonic::pmullw: return X86Mnemonic::vpmullw;
        case X86Mnemonic::psrlw: return X86Mnemonic::vpsrlw;
        case X86Mnemonic::psraw: return X86Mnemonic::vpsraw;
        case X86Mnemonic::psllw: return X86Mnemonic::vpsllw;
        case X86Mnemonic::psrld: return X86Mnemonic::vpsrld;
        case X86Mnemonic::psrad: return X86Mnemonic::vpsrad;
        case X86Mnemonic::pslld: return X86Mnemonic::vpslld;
        case X86Mnemonic::psrlq: return X86Mnemonic::vpsrlq;
        case X86Mnemonic::psllq: return X86Mnemonic::vpsllq;
        default: return X86Mnemonic::invalid;
        }
    }

    [[nodiscard]]
    Result<void> decode_vector_variable_shift(X86Mnemonic mnemonic)
    {
        const unsigned vector_width = encoding_.vector_length_bits;
        const RegisterClass destination_class = vector_register_class();
        // The variable-count operand is XMM/m128 even when the destination
        // and first source are YMM or ZMM registers.
        auto modrm = parse_modrm(vector_width, 128U,
            destination_class, RegisterClass::xmm);
        if (!modrm) return std::unexpected(modrm.error());
        instruction_.mnemonic = mnemonic;
        set_operands(modrm->reg_operand, vector_vvvv_operand(),
            modrm->rm_operand);
        return {};
    }

    [[nodiscard]]
    Result<void> decode_evex_mask_compare(
        X86Mnemonic mnemonic,
        unsigned memory_width_bits,
        bool has_immediate,
        unsigned broadcast_element_bits = 0U)
    {
        if (encoding_.family != X86EncodingFamily::evex) {
            return make_error<void>(ErrorCode::internal_error,
                "EVEX mask comparison helper used for a non-EVEX encoding.");
        }

        const unsigned vector_width = encoding_.vector_length_bits;
        if (encoding_.prefixes.opmask != 0U ||
            encoding_.prefixes.zeroing_mask) {
            return make_error<void>(ErrorCode::malformed_binary,
                "EVEX compare-to-mask instructions do not accept an opmask destination decorator.");
        }
        const bool broadcast = encoding_.prefixes.broadcast_or_rounding;
        if (broadcast && broadcast_element_bits == 0U) {
            return make_error<void>(ErrorCode::unsupported_format,
                "EVEX.b is not valid for this mask comparison form.");
        }
        if (broadcast) {
            memory_width_bits = broadcast_element_bits;
            encoding_.evex_disp8_scale = static_cast<std::uint8_t>(
                broadcast_element_bits / 8U);
        } else {
            encoding_.evex_disp8_scale = static_cast<std::uint8_t>(
                vector_width / 8U);
        }

        auto modrm = parse_modrm(64U, memory_width_bits,
            RegisterClass::mask, vector_register_class());
        if (!modrm) return std::unexpected(modrm.error());

        if (broadcast && modrm->rm_operand.kind != X86OperandKind::memory_operand) {
            return make_error<void>(ErrorCode::unsupported_format,
                "EVEX.b broadcast requires a memory source operand.");
        }

        const X86Operand destination = modrm->reg_operand;
        const X86Operand source1 = vector_vvvv_operand();
        instruction_.mnemonic = mnemonic;

        if (has_immediate) {
            auto immediate = read_u8();
            if (!immediate) return std::unexpected(immediate.error());
            set_operands(destination, source1, modrm->rm_operand,
                make_immediate_operand(*immediate, 8U, 8U, false));
        } else {
            set_operands(destination, source1, modrm->rm_operand);
        }
        return {};
    }

    [[nodiscard]]
    Result<void> decode_vector_opcode(std::uint8_t opcode)
    {
        const bool evex = encoding_.family == X86EncodingFamily::evex;
        const std::uint8_t pp = encoding_.vector_pp;
        const unsigned width = encoding_.vector_length_bits;
        const bool scalar = pp == 2U || pp == 3U;
        const unsigned scalar_width = pp == 2U ? 32U : 64U;

        if (encoding_.vector_map == 1U) {
            if (opcode == 0x77U) {
                if (evex || pp != 0U) return make_error<void>(
                    ErrorCode::unsupported_format, "Invalid VZEROUPPER/VZEROALL encoding.");
                auto reserved = require_vector_vvvv_reserved();
                if (!reserved) return reserved;
                instruction_.mnemonic = width == 128U
                    ? X86Mnemonic::vzeroupper : X86Mnemonic::vzeroall;
                return {};
            }

            if (opcode == 0x10U || opcode == 0x11U) {
                X86Mnemonic mnemonic = X86Mnemonic::vmovups;
                unsigned memory_width = width;
                bool scalar_merge = false;
                switch (pp) {
                case 0: mnemonic = X86Mnemonic::vmovups; break;
                case 1: mnemonic = X86Mnemonic::vmovupd; break;
                case 2: mnemonic = X86Mnemonic::vmovss; memory_width = 32U; scalar_merge = opcode == 0x10U; break;
                case 3: mnemonic = X86Mnemonic::vmovsd; memory_width = 64U; scalar_merge = opcode == 0x10U; break;
                default: break;
                }
                if (scalar && width != 128U) return make_error<void>(
                    ErrorCode::malformed_binary, "Scalar VMOVSS/VMOVSD require VEX.L=0.");
                if (evex && (pp == 2U || pp == 3U)) return make_error<void>(
                    ErrorCode::unsupported_format, "EVEX scalar VMOVSS/VMOVSD are not in the M7/M8 subset.");
                return decode_vector_move(mnemonic, opcode == 0x11U,
                    memory_width, scalar_merge && opcode == 0x10U);
            }

            if (opcode == 0x28U || opcode == 0x29U) {
                if (pp > 1U) return make_error<void>(ErrorCode::malformed_binary,
                    "VMOVAPS/VMOVAPD requires pp=0 or pp=1.");
                return decode_vector_move(pp == 0U ? X86Mnemonic::vmovaps : X86Mnemonic::vmovapd,
                    opcode == 0x29U, width);
            }

            if (opcode == 0x6FU || opcode == 0x7FU) {
                X86Mnemonic mnemonic;
                if (evex) {
                    if (pp == 1U) mnemonic = encoding_.vector_w
                        ? X86Mnemonic::vmovdqa64 : X86Mnemonic::vmovdqa32;
                    else if (pp == 2U) mnemonic = encoding_.vector_w
                        ? X86Mnemonic::vmovdqu64 : X86Mnemonic::vmovdqu32;
                    else if (pp == 3U) mnemonic = encoding_.vector_w
                        ? X86Mnemonic::vmovdqu16 : X86Mnemonic::vmovdqu8;
                    else return make_error<void>(ErrorCode::malformed_binary,
                        "Invalid mandatory prefix for EVEX vector move.");
                } else {
                    if (pp == 1U) mnemonic = X86Mnemonic::vmovdqa;
                    else if (pp == 2U) mnemonic = X86Mnemonic::vmovdqu;
                    else return make_error<void>(ErrorCode::malformed_binary,
                        "VEX VMOVDQA/VMOVDQU requires pp=1 or pp=2.");
                }
                if (encoding_.prefixes.broadcast_or_rounding) return make_error<void>(
                    ErrorCode::malformed_binary, "EVEX.b is not valid for this move encoding.");
                return decode_vector_move(mnemonic, opcode == 0x7FU, width);
            }

            // Floating-point arithmetic and logical instructions.
            X86Mnemonic mnemonic = X86Mnemonic::invalid;
            unsigned memory_width = width;
            bool uses_vvvv = true;
            switch (opcode) {
            case 0x51:
                if (pp == 0U) mnemonic = X86Mnemonic::vsqrtps;
                else if (pp == 1U) mnemonic = X86Mnemonic::vsqrtpd;
                else if (pp == 2U) { mnemonic = X86Mnemonic::vsqrtss; memory_width = 32U; }
                else { mnemonic = X86Mnemonic::vsqrtsd; memory_width = 64U; }
                uses_vvvv = false;
                break;
            case 0x52:
                if (pp == 0U) { mnemonic = X86Mnemonic::vrsqrtps; uses_vvvv = false; }
                else if (pp == 2U) { mnemonic = X86Mnemonic::vrsqrtss; memory_width = 32U; uses_vvvv = false; }
                break;
            case 0x53:
                if (pp == 0U) { mnemonic = X86Mnemonic::vrcpps; uses_vvvv = false; }
                else if (pp == 2U) { mnemonic = X86Mnemonic::vrcpss; memory_width = 32U; uses_vvvv = false; }
                break;
            case 0x54: case 0x55: case 0x56: case 0x57:
                if (pp <= 1U) {
                    static constexpr X86Mnemonic ps[] = {
                        X86Mnemonic::vandps, X86Mnemonic::vandnps,
                        X86Mnemonic::vorps, X86Mnemonic::vxorps};
                    static constexpr X86Mnemonic pd[] = {
                        X86Mnemonic::vandpd, X86Mnemonic::vandnpd,
                        X86Mnemonic::vorpd, X86Mnemonic::vxorpd};
                    mnemonic = pp == 0U ? ps[opcode - 0x54U] : pd[opcode - 0x54U];
                }
                break;
            case 0x58: case 0x59: case 0x5C: case 0x5D: case 0x5E: case 0x5F: {
                const unsigned family = opcode == 0x58U ? 0U : opcode == 0x59U ? 1U
                    : opcode == 0x5CU ? 2U : opcode == 0x5DU ? 3U
                    : opcode == 0x5EU ? 4U : 5U;
                static constexpr X86Mnemonic packed[6][2] = {
                    {X86Mnemonic::vaddps, X86Mnemonic::vaddpd},
                    {X86Mnemonic::vmulps, X86Mnemonic::vmulpd},
                    {X86Mnemonic::vsubps, X86Mnemonic::vsubpd},
                    {X86Mnemonic::vminps, X86Mnemonic::vminpd},
                    {X86Mnemonic::vdivps, X86Mnemonic::vdivpd},
                    {X86Mnemonic::vmaxps, X86Mnemonic::vmaxpd}};
                static constexpr X86Mnemonic single[6] = {
                    X86Mnemonic::vaddss, X86Mnemonic::vmulss, X86Mnemonic::vsubss,
                    X86Mnemonic::vminss, X86Mnemonic::vdivss, X86Mnemonic::vmaxss};
                static constexpr X86Mnemonic dbl[6] = {
                    X86Mnemonic::vaddsd, X86Mnemonic::vmulsd, X86Mnemonic::vsubsd,
                    X86Mnemonic::vminsd, X86Mnemonic::vdivsd, X86Mnemonic::vmaxsd};
                if (pp <= 1U) mnemonic = packed[family][pp];
                else {
                    mnemonic = pp == 2U ? single[family] : dbl[family];
                    memory_width = pp == 2U ? 32U : 64U;
                }
                break;
            }
            default: break;
            }
            if (mnemonic != X86Mnemonic::invalid) {
                if (scalar && width != 128U) return make_error<void>(
                    ErrorCode::malformed_binary, "Scalar vector arithmetic requires 128-bit length.");
                const unsigned element_width = scalar ? scalar_width
                    : (pp == 1U ? 64U : 32U);
                return decode_vector_binary_nds(mnemonic, memory_width,
                    uses_vvvv, false, element_width);
            }

            if (evex && pp == 1U &&
                ((opcode >= 0x64U && opcode <= 0x66U) ||
                 (opcode >= 0x74U && opcode <= 0x76U))) {
                const auto legacy = packed_integer_mnemonic(opcode);
                if (!legacy) {
                    return make_error<void>(ErrorCode::internal_error,
                        "Missing packed integer compare mapping.");
                }
                const X86Mnemonic compare = vectorized_packed_mnemonic(*legacy);
                if (compare == X86Mnemonic::invalid) {
                    return make_error<void>(ErrorCode::internal_error,
                        "Missing vector compare mnemonic mapping.");
                }
                return decode_evex_mask_compare(compare, width, false);
            }

            // VEX packed immediate shifts. For these encodings VEX.vvvv is
            // the destination register, while ModRM.reg is an opcode extension.
            if (opcode == 0x71U || opcode == 0x72U || opcode == 0x73U) {
                if (pp != 1U) return make_error<void>(ErrorCode::malformed_binary,
                    "Packed immediate shifts require the 66 mandatory prefix.");
                if (evex && encoding_.prefixes.broadcast_or_rounding) {
                    return make_error<void>(ErrorCode::unsupported_format,
                        "EVEX.b is not valid for packed immediate shifts.");
                }
                if (evex) encoding_.evex_disp8_scale =
                    static_cast<std::uint8_t>(width / 8U);
                auto modrm = parse_modrm(width, width, RegisterClass::general,
                    vector_register_class());
                if (!modrm) return std::unexpected(modrm.error());
                const std::uint8_t group = modrm->group;
                X86Mnemonic shift = X86Mnemonic::invalid;
                if (opcode == 0x71U) {
                    if (group == 2U) shift = X86Mnemonic::vpsrlw;
                    else if (group == 4U) shift = X86Mnemonic::vpsraw;
                    else if (group == 6U) shift = X86Mnemonic::vpsllw;
                } else if (opcode == 0x72U) {
                    if (group == 2U) shift = X86Mnemonic::vpsrld;
                    else if (group == 4U) shift = X86Mnemonic::vpsrad;
                    else if (group == 6U) shift = X86Mnemonic::vpslld;
                } else {
                    if (group == 2U) shift = X86Mnemonic::vpsrlq;
                    else if (group == 6U) shift = X86Mnemonic::vpsllq;
                    else if (group == 3U) shift = X86Mnemonic::vpsrldq;
                    else if (group == 7U) shift = X86Mnemonic::vpslldq;
                }
                if (shift == X86Mnemonic::invalid ||
                    modrm->rm_operand.kind == X86OperandKind::none) {
                    return make_error<void>(ErrorCode::unsupported_format,
                        "Unsupported VEX packed-shift opcode extension.");
                }
                auto imm = read_u8();
                if (!imm) return std::unexpected(imm.error());
                const X86Operand destination = vector_vvvv_operand();
                set_operands(destination, modrm->rm_operand,
                    make_immediate_operand(*imm, 8, 8, false));
                instruction_.mnemonic = shift;
                return {};
            }

            if (pp == 1U &&
                (opcode == 0xD1U || opcode == 0xD2U || opcode == 0xD3U ||
                 opcode == 0xE1U || opcode == 0xE2U ||
                 opcode == 0xF1U || opcode == 0xF2U || opcode == 0xF3U)) {
                X86Mnemonic shift = X86Mnemonic::invalid;
                switch (opcode) {
                case 0xD1: shift = X86Mnemonic::vpsrlw; break;
                case 0xD2: shift = X86Mnemonic::vpsrld; break;
                case 0xD3: shift = X86Mnemonic::vpsrlq; break;
                case 0xE1: shift = X86Mnemonic::vpsraw; break;
                case 0xE2: shift = X86Mnemonic::vpsrad; break;
                case 0xF1: shift = X86Mnemonic::vpsllw; break;
                case 0xF2: shift = X86Mnemonic::vpslld; break;
                case 0xF3: shift = X86Mnemonic::vpsllq; break;
                default: break;
                }
                if (evex) encoding_.evex_disp8_scale = 16U;
                if (evex && encoding_.prefixes.broadcast_or_rounding) {
                    return make_error<void>(ErrorCode::unsupported_format,
                        "EVEX.b is not valid for variable-count packed shifts.");
                }
                return decode_vector_variable_shift(shift);
            }

            // AVX2 packed integer operations use the mandatory 66 prefix.
            if (pp == 1U) {
                if (auto legacy = packed_integer_mnemonic(opcode)) {
                    const X86Mnemonic vector_mnemonic = vectorized_packed_mnemonic(*legacy);
                    if (vector_mnemonic != X86Mnemonic::invalid) {
                        return decode_vector_binary_nds(vector_mnemonic, width);
                    }
                }
            }

            if (opcode == 0xD7U && pp == 1U) {
                if (evex) return make_error<void>(ErrorCode::unsupported_format,
                    "VPMOVMSKB has no EVEX encoding; use an EVEX vector-to-mask instruction.");
                auto reserved = require_vector_vvvv_reserved();
                if (!reserved) return reserved;
                auto modrm = parse_modrm(32U, width, RegisterClass::general,
                    vector_register_class());
                if (!modrm) return std::unexpected(modrm.error());
                modrm->rm_operand.size_bits = static_cast<std::uint16_t>(width);
                instruction_.mnemonic = X86Mnemonic::vpmovmskb;
                set_operands(modrm->reg_operand, modrm->rm_operand);
                return {};
            }

            if (opcode == 0x70U) {
                X86Mnemonic shuffle = X86Mnemonic::invalid;
                if (pp == 1U) shuffle = X86Mnemonic::vpshufd;
                else if (pp == 2U) shuffle = X86Mnemonic::vpshufhw;
                else if (pp == 3U) shuffle = X86Mnemonic::vpshuflw;
                if (shuffle == X86Mnemonic::invalid) return make_error<void>(
                    ErrorCode::malformed_binary, "Invalid prefix for VPSHUF*.");
                return decode_vector_binary_nds(shuffle, width, false, true);
            }

            if (evex && opcode == 0xC2U) {
                if (pp >= 2U && width != 128U) {
                    return make_error<void>(ErrorCode::malformed_binary,
                        "Scalar EVEX compare requires 128-bit vector length.");
                }
                if (encoding_.prefixes.broadcast_or_rounding && pp >= 2U) {
                    return make_error<void>(ErrorCode::unsupported_format,
                        "EVEX scalar compare SAE form is not supported.");
                }
                const X86Mnemonic compare = pp == 0U ? X86Mnemonic::vcmpps
                    : pp == 1U ? X86Mnemonic::vcmppd
                    : pp == 2U ? X86Mnemonic::vcmpss : X86Mnemonic::vcmpsd;
                const unsigned memory_width = pp == 2U ? 32U
                    : pp == 3U ? 64U : width;
                const unsigned broadcast_width = pp == 1U || pp == 3U ? 64U : 32U;
                return decode_evex_mask_compare(compare, memory_width, true,
                    pp < 2U ? broadcast_width : 0U);
            }

            if (opcode == 0xC2U) {
                X86Mnemonic compare = pp == 0U ? X86Mnemonic::vcmpps
                    : pp == 1U ? X86Mnemonic::vcmppd
                    : pp == 2U ? X86Mnemonic::vcmpss : X86Mnemonic::vcmpsd;
                const unsigned mem = pp == 2U ? 32U : pp == 3U ? 64U : width;
                if ((pp >= 2U) && width != 128U) return make_error<void>(
                    ErrorCode::malformed_binary, "Scalar VCMP requires 128-bit length.");
                return decode_vector_binary_nds(compare, mem, true, true,
                    pp == 2U ? 32U : pp == 3U ? 64U : 0U);
            }

            if (opcode == 0xC6U) {
                if (pp > 1U) return make_error<void>(ErrorCode::malformed_binary,
                    "VSHUFPS/VSHUFPD requires pp=0 or pp=1.");
                return decode_vector_binary_nds(pp == 0U ? X86Mnemonic::vshufps : X86Mnemonic::vshufpd,
                    width, true, true);
            }

            return make_error<void>(ErrorCode::unsupported_format,
                "Unsupported opcode in the VEX/EVEX 0F map subset.");
        }

        if (encoding_.vector_map == 2U) {
            if (pp != 1U) return make_error<void>(ErrorCode::malformed_binary,
                "Implemented AVX2/AVX-512 integer operations require pp=1.");
            X86Mnemonic mnemonic = X86Mnemonic::invalid;
            bool uses_vvvv = true;
            switch (opcode) {
            case 0x00: mnemonic = X86Mnemonic::vpshufb; break;
            case 0x01: mnemonic = X86Mnemonic::vphaddw; break;
            case 0x02: mnemonic = X86Mnemonic::vphaddd; break;
            case 0x03: mnemonic = X86Mnemonic::vphaddsw; break;
            case 0x04: mnemonic = X86Mnemonic::vpmaddubsw; break;
            case 0x05: mnemonic = X86Mnemonic::vphsubw; break;
            case 0x06: mnemonic = X86Mnemonic::vphsubd; break;
            case 0x07: mnemonic = X86Mnemonic::vphsubsw; break;
            case 0x08: mnemonic = X86Mnemonic::vpsignb; break;
            case 0x09: mnemonic = X86Mnemonic::vpsignw; break;
            case 0x0A: mnemonic = X86Mnemonic::vpsignd; break;
            case 0x0B: mnemonic = X86Mnemonic::vpmulhrsw; break;
            case 0x1C: mnemonic = X86Mnemonic::vpabsb; uses_vvvv = false; break;
            case 0x1D: mnemonic = X86Mnemonic::vpabsw; uses_vvvv = false; break;
            case 0x1E: mnemonic = X86Mnemonic::vpabsd; uses_vvvv = false; break;
            case 0x28: mnemonic = X86Mnemonic::vpmuldq; break;
            case 0x29: mnemonic = X86Mnemonic::vpcmpeqq; break;
            case 0x2B: mnemonic = X86Mnemonic::vpackusdw; break;
            case 0x40: mnemonic = X86Mnemonic::vpmulld; break;
            default: break;
            }
            if (evex && pp == 1U && (opcode == 0x29U || opcode == 0x37U)) {
                return decode_evex_mask_compare(
                    opcode == 0x29U ? X86Mnemonic::vpcmpeqq : X86Mnemonic::vpcmpgtq,
                    width, false);
            }
            if (mnemonic != X86Mnemonic::invalid) {
                if (evex && opcode >= 0x01U && opcode <= 0x0AU &&
                    opcode != 0x04U) {
                    return make_error<void>(ErrorCode::unsupported_format,
                        "This SSSE3 map-0F38 operation has no EVEX form in the implemented subset.");
                }
                if (evex && encoding_.prefixes.broadcast_or_rounding &&
                    (opcode == 0x1CU || opcode == 0x1DU || opcode == 0x1EU)) {
                    return make_error<void>(ErrorCode::malformed_binary,
                        "EVEX.b is not supported for this unary packed operation.");
                }
                return decode_vector_binary_nds(mnemonic, width, uses_vvvv,
                    false, 0U);
            }
            return make_error<void>(ErrorCode::unsupported_format,
                "Unsupported opcode in the VEX/EVEX 0F38 map subset.");
        }

        if (encoding_.vector_map == 3U) {
            if (evex) {
                if (encoding_.prefixes.broadcast_or_rounding) {
                    return make_error<void>(ErrorCode::unsupported_format,
                        "EVEX.b is not supported for the implemented EVEX 0F3A forms.");
                }
                if (opcode == 0x0FU && pp == 1U) {
                    return decode_vector_binary_nds(X86Mnemonic::vpalignr,
                        width, true, true);
                }
                if (opcode == 0xC6U && pp <= 1U) {
                    return decode_vector_binary_nds(pp == 0U
                        ? X86Mnemonic::vshufps : X86Mnemonic::vshufpd,
                        width, true, true);
                }
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported EVEX opcode in the 0F3A map subset.");
            }
            if (pp != 1U) {
                return make_error<void>(ErrorCode::malformed_binary,
                    "Implemented VEX 0F3A instructions require the 66 mandatory prefix.");
            }
            if (opcode == 0x0FU) {
                return decode_vector_binary_nds(X86Mnemonic::vpalignr, width, true, true);
            }
            if (opcode == 0x06U || opcode == 0x46U) {
                if (width != 256U) return make_error<void>(
                    ErrorCode::malformed_binary, "VPERM2F128/VPERM2I128 require 256-bit vectors.");
                return decode_vector_binary_nds(opcode == 0x06U
                    ? X86Mnemonic::vperm2f128 : X86Mnemonic::vperm2i128,
                    width, true, true);
            }
            if (opcode == 0x0CU || opcode == 0x0DU || opcode == 0x0EU) {
                const X86Mnemonic blend = opcode == 0x0CU ? X86Mnemonic::vblendps
                    : opcode == 0x0DU ? X86Mnemonic::vblendpd : X86Mnemonic::vpblendw;
                return decode_vector_binary_nds(blend, width, true, true);
            }
            return make_error<void>(ErrorCode::unsupported_format,
                "Unsupported opcode in the VEX 0F3A map subset.");
        }

        return make_error<void>(ErrorCode::unsupported_format,
            "Unsupported VEX/EVEX opcode map.");
    }

    // Primary opcode map

    [[nodiscard]]
    Result<void> decode_primary_opcode(
        std::uint8_t opcode)
    {
        // Arithmetic opcode families:
        // ADD, OR, ADC, SBB, AND, SUB, XOR, CMP.
        if (opcode <= 0x3D) {

            const std::uint8_t base = opcode & 0xF8;
            const std::uint8_t form = opcode & 7;

            X86Mnemonic mnemonic = X86Mnemonic::invalid;

            switch (base) {
            case 0x00: mnemonic = X86Mnemonic::add; break;
            case 0x08: mnemonic = X86Mnemonic::bit_or; break;
            case 0x10: mnemonic = X86Mnemonic::adc; break;
            case 0x18: mnemonic = X86Mnemonic::sbb; break;
            case 0x20: mnemonic = X86Mnemonic::bit_and; break;
            case 0x28: mnemonic = X86Mnemonic::sub; break;
            case 0x30: mnemonic = X86Mnemonic::bit_xor; break;
            case 0x38: mnemonic = X86Mnemonic::cmp; break;
            default: break;
            }

            if (mnemonic != X86Mnemonic::invalid) {

                if (form <= 3) {
                    const bool byte_operation = (form & 1) == 0;
                    const bool direction = (form & 2) != 0;

                    const unsigned width =
                        byte_operation ? 8 : operand_size();

                    return decode_modrm_binary(
                        mnemonic,
                        width,
                        direction
                    );
                }

                if (form == 4 || form == 5) {
                    const unsigned width =
                        form == 4 ? 8 : operand_size();

                    const unsigned immediate_bits =
                        width == 8 ? 8 : (width == 16 ? 16 : 32);

                    return decode_accumulator_immediate(
                        mnemonic,
                        width,
                        immediate_bits
                    );
                }
            }
        }

        if (opcode >= 0xD8 && opcode <= 0xDF) {
            return decode_x87_opcode(opcode);
        }

        switch (opcode) {

        // String instructions use implicit index and accumulator registers.
        // REP/REPNE prefixes are preserved for later semantic analysis.
        case 0xA4: case 0xA5:
        case 0xA6: case 0xA7:
        case 0xAA: case 0xAB:
        case 0xAC: case 0xAD:
        case 0xAE: case 0xAF:
            return decode_string_instruction(opcode);

        // INS/OUTS use DX and implicit string index registers. REX.W does
        // not create 64-bit port-I/O forms; operand size is 16 or 32 bits.
        case 0x6C:
        case 0x6D:
        case 0x6E:
        case 0x6F: {
            const bool input = opcode == 0x6C || opcode == 0x6D;
            const bool byte_operation = opcode == 0x6C || opcode == 0x6E;
            const unsigned width = byte_operation ? 8U
                : encoding_.prefixes.operand_size_override ? 16U : 32U;
            instruction_.mnemonic = input
                ? (width == 8 ? X86Mnemonic::insb
                              : width == 16 ? X86Mnemonic::insw : X86Mnemonic::insd)
                : (width == 8 ? X86Mnemonic::outsb
                              : width == 16 ? X86Mnemonic::outsw : X86Mnemonic::outsd);
            // INS/OUTS operands are implicit (DX and ES:[RDI]/DS:[RSI]).
            // Do not encode them as explicit operands without a dedicated
            // implicit-operand representation in X86Instruction.
            return {};
        }

        case 0x63: {
            // MOVSXD in 64-bit mode.
            // MOVSXD follows the ordinary operand-size rules: REX.W selects
            // a 64-bit destination; otherwise 66h selects 16 bits and the
            // default is 32 bits. The source remains r/m32 in all three forms.
            const unsigned destination_width = operand_size();

            auto modrm_result =
                parse_modrm(destination_width, 32);

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            instruction_.mnemonic = X86Mnemonic::movsxd;

            set_operands(
                modrm_result->reg_operand,
                modrm_result->rm_operand
            );

            return {};
        }

        // PUSH register.
        case 0x50: case 0x51: case 0x52: case 0x53:
        case 0x54: case 0x55: case 0x56: case 0x57:

        // POP register.
        case 0x58: case 0x59: case 0x5A: case 0x5B:
        case 0x5C: case 0x5D: case 0x5E: case 0x5F:
            return decode_push_pop_register(opcode);

        // PUSH imm32 or imm16.
        case 0x68: {
            const unsigned width = stack_operand_size();
            const unsigned encoded_bits =
                width == 16 ? 16 : 32;

            auto immediate = read_immediate(encoded_bits);

            if (!immediate) {
                return std::unexpected(immediate.error());
            }

            instruction_.mnemonic = X86Mnemonic::push;

            set_operand(
                make_immediate_operand(
                    *immediate,
                    encoded_bits,
                    width,
                    width == 64
                )
            );

            return {};
        }

        // PUSH sign-extended imm8.
        case 0x6A: {
            auto immediate = read_immediate(8);

            if (!immediate) {
                return std::unexpected(immediate.error());
            }

            const unsigned width = stack_operand_size();

            instruction_.mnemonic = X86Mnemonic::push;

            set_operand(
                make_immediate_operand(
                    *immediate,
                    8,
                    width,
                    true
                )
            );

            return {};
        }

        // Short conditional branches.
        case 0x70: case 0x71: case 0x72: case 0x73:
        case 0x74: case 0x75: case 0x76: case 0x77:
        case 0x78: case 0x79: case 0x7A: case 0x7B:
        case 0x7C: case 0x7D: case 0x7E: case 0x7F:
        {
            const auto mnemonic =
                condition_mnemonic(opcode & 0x0F);

            return decode_relative_branch(mnemonic, 8);
        }

        case 0x80:
        case 0x81:
        case 0x83:
            return decode_group_one(opcode);

        // TEST r/m, reg.
        case 0x84:
        case 0x85:
            return decode_modrm_binary(
                X86Mnemonic::test,
                opcode == 0x84 ? 8 : operand_size(),
                false
            );

        // XCHG r/m, reg.
        case 0x86:
        case 0x87:
            return decode_modrm_binary(
                X86Mnemonic::xchg,
                opcode == 0x86 ? 8 : operand_size(),
                false
            );

        // MOV r/m, reg and MOV reg, r/m.
        case 0x88:
        case 0x89:
        case 0x8A:
        case 0x8B:
            return decode_modrm_binary(
                X86Mnemonic::mov,
                (opcode == 0x88 || opcode == 0x8A)
                    ? 8 : operand_size(),
                (opcode & 2) != 0
            );

        // LEA.
        case 0x8D: {
            const unsigned width = operand_size();

            auto modrm_result =
                parse_modrm(width, width);

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            if (modrm_result->rm_operand.kind !=
                X86OperandKind::memory_operand) {

                return make_error<void>(
                    ErrorCode::malformed_binary,
                    "LEA requires a memory addressing operand."
                );
            }

            instruction_.mnemonic = X86Mnemonic::lea;

            set_operands(
                modrm_result->reg_operand,
                modrm_result->rm_operand
            );

            return {};
        }

        // POP r/m.
        case 0x8F: {
            auto modrm_result =
                parse_modrm(stack_operand_size(), stack_operand_size());

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            if (modrm_result->group != 0) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported 8F opcode group."
                );
            }

            instruction_.mnemonic = X86Mnemonic::pop;
            set_operand(modrm_result->rm_operand);

            return {};
        }

        case 0x90:
            if (encoding_.prefixes.repeat) {
                instruction_.mnemonic = X86Mnemonic::pause;
            } else if (rex_b()) {
                instruction_.mnemonic = X86Mnemonic::xchg;

                set_operands(
                    make_register_operand(0, operand_size()),
                    make_register_operand(8, operand_size())
                );
            } else {
                instruction_.mnemonic = X86Mnemonic::nop;
            }
            return {};

        case 0x9B:
            instruction_.mnemonic = X86Mnemonic::wait;
            return {};

        case 0x98:
            if (rex_w()) {
                instruction_.mnemonic = X86Mnemonic::cdqe;
            } else if (encoding_.prefixes.operand_size_override) {
                instruction_.mnemonic = X86Mnemonic::cbw;
            } else {
                instruction_.mnemonic = X86Mnemonic::cwde;
            }
            return {};

        case 0x99:
            if (rex_w()) {
                instruction_.mnemonic = X86Mnemonic::cqo;
            } else if (encoding_.prefixes.operand_size_override) {
                instruction_.mnemonic = X86Mnemonic::cwd;
            } else {
                instruction_.mnemonic = X86Mnemonic::cdq;
            }
            return {};

        case 0x9E:
            instruction_.mnemonic = X86Mnemonic::sahf;
            return {};

        case 0x9F:
            instruction_.mnemonic = X86Mnemonic::lahf;
            return {};

        case 0x9C:
            instruction_.mnemonic =
                encoding_.prefixes.operand_size_override
                    ? X86Mnemonic::pushf
                    : X86Mnemonic::pushfq;
            return {};

        case 0x9D:
            instruction_.mnemonic =
                encoding_.prefixes.operand_size_override
                    ? X86Mnemonic::popf
                    : X86Mnemonic::popfq;
            return {};

        // MOV accumulator and moffs.
        case 0xA0:
        case 0xA1:
        case 0xA2:
        case 0xA3:
            return decode_moffs(opcode);

        case 0xA8:
        case 0xA9:
            return decode_accumulator_immediate(
                X86Mnemonic::test,
                opcode == 0xA8 ? 8 : operand_size(),
                opcode == 0xA8
                    ? 8
                    : (operand_size() == 16 ? 16 : 32)
            );

        // MOV immediate to byte register.
        case 0xB0: case 0xB1: case 0xB2: case 0xB3:
        case 0xB4: case 0xB5: case 0xB6: case 0xB7:
            return decode_mov_immediate_register(opcode);

        // MOV immediate to register.
        case 0xB8: case 0xB9: case 0xBA: case 0xBB:
        case 0xBC: case 0xBD: case 0xBE: case 0xBF:
            return decode_mov_immediate_register(opcode);

        // Shift groups: immediate, implicit one, and CL counts.
        case 0xC0:
        case 0xC1:
        case 0xD0:
        case 0xD1:
        case 0xD2:
        case 0xD3:
            return decode_shift_group(opcode);

        case 0xCA: {
            auto adjustment = read_u16();
            if (!adjustment) {
                return std::unexpected(adjustment.error());
            }
            instruction_.mnemonic = X86Mnemonic::retf;
            set_operand(make_immediate_operand(*adjustment, 16, 16, false));
            return {};
        }

        case 0xCB:
            instruction_.mnemonic = X86Mnemonic::retf;
            return {};

        case 0xC2: {
            auto adjustment = read_u16();

            if (!adjustment) {
                return std::unexpected(adjustment.error());
            }

            instruction_.mnemonic = X86Mnemonic::ret;

            set_operand(
                make_immediate_operand(
                    *adjustment,
                    16,
                    16,
                    false
                )
            );

            return {};
        }

        case 0xC3:
            instruction_.mnemonic = X86Mnemonic::ret;
            return {};

        case 0xC6:
        case 0xC7:
            return decode_mov_rm_immediate(opcode);

        case 0xC8: {
            auto allocation = read_u16();
            if (!allocation) {
                return std::unexpected(allocation.error());
            }
            auto nesting = read_u8();
            if (!nesting) {
                return std::unexpected(nesting.error());
            }
            instruction_.mnemonic = X86Mnemonic::enter;
            set_operands(
                make_immediate_operand(*allocation, 16, 16, false),
                make_immediate_operand(*nesting, 8, 8, false)
            );
            return {};
        }

        case 0xC9:
            instruction_.mnemonic = X86Mnemonic::leave;
            return {};

        case 0xCD: {
            auto vector = read_u8();
            if (!vector) {
                return std::unexpected(vector.error());
            }
            instruction_.mnemonic = X86Mnemonic::int_imm;
            set_operand(make_immediate_operand(*vector, 8, 8, false));
            return {};
        }

        case 0xCF:
            instruction_.mnemonic = X86Mnemonic::iretq;
            return {};

        case 0xCC:
            instruction_.mnemonic = X86Mnemonic::int3;
            return {};

        // IMUL with immediate.
        case 0x69:
        case 0x6B:
            return decode_imul_immediate(opcode);

        // CALL relative.
        case 0xE8:
            instruction_.mnemonic = X86Mnemonic::call;
            return decode_relative_branch(X86Mnemonic::call, 32);

        // JMP relative.
        case 0xE9:
            instruction_.mnemonic = X86Mnemonic::jmp;
            return decode_relative_branch(X86Mnemonic::jmp, 32);

        case 0xEB:
            instruction_.mnemonic = X86Mnemonic::jmp;
            return decode_relative_branch(X86Mnemonic::jmp, 8);

        // Short loop-family branches.
        case 0xE0:
        case 0xE1:
        case 0xE2: {
            const X86Mnemonic mnemonic = opcode == 0xE0
                ? X86Mnemonic::loopne
                : opcode == 0xE1 ? X86Mnemonic::loope : X86Mnemonic::loop;
            return decode_relative_branch(mnemonic, 8);
        }

        case 0xE3:
            return decode_relative_branch(
                encoding_.prefixes.address_size_override
                    ? X86Mnemonic::jecxz : X86Mnemonic::jrcxz,
                8
            );

        // IN/OUT immediate-port and DX-port forms.
        case 0xE4: case 0xE5: case 0xE6: case 0xE7:
        case 0xEC: case 0xED: case 0xEE: case 0xEF:
            return decode_port_io(opcode);

        case 0xF4:
            instruction_.mnemonic = X86Mnemonic::hlt;
            return {};

        case 0xF5: instruction_.mnemonic = X86Mnemonic::cmc; return {};
        case 0xF8: instruction_.mnemonic = X86Mnemonic::clc; return {};
        case 0xF9: instruction_.mnemonic = X86Mnemonic::stc; return {};
        case 0xFA: instruction_.mnemonic = X86Mnemonic::cli; return {};
        case 0xFB: instruction_.mnemonic = X86Mnemonic::sti; return {};
        case 0xFC: instruction_.mnemonic = X86Mnemonic::cld; return {};
        case 0xFD: instruction_.mnemonic = X86Mnemonic::std; return {};

        case 0xF6:
        case 0xF7:
            return decode_group_f6_f7(opcode);

        case 0xFE:
            return decode_group_fe();

        case 0xFF:
            return decode_group_ff();

        case 0x0F:
            return decode_extended_opcode();

        default:
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported x86-64 primary opcode."
            );
        }
    }

    // Legacy MMX/SSE helpers (M6)

    [[nodiscard]]
    Result<void> decode_mmx_xmm_binary(X86Mnemonic mnemonic, bool xmm_only = false)
    {
        if (encoding_.prefixes.repeat ||
            encoding_.prefixes.repeat_not_equal ||
            (xmm_only && !encoding_.prefixes.operand_size_override)) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Invalid mandatory prefix for MMX/SSE instruction."
            );
        }

        const bool xmm = encoding_.prefixes.operand_size_override;
        const unsigned width = xmm ? 128U : 64U;
        const RegisterClass register_class = xmm
            ? RegisterClass::xmm : RegisterClass::mmx;
        return decode_vector_binary(
            mnemonic, width, width, register_class, true
        );
    }

    [[nodiscard]]
    Result<void> decode_sse_arithmetic(std::uint8_t opcode)
    {
        const bool p66 = encoding_.prefixes.operand_size_override;
        const bool f3 = encoding_.prefixes.repeat;
        const bool f2 = encoding_.prefixes.repeat_not_equal;
        if ((f3 && f2) || (p66 && (f3 || f2))) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Conflicting mandatory prefixes for SSE arithmetic."
            );
        }

        X86Mnemonic mnemonic = X86Mnemonic::invalid;
        unsigned memory_width = 128;
        switch (opcode) {
        case 0x51:
            if (f3) { mnemonic = X86Mnemonic::sqrtss; memory_width = 32; }
            else if (f2) { mnemonic = X86Mnemonic::sqrtsd; memory_width = 64; }
            else mnemonic = p66 ? X86Mnemonic::sqrtpd : X86Mnemonic::sqrtps;
            break;
        case 0x52:
            if (f3) { mnemonic = X86Mnemonic::rsqrtss; memory_width = 32; }
            else if (!p66 && !f2) mnemonic = X86Mnemonic::rsqrtps;
            break;
        case 0x53:
            if (f3) { mnemonic = X86Mnemonic::rcpss; memory_width = 32; }
            else if (!p66 && !f2) mnemonic = X86Mnemonic::rcpps;
            break;
        case 0x54: case 0x55: case 0x56: case 0x57:
            if (f3 || f2) break;
            if (opcode == 0x54) mnemonic = p66 ? X86Mnemonic::andpd : X86Mnemonic::andps;
            else if (opcode == 0x55) mnemonic = p66 ? X86Mnemonic::andnpd : X86Mnemonic::andnps;
            else if (opcode == 0x56) mnemonic = p66 ? X86Mnemonic::orpd : X86Mnemonic::orps;
            else mnemonic = p66 ? X86Mnemonic::xorpd : X86Mnemonic::xorps;
            break;
        case 0x58:
            if (f3) { mnemonic = X86Mnemonic::addss; memory_width = 32; }
            else if (f2) { mnemonic = X86Mnemonic::addsd; memory_width = 64; }
            else mnemonic = p66 ? X86Mnemonic::addpd : X86Mnemonic::addps;
            break;
        case 0x59:
            if (f3) { mnemonic = X86Mnemonic::mulss; memory_width = 32; }
            else if (f2) { mnemonic = X86Mnemonic::mulsd; memory_width = 64; }
            else mnemonic = p66 ? X86Mnemonic::mulpd : X86Mnemonic::mulps;
            break;
        case 0x5C:
            if (f3) { mnemonic = X86Mnemonic::subss; memory_width = 32; }
            else if (f2) { mnemonic = X86Mnemonic::subsd; memory_width = 64; }
            else mnemonic = p66 ? X86Mnemonic::subpd : X86Mnemonic::subps;
            break;
        case 0x5D:
            if (f3) { mnemonic = X86Mnemonic::minss; memory_width = 32; }
            else if (f2) { mnemonic = X86Mnemonic::minsd; memory_width = 64; }
            else mnemonic = p66 ? X86Mnemonic::minpd : X86Mnemonic::minps;
            break;
        case 0x5E:
            if (f3) { mnemonic = X86Mnemonic::divss; memory_width = 32; }
            else if (f2) { mnemonic = X86Mnemonic::divsd; memory_width = 64; }
            else mnemonic = p66 ? X86Mnemonic::divpd : X86Mnemonic::divps;
            break;
        case 0x5F:
            if (f3) { mnemonic = X86Mnemonic::maxss; memory_width = 32; }
            else if (f2) { mnemonic = X86Mnemonic::maxsd; memory_width = 64; }
            else mnemonic = p66 ? X86Mnemonic::maxpd : X86Mnemonic::maxps;
            break;
        default:
            break;
        }
        if (mnemonic == X86Mnemonic::invalid) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported mandatory-prefix form of SSE arithmetic."
            );
        }
        return decode_vector_binary(
            mnemonic, 128, memory_width, RegisterClass::xmm, true
        );
    }

    [[nodiscard]]
    static std::optional<X86Mnemonic> packed_integer_mnemonic(
        std::uint8_t opcode) noexcept
    {
        switch (opcode) {
        case 0x60: return X86Mnemonic::unpcklbw;
        case 0x61: return X86Mnemonic::unpcklwd;
        case 0x62: return X86Mnemonic::punpckldq;
        case 0x63: return X86Mnemonic::packsswb;
        case 0x64: return X86Mnemonic::pcmpgtb;
        case 0x65: return X86Mnemonic::pcmpgtw;
        case 0x66: return X86Mnemonic::pcmpgtd;
        case 0x67: return X86Mnemonic::packuswb;
        case 0x68: return X86Mnemonic::unpckhbw;
        case 0x69: return X86Mnemonic::unpckhwd;
        case 0x6A: return X86Mnemonic::unpckhdq;
        case 0x6B: return X86Mnemonic::packssdw;
        case 0x74: return X86Mnemonic::pcmpeqb;
        case 0x75: return X86Mnemonic::pcmpeqw;
        case 0x76: return X86Mnemonic::pcmpeqd;
        case 0xD1: return X86Mnemonic::psrlw;
        case 0xD2: return X86Mnemonic::psrld;
        case 0xD3: return X86Mnemonic::psrlq;
        case 0xD4: return X86Mnemonic::paddq;
        case 0xD5: return X86Mnemonic::pmullw;
        case 0xD8: return X86Mnemonic::psubusb;
        case 0xD9: return X86Mnemonic::psubusw;
        case 0xDA: return X86Mnemonic::pminub;
        case 0xDB: return X86Mnemonic::pand;
        case 0xDF: return X86Mnemonic::pandn;
        case 0xDC: return X86Mnemonic::paddusb;
        case 0xDD: return X86Mnemonic::paddusw;
        case 0xDE: return X86Mnemonic::pmaxub;
        case 0xE0: return X86Mnemonic::pavgb;
        case 0xE1: return X86Mnemonic::psraw;
        case 0xE2: return X86Mnemonic::psrad;
        case 0xE3: return X86Mnemonic::pavgw;
        case 0xE4: return X86Mnemonic::pmulhuw;
        case 0xE5: return X86Mnemonic::pmulhw;
        case 0xE8: return X86Mnemonic::psubsb;
        case 0xE9: return X86Mnemonic::psubsw;
        case 0xEA: return X86Mnemonic::pminsw;
        case 0xEB: return X86Mnemonic::por;
        case 0xEC: return X86Mnemonic::paddsb;
        case 0xED: return X86Mnemonic::paddsw;
        case 0xEE: return X86Mnemonic::pmaxsw;
        case 0xEF: return X86Mnemonic::pxor;
        case 0xF1: return X86Mnemonic::psllw;
        case 0xF2: return X86Mnemonic::pslld;
        case 0xF3: return X86Mnemonic::psllq;
        case 0xF4: return X86Mnemonic::pmuludq;
        case 0xF5: return X86Mnemonic::pmaddwd;
        case 0xF6: return X86Mnemonic::psadbw;
        case 0xF8: return X86Mnemonic::psubb;
        case 0xF9: return X86Mnemonic::psubw;
        case 0xFA: return X86Mnemonic::psubd;
        case 0xFB: return X86Mnemonic::psubq;
        case 0xFC: return X86Mnemonic::paddb;
        case 0xFD: return X86Mnemonic::paddw;
        case 0xFE: return X86Mnemonic::paddd;
        default: return std::nullopt;
        }
    }

    [[nodiscard]]
    Result<void> decode_packed_shift(std::uint8_t opcode)
    {
        if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported prefix for packed shift."
            );
        }
        const bool xmm = encoding_.prefixes.operand_size_override;
        const unsigned width = xmm ? 128U : 64U;
        const RegisterClass cls = xmm ? RegisterClass::xmm : RegisterClass::mmx;
        auto modrm = parse_modrm(width, width, cls, cls);
        if (!modrm) return std::unexpected(modrm.error());
        if (modrm->rm_operand.kind != X86OperandKind::register_operand) {
            return make_error<void>(
                ErrorCode::malformed_binary,
                "Packed immediate shifts require a vector-register destination."
            );
        }
        X86Mnemonic mnemonic = X86Mnemonic::invalid;
        switch (opcode) {
        case 0x71:
            if (modrm->group == 2) mnemonic = X86Mnemonic::psrlw;
            else if (modrm->group == 4) mnemonic = X86Mnemonic::psraw;
            else if (modrm->group == 6) mnemonic = X86Mnemonic::psllw;
            break;
        case 0x72:
            if (modrm->group == 2) mnemonic = X86Mnemonic::psrld;
            else if (modrm->group == 4) mnemonic = X86Mnemonic::psrad;
            else if (modrm->group == 6) mnemonic = X86Mnemonic::pslld;
            break;
        case 0x73:
            if (modrm->group == 2) mnemonic = X86Mnemonic::psrlq;
            else if (modrm->group == 3 && xmm) mnemonic = X86Mnemonic::psrldq;
            else if (modrm->group == 6) mnemonic = X86Mnemonic::psllq;
            else if (modrm->group == 7 && xmm) mnemonic = X86Mnemonic::pslldq;
            break;
        default: break;
        }
        if (mnemonic == X86Mnemonic::invalid) {
            return make_error<void>(
                ErrorCode::malformed_binary,
                "Reserved packed immediate-shift opcode extension."
            );
        }
        auto immediate = read_u8();
        if (!immediate) return std::unexpected(immediate.error());
        instruction_.mnemonic = mnemonic;
        set_operands(
            modrm->rm_operand,
            make_immediate_operand(*immediate, 8, 8, false)
        );
        return {};
    }

    [[nodiscard]]
    Result<void> decode_0f38_opcode(std::uint8_t opcode)
    {
        if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported mandatory prefix for the 0F38 MMX/SSE map."
            );
        }
        X86Mnemonic mnemonic = X86Mnemonic::invalid;
        switch (opcode) {
        case 0x00: mnemonic = X86Mnemonic::pshufb; break;
        case 0x01: mnemonic = X86Mnemonic::phaddw; break;
        case 0x02: mnemonic = X86Mnemonic::phaddd; break;
        case 0x03: mnemonic = X86Mnemonic::phaddsw; break;
        case 0x04: mnemonic = X86Mnemonic::pmaddubsw; break;
        case 0x05: mnemonic = X86Mnemonic::phsubw; break;
        case 0x06: mnemonic = X86Mnemonic::phsubd; break;
        case 0x07: mnemonic = X86Mnemonic::phsubsw; break;
        case 0x08: mnemonic = X86Mnemonic::psignb; break;
        case 0x09: mnemonic = X86Mnemonic::psignw; break;
        case 0x0A: mnemonic = X86Mnemonic::psignd; break;
        case 0x0B: mnemonic = X86Mnemonic::pmulhrsw; break;
        case 0x1C: mnemonic = X86Mnemonic::pabsb; break;
        case 0x1D: mnemonic = X86Mnemonic::pabsw; break;
        case 0x1E: mnemonic = X86Mnemonic::pabsd; break;
        default:
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported 0F38 opcode in the M6 SSSE3 subset."
            );
        }
        return decode_mmx_xmm_binary(mnemonic);
    }

    [[nodiscard]]
    Result<void> decode_0f3a_opcode(std::uint8_t opcode)
    {
        if (opcode != 0x0F || encoding_.prefixes.repeat ||
            encoding_.prefixes.repeat_not_equal) {
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported 0F3A opcode in the M6 legacy-SIMD subset."
            );
        }
        const bool xmm = encoding_.prefixes.operand_size_override;
        const unsigned width = xmm ? 128U : 64U;
        const RegisterClass cls = xmm ? RegisterClass::xmm : RegisterClass::mmx;
        auto modrm = parse_modrm(width, width, cls, cls);
        if (!modrm) return std::unexpected(modrm.error());
        auto immediate = read_u8();
        if (!immediate) return std::unexpected(immediate.error());
        instruction_.mnemonic = X86Mnemonic::palignr;
        set_operands(
            modrm->reg_operand,
            modrm->rm_operand,
            make_immediate_operand(*immediate, 8, 8, false)
        );
        return {};
    }

    [[nodiscard]]
    Result<void> decode_sse_immediate_compare()
    {
        const bool p66 = encoding_.prefixes.operand_size_override;
        const bool f3 = encoding_.prefixes.repeat;
        const bool f2 = encoding_.prefixes.repeat_not_equal;
        if ((f3 && f2) || (p66 && (f3 || f2))) {
            return make_error<void>(ErrorCode::unsupported_format,
                "Conflicting mandatory prefix for CMP SIMD instruction.");
        }
        const auto mnemonic = p66 ? X86Mnemonic::cmppd
            : f3 ? X86Mnemonic::cmpss
            : f2 ? X86Mnemonic::cmpsd_scalar
                 : X86Mnemonic::cmpps;
        const unsigned mem_width = f3 ? 32U : f2 ? 64U : 128U;
        auto modrm = parse_modrm(128, mem_width, RegisterClass::xmm, RegisterClass::xmm);
        if (!modrm) return std::unexpected(modrm.error());
        auto immediate = read_u8();
        if (!immediate) return std::unexpected(immediate.error());
        instruction_.mnemonic = mnemonic;
        set_operands(modrm->reg_operand, modrm->rm_operand,
            make_immediate_operand(*immediate, 8, 8, false));
        return {};
    }

    // 0F opcode map

    [[nodiscard]]
    Result<void> decode_extended_opcode()
    {
        auto opcode_result = read_u8();

        if (!opcode_result) {
            return std::unexpected(opcode_result.error());
        }

        const std::uint8_t opcode = *opcode_result;

        if (opcode == 0x38 || opcode == 0x3A) {

            encoding_.opcode_map =
                opcode == 0x38
                    ? X86OpcodeMap::map_0f38
                    : X86OpcodeMap::map_0f3a;

            auto third_opcode = read_u8();

            if (!third_opcode) {
                return std::unexpected(third_opcode.error());
            }

            encoding_.opcode = *third_opcode;
            return opcode == 0x38
                ? decode_0f38_opcode(*third_opcode)
                : decode_0f3a_opcode(*third_opcode);
        }

        encoding_.opcode_map = X86OpcodeMap::map_0f;
        encoding_.opcode = opcode;

        if ((opcode >= 0x51 && opcode <= 0x59) ||
            (opcode >= 0x5C && opcode <= 0x5F)) {
            return decode_sse_arithmetic(opcode);
        }

        if (const auto mnemonic = packed_integer_mnemonic(opcode)) {
            return decode_mmx_xmm_binary(*mnemonic);
        }

        if (opcode == 0x71 || opcode == 0x72 || opcode == 0x73) {
            return decode_packed_shift(opcode);
        }

        // CMOVcc: 0F 40-4F /r.
        if (opcode >= 0x40 && opcode <= 0x4F) {
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for CMOVcc."
                );
            }

            const unsigned width = operand_size();
            auto modrm_result = parse_modrm(width, width);

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            instruction_.mnemonic =
                conditional_move_mnemonic(opcode & 0x0F);

            set_operands(
                modrm_result->reg_operand,
                modrm_result->rm_operand
            );

            return {};
        }

        switch (opcode) {

        case 0x00:
            return decode_system_group_00();
        case 0x01:
            return decode_system_group_01();

        case 0x06: instruction_.mnemonic = X86Mnemonic::clts; return {};
        case 0x08: instruction_.mnemonic = X86Mnemonic::invd; return {};
        case 0x09: instruction_.mnemonic = X86Mnemonic::wbinvd; return {};
        case 0x30: instruction_.mnemonic = X86Mnemonic::wrmsr; return {};
        case 0x31: instruction_.mnemonic = X86Mnemonic::rdtsc; return {};
        case 0x32: instruction_.mnemonic = X86Mnemonic::rdmsr; return {};
        case 0x33: instruction_.mnemonic = X86Mnemonic::rdpmc; return {};
        case 0x34: instruction_.mnemonic = X86Mnemonic::sysenter; return {};
        case 0x35: instruction_.mnemonic = X86Mnemonic::sysexit; return {};
        case 0xAA: instruction_.mnemonic = X86Mnemonic::rsm; return {};

        // MOV r64, CR/DR and MOV CR/DR, r64. These instructions require
        // register-direct ModRM addressing and are privileged as applicable.
        case 0x20: case 0x21: case 0x22: case 0x23:
            return decode_control_debug_move(opcode);

        // MOVUPS/MOVUPD/MOVSD load and store forms.
        case 0x10:
        case 0x11: {
            if ((encoding_.prefixes.repeat && encoding_.prefixes.repeat_not_equal) ||
                ((encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal) &&
                 encoding_.prefixes.operand_size_override)) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for 0F 10/11."
                );
            }

            const bool scalar_single = encoding_.prefixes.repeat;
            const bool scalar_double = encoding_.prefixes.repeat_not_equal;
            const bool packed_double = encoding_.prefixes.operand_size_override;

            const X86Mnemonic mnemonic =
                scalar_single ? X86Mnemonic::movss
                : scalar_double ? X86Mnemonic::movsd
                : packed_double ? X86Mnemonic::movupd
                                : X86Mnemonic::movups;

            const unsigned memory_width = scalar_single ? 32U
                : scalar_double ? 64U : 128U;

            return decode_vector_binary(
                mnemonic,
                128,
                memory_width,
                RegisterClass::xmm,
                opcode == 0x10
            );
        }

        // CVTPI2PS/PD (MMX source) and CVTSI2SS/SD (GPR source).
        case 0x2A: {
            if (encoding_.prefixes.repeat && encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Conflicting mandatory prefixes for 0F 2A.");
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal) {
                if (encoding_.prefixes.operand_size_override)
                    return make_error<void>(ErrorCode::unsupported_format,
                        "Conflicting mandatory prefixes for scalar conversion.");
                const unsigned source_width = rex_w() ? 64U : 32U;
                auto modrm = parse_modrm(128, source_width,
                    RegisterClass::xmm, RegisterClass::general);
                if (!modrm) return std::unexpected(modrm.error());
                instruction_.mnemonic = encoding_.prefixes.repeat
                    ? X86Mnemonic::cvtsi2ss : X86Mnemonic::cvtsi2sd;
                set_operands(modrm->reg_operand, modrm->rm_operand);
                return {};
            }
            auto modrm = parse_modrm(128, 64,
                RegisterClass::xmm, RegisterClass::mmx);
            if (!modrm) return std::unexpected(modrm.error());
            instruction_.mnemonic = encoding_.prefixes.operand_size_override
                ? X86Mnemonic::cvtpi2pd : X86Mnemonic::cvtpi2ps;
            set_operands(modrm->reg_operand, modrm->rm_operand);
            return {};
        }

        // Packed MMX conversions and scalar CVTT/CVT to integer.
        case 0x2C:
        case 0x2D: {
            if (!encoding_.prefixes.repeat && !encoding_.prefixes.repeat_not_equal) {
                const bool pd = encoding_.prefixes.operand_size_override;
                const unsigned source_width = pd ? 128U : 64U;
                auto modrm = parse_modrm(64, source_width,
                    RegisterClass::mmx, RegisterClass::xmm);
                if (!modrm) return std::unexpected(modrm.error());
                if (modrm->rm_operand.kind == X86OperandKind::register_operand)
                    modrm->rm_operand.size_bits = 128;
                instruction_.mnemonic = opcode == 0x2C
                    ? (pd ? X86Mnemonic::cvttpd2pi : X86Mnemonic::cvttps2pi)
                    : (pd ? X86Mnemonic::cvtpd2pi : X86Mnemonic::cvtps2pi);
                set_operands(modrm->reg_operand, modrm->rm_operand);
                return {};
            }
            if (encoding_.prefixes.operand_size_override ||
                (encoding_.prefixes.repeat == encoding_.prefixes.repeat_not_equal)) {
                return make_error<void>(ErrorCode::unsupported_format,
                    "Scalar conversion requires exactly F3 (single) or F2 (double).");
            }
            const bool single = encoding_.prefixes.repeat;
            const unsigned destination_width = rex_w() ? 64U : 32U;
            const unsigned source_width = single ? 32U : 64U;
            auto modrm = parse_modrm(destination_width, source_width,
                RegisterClass::general, RegisterClass::xmm);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind == X86OperandKind::register_operand)
                modrm->rm_operand.size_bits = 128;
            if (opcode == 0x2C)
                instruction_.mnemonic = single ? X86Mnemonic::cvttss2si : X86Mnemonic::cvttsd2si;
            else
                instruction_.mnemonic = single ? X86Mnemonic::cvtss2si : X86Mnemonic::cvtsd2si;
            set_operands(modrm->reg_operand, modrm->rm_operand);
            return {};
        }

        // Scalar double-precision arithmetic: F2 0F 59/5C/5E.
        case 0x59:
        case 0x5C:
        case 0x5E: {
            if (encoding_.prefixes.repeat ||
                !encoding_.prefixes.repeat_not_equal ||
                encoding_.prefixes.operand_size_override) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Scalar double arithmetic requires the F2 prefix."
                );
            }

            const X86Mnemonic mnemonic =
                opcode == 0x59 ? X86Mnemonic::mulsd
                : opcode == 0x5C ? X86Mnemonic::subsd
                                  : X86Mnemonic::divsd;

            return decode_vector_binary(
                mnemonic,
                128,
                64,
                RegisterClass::xmm,
                true
            );
        }

        // COMISS/UCOMISS and their 64-bit scalar COMISD/UCOMISD forms.
        case 0x2E:
        case 0x2F: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for COMISS/UCOMISS.");
            const bool is_double = encoding_.prefixes.operand_size_override;
            const unsigned source_width = is_double ? 64U : 32U;
            auto modrm = parse_modrm(128, source_width,
                RegisterClass::xmm, RegisterClass::xmm);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind == X86OperandKind::register_operand)
                modrm->rm_operand.size_bits = 128;
            instruction_.mnemonic = opcode == 0x2E
                ? (is_double ? X86Mnemonic::ucomisd : X86Mnemonic::ucomiss)
                : (is_double ? X86Mnemonic::comisd : X86Mnemonic::comiss);
            set_operands(modrm->reg_operand, modrm->rm_operand);
            return {};
        }

        // MOVMSKPS/MOVMSKPD extract the sign bits of packed lanes.
        case 0x50: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for MOVMSKPS/MOVMSKPD.");
            auto modrm = parse_modrm(32, 128, RegisterClass::general, RegisterClass::xmm);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind != X86OperandKind::register_operand)
                return make_error<void>(ErrorCode::malformed_binary,
                    "MOVMSKPS/MOVMSKPD requires an XMM register source.");
            instruction_.mnemonic = encoding_.prefixes.operand_size_override
                ? X86Mnemonic::movmskpd : X86Mnemonic::movmskps;
            set_operands(modrm->reg_operand, modrm->rm_operand);
            return {};
        }

        // Non-temporal aligned stores: MOVNTPS/MOVNTPD.
        case 0x2B: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for MOVNTPS/MOVNTPD.");
            auto modrm = parse_modrm(128, 128, RegisterClass::xmm, RegisterClass::xmm);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind != X86OperandKind::memory_operand)
                return make_error<void>(ErrorCode::malformed_binary,
                    "MOVNTPS/MOVNTPD requires a memory destination.");
            instruction_.mnemonic = encoding_.prefixes.operand_size_override
                ? X86Mnemonic::movntpd : X86Mnemonic::movntps;
            set_operands(modrm->rm_operand, modrm->reg_operand);
            return {};
        }

        // MOVLPS/MOVLPD/MOVHPS/MOVHPD and register-only MOVHLPS/MOVLHPS.
        case 0x12: case 0x13: case 0x16: case 0x17: {
            if (opcode == 0x12 && encoding_.prefixes.repeat_not_equal &&
                !encoding_.prefixes.repeat && !encoding_.prefixes.operand_size_override)
                return decode_vector_binary(X86Mnemonic::movddup, 128, 64, RegisterClass::xmm, true);
            if (opcode == 0x12 && encoding_.prefixes.repeat &&
                !encoding_.prefixes.repeat_not_equal && !encoding_.prefixes.operand_size_override)
                return decode_vector_binary(X86Mnemonic::movsldup, 128, 128, RegisterClass::xmm, true);
            if (opcode == 0x16 && encoding_.prefixes.repeat &&
                !encoding_.prefixes.repeat_not_equal && !encoding_.prefixes.operand_size_override)
                return decode_vector_binary(X86Mnemonic::movshdup, 128, 128, RegisterClass::xmm, true);
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for partial XMM move.");
            const bool p66 = encoding_.prefixes.operand_size_override;
            const bool load = opcode == 0x12 || opcode == 0x16;
            const bool high = opcode == 0x16 || opcode == 0x17;
            auto modrm = parse_modrm(128, 64, RegisterClass::xmm, RegisterClass::xmm);
            if (!modrm) return std::unexpected(modrm.error());
            if (load && modrm->rm_operand.kind == X86OperandKind::register_operand) {
                if (p66 || high != (opcode == 0x16))
                    return make_error<void>(ErrorCode::malformed_binary,
                        "Reserved register form of partial XMM move.");
                modrm->rm_operand.size_bits = 128;
                instruction_.mnemonic = high ? X86Mnemonic::movlhps : X86Mnemonic::movhlps;
            } else {
                if (modrm->rm_operand.kind != X86OperandKind::memory_operand)
                    return make_error<void>(ErrorCode::malformed_binary,
                        "Partial XMM store requires memory destination.");
                instruction_.mnemonic = p66
                    ? (high ? X86Mnemonic::movhpd : X86Mnemonic::movlpd)
                    : (high ? X86Mnemonic::movhps : X86Mnemonic::movlps);
            }
            if (load) set_operands(modrm->reg_operand, modrm->rm_operand);
            else set_operands(modrm->rm_operand, modrm->reg_operand);
            return {};
        }

        // UNPCKLPS/HPS and UNPCKLPD/HPD.
        case 0x14: case 0x15: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for UNPCK instruction.");
            const bool high = opcode == 0x15;
            const bool pd = encoding_.prefixes.operand_size_override;
            const X86Mnemonic mnemonic = high
                ? (pd ? X86Mnemonic::unpckhpd : X86Mnemonic::unpckhps)
                : (pd ? X86Mnemonic::unpcklpd : X86Mnemonic::unpcklps);
            return decode_vector_binary(mnemonic, 128, 128, RegisterClass::xmm, true);
        }

        // CVTPS2PD/CVTPD2PS and scalar width conversions.
        case 0x5A: {
            if ((encoding_.prefixes.repeat && encoding_.prefixes.repeat_not_equal) ||
                (encoding_.prefixes.repeat && encoding_.prefixes.operand_size_override) ||
                (encoding_.prefixes.repeat_not_equal && encoding_.prefixes.operand_size_override))
                return make_error<void>(ErrorCode::unsupported_format,
                    "Conflicting mandatory prefix for conversion.");
            X86Mnemonic mnemonic;
            unsigned memory_width;
            if (encoding_.prefixes.repeat) { mnemonic = X86Mnemonic::cvtss2sd; memory_width = 32; }
            else if (encoding_.prefixes.repeat_not_equal) { mnemonic = X86Mnemonic::cvtsd2ss; memory_width = 64; }
            else if (encoding_.prefixes.operand_size_override) { mnemonic = X86Mnemonic::cvtpd2ps; memory_width = 128; }
            else { mnemonic = X86Mnemonic::cvtps2pd; memory_width = 64; }
            auto modrm = parse_modrm(128, memory_width, RegisterClass::xmm, RegisterClass::xmm);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind == X86OperandKind::register_operand)
                modrm->rm_operand.size_bits = 128;
            instruction_.mnemonic = mnemonic;
            set_operands(modrm->reg_operand, modrm->rm_operand);
            return {};
        }

        // CVTDQ2PS, CVTPS2DQ and CVTTPS2DQ.
        case 0x5B: {
            if (encoding_.prefixes.repeat_not_equal ||
                (encoding_.prefixes.repeat && encoding_.prefixes.operand_size_override))
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for 0F 5B.");
            X86Mnemonic mnemonic;
            if (encoding_.prefixes.repeat) mnemonic = X86Mnemonic::cvttps2dq;
            else if (encoding_.prefixes.operand_size_override) mnemonic = X86Mnemonic::cvtps2dq;
            else mnemonic = X86Mnemonic::cvtdq2ps;
            return decode_vector_binary(mnemonic, 128, 128, RegisterClass::xmm, true);
        }

        // CMPPS/CMPPD/CMPSS/CMPSD immediate predicates.
        case 0xC2:
            return decode_sse_immediate_compare();

        // SHUFPS/SHUFPD immediate lane selection.
        case 0xC6: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for SHUFPS/SHUFPD.");
            auto modrm = parse_modrm(128, 128, RegisterClass::xmm, RegisterClass::xmm);
            if (!modrm) return std::unexpected(modrm.error());
            auto immediate = read_u8();
            if (!immediate) return std::unexpected(immediate.error());
            instruction_.mnemonic = encoding_.prefixes.operand_size_override
                ? X86Mnemonic::shufpd : X86Mnemonic::shufps;
            set_operands(modrm->reg_operand, modrm->rm_operand,
                make_immediate_operand(*immediate, 8, 8, false));
            return {};
        }

        // Horizontal add/subtract (SSE3), selected by F2/66.
        case 0x7C: case 0x7D: {
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal == encoding_.prefixes.operand_size_override)
                return make_error<void>(ErrorCode::unsupported_format,
                    "HADD/HSUB requires exactly F2 (packed single) or 66 (packed double).");
            const bool high = opcode == 0x7D;
            const bool pd = encoding_.prefixes.operand_size_override;
            const X86Mnemonic mnemonic = high
                ? (pd ? X86Mnemonic::hsubpd : X86Mnemonic::hsubps)
                : (pd ? X86Mnemonic::haddpd : X86Mnemonic::haddps);
            return decode_vector_binary(mnemonic, 128, 128, RegisterClass::xmm, true);
        }

        // EMMS exits MMX state.
        case 0x77:
            if (encoding_.prefixes.operand_size_override || encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported prefix for EMMS.");
            instruction_.mnemonic = X86Mnemonic::emms;
            return {};

        // MOVAPD/MOVAPS aligned packed single/double moves.
        case 0x28:
        case 0x29: {
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for 0F 28/29."
                );
            }

            const X86Mnemonic mnemonic =
                encoding_.prefixes.operand_size_override
                    ? X86Mnemonic::movapd
                    : X86Mnemonic::movaps;

            return decode_vector_binary(
                mnemonic,
                128,
                128,
                RegisterClass::xmm,
                opcode == 0x28
            );
        }

        // MOVDQA, MOVDQU, and the MMX MOVQ load/store forms.
        case 0x6F:
        case 0x7F: {
            if (encoding_.prefixes.repeat_not_equal ||
                (encoding_.prefixes.operand_size_override && encoding_.prefixes.repeat)) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for 0F 6F/7F."
                );
            }

            const bool xmm_encoding =
                encoding_.prefixes.operand_size_override || encoding_.prefixes.repeat;

            const bool unaligned_xmm = encoding_.prefixes.repeat;
            const X86Mnemonic mnemonic =
                !xmm_encoding ? X86Mnemonic::movq
                : unaligned_xmm ? X86Mnemonic::movdqu
                                : X86Mnemonic::movdqa;

            const unsigned width = xmm_encoding ? 128 : 64;
            const RegisterClass register_class =
                xmm_encoding ? RegisterClass::xmm : RegisterClass::mmx;

            return decode_vector_binary(
                mnemonic,
                width,
                width,
                register_class,
                opcode == 0x6F
            );
        }

        // Packed integer binary operations. Without 66 these are MMX;
        // with 66 they operate on XMM registers.
        case 0x62: // PUNPCKLDQ
        case 0x64: // PCMPGTB
        case 0x76: // PCMPEQD
        case 0xEB: // POR
        case 0xEF: { // PXOR
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for packed integer operation."
                );
            }

            const bool xmm_encoding = encoding_.prefixes.operand_size_override;
            const unsigned width = xmm_encoding ? 128 : 64;
            const RegisterClass register_class =
                xmm_encoding ? RegisterClass::xmm : RegisterClass::mmx;

            const X86Mnemonic mnemonic =
                opcode == 0x62 ? X86Mnemonic::punpckldq
                : opcode == 0x64 ? X86Mnemonic::pcmpgtb
                : opcode == 0x76 ? X86Mnemonic::pcmpeqd
                : opcode == 0xEB ? X86Mnemonic::por
                                 : X86Mnemonic::pxor;

            return decode_vector_binary(
                mnemonic,
                width,
                width,
                register_class,
                true
            );
        }

        // PUNPCKLQDQ is an XMM/SSE2 instruction (66 0F 6C /r).
        case 0x6C:
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal ||
                !encoding_.prefixes.operand_size_override) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "PUNPCKLQDQ requires the 66 prefix."
                );
            }
            return decode_vector_binary(
                X86Mnemonic::punpcklqdq,
                128,
                128,
                RegisterClass::xmm,
                true
            );

        // PSLLD xmm/m128, imm8 (or MMX mm/m64, imm8), /6.
        case 0x72: {
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for packed shift."
                );
            }

            const bool xmm_encoding = encoding_.prefixes.operand_size_override;
            const unsigned width = xmm_encoding ? 128 : 64;
            const RegisterClass register_class =
                xmm_encoding ? RegisterClass::xmm : RegisterClass::mmx;

            auto modrm_result = parse_modrm(
                width,
                width,
                register_class,
                register_class
            );

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            if (modrm_result->group != 6) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported 0F 72 packed-shift extension."
                );
            }

            // The immediate PSLLD form encodes its destination in ModRM.r/m
            // as an MMX or XMM register. A memory destination is not valid.
            if ((modrm_result->raw >> 6U) != 3U) {
                return make_error<void>(
                    ErrorCode::malformed_binary,
                    "Immediate PSLLD requires a register destination."
                );
            }

            auto immediate = read_u8();
            if (!immediate) {
                return std::unexpected(immediate.error());
            }

            instruction_.mnemonic = X86Mnemonic::pslld;
            set_operands(
                modrm_result->rm_operand,
                make_immediate_operand(*immediate, 8, 8, false)
            );
            return {};
        }

        // BSF/BSR and their F3-prefixed TZCNT/LZCNT encodings.
        case 0xBC:
        case 0xBD: {
            if (encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "F2 is not a supported prefix for BSF/BSR."
                );
            }
            const bool f3 = encoding_.prefixes.repeat;
            instruction_.mnemonic = opcode == 0xBC
                ? (f3 ? X86Mnemonic::tzcnt : X86Mnemonic::bsf)
                : (f3 ? X86Mnemonic::lzcnt : X86Mnemonic::bsr);
            return decode_modrm_binary(
                instruction_.mnemonic,
                operand_size(),
                true
            );
        }

        // POPCNT requires the F3 mandatory prefix.
        case 0xB8:
            if (!encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "POPCNT requires the F3 mandatory prefix."
                );
            }
            return decode_modrm_binary(
                X86Mnemonic::popcnt,
                operand_size(),
                true
            );



        // CMPXCHG r/m8, r8 and r/m, reg.
        // 0F B0 /r uses byte operands; 0F B1 /r uses operand-size operands.
        // LOCK is valid only with a memory destination.
        case 0xB0:
        case 0xB1: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for CMPXCHG."
                );
            }

            const unsigned width =
                opcode == 0xB0 ? 8U : operand_size();

            auto modrm_result = parse_modrm(width, width);

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            instruction_.mnemonic = X86Mnemonic::cmpxchg;

            set_operands(
                modrm_result->rm_operand,
                modrm_result->reg_operand
            );

            return {};
        }

        // XADD r/m8, r8 and XADD r/m, reg.
        // LOCK is permitted only when the destination is memory.
        case 0xC0:
        case 0xC1: {
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for XADD."
                );
            }

            const unsigned width =
                opcode == 0xC0 ? 8U : operand_size();

            auto modrm_result = parse_modrm(width, width);

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            instruction_.mnemonic = X86Mnemonic::xadd;

            set_operands(
                modrm_result->rm_operand,
                modrm_result->reg_operand
            );

            return {};
        }

        // Register-indexed bit test and modification operations.
        case 0xA3: case 0xAB: case 0xB3: case 0xBB:
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for bit-test instruction."
                );
            }
            return decode_bit_register(opcode);

        // Immediate-indexed BT/BTS/BTR/BTC.
        case 0xBA:
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for immediate bit instruction."
                );
            }
            return decode_bit_immediate();

        // SHLD/SHRD with immediate count or CL.
        case 0xA4: case 0xA5: case 0xAC: case 0xAD:
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for SHLD/SHRD."
                );
            }
            return decode_double_shift(opcode);

        // BSWAP r32/r64.
        case 0xC8: case 0xC9: case 0xCA: case 0xCB:
        case 0xCC: case 0xCD: case 0xCE: case 0xCF: {
            const unsigned width = rex_w() ? 64U : 32U;
            const unsigned register_code =
                (opcode & 7U) + (rex_b() ? 8U : 0U);
            instruction_.mnemonic = X86Mnemonic::bswap;
            set_operand(make_register_operand(register_code, width));
            return {};
        }

        // CMPXCHG8B and CMPXCHG16B are encoded as 0F C7 /1 (memory only).
        case 0xC7: {
            auto modrm_result = parse_modrm(128, 128);
            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }
            if (modrm_result->group != 1 ||
                modrm_result->rm_operand.kind != X86OperandKind::memory_operand) {
                return make_error<void>(
                    ErrorCode::malformed_binary,
                    "0F C7 /1 CMPXCHG8B/16B requires a memory operand."
                );
            }
            const bool sixteen_byte = rex_w();
            instruction_.mnemonic = sixteen_byte
                ? X86Mnemonic::cmpxchg16b : X86Mnemonic::cmpxchg8b;
            modrm_result->rm_operand.size_bits =
                static_cast<std::uint16_t>(sixteen_byte ? 128 : 64);
            set_operand(modrm_result->rm_operand);
            return {};
        }

        case 0x05:
            instruction_.mnemonic = X86Mnemonic::syscall;
            return {};

        // CPUID: processor identification and feature information.
        case 0xA2:
            instruction_.mnemonic = X86Mnemonic::cpuid;
            return {};

        case 0x0B:
            instruction_.mnemonic = X86Mnemonic::ud2;
            return {};

        // ENDBR32 and ENDBR64.
        case 0x1E: {
            if (!encoding_.prefixes.repeat) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported 0F 1E instruction without F3 prefix."
                );
            }

            auto modrm_result = read_u8();

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            if (*modrm_result == 0xFA) {
                instruction_.mnemonic = X86Mnemonic::endbr64;
                return {};
            }

            if (*modrm_result == 0xFB) {
                instruction_.mnemonic = X86Mnemonic::endbr32;
                return {};
            }

            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported 0F 1E encoding."
            );
        }

        // Multi-byte NOP.
        case 0x1F: {
            auto modrm_result =
                parse_modrm(operand_size(), operand_size());

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            if (modrm_result->group != 0) {
                return make_error<void>(
                    ErrorCode::malformed_binary,
                    "Invalid multi-byte NOP opcode extension."
                );
            }

            instruction_.mnemonic = X86Mnemonic::nop;
            set_operand(modrm_result->rm_operand);

            return {};
        }

        // Packed shuffle immediate: MMX PSHUFW, XMM PSHUFD/PSHUFHW/PSHUFLW.
        case 0x70: {
            if (encoding_.prefixes.operand_size_override &&
                (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal))
                return make_error<void>(ErrorCode::unsupported_format,
                    "Conflicting mandatory prefixes for packed shuffle.");
            X86Mnemonic mnemonic;
            unsigned width;
            RegisterClass cls;
            if (encoding_.prefixes.repeat_not_equal) {
                mnemonic = X86Mnemonic::pshuflw; width = 128; cls = RegisterClass::xmm;
            } else if (encoding_.prefixes.repeat) {
                mnemonic = X86Mnemonic::pshufhw; width = 128; cls = RegisterClass::xmm;
            } else if (encoding_.prefixes.operand_size_override) {
                mnemonic = X86Mnemonic::pshufd; width = 128; cls = RegisterClass::xmm;
            } else {
                mnemonic = X86Mnemonic::pshufw; width = 64; cls = RegisterClass::mmx;
            }
            auto modrm = parse_modrm(width, width, cls, cls);
            if (!modrm) return std::unexpected(modrm.error());
            auto immediate = read_u8();
            if (!immediate) return std::unexpected(immediate.error());
            instruction_.mnemonic = mnemonic;
            set_operands(modrm->reg_operand, modrm->rm_operand,
                make_immediate_operand(*immediate, 8, 8, false));
            return {};
        }

        // 66 0F 6D PUNPCKHQDQ.
        case 0x6D:
            if (!encoding_.prefixes.operand_size_override || encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "PUNPCKHQDQ requires the 66 prefix.");
            return decode_vector_binary(X86Mnemonic::unpckhqdq, 128, 128,
                RegisterClass::xmm, true);

        // MOVD/MOVQ r/m32 or r/m64 -> MMX/XMM.
        case 0x6E: {
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for 0F 6E."
                );
            }

            const bool xmm_encoding =
                encoding_.prefixes.operand_size_override;

            const unsigned width = rex_w() ? 64 : 32;

            const RegisterClass destination_class =
                xmm_encoding
                    ? RegisterClass::xmm
                    : RegisterClass::mmx;

            const unsigned destination_width =
                xmm_encoding ? 128 : 64;

            auto modrm_result = parse_modrm(
                destination_width,
                width,
                destination_class,
                RegisterClass::general
            );

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            instruction_.mnemonic =
                width == 64
                    ? X86Mnemonic::movq
                    : X86Mnemonic::movd;

            set_operands(
                modrm_result->reg_operand,
                modrm_result->rm_operand
            );

            return {};
        }

        // Near conditional branches.
        case 0x80: case 0x81: case 0x82: case 0x83:
        case 0x84: case 0x85: case 0x86: case 0x87:
        case 0x88: case 0x89: case 0x8A: case 0x8B:
        case 0x8C: case 0x8D: case 0x8E: case 0x8F:
            return decode_relative_branch(
                condition_mnemonic(opcode & 0x0F),
                32
            );

        // SETcc r/m8.
        case 0x90: case 0x91: case 0x92: case 0x93:
        case 0x94: case 0x95: case 0x96: case 0x97:
        case 0x98: case 0x99: case 0x9A: case 0x9B:
        case 0x9C: case 0x9D: case 0x9E: case 0x9F: {
            auto modrm_result = parse_modrm(8, 8);

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            // SETcc uses the /0 opcode extension.
            if (modrm_result->group != 0) {
                return make_error<void>(
                    ErrorCode::malformed_binary,
                    "Invalid SETcc opcode extension."
                );
            }

            instruction_.mnemonic =
                setcc_mnemonic(opcode & 0x0F);

            set_operand(modrm_result->rm_operand);

            return {};
        }

        // IMUL reg, r/m.
        case 0xAF: {
            const unsigned width = operand_size();

            auto modrm_result =
                parse_modrm(width, width);

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            instruction_.mnemonic = X86Mnemonic::imul;

            set_operands(
                modrm_result->reg_operand,
                modrm_result->rm_operand
            );

            return {};
        }

        // MOVZX / MOVSX.
        case 0xB6:
        case 0xB7:
        case 0xBE:
        case 0xBF: {
            const unsigned destination_width = operand_size();

            const unsigned source_width =
                (opcode == 0xB6 || opcode == 0xBE)
                    ? 8 : 16;

            auto modrm_result =
                parse_modrm(
                    destination_width,
                    source_width
                );

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            instruction_.mnemonic =
                (opcode == 0xB6 || opcode == 0xB7)
                    ? X86Mnemonic::movzx
                    : X86Mnemonic::movsx;

            set_operands(
                modrm_result->reg_operand,
                modrm_result->rm_operand
            );

            return {};
        }

        // MOVNTI r/m32/r/m64, r32/r64: non-temporal integer store.
        case 0xC3: {
            if (encoding_.prefixes.operand_size_override ||
                encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported prefix for MOVNTI.");
            const unsigned width = rex_w() ? 64U : 32U;
            auto modrm = parse_modrm(width, width,
                RegisterClass::general, RegisterClass::general);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind != X86OperandKind::memory_operand)
                return make_error<void>(ErrorCode::malformed_binary,
                    "MOVNTI requires a memory destination.");
            instruction_.mnemonic = X86Mnemonic::movnti;
            set_operands(modrm->rm_operand, modrm->reg_operand);
            return {};
        }

        // PINSRW / PEXTRW lane transfers.
        case 0xC4: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported prefix for PINSRW.");
            const bool xmm = encoding_.prefixes.operand_size_override;
            const unsigned width = xmm ? 128U : 64U;
            const RegisterClass cls = xmm ? RegisterClass::xmm : RegisterClass::mmx;
            auto modrm = parse_modrm(width, 16, cls, RegisterClass::general);
            if (!modrm) return std::unexpected(modrm.error());
            auto immediate = read_u8();
            if (!immediate) return std::unexpected(immediate.error());
            instruction_.mnemonic = X86Mnemonic::pinsrw;
            set_operands(modrm->reg_operand, modrm->rm_operand,
                make_immediate_operand(*immediate, 8, 8, false));
            return {};
        }
        case 0xC5: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported prefix for PEXTRW.");
            const bool xmm = encoding_.prefixes.operand_size_override;
            const unsigned width = xmm ? 128U : 64U;
            const RegisterClass cls = xmm ? RegisterClass::xmm : RegisterClass::mmx;
            auto modrm = parse_modrm(width, 32, cls, RegisterClass::general);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind != X86OperandKind::register_operand)
                return make_error<void>(ErrorCode::malformed_binary,
                    "PEXTRW requires a GPR register destination.");
            auto immediate = read_u8();
            if (!immediate) return std::unexpected(immediate.error());
            instruction_.mnemonic = X86Mnemonic::pextrw;
            set_operands(modrm->rm_operand, modrm->reg_operand,
                make_immediate_operand(*immediate, 8, 8, false));
            return {};
        }

        // ADDSUBPS/ADDSUBPD (SSE3): F2 selects PS; 66 selects PD.
        case 0xD0: {
            if (encoding_.prefixes.repeat ||
                encoding_.prefixes.repeat_not_equal == encoding_.prefixes.operand_size_override)
                return make_error<void>(ErrorCode::unsupported_format,
                    "ADDSUBPS requires F2; ADDSUBPD requires 66.");
            const auto mnemonic = encoding_.prefixes.operand_size_override
                ? X86Mnemonic::addsubpd : X86Mnemonic::addsubps;
            return decode_vector_binary(mnemonic, 128, 128, RegisterClass::xmm, true);
        }

        // MOVQ / MOVDQ2Q / MOVQ2DQ direction variants.
        case 0xD6: {
            if (encoding_.prefixes.operand_size_override &&
                !encoding_.prefixes.repeat && !encoding_.prefixes.repeat_not_equal) {
                auto modrm = parse_modrm(128, 64, RegisterClass::xmm, RegisterClass::xmm);
                if (!modrm) return std::unexpected(modrm.error());
                set_operands(modrm->rm_operand, modrm->reg_operand);
                instruction_.mnemonic = X86Mnemonic::movq;
                return {};
            }
            if (encoding_.prefixes.repeat_not_equal && !encoding_.prefixes.repeat &&
                !encoding_.prefixes.operand_size_override) {
                auto modrm = parse_modrm(64, 128, RegisterClass::mmx, RegisterClass::xmm);
                if (!modrm) return std::unexpected(modrm.error());
                if (modrm->rm_operand.kind != X86OperandKind::register_operand)
                    return make_error<void>(ErrorCode::malformed_binary,
                        "MOVDQ2Q requires an XMM register source.");
                instruction_.mnemonic = X86Mnemonic::movdq2q;
                set_operands(modrm->reg_operand, modrm->rm_operand);
                return {};
            }
            if (encoding_.prefixes.repeat && !encoding_.prefixes.repeat_not_equal &&
                !encoding_.prefixes.operand_size_override) {
                auto modrm = parse_modrm(128, 64, RegisterClass::xmm, RegisterClass::mmx);
                if (!modrm) return std::unexpected(modrm.error());
                if (modrm->rm_operand.kind != X86OperandKind::register_operand)
                    return make_error<void>(ErrorCode::malformed_binary,
                        "MOVQ2DQ requires an MMX register source.");
                instruction_.mnemonic = X86Mnemonic::movq2dq;
                set_operands(modrm->reg_operand, modrm->rm_operand);
                return {};
            }
            return make_error<void>(ErrorCode::unsupported_format,
                "Unsupported prefix for 0F D6.");
        }

        // CVTTPD2DQ/CVTPD2DQ/CVTDQ2PD (SSE2).
        case 0xE6: {
            X86Mnemonic mnemonic;
            unsigned memory_width;
            if (encoding_.prefixes.repeat_not_equal &&
                !encoding_.prefixes.repeat && !encoding_.prefixes.operand_size_override) {
                mnemonic = X86Mnemonic::cvtpd2dq; memory_width = 128;
            } else if (encoding_.prefixes.operand_size_override &&
                !encoding_.prefixes.repeat && !encoding_.prefixes.repeat_not_equal) {
                mnemonic = X86Mnemonic::cvttpd2dq; memory_width = 128;
            } else if (encoding_.prefixes.repeat && !encoding_.prefixes.operand_size_override &&
                !encoding_.prefixes.repeat_not_equal) {
                mnemonic = X86Mnemonic::cvtdq2pd; memory_width = 64;
            } else {
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported prefix for 0F E6.");
            }
            auto modrm = parse_modrm(128, memory_width, RegisterClass::xmm, RegisterClass::xmm);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind == X86OperandKind::register_operand)
                modrm->rm_operand.size_bits = 128;
            instruction_.mnemonic = mnemonic;
            set_operands(modrm->reg_operand, modrm->rm_operand);
            return {};
        }

        // MOVNTQ/MOVNTDQ: memory destination only.
        case 0xE7: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported prefix for MOVNTQ/MOVNTDQ.");
            const bool xmm = encoding_.prefixes.operand_size_override;
            const unsigned width = xmm ? 128U : 64U;
            const RegisterClass cls = xmm ? RegisterClass::xmm : RegisterClass::mmx;
            auto modrm = parse_modrm(width, width, cls, cls);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind != X86OperandKind::memory_operand)
                return make_error<void>(ErrorCode::malformed_binary,
                    "MOVNTQ/MOVNTDQ requires a memory destination.");
            instruction_.mnemonic = xmm ? X86Mnemonic::movntdq : X86Mnemonic::movntq;
            set_operands(modrm->rm_operand, modrm->reg_operand);
            return {};
        }

        // LDDQU (SSE3).
        case 0xF0:
            if (!encoding_.prefixes.repeat_not_equal || encoding_.prefixes.repeat ||
                encoding_.prefixes.operand_size_override)
                return make_error<void>(ErrorCode::unsupported_format,
                    "LDDQU requires F2 without 66/F3.");
            return decode_vector_binary(X86Mnemonic::lddqu, 128, 128,
                RegisterClass::xmm, true);

        // MASKMOVQ/MASKMOVDQU: implicit destination memory is RDI-based.
        case 0xF7: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported prefix for MASKMOV.");
            const bool xmm = encoding_.prefixes.operand_size_override;
            const unsigned width = xmm ? 128U : 64U;
            const RegisterClass cls = xmm ? RegisterClass::xmm : RegisterClass::mmx;
            auto modrm = parse_modrm(width, width, cls, cls);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind != X86OperandKind::register_operand)
                return make_error<void>(ErrorCode::malformed_binary,
                    "MASKMOV requires register-direct ModRM addressing.");
            instruction_.mnemonic = xmm ? X86Mnemonic::maskmovdqu : X86Mnemonic::maskmovq;
            set_operands(modrm->reg_operand, modrm->rm_operand);
            return {};
        }

        // MOVQ/MOVD forms using opcode 0F 7E.
        case 0x7E: {
            if (encoding_.prefixes.repeat_not_equal ||
                (encoding_.prefixes.repeat && encoding_.prefixes.operand_size_override)) {
                return make_error<void>(
                    ErrorCode::unsupported_format,
                    "Unsupported prefix for 0F 7E."
                );
            }

            // No prefix: MOVD r/m32, mm.
            if (!encoding_.prefixes.repeat && !encoding_.prefixes.operand_size_override) {
                auto mmx_modrm = parse_modrm(64, 32,
                    RegisterClass::mmx, RegisterClass::general);
                if (!mmx_modrm) return std::unexpected(mmx_modrm.error());
                instruction_.mnemonic = X86Mnemonic::movd;
                set_operands(mmx_modrm->rm_operand, mmx_modrm->reg_operand);
                return {};
            }

            // F3 0F 7E: MOVQ xmm, xmm/m64.
            if (encoding_.prefixes.repeat) {
                return decode_vector_binary(
                    X86Mnemonic::movq,
                    128,
                    64,
                    RegisterClass::xmm,
                    true
                );
            }

            // 66 0F 7E: MOVD r/m32, xmm.
            // 66 REX.W 0F 7E: MOVQ r/m64, xmm.
            const unsigned width = rex_w() ? 64 : 32;

            auto modrm_result = parse_modrm(
                128,
                width,
                RegisterClass::xmm,
                RegisterClass::general
            );

            if (!modrm_result) {
                return std::unexpected(modrm_result.error());
            }

            instruction_.mnemonic =
                width == 64
                    ? X86Mnemonic::movq
                    : X86Mnemonic::movd;

            set_operands(
                modrm_result->rm_operand,
                modrm_result->reg_operand
            );

            return {};
        }

        // PMOVMSKB r32, mm/xmm.
        case 0xD7: {
            if (encoding_.prefixes.repeat || encoding_.prefixes.repeat_not_equal)
                return make_error<void>(ErrorCode::unsupported_format,
                    "Unsupported mandatory prefix for PMOVMSKB.");
            const bool xmm = encoding_.prefixes.operand_size_override;
            const unsigned width = xmm ? 128U : 64U;
            const RegisterClass cls = xmm ? RegisterClass::xmm : RegisterClass::mmx;
            auto modrm = parse_modrm(32, width, RegisterClass::general, cls);
            if (!modrm) return std::unexpected(modrm.error());
            if (modrm->rm_operand.kind != X86OperandKind::register_operand)
                return make_error<void>(ErrorCode::malformed_binary,
                    "PMOVMSKB requires a vector register source.");
            instruction_.mnemonic = X86Mnemonic::pmovmskb;
            set_operands(modrm->reg_operand, modrm->rm_operand);
            return {};
        }

        default:
            return make_error<void>(
                ErrorCode::unsupported_format,
                "Unsupported x86-64 0F opcode."
            );
        }
    }

    std::span<const std::byte> code_;
    ByteReader reader_;

    std::uint64_t address_;

    X86EncodingState encoding_{};
    X86Instruction instruction_{};
};

} // namespace

// Public register-name conversion

std::string_view x86_register_name(
    X86Register reg,
    std::uint8_t size_bits,
    bool high_byte) noexcept
{
    constexpr std::string_view gpr8[] = {
        "al", "cl", "dl", "bl",
        "spl", "bpl", "sil", "dil",
        "r8b", "r9b", "r10b", "r11b",
        "r12b", "r13b", "r14b", "r15b"
    };

    constexpr std::string_view gpr16[] = {
        "ax", "cx", "dx", "bx",
        "sp", "bp", "si", "di",
        "r8w", "r9w", "r10w", "r11w",
        "r12w", "r13w", "r14w", "r15w"
    };

    constexpr std::string_view gpr32[] = {
        "eax", "ecx", "edx", "ebx",
        "esp", "ebp", "esi", "edi",
        "r8d", "r9d", "r10d", "r11d",
        "r12d", "r13d", "r14d", "r15d"
    };

    constexpr std::string_view gpr64[] = {
        "rax", "rcx", "rdx", "rbx",
        "rsp", "rbp", "rsi", "rdi",
        "r8", "r9", "r10", "r11",
        "r12", "r13", "r14", "r15"
    };

    constexpr std::string_view high8[] = {
        "ah", "ch", "dh", "bh"
    };

    constexpr std::string_view control[] = {
        "cr0", "cr1", "cr2", "cr3",
        "cr4", "cr5", "cr6", "cr7",
        "cr8", "cr9", "cr10", "cr11",
        "cr12", "cr13", "cr14", "cr15"
    };

    constexpr std::string_view debug[] = {
        "dr0", "dr1", "dr2", "dr3",
        "dr4", "dr5", "dr6", "dr7",
        "dr8", "dr9", "dr10", "dr11",
        "dr12", "dr13", "dr14", "dr15"
    };

    constexpr std::string_view bounds[] = {
        "bnd0", "bnd1", "bnd2", "bnd3"
    };

    constexpr std::string_view tiles[] = {
        "tmm0", "tmm1", "tmm2", "tmm3",
        "tmm4", "tmm5", "tmm6", "tmm7"
    };

    const auto id = static_cast<std::uint16_t>(reg);

    if (reg == X86Register::none) {
        return "none";
    }

    if (id <= 15) {
        if (high_byte &&
            size_bits == 8 &&
            id >= 4 &&
            id <= 7) {

            return high8[id - 4];
        }

        switch (size_bits) {
        case 8: return gpr8[id];
        case 16: return gpr16[id];
        case 32: return gpr32[id];
        case 64: return gpr64[id];
        default: return "unknown";
        }
    }

    if (id == 16) {
        switch (size_bits) {
        case 16: return "ip";
        case 32: return "eip";
        case 64: return "rip";
        default: return "rip";
        }
    }

    if (id >= 17 && id <= 48) {
        static constexpr std::string_view names[] = {
            "xmm0", "xmm1", "xmm2", "xmm3",
            "xmm4", "xmm5", "xmm6", "xmm7",
            "xmm8", "xmm9", "xmm10", "xmm11",
            "xmm12", "xmm13", "xmm14", "xmm15",
            "xmm16", "xmm17", "xmm18", "xmm19",
            "xmm20", "xmm21", "xmm22", "xmm23",
            "xmm24", "xmm25", "xmm26", "xmm27",
            "xmm28", "xmm29", "xmm30", "xmm31"
        };

        return names[id - 17];
    }

    if (id >= 49 && id <= 80) {
        static constexpr std::string_view names[] = {
            "ymm0", "ymm1", "ymm2", "ymm3",
            "ymm4", "ymm5", "ymm6", "ymm7",
            "ymm8", "ymm9", "ymm10", "ymm11",
            "ymm12", "ymm13", "ymm14", "ymm15",
            "ymm16", "ymm17", "ymm18", "ymm19",
            "ymm20", "ymm21", "ymm22", "ymm23",
            "ymm24", "ymm25", "ymm26", "ymm27",
            "ymm28", "ymm29", "ymm30", "ymm31"
        };

        return names[id - 49];
    }

    if (id >= 81 && id <= 112) {
        static constexpr std::string_view names[] = {
            "zmm0", "zmm1", "zmm2", "zmm3",
            "zmm4", "zmm5", "zmm6", "zmm7",
            "zmm8", "zmm9", "zmm10", "zmm11",
            "zmm12", "zmm13", "zmm14", "zmm15",
            "zmm16", "zmm17", "zmm18", "zmm19",
            "zmm20", "zmm21", "zmm22", "zmm23",
            "zmm24", "zmm25", "zmm26", "zmm27",
            "zmm28", "zmm29", "zmm30", "zmm31"
        };

        return names[id - 81];
    }

    if (id >= 113 && id <= 120) {
        static constexpr std::string_view names[] = {
            "mm0", "mm1", "mm2", "mm3",
            "mm4", "mm5", "mm6", "mm7"
        };

        return names[id - 113];
    }

    if (id >= 121 && id <= 128) {
        static constexpr std::string_view names[] = {
            "st0", "st1", "st2", "st3",
            "st4", "st5", "st6", "st7"
        };

        return names[id - 121];
    }

    if (id >= 129 && id <= 136) {
        static constexpr std::string_view names[] = {
            "k0", "k1", "k2", "k3",
            "k4", "k5", "k6", "k7"
        };

        return names[id - 129];
    }

    if (id >= 137 && id <= 152) {
        return control[id - 137];
    }

    if (id >= 153 && id <= 168) {
        return debug[id - 153];
    }

    if (id >= 169 && id <= 172) {
        return bounds[id - 169];
    }

    if (id >= 173 && id <= 180) {
        return tiles[id - 173];
    }

    return "unknown";
}

// Public mnemonic-name conversion

std::string_view x86_mnemonic_name(
    X86Mnemonic mnemonic) noexcept
{
    switch (mnemonic) {
    case X86Mnemonic::emms: return "emms";
    case X86Mnemonic::movhlps: return "movhlps";
    case X86Mnemonic::movmskpd: return "movmskpd";
    case X86Mnemonic::addss: return "addss";
    case X86Mnemonic::mulss: return "mulss";
    case X86Mnemonic::subss: return "subss";
    case X86Mnemonic::addsd: return "addsd";
    case X86Mnemonic::cmpunordps: return "cmpunordps";
    case X86Mnemonic::cmpordps: return "cmpordps";
    case X86Mnemonic::cvtss2si: return "cvtss2si";
    case X86Mnemonic::cvtsd2si: return "cvtsd2si";
    case X86Mnemonic::cvttss2si: return "cvttss2si";
    case X86Mnemonic::cvtsi2ss: return "cvtsi2ss";
    case X86Mnemonic::cvtps2pi: return "cvtps2pi";
    case X86Mnemonic::cvttps2pi: return "cvttps2pi";
    case X86Mnemonic::cvtpi2ps: return "cvtpi2ps";
    case X86Mnemonic::cvtpi2pd: return "cvtpi2pd";
    case X86Mnemonic::cvtpd2dq: return "cvtpd2dq";
    case X86Mnemonic::cvttpd2dq: return "cvttpd2dq";
    case X86Mnemonic::cvtpd2pi: return "cvtpd2pi";
    case X86Mnemonic::cvttpd2pi: return "cvttpd2pi";
    case X86Mnemonic::movq2dq: return "movq2dq";
    case X86Mnemonic::movdq2q: return "movdq2q";
    case X86Mnemonic::maskmovq: return "maskmovq";
    case X86Mnemonic::maskmovdqu: return "maskmovdqu";
    case X86Mnemonic::psllw: return "psllw";
    case X86Mnemonic::psrlw: return "psrlw";
    case X86Mnemonic::movss: return "movss";
    case X86Mnemonic::movlps: return "movlps";
    case X86Mnemonic::movlpd: return "movlpd";
    case X86Mnemonic::movhpd: return "movhpd";
    case X86Mnemonic::movntq: return "movntq";
    case X86Mnemonic::movntdq: return "movntdq";
    case X86Mnemonic::movntps: return "movntps";
    case X86Mnemonic::movntpd: return "movntpd";
    case X86Mnemonic::movmskps: return "movmskps";
    case X86Mnemonic::unpcklps: return "unpcklps";
    case X86Mnemonic::unpckhps: return "unpckhps";
    case X86Mnemonic::unpcklpd: return "unpcklpd";
    case X86Mnemonic::unpckhpd: return "unpckhpd";
    case X86Mnemonic::sqrtps: return "sqrtps";
    case X86Mnemonic::sqrtpd: return "sqrtpd";
    case X86Mnemonic::sqrtss: return "sqrtss";
    case X86Mnemonic::sqrtsd: return "sqrtsd";
    case X86Mnemonic::rsqrtps: return "rsqrtps";
    case X86Mnemonic::rsqrtss: return "rsqrtss";
    case X86Mnemonic::rcpps: return "rcpps";
    case X86Mnemonic::rcpss: return "rcpss";
    case X86Mnemonic::andps: return "andps";
    case X86Mnemonic::andpd: return "andpd";
    case X86Mnemonic::andnps: return "andnps";
    case X86Mnemonic::andnpd: return "andnpd";
    case X86Mnemonic::orps: return "orps";
    case X86Mnemonic::orpd: return "orpd";
    case X86Mnemonic::xorps: return "xorps";
    case X86Mnemonic::xorpd: return "xorpd";
    case X86Mnemonic::addps: return "addps";
    case X86Mnemonic::addpd: return "addpd";
    case X86Mnemonic::mulps: return "mulps";
    case X86Mnemonic::mulpd: return "mulpd";
    case X86Mnemonic::subps: return "subps";
    case X86Mnemonic::subpd: return "subpd";
    case X86Mnemonic::divps: return "divps";
    case X86Mnemonic::divpd: return "divpd";
    case X86Mnemonic::divss: return "divss";
    case X86Mnemonic::minps: return "minps";
    case X86Mnemonic::minpd: return "minpd";
    case X86Mnemonic::minss: return "minss";
    case X86Mnemonic::minsd: return "minsd";
    case X86Mnemonic::maxps: return "maxps";
    case X86Mnemonic::maxpd: return "maxpd";
    case X86Mnemonic::maxss: return "maxss";
    case X86Mnemonic::maxsd: return "maxsd";
    case X86Mnemonic::cmpps: return "cmpps";
    case X86Mnemonic::cmppd: return "cmppd";
    case X86Mnemonic::cmpss: return "cmpss";
    case X86Mnemonic::cmpsd_scalar: return "cmpsd";
    case X86Mnemonic::pmaddubsw: return "pmaddubsw";
    case X86Mnemonic::unpcklbw: return "unpcklbw";
    case X86Mnemonic::unpcklwd: return "unpcklwd";
    case X86Mnemonic::unpckldq: return "unpckldq";
    case X86Mnemonic::packsswb: return "packsswb";
    case X86Mnemonic::packuswb: return "packuswb";
    case X86Mnemonic::pcmpgtw: return "pcmpgtw";
    case X86Mnemonic::pcmpgtd: return "pcmpgtd";
    case X86Mnemonic::pcmpeqb: return "pcmpeqb";
    case X86Mnemonic::pcmpeqw: return "pcmpeqw";
    case X86Mnemonic::packssdw: return "packssdw";
    case X86Mnemonic::unpckhbw: return "unpckhbw";
    case X86Mnemonic::unpckhwd: return "unpckhwd";
    case X86Mnemonic::unpckhdq: return "unpckhdq";
    case X86Mnemonic::unpckhqdq: return "unpckhqdq";
    case X86Mnemonic::psrld: return "psrld";
    case X86Mnemonic::psrlq: return "psrlq";
    case X86Mnemonic::psraw: return "psraw";
    case X86Mnemonic::psrad: return "psrad";
    case X86Mnemonic::psllq: return "psllq";
    case X86Mnemonic::pmullw: return "pmullw";
    case X86Mnemonic::pmulhw: return "pmulhw";
    case X86Mnemonic::pmulhuw: return "pmulhuw";
    case X86Mnemonic::pmuludq: return "pmuludq";
    case X86Mnemonic::pmaddwd: return "pmaddwd";
    case X86Mnemonic::psadbw: return "psadbw";
    case X86Mnemonic::paddb: return "paddb";
    case X86Mnemonic::paddw: return "paddw";
    case X86Mnemonic::paddd: return "paddd";
    case X86Mnemonic::paddq: return "paddq";
    case X86Mnemonic::psubb: return "psubb";
    case X86Mnemonic::psubw: return "psubw";
    case X86Mnemonic::psubd: return "psubd";
    case X86Mnemonic::psubq: return "psubq";
    case X86Mnemonic::pavgb: return "pavgb";
    case X86Mnemonic::pavgw: return "pavgw";
    case X86Mnemonic::pmaxsw: return "pmaxsw";
    case X86Mnemonic::pmaxub: return "pmaxub";
    case X86Mnemonic::pminsw: return "pminsw";
    case X86Mnemonic::pminub: return "pminub";
    case X86Mnemonic::pshufw: return "pshufw";
    case X86Mnemonic::pshufd: return "pshufd";
    case X86Mnemonic::pshufhw: return "pshufhw";
    case X86Mnemonic::pshuflw: return "pshuflw";
    case X86Mnemonic::pinsrw: return "pinsrw";
    case X86Mnemonic::pextrw: return "pextrw";
    case X86Mnemonic::shufps: return "shufps";
    case X86Mnemonic::shufpd: return "shufpd";
    case X86Mnemonic::haddps: return "haddps";
    case X86Mnemonic::haddpd: return "haddpd";
    case X86Mnemonic::hsubps: return "hsubps";
    case X86Mnemonic::hsubpd: return "hsubpd";
    case X86Mnemonic::addsubps: return "addsubps";
    case X86Mnemonic::addsubpd: return "addsubpd";
    case X86Mnemonic::movddup: return "movddup";
    case X86Mnemonic::movsldup: return "movsldup";
    case X86Mnemonic::movshdup: return "movshdup";
    case X86Mnemonic::pshufb: return "pshufb";
    case X86Mnemonic::phaddw: return "phaddw";
    case X86Mnemonic::phaddd: return "phaddd";
    case X86Mnemonic::phaddsw: return "phaddsw";
    case X86Mnemonic::phsubw: return "phsubw";
    case X86Mnemonic::phsubd: return "phsubd";
    case X86Mnemonic::phsubsw: return "phsubsw";
    case X86Mnemonic::psignb: return "psignb";
    case X86Mnemonic::psignw: return "psignw";
    case X86Mnemonic::psignd: return "psignd";
    case X86Mnemonic::pmulhrsw: return "pmulhrsw";
    case X86Mnemonic::pabsb: return "pabsb";
    case X86Mnemonic::pabsw: return "pabsw";
    case X86Mnemonic::pabsd: return "pabsd";
    case X86Mnemonic::palignr: return "palignr";
    case X86Mnemonic::lddqu: return "lddqu";
    case X86Mnemonic::movnti: return "movnti";
    case X86Mnemonic::cvtps2pd: return "cvtps2pd";
    case X86Mnemonic::cvtpd2ps: return "cvtpd2ps";
    case X86Mnemonic::cvtss2sd: return "cvtss2sd";
    case X86Mnemonic::cvtsd2ss: return "cvtsd2ss";
    case X86Mnemonic::cvtdq2ps: return "cvtdq2ps";
    case X86Mnemonic::cvtdq2pd: return "cvtdq2pd";
    case X86Mnemonic::cvtps2dq: return "cvtps2dq";
    case X86Mnemonic::cvttps2dq: return "cvttps2dq";
    case X86Mnemonic::comiss: return "comiss";
    case X86Mnemonic::comisd: return "comisd";
    case X86Mnemonic::ucomiss: return "ucomiss";
    case X86Mnemonic::ucomisd: return "ucomisd";
    case X86Mnemonic::psubusb: return "psubusb";
    case X86Mnemonic::psubusw: return "psubusw";
    case X86Mnemonic::pand: return "pand";
    case X86Mnemonic::pandn: return "pandn";
    case X86Mnemonic::paddusb: return "paddusb";
    case X86Mnemonic::paddusw: return "paddusw";
    case X86Mnemonic::psubsb: return "psubsb";
    case X86Mnemonic::psubsw: return "psubsw";
    case X86Mnemonic::paddsb: return "paddsb";
    case X86Mnemonic::paddsw: return "paddsw";
    case X86Mnemonic::psrldq: return "psrldq";
    case X86Mnemonic::pslldq: return "pslldq";
    case X86Mnemonic::mov: return "mov";
    case X86Mnemonic::movzx: return "movzx";
    case X86Mnemonic::movsx: return "movsx";
    case X86Mnemonic::movsxd: return "movsxd";
    case X86Mnemonic::movsb: return "movsb";
    case X86Mnemonic::movd: return "movd";
    case X86Mnemonic::movq: return "movq";
    case X86Mnemonic::movaps: return "movaps";
    case X86Mnemonic::movapd: return "movapd";
    case X86Mnemonic::movdqa: return "movdqa";
    case X86Mnemonic::movdqu: return "movdqu";
    case X86Mnemonic::movups: return "movups";
    case X86Mnemonic::movupd: return "movupd";
    case X86Mnemonic::movsd: return "movsd";
    case X86Mnemonic::movhps: return "movhps";
    case X86Mnemonic::movlhps: return "movlhps";
    case X86Mnemonic::lea: return "lea";
    case X86Mnemonic::xchg: return "xchg";
    case X86Mnemonic::xadd: return "xadd";
    case X86Mnemonic::rol: return "rol";
    case X86Mnemonic::ror: return "ror";
    case X86Mnemonic::rcl: return "rcl";
    case X86Mnemonic::rcr: return "rcr";
    case X86Mnemonic::bts: return "bts";
    case X86Mnemonic::btr: return "btr";
    case X86Mnemonic::btc: return "btc";
    case X86Mnemonic::shld: return "shld";
    case X86Mnemonic::shrd: return "shrd";
    case X86Mnemonic::bswap: return "bswap";
    case X86Mnemonic::popcnt: return "popcnt";
    case X86Mnemonic::lzcnt: return "lzcnt";
    case X86Mnemonic::tzcnt: return "tzcnt";
    case X86Mnemonic::cmpxchg8b: return "cmpxchg8b";
    case X86Mnemonic::cmpxchg16b: return "cmpxchg16b";

    case X86Mnemonic::add: return "add";
    case X86Mnemonic::adc: return "adc";
    case X86Mnemonic::sub: return "sub";
    case X86Mnemonic::sbb: return "sbb";
    case X86Mnemonic::inc: return "inc";
    case X86Mnemonic::dec: return "dec";
    case X86Mnemonic::neg: return "neg";
    case X86Mnemonic::mul: return "mul";
    case X86Mnemonic::imul: return "imul";
    case X86Mnemonic::div: return "div";
    case X86Mnemonic::idiv: return "idiv";
    case X86Mnemonic::shl: return "shl";
    case X86Mnemonic::shr: return "shr";
    case X86Mnemonic::sar: return "sar";
    case X86Mnemonic::cvtsi2sd: return "cvtsi2sd";
    case X86Mnemonic::cvttsd2si: return "cvttsd2si";
    case X86Mnemonic::divsd: return "divsd";
    case X86Mnemonic::mulsd: return "mulsd";
    case X86Mnemonic::subsd: return "subsd";
    case X86Mnemonic::pcmpeqd: return "pcmpeqd";
    case X86Mnemonic::pcmpgtb: return "pcmpgtb";
    case X86Mnemonic::pslld: return "pslld";
    case X86Mnemonic::punpckldq: return "punpckldq";
    case X86Mnemonic::punpcklqdq: return "punpcklqdq";
    case X86Mnemonic::pxor: return "pxor";
    case X86Mnemonic::por: return "por";
    case X86Mnemonic::pmovmskb: return "pmovmskb";

    case X86Mnemonic::bit_and: return "and";
    case X86Mnemonic::bit_or: return "or";
    case X86Mnemonic::bit_xor: return "xor";
    case X86Mnemonic::bit_not: return "not";
    case X86Mnemonic::cmp: return "cmp";
    case X86Mnemonic::cmpxchg: return "cmpxchg";
    case X86Mnemonic::test: return "test";
    case X86Mnemonic::bt: return "bt";
    case X86Mnemonic::bsf: return "bsf";
    case X86Mnemonic::bsr: return "bsr";

    case X86Mnemonic::call: return "call";
    case X86Mnemonic::cmovo: return "cmovo";
    case X86Mnemonic::cmovno: return "cmovno";
    case X86Mnemonic::cmovb: return "cmovb";
    case X86Mnemonic::cmovae: return "cmovae";
    case X86Mnemonic::cmove: return "cmove";
    case X86Mnemonic::cmovne: return "cmovne";
    case X86Mnemonic::cmovbe: return "cmovbe";
    case X86Mnemonic::cmova: return "cmova";
    case X86Mnemonic::cmovs: return "cmovs";
    case X86Mnemonic::cmovns: return "cmovns";
    case X86Mnemonic::cmovp: return "cmovp";
    case X86Mnemonic::cmovnp: return "cmovnp";
    case X86Mnemonic::cmovl: return "cmovl";
    case X86Mnemonic::cmovge: return "cmovge";
    case X86Mnemonic::cmovle: return "cmovle";
    case X86Mnemonic::cmovg: return "cmovg";
    case X86Mnemonic::jmp: return "jmp";
    case X86Mnemonic::jo: return "jo";
    case X86Mnemonic::jno: return "jno";
    case X86Mnemonic::jb: return "jb";
    case X86Mnemonic::jae: return "jae";
    case X86Mnemonic::je: return "je";
    case X86Mnemonic::jne: return "jne";
    case X86Mnemonic::jbe: return "jbe";
    case X86Mnemonic::ja: return "ja";
    case X86Mnemonic::js: return "js";
    case X86Mnemonic::jns: return "jns";
    case X86Mnemonic::jp: return "jp";
    case X86Mnemonic::jnp: return "jnp";
    case X86Mnemonic::jl: return "jl";
    case X86Mnemonic::jge: return "jge";
    case X86Mnemonic::jle: return "jle";
    case X86Mnemonic::jg: return "jg";

    case X86Mnemonic::seto: return "seto";
    case X86Mnemonic::setno: return "setno";
    case X86Mnemonic::setb: return "setb";
    case X86Mnemonic::setae: return "setae";
    case X86Mnemonic::sete: return "sete";
    case X86Mnemonic::setne: return "setne";
    case X86Mnemonic::setbe: return "setbe";
    case X86Mnemonic::seta: return "seta";
    case X86Mnemonic::sets: return "sets";
    case X86Mnemonic::setns: return "setns";
    case X86Mnemonic::setp: return "setp";
    case X86Mnemonic::setnp: return "setnp";
    case X86Mnemonic::setl: return "setl";
    case X86Mnemonic::setge: return "setge";
    case X86Mnemonic::setle: return "setle";
    case X86Mnemonic::setg: return "setg";

    case X86Mnemonic::push: return "push";
    case X86Mnemonic::pop: return "pop";
    case X86Mnemonic::pushfq: return "pushfq";
    case X86Mnemonic::popfq: return "popfq";
    case X86Mnemonic::pushf: return "pushf";
    case X86Mnemonic::popf: return "popf";
    case X86Mnemonic::leave: return "leave";

    case X86Mnemonic::nop: return "nop";
    case X86Mnemonic::pause: return "pause";
    case X86Mnemonic::ret: return "ret";
    case X86Mnemonic::int3: return "int3";
    case X86Mnemonic::hlt: return "hlt";
    case X86Mnemonic::syscall: return "syscall";
    case X86Mnemonic::cpuid: return "cpuid";
    case X86Mnemonic::ud2: return "ud2";
    case X86Mnemonic::endbr32: return "endbr32";
    case X86Mnemonic::endbr64: return "endbr64";

    case X86Mnemonic::cbw: return "cbw";
    case X86Mnemonic::cwde: return "cwde";
    case X86Mnemonic::cdqe: return "cdqe";
    case X86Mnemonic::cwd: return "cwd";
    case X86Mnemonic::cdq: return "cdq";
    case X86Mnemonic::cqo: return "cqo";

    case X86Mnemonic::movsw: return "movsw";
    case X86Mnemonic::movsd_string: return "movsd";
    case X86Mnemonic::movsq: return "movsq";
    case X86Mnemonic::cmpsb: return "cmpsb";
    case X86Mnemonic::cmpsw: return "cmpsw";
    case X86Mnemonic::cmpsd: return "cmpsd";
    case X86Mnemonic::cmpsq: return "cmpsq";
    case X86Mnemonic::stosb: return "stosb";
    case X86Mnemonic::stosw: return "stosw";
    case X86Mnemonic::stosd: return "stosd";
    case X86Mnemonic::stosq: return "stosq";
    case X86Mnemonic::lodsb: return "lodsb";
    case X86Mnemonic::lodsw: return "lodsw";
    case X86Mnemonic::lodsd: return "lodsd";
    case X86Mnemonic::lodsq: return "lodsq";
    case X86Mnemonic::scasb: return "scasb";
    case X86Mnemonic::scasw: return "scasw";
    case X86Mnemonic::scasd: return "scasd";
    case X86Mnemonic::scasq: return "scasq";
    case X86Mnemonic::insb: return "insb";
    case X86Mnemonic::insw: return "insw";
    case X86Mnemonic::insd: return "insd";
    case X86Mnemonic::outsb: return "outsb";
    case X86Mnemonic::outsw: return "outsw";
    case X86Mnemonic::outsd: return "outsd";

    case X86Mnemonic::loopne: return "loopne";
    case X86Mnemonic::loope: return "loope";
    case X86Mnemonic::loop: return "loop";
    case X86Mnemonic::jecxz: return "jecxz";
    case X86Mnemonic::jrcxz: return "jrcxz";
    case X86Mnemonic::in: return "in";
    case X86Mnemonic::out: return "out";
    case X86Mnemonic::lahf: return "lahf";
    case X86Mnemonic::sahf: return "sahf";
    case X86Mnemonic::cli: return "cli";
    case X86Mnemonic::sti: return "sti";
    case X86Mnemonic::clc: return "clc";
    case X86Mnemonic::stc: return "stc";
    case X86Mnemonic::cmc: return "cmc";
    case X86Mnemonic::cld: return "cld";
    case X86Mnemonic::std: return "std";
    case X86Mnemonic::int_imm: return "int";
    case X86Mnemonic::iretq: return "iretq";
    case X86Mnemonic::enter: return "enter";
    case X86Mnemonic::rdtsc: return "rdtsc";
    case X86Mnemonic::rdtscp: return "rdtscp";
    case X86Mnemonic::rdmsr: return "rdmsr";
    case X86Mnemonic::wrmsr: return "wrmsr";
    case X86Mnemonic::rdpmc: return "rdpmc";
    case X86Mnemonic::sysenter: return "sysenter";
    case X86Mnemonic::sysexit: return "sysexit";
    case X86Mnemonic::clts: return "clts";
    case X86Mnemonic::invd: return "invd";
    case X86Mnemonic::wbinvd: return "wbinvd";
    case X86Mnemonic::rsm: return "rsm";
    case X86Mnemonic::xgetbv: return "xgetbv";
    case X86Mnemonic::xsetbv: return "xsetbv";
    case X86Mnemonic::swapgs: return "swapgs";
    case X86Mnemonic::sldt: return "sldt";
    case X86Mnemonic::str: return "str";
    case X86Mnemonic::lldt: return "lldt";
    case X86Mnemonic::ltr: return "ltr";
    case X86Mnemonic::verr: return "verr";
    case X86Mnemonic::verw: return "verw";
    case X86Mnemonic::sgdt: return "sgdt";
    case X86Mnemonic::sidt: return "sidt";
    case X86Mnemonic::lgdt: return "lgdt";
    case X86Mnemonic::lidt: return "lidt";
    case X86Mnemonic::smsw: return "smsw";
    case X86Mnemonic::lmsw: return "lmsw";
    case X86Mnemonic::invlpg: return "invlpg";
    case X86Mnemonic::call_far: return "call";
    case X86Mnemonic::jmp_far: return "jmp";
    case X86Mnemonic::retf: return "retf";

    case X86Mnemonic::f2xm1: return "f2xm1";
    case X86Mnemonic::fabs: return "fabs";
    case X86Mnemonic::fadd: return "fadd";
    case X86Mnemonic::faddp: return "faddp";
    case X86Mnemonic::fbld: return "fbld";
    case X86Mnemonic::fbstp: return "fbstp";
    case X86Mnemonic::fchs: return "fchs";
    case X86Mnemonic::fcom: return "fcom";
    case X86Mnemonic::fcomp: return "fcomp";
    case X86Mnemonic::fcompp: return "fcompp";
    case X86Mnemonic::fcomi: return "fcomi";
    case X86Mnemonic::fcomip: return "fcomip";
    case X86Mnemonic::fcos: return "fcos";
    case X86Mnemonic::fcmovb: return "fcmovb";
    case X86Mnemonic::fcmovbe: return "fcmovbe";
    case X86Mnemonic::fcmove: return "fcmove";
    case X86Mnemonic::fcmovu: return "fcmovu";
    case X86Mnemonic::fcmovnb: return "fcmovnb";
    case X86Mnemonic::fcmovnbe: return "fcmovnbe";
    case X86Mnemonic::fcmovne: return "fcmovne";
    case X86Mnemonic::fcmovnu: return "fcmovnu";
    case X86Mnemonic::fdecstp: return "fdecstp";
    case X86Mnemonic::fdiv: return "fdiv";
    case X86Mnemonic::fdivp: return "fdivp";
    case X86Mnemonic::fdivr: return "fdivr";
    case X86Mnemonic::fdivrp: return "fdivrp";
    case X86Mnemonic::ffree: return "ffree";
    case X86Mnemonic::fiadd: return "fiadd";
    case X86Mnemonic::ficom: return "ficom";
    case X86Mnemonic::ficomp: return "ficomp";
    case X86Mnemonic::fidiv: return "fidiv";
    case X86Mnemonic::fidivr: return "fidivr";
    case X86Mnemonic::fild: return "fild";
    case X86Mnemonic::fimul: return "fimul";
    case X86Mnemonic::fist: return "fist";
    case X86Mnemonic::fistp: return "fistp";
    case X86Mnemonic::fisttp: return "fisttp";
    case X86Mnemonic::fisub: return "fisub";
    case X86Mnemonic::fisubr: return "fisubr";
    case X86Mnemonic::fld: return "fld";
    case X86Mnemonic::fld1: return "fld1";
    case X86Mnemonic::fldl2t: return "fldl2t";
    case X86Mnemonic::fldl2e: return "fldl2e";
    case X86Mnemonic::fldpi: return "fldpi";
    case X86Mnemonic::fldlg2: return "fldlg2";
    case X86Mnemonic::fldln2: return "fldln2";
    case X86Mnemonic::fldz: return "fldz";
    case X86Mnemonic::fldcw: return "fldcw";
    case X86Mnemonic::fldenv: return "fldenv";
    case X86Mnemonic::fmul: return "fmul";
    case X86Mnemonic::fmulp: return "fmulp";
    case X86Mnemonic::fnclex: return "fnclex";
    case X86Mnemonic::fninit: return "fninit";
    case X86Mnemonic::fnop: return "fnop";
    case X86Mnemonic::fnsave: return "fnsave";
    case X86Mnemonic::fnstcw: return "fnstcw";
    case X86Mnemonic::fnstenv: return "fnstenv";
    case X86Mnemonic::fnstsw: return "fnstsw";
    case X86Mnemonic::fpatan: return "fpatan";
    case X86Mnemonic::fprem: return "fprem";
    case X86Mnemonic::fprem1: return "fprem1";
    case X86Mnemonic::fptan: return "fptan";
    case X86Mnemonic::frndint: return "frndint";
    case X86Mnemonic::frstor: return "frstor";
    case X86Mnemonic::fscale: return "fscale";
    case X86Mnemonic::fsin: return "fsin";
    case X86Mnemonic::fsincos: return "fsincos";
    case X86Mnemonic::fsqrt: return "fsqrt";
    case X86Mnemonic::fst: return "fst";
    case X86Mnemonic::fstp: return "fstp";
    case X86Mnemonic::fsub: return "fsub";
    case X86Mnemonic::fsubp: return "fsubp";
    case X86Mnemonic::fsubr: return "fsubr";
    case X86Mnemonic::fsubrp: return "fsubrp";
    case X86Mnemonic::ftst: return "ftst";
    case X86Mnemonic::fucom: return "fucom";
    case X86Mnemonic::fucomp: return "fucomp";
    case X86Mnemonic::fucompp: return "fucompp";
    case X86Mnemonic::fucomi: return "fucomi";
    case X86Mnemonic::fucomip: return "fucomip";
    case X86Mnemonic::fxam: return "fxam";
    case X86Mnemonic::fxch: return "fxch";
    case X86Mnemonic::fxtract: return "fxtract";
    case X86Mnemonic::fyl2x: return "fyl2x";
    case X86Mnemonic::fyl2xp1: return "fyl2xp1";
    case X86Mnemonic::fincstp: return "fincstp";
    case X86Mnemonic::wait: return "wait";

    case X86Mnemonic::vzeroupper: return "vzeroupper";
    case X86Mnemonic::vzeroall: return "vzeroall";
    case X86Mnemonic::vmovups: return "vmovups";
    case X86Mnemonic::vmovupd: return "vmovupd";
    case X86Mnemonic::vmovss: return "vmovss";
    case X86Mnemonic::vmovsd: return "vmovsd";
    case X86Mnemonic::vmovaps: return "vmovaps";
    case X86Mnemonic::vmovapd: return "vmovapd";
    case X86Mnemonic::vmovdqa: return "vmovdqa";
    case X86Mnemonic::vmovdqu: return "vmovdqu";
    case X86Mnemonic::vmovdqa32: return "vmovdqa32";
    case X86Mnemonic::vmovdqa64: return "vmovdqa64";
    case X86Mnemonic::vmovdqu8: return "vmovdqu8";
    case X86Mnemonic::vmovdqu16: return "vmovdqu16";
    case X86Mnemonic::vmovdqu32: return "vmovdqu32";
    case X86Mnemonic::vmovdqu64: return "vmovdqu64";
    case X86Mnemonic::vaddps: return "vaddps";
    case X86Mnemonic::vaddpd: return "vaddpd";
    case X86Mnemonic::vaddss: return "vaddss";
    case X86Mnemonic::vaddsd: return "vaddsd";
    case X86Mnemonic::vmulps: return "vmulps";
    case X86Mnemonic::vmulpd: return "vmulpd";
    case X86Mnemonic::vmulss: return "vmulss";
    case X86Mnemonic::vmulsd: return "vmulsd";
    case X86Mnemonic::vsubps: return "vsubps";
    case X86Mnemonic::vsubpd: return "vsubpd";
    case X86Mnemonic::vsubss: return "vsubss";
    case X86Mnemonic::vsubsd: return "vsubsd";
    case X86Mnemonic::vdivps: return "vdivps";
    case X86Mnemonic::vdivpd: return "vdivpd";
    case X86Mnemonic::vdivss: return "vdivss";
    case X86Mnemonic::vdivsd: return "vdivsd";
    case X86Mnemonic::vminps: return "vminps";
    case X86Mnemonic::vminpd: return "vminpd";
    case X86Mnemonic::vminss: return "vminss";
    case X86Mnemonic::vminsd: return "vminsd";
    case X86Mnemonic::vmaxps: return "vmaxps";
    case X86Mnemonic::vmaxpd: return "vmaxpd";
    case X86Mnemonic::vmaxss: return "vmaxss";
    case X86Mnemonic::vmaxsd: return "vmaxsd";
    case X86Mnemonic::vsqrtps: return "vsqrtps";
    case X86Mnemonic::vsqrtpd: return "vsqrtpd";
    case X86Mnemonic::vsqrtss: return "vsqrtss";
    case X86Mnemonic::vsqrtsd: return "vsqrtsd";
    case X86Mnemonic::vrsqrtps: return "vrsqrtps";
    case X86Mnemonic::vrsqrtss: return "vrsqrtss";
    case X86Mnemonic::vrcpps: return "vrcpps";
    case X86Mnemonic::vrcpss: return "vrcpss";
    case X86Mnemonic::vandps: return "vandps";
    case X86Mnemonic::vandpd: return "vandpd";
    case X86Mnemonic::vandnps: return "vandnps";
    case X86Mnemonic::vandnpd: return "vandnpd";
    case X86Mnemonic::vorps: return "vorps";
    case X86Mnemonic::vorpd: return "vorpd";
    case X86Mnemonic::vxorps: return "vxorps";
    case X86Mnemonic::vxorpd: return "vxorpd";
    case X86Mnemonic::vcmpps: return "vcmpps";
    case X86Mnemonic::vcmppd: return "vcmppd";
    case X86Mnemonic::vcmpss: return "vcmpss";
    case X86Mnemonic::vcmpsd: return "vcmpsd";
    case X86Mnemonic::vshufps: return "vshufps";
    case X86Mnemonic::vshufpd: return "vshufpd";
    case X86Mnemonic::vpshufd: return "vpshufd";
    case X86Mnemonic::vpshufhw: return "vpshufhw";
    case X86Mnemonic::vpshuflw: return "vpshuflw";
    case X86Mnemonic::vpshufb: return "vpshufb";
    case X86Mnemonic::vpalignr: return "vpalignr";
    case X86Mnemonic::vphaddw: return "vphaddw";
    case X86Mnemonic::vphaddd: return "vphaddd";
    case X86Mnemonic::vphaddsw: return "vphaddsw";
    case X86Mnemonic::vphsubw: return "vphsubw";
    case X86Mnemonic::vphsubd: return "vphsubd";
    case X86Mnemonic::vphsubsw: return "vphsubsw";
    case X86Mnemonic::vpsignb: return "vpsignb";
    case X86Mnemonic::vpsignw: return "vpsignw";
    case X86Mnemonic::vpsignd: return "vpsignd";
    case X86Mnemonic::vpmaddubsw: return "vpmaddubsw";
    case X86Mnemonic::vpmulhrsw: return "vpmulhrsw";
    case X86Mnemonic::vpabsb: return "vpabsb";
    case X86Mnemonic::vpabsw: return "vpabsw";
    case X86Mnemonic::vpabsd: return "vpabsd";
    case X86Mnemonic::vpaddb: return "vpaddb";
    case X86Mnemonic::vpaddw: return "vpaddw";
    case X86Mnemonic::vpaddd: return "vpaddd";
    case X86Mnemonic::vpaddq: return "vpaddq";
    case X86Mnemonic::vpsubb: return "vpsubb";
    case X86Mnemonic::vpsubw: return "vpsubw";
    case X86Mnemonic::vpsubd: return "vpsubd";
    case X86Mnemonic::vpsubq: return "vpsubq";
    case X86Mnemonic::vpand: return "vpand";
    case X86Mnemonic::vpandn: return "vpandn";
    case X86Mnemonic::vpor: return "vpor";
    case X86Mnemonic::vpxor: return "vpxor";
    case X86Mnemonic::vpcmpeqb: return "vpcmpeqb";
    case X86Mnemonic::vpcmpeqw: return "vpcmpeqw";
    case X86Mnemonic::vpcmpeqd: return "vpcmpeqd";
    case X86Mnemonic::vpcmpeqq: return "vpcmpeqq";
    case X86Mnemonic::vpcmpgtb: return "vpcmpgtb";
    case X86Mnemonic::vpcmpgtw: return "vpcmpgtw";
    case X86Mnemonic::vpcmpgtd: return "vpcmpgtd";
    case X86Mnemonic::vpcmpgtq: return "vpcmpgtq";
    case X86Mnemonic::vpmulld: return "vpmulld";
    case X86Mnemonic::vpmullw: return "vpmullw";
    case X86Mnemonic::vpmuldq: return "vpmuldq";
    case X86Mnemonic::vpackusdw: return "vpackusdw";
    case X86Mnemonic::vpmovmskb: return "vpmovmskb";
    case X86Mnemonic::vperm2f128: return "vperm2f128";
    case X86Mnemonic::vperm2i128: return "vperm2i128";
    case X86Mnemonic::vblendps: return "vblendps";
    case X86Mnemonic::vblendpd: return "vblendpd";
    case X86Mnemonic::vpblendw: return "vpblendw";
    case X86Mnemonic::vpsrlw: return "vpsrlw";
    case X86Mnemonic::vpsraw: return "vpsraw";
    case X86Mnemonic::vpsllw: return "vpsllw";
    case X86Mnemonic::vpsrld: return "vpsrld";
    case X86Mnemonic::vpsrad: return "vpsrad";
    case X86Mnemonic::vpslld: return "vpslld";
    case X86Mnemonic::vpsrlq: return "vpsrlq";
    case X86Mnemonic::vpsllq: return "vpsllq";
    case X86Mnemonic::vpsrldq: return "vpsrldq";
    case X86Mnemonic::vpslldq: return "vpslldq";
    case X86Mnemonic::vpunpcklbw: return "vpunpcklbw";
    case X86Mnemonic::vpunpcklwd: return "vpunpcklwd";
    case X86Mnemonic::vpunpckldq: return "vpunpckldq";
    case X86Mnemonic::vpunpckhbw: return "vpunpckhbw";
    case X86Mnemonic::vpunpckhwd: return "vpunpckhwd";
    case X86Mnemonic::vpunpckhdq: return "vpunpckhdq";
    case X86Mnemonic::vpacksswb: return "vpacksswb";
    case X86Mnemonic::vpackuswb: return "vpackuswb";
    case X86Mnemonic::vpackssdw: return "vpackssdw";
    case X86Mnemonic::vpsubusb: return "vpsubusb";
    case X86Mnemonic::vpsubusw: return "vpsubusw";
    case X86Mnemonic::vpaddusb: return "vpaddusb";
    case X86Mnemonic::vpaddusw: return "vpaddusw";
    case X86Mnemonic::vpsubsb: return "vpsubsb";
    case X86Mnemonic::vpsubsw: return "vpsubsw";
    case X86Mnemonic::vpaddsb: return "vpaddsb";
    case X86Mnemonic::vpaddsw: return "vpaddsw";
    case X86Mnemonic::vpavgb: return "vpavgb";
    case X86Mnemonic::vpavgw: return "vpavgw";
    case X86Mnemonic::vpmaxsw: return "vpmaxsw";
    case X86Mnemonic::vpmaxub: return "vpmaxub";
    case X86Mnemonic::vpminsw: return "vpminsw";
    case X86Mnemonic::vpminub: return "vpminub";
    case X86Mnemonic::vpmulhw: return "vpmulhw";
    case X86Mnemonic::vpmulhuw: return "vpmulhuw";
    case X86Mnemonic::vpmuludq: return "vpmuludq";
    case X86Mnemonic::vpmaddwd: return "vpmaddwd";
    case X86Mnemonic::vpsadbw: return "vpsadbw";

    default:
        return "invalid";
    }
}

// Public decoding functions

Result<X86Instruction> decode_x86_64_instruction(
    std::span<const std::byte> code,
    std::uint64_t address)
{
    InstructionDecoder decoder(code, address);

    return decoder.decode();
}

X86DecodeReport decode_x86_64_instructions_report(
    std::span<const std::byte> code,
    std::uint64_t starting_address,
    std::size_t max_instruction_count)
{
    X86DecodeReport report{};
    std::size_t offset = 0;

    while (offset < code.size()) {

        if (max_instruction_count != 0 &&
            report.instructions.size() >= max_instruction_count) {
            report.status = X86DecodeStatus::instruction_limit_reached;
            break;
        }

        // Do not allow the virtual address calculation to wrap around.
        const std::uint64_t offset_address =
            static_cast<std::uint64_t>(offset);

        if (static_cast<std::size_t>(offset_address) != offset ||
            offset_address >
                std::numeric_limits<std::uint64_t>::max() - starting_address) {
            report.status = X86DecodeStatus::address_overflow;
            break;
        }

        const std::uint64_t instruction_address =
            starting_address + offset_address;

        auto instruction_result = decode_x86_64_instruction(
            code.subspan(offset),
            instruction_address
        );

        if (!instruction_result) {
            report.status = X86DecodeStatus::decode_error;
            break;
        }

        const std::size_t instruction_length =
            instruction_result->length;

        // Treat an impossible decoder result as a decode failure. In
        // particular, never let a zero or out-of-range length corrupt the
        // batch offset or cause an infinite loop.
        if (instruction_length == 0 ||
            instruction_length > maximum_instruction_size ||
            instruction_length > code.size() - offset) {
            report.status = X86DecodeStatus::decode_error;
            break;
        }

        // Do not accept an instruction whose byte range itself crosses the
        // uint64_t address boundary. This also prevents relative-target
        // calculations later consumers might perform from being based on a
        // wrapped next-instruction address.
        const std::uint64_t final_byte_offset =
            static_cast<std::uint64_t>(instruction_length - 1U);
        if (static_cast<std::size_t>(final_byte_offset) !=
                instruction_length - 1U ||
            final_byte_offset >
                std::numeric_limits<std::uint64_t>::max() - instruction_address) {
            report.status = X86DecodeStatus::address_overflow;
            break;
        }

        offset += instruction_length;
        report.instructions.push_back(std::move(*instruction_result));
    }

    report.bytes_consumed = offset;
    report.stop_offset = offset;

    const std::uint64_t stop_offset_address =
        static_cast<std::uint64_t>(offset);

    if (static_cast<std::size_t>(stop_offset_address) == offset &&
        stop_offset_address <=
            std::numeric_limits<std::uint64_t>::max() - starting_address) {
        report.stop_address = starting_address + stop_offset_address;
    }

    // Reaching the end of the byte range is complete even when the address
    // immediately after the final byte is not representable in uint64_t.
    if (offset == code.size()) {
        report.status = X86DecodeStatus::complete;
    }

    return report;
}

Result<std::vector<X86Instruction>> decode_x86_64_instructions(
    std::span<const std::byte> code,
    std::uint64_t starting_address,
    std::size_t max_instruction_count)
{
    std::vector<X86Instruction> instructions;

    std::size_t offset = 0;

    while (offset < code.size()) {

        if (max_instruction_count != 0 &&
            instructions.size() >= max_instruction_count) {
            break;
        }

        const std::uint64_t offset_address =
            static_cast<std::uint64_t>(offset);
        if (static_cast<std::size_t>(offset_address) != offset ||
            offset_address >
                std::numeric_limits<std::uint64_t>::max() - starting_address) {
            return make_error<std::vector<X86Instruction>>(
                ErrorCode::malformed_binary,
                "Batch decode instruction address overflows uint64_t."
            );
        }

        const std::uint64_t instruction_address =
            starting_address + offset_address;

        auto instruction_result =
            decode_x86_64_instruction(
                code.subspan(offset),
                instruction_address
            );

        if (!instruction_result) {
            return std::unexpected(instruction_result.error());
        }

        const std::size_t instruction_length = instruction_result->length;
        if (instruction_length == 0 ||
            instruction_length > maximum_instruction_size ||
            instruction_length > code.size() - offset) {
            return make_error<std::vector<X86Instruction>>(
                ErrorCode::internal_error,
                "Decoder produced an invalid instruction length."
            );
        }

        const std::uint64_t final_byte_offset =
            static_cast<std::uint64_t>(instruction_length - 1U);
        if (static_cast<std::size_t>(final_byte_offset) !=
                instruction_length - 1U ||
            final_byte_offset >
                std::numeric_limits<std::uint64_t>::max() - instruction_address) {
            return make_error<std::vector<X86Instruction>>(
                ErrorCode::malformed_binary,
                "Decoded instruction crosses the uint64_t address boundary."
            );
        }

        offset += instruction_length;

        instructions.push_back(
            std::move(*instruction_result)
        );
    }

    return instructions;
}

} // namespace e3fc::architecture::x86_64