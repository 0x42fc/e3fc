// Copyright 2026 e3. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "e3fc/core/result.hpp"

namespace e3fc::architecture::x86_64
{

inline constexpr std::size_t maximum_instruction_size = 15;

// Registers

enum class X86Register : std::uint16_t
{
    // General-purpose registers.
    rax = 0,
    rcx,
    rdx,
    rbx,
    rsp,
    rbp,
    rsi,
    rdi,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    r15,

    rip,

    // XMM registers.
    xmm0 = 17,
    xmm1,
    xmm2,
    xmm3,
    xmm4,
    xmm5,
    xmm6,
    xmm7,
    xmm8,
    xmm9,
    xmm10,
    xmm11,
    xmm12,
    xmm13,
    xmm14,
    xmm15,
    xmm16,
    xmm17,
    xmm18,
    xmm19,
    xmm20,
    xmm21,
    xmm22,
    xmm23,
    xmm24,
    xmm25,
    xmm26,
    xmm27,
    xmm28,
    xmm29,
    xmm30,
    xmm31,

    // YMM registers.
    ymm0 = 49,
    ymm1,
    ymm2,
    ymm3,
    ymm4,
    ymm5,
    ymm6,
    ymm7,
    ymm8,
    ymm9,
    ymm10,
    ymm11,
    ymm12,
    ymm13,
    ymm14,
    ymm15,
    ymm16,
    ymm17,
    ymm18,
    ymm19,
    ymm20,
    ymm21,
    ymm22,
    ymm23,
    ymm24,
    ymm25,
    ymm26,
    ymm27,
    ymm28,
    ymm29,
    ymm30,
    ymm31,

    // ZMM registers.
    zmm0 = 81,
    zmm1,
    zmm2,
    zmm3,
    zmm4,
    zmm5,
    zmm6,
    zmm7,
    zmm8,
    zmm9,
    zmm10,
    zmm11,
    zmm12,
    zmm13,
    zmm14,
    zmm15,
    zmm16,
    zmm17,
    zmm18,
    zmm19,
    zmm20,
    zmm21,
    zmm22,
    zmm23,
    zmm24,
    zmm25,
    zmm26,
    zmm27,
    zmm28,
    zmm29,
    zmm30,
    zmm31,

    // MMX registers.
    mm0 = 113,
    mm1,
    mm2,
    mm3,
    mm4,
    mm5,
    mm6,
    mm7,

    // x87 floating-point registers.
    st0 = 121,
    st1,
    st2,
    st3,
    st4,
    st5,
    st6,
    st7,

    // Mask registers.
    k0 = 129,
    k1,
    k2,
    k3,
    k4,
    k5,
    k6,
    k7,

    // Control registers.
    cr0 = 137,
    cr1,
    cr2,
    cr3,
    cr4,
    cr5,
    cr6,
    cr7,
    cr8,
    cr9,
    cr10,
    cr11,
    cr12,
    cr13,
    cr14,
    cr15,

    // Debug registers.
    dr0 = 153,
    dr1,
    dr2,
    dr3,
    dr4,
    dr5,
    dr6,
    dr7,
    dr8,
    dr9,
    dr10,
    dr11,
    dr12,
    dr13,
    dr14,
    dr15,

    // Bounds registers.
    bnd0 = 169,
    bnd1,
    bnd2,
    bnd3,

    // Tile registers.
    tmm0 = 173,
    tmm1,
    tmm2,
    tmm3,
    tmm4,
    tmm5,
    tmm6,
    tmm7,

    none = 0xFFFF
};

enum class X86SegmentRegister : std::uint8_t
{
    es,
    cs,
    ss,
    ds,
    fs,
    gs
};

// Instruction encoding

enum class X86OpcodeMap : std::uint8_t
{
    primary,
    map_0f,
    map_0f38,
    map_0f3a
};

// Mnemonics

enum class X86Mnemonic : std::uint16_t
{
    invalid,

    // Data movement.
    mov,
    movzx,
    movsx,
    movsxd,
    movsb,
    lea,
    xchg,
    movd,
    movq,
    movaps,
    movapd,
    movdqa,
    movdqu,
    movups,
    movupd,
    movsd,
    movhps,
    movlhps,

    // Arithmetic.
    add,
    adc,
    sub,
    sbb,
    inc,
    dec,
    neg,
    mul,
    imul,
    div,
    idiv,
    shl,
    shr,
    sar,

    // Scalar floating-point and packed-integer operations.
    cvtsi2sd,
    cvttsd2si,
    divsd,
    mulsd,
    subsd,
    pcmpeqd,
    pslld,
    punpckldq,
    punpcklqdq,
    pxor,
    pmovmskb,

    // Logical and comparison.
    bit_and,
    bit_or,
    bit_xor,
    bit_not,
    cmp,
    cmpxchg,
    test,
    bt,
    bsf,
    bsr,

    // Control flow.
    call,
    jmp,

    // Conditional moves.
    cmovo,
    cmovno,
    cmovb,
    cmovae,
    cmove,
    cmovne,
    cmovbe,
    cmova,
    cmovs,
    cmovns,
    cmovp,
    cmovnp,
    cmovl,
    cmovge,
    cmovle,
    cmovg,

    jo,
    jno,
    jb,
    jae,
    je,
    jne,
    jbe,
    ja,
    js,
    jns,
    jp,
    jnp,
    jl,
    jge,
    jle,
    jg,

    // Conditional byte assignment.
    seto,
    setno,
    setb,
    setae,
    sete,
    setne,
    setbe,
    seta,
    sets,
    setns,
    setp,
    setnp,
    setl,
    setge,
    setle,
    setg,

    // Stack.
    push,
    pop,
    pushfq,
    popfq,
    leave,

    // Other.
    nop,
    pause,
    ret,
    int3,
    hlt,
    syscall,
    cpuid,
    ud2,
    endbr32,
    endbr64,

    // Sign extension.
    cbw,
    cwde,
    cdqe,
    cwd,
    cdq,
    cqo,
    pcmpgtb,
    por,
    xadd,

    // 16-bit flag-stack operations (66h prefix in 64-bit mode).
    pushf,
    popf,

    // Rotate operations.
    rol,
    ror,
    rcl,
    rcr,

    // Bit manipulation and double-precision shifts.
    bts,
    btr,
    btc,
    shld,
    shrd,
    bswap,
    popcnt,
    lzcnt,
    tzcnt,
    cmpxchg8b,
    cmpxchg16b,

    // Loop control.
    loopne,
    loope,
    loop,
    jecxz,
    jrcxz,

    // String instructions. MOVSB already exists above; MOVSD_STRING keeps
    // the string form distinct from scalar-SSE MOVSD in the enum.
    movsw,
    movsd_string,
    movsq,
    cmpsb,
    cmpsw,
    cmpsd,
    cmpsq,
    stosb,
    stosw,
    stosd,
    stosq,
    lodsb,
    lodsw,
    lodsd,
    lodsq,
    scasb,
    scasw,
    scasd,
    scasq,
    insb,
    insw,
    insd,
    outsb,
    outsw,
    outsd,

    // Port-I/O, flag-control, interrupt, and system instructions.
    in,
    out,
    lahf,
    sahf,
    cli,
    sti,
    clc,
    stc,
    cmc,
    cld,
    std,
    int_imm,
    iretq,
    enter,
    rdtsc,
    rdtscp,
    rdmsr,
    wrmsr,
    rdpmc,
    sysenter,
    sysexit,
    clts,
    invd,
    wbinvd,
    rsm,
    xgetbv,
    xsetbv,
    swapgs,
    sldt,
    str,
    lldt,
    ltr,
    verr,
    verw,
    sgdt,
    sidt,
    lgdt,
    lidt,
    smsw,
    lmsw,
    invlpg,
    call_far,
    jmp_far,
    retf,

    // x87 FPU instructions (D8h-DFh escape opcode families).
    f2xm1,
    fabs,
    fadd,
    faddp,
    fbld,
    fbstp,
    fchs,
    fcom,
    fcomp,
    fcompp,
    fcomi,
    fcomip,
    fcos,
    fcmovb,
    fcmovbe,
    fcmove,
    fcmovu,
    fcmovnb,
    fcmovnbe,
    fcmovne,
    fcmovnu,
    fdecstp,
    fdiv,
    fdivp,
    fdivr,
    fdivrp,
    ffree,
    fiadd,
    ficom,
    ficomp,
    fidiv,
    fidivr,
    fild,
    fimul,
    fist,
    fistp,
    fisttp,
    fisub,
    fisubr,
    fld,
    fld1,
    fldl2t,
    fldl2e,
    fldpi,
    fldlg2,
    fldln2,
    fldz,
    fldcw,
    fldenv,
    fmul,
    fmulp,
    fnclex,
    fninit,
    fnop,
    fnsave,
    fnstcw,
    fnstenv,
    fnstsw,
    fpatan,
    fprem,
    fprem1,
    fptan,
    frndint,
    frstor,
    fscale,
    fsin,
    fsincos,
    fsqrt,
    fst,
    fstp,
    fsub,
    fsubp,
    fsubr,
    fsubrp,
    ftst,
    fucom,
    fucomp,
    fucompp,
    fucomi,
    fucomip,
    fxam,
    fxch,
    fxtract,
    fyl2x,
    fyl2xp1,
    fincstp,
    wait,

    // MMX, SSE, SSE2, SSE3 and SSSE3 instruction coverage (M6).
    emms,
    movhlps,
    movmskpd,
    addss,
    mulss,
    subss,
    addsd,
    cmpunordps,
    cmpordps,
    cvtss2si,
    cvtsd2si,
    cvttss2si,
    cvtsi2ss,
    cvtps2pi,
    cvttps2pi,
    cvtpi2ps,
    cvtpi2pd,
    cvtpd2dq,
    cvttpd2dq,
    cvtpd2pi,
    cvttpd2pi,
    movq2dq,
    movdq2q,
    maskmovq,
    maskmovdqu,
    psllw,
    psrlw,
    movss,
    movlps,
    movlpd,
    movhpd,
    movntq,
    movntdq,
    movntps,
    movntpd,
    movmskps,
    unpcklps,
    unpckhps,
    unpcklpd,
    unpckhpd,
    sqrtps,
    sqrtpd,
    sqrtss,
    sqrtsd,
    rsqrtps,
    rsqrtss,
    rcpps,
    rcpss,
    andps,
    andpd,
    andnps,
    andnpd,
    orps,
    orpd,
    xorps,
    xorpd,
    addps,
    addpd,
    mulps,
    mulpd,
    subps,
    subpd,
    divps,
    divpd,
    divss,
    minps,
    minpd,
    minss,
    minsd,
    maxps,
    maxpd,
    maxss,
    maxsd,
    cmpps,
    cmppd,
    cmpss,
    cmpsd_scalar,
    pmaddubsw,
    unpcklbw,
    unpcklwd,
    unpckldq,
    packsswb,
    packuswb,
    pcmpgtw,
    pcmpgtd,
    pcmpeqb,
    pcmpeqw,
    packssdw,
    unpckhbw,
    unpckhwd,
    unpckhdq,
    unpckhqdq,
    psrld,
    psrlq,
    psraw,
    psrad,
    psllq,
    pmullw,
    pmulhw,
    pmulhuw,
    pmuludq,
    pmaddwd,
    psadbw,
    paddb,
    paddw,
    paddd,
    paddq,
    psubb,
    psubw,
    psubd,
    psubq,
    pavgb,
    pavgw,
    pmaxsw,
    pmaxub,
    pminsw,
    pminub,
    pshufw,
    pshufd,
    pshufhw,
    pshuflw,
    pinsrw,
    pextrw,
    shufps,
    shufpd,
    haddps,
    haddpd,
    hsubps,
    hsubpd,
    addsubps,
    addsubpd,
    movddup,
    movsldup,
    movshdup,
    pshufb,
    phaddw,
    phaddd,
    phaddsw,
    phsubw,
    phsubd,
    phsubsw,
    psignb,
    psignw,
    psignd,
    pmulhrsw,
    pabsb,
    pabsw,
    pabsd,
    palignr,
    lddqu,
    movnti,
    cvtps2pd,
    cvtpd2ps,
    cvtss2sd,
    cvtsd2ss,
    cvtdq2ps,
    cvtdq2pd,
    cvtps2dq,
    cvttps2dq,
    comiss,
    comisd,
    ucomiss,
    ucomisd,

    psubusb,
    psubusw,
    pand,
    pandn,
    paddusb,
    paddusw,
    psubsb,
    psubsw,
    paddsb,
    paddsw,
    psrldq,
    pslldq,

    // VEX/AVX/AVX2 and EVEX/AVX-512 supported decoding subset (M7/M8).
    vzeroupper,
    vzeroall,
    vmovups, vmovupd, vmovss, vmovsd,
    vmovaps, vmovapd, vmovdqa, vmovdqu,
    vmovdqa32, vmovdqa64, vmovdqu8, vmovdqu16,
    vmovdqu32, vmovdqu64,
    vaddps, vaddpd, vaddss, vaddsd,
    vmulps, vmulpd, vmulss, vmulsd,
    vsubps, vsubpd, vsubss, vsubsd,
    vdivps, vdivpd, vdivss, vdivsd,
    vminps, vminpd, vminss, vminsd,
    vmaxps, vmaxpd, vmaxss, vmaxsd,
    vsqrtps, vsqrtpd, vsqrtss, vsqrtsd,
    vrsqrtps, vrsqrtss, vrcpps, vrcpss,
    vandps, vandpd, vandnps, vandnpd,
    vorps, vorpd, vxorps, vxorpd,
    vcmpps, vcmppd, vcmpss, vcmpsd,
    vshufps, vshufpd, vpshufd, vpshufhw, vpshuflw,
    vpshufb, vpalignr, vphaddw, vphaddd, vphaddsw,
    vphsubw, vphsubd, vphsubsw, vpsignb, vpsignw, vpsignd,
    vpmaddubsw, vpmulhrsw, vpabsb, vpabsw, vpabsd,
    vpaddb, vpaddw, vpaddd, vpaddq,
    vpsubb, vpsubw, vpsubd, vpsubq,
    vpand, vpandn, vpor, vpxor,
    vpcmpeqb, vpcmpeqw, vpcmpeqd, vpcmpeqq,
    vpcmpgtb, vpcmpgtw, vpcmpgtd, vpcmpgtq,
    vpmulld, vpmuldq, vpmullw, vpackusdw, vpmovmskb,
    vperm2f128, vperm2i128, vblendps, vblendpd, vpblendw,
    vpsrlw, vpsraw, vpsllw, vpsrld, vpsrad, vpslld,
    vpsrlq, vpsllq, vpsrldq, vpslldq,
    vpunpcklbw, vpunpcklwd, vpunpckldq, vpunpckhbw, vpunpckhwd, vpunpckhdq,
    vpacksswb, vpackuswb, vpackssdw,
    vpsubusb, vpsubusw, vpaddusb, vpaddusw, vpsubsb, vpsubsw,
    vpaddsb, vpaddsw, vpavgb, vpavgw, vpmaxsw, vpmaxub, vpminsw, vpminub,
    vpmulhw, vpmulhuw, vpmuludq, vpmaddwd, vpsadbw,
};

// Prefixes

struct X86Prefixes
{
    bool lock{};
    bool repeat{};
    bool repeat_not_equal{};

    bool operand_size_override{};
    bool address_size_override{};

    std::optional<X86SegmentRegister> segment{};
    bool notrack{};

    bool rex_present{};
    std::uint8_t rex{};

    // VEX/EVEX prefix information. `vector_length_bits` is 128, 256, or 512.
    bool vex_present{};
    bool evex_present{};
    std::uint16_t vector_length_bits{};
    std::uint8_t vector_map{};
    std::uint8_t vector_pp{};
    std::uint8_t vector_vvvv{};
    bool vector_w{};
    std::uint8_t opmask{};
    bool zeroing_mask{};
    bool broadcast_or_rounding{};
};

// Operand representation

enum class X86OperandKind : std::uint8_t
{
    none,
    register_operand,
    memory_operand,
    immediate,
    relative
};

struct X86MemoryOperand
{
    std::optional<X86Register> base{};
    std::optional<X86Register> index{};

    std::uint8_t scale{1};
    std::uint8_t address_size{64};

    // Relative displacement used with base/index registers or instruction-
    // pointer-relative addressing. For a base-less indexed 32-bit SIB address,
    // this stores zero-extended disp32; address_size determines effective-
    // address truncation and wrapping.
    std::int64_t displacement{};
    bool has_displacement{};

    // Absolute address for base-less, index-less addressing. When this flag
    // is set, has_displacement is false.
    std::uint64_t absolute_address{};
    bool has_absolute_address{};

    // ModRM mod=00,r/m=101 in 64-bit mode is instruction-pointer relative.
    // With a 64-bit address size it is RIP-relative; with address-size
    // override it is EIP-relative and the effective offset wraps at 32 bits
    // before being zero-extended to 64 bits. These flags are mutually exclusive.
    bool rip_relative{};
    bool eip_relative{};

    std::optional<X86SegmentRegister> segment{};
};

struct X86Operand
{
    X86OperandKind kind{X86OperandKind::none};

    std::uint16_t size_bits{};
    std::uint16_t encoded_size_bits{};

    X86Register reg{X86Register::none};
    bool high_byte_register{};

    std::uint64_t immediate{};
    std::int64_t signed_immediate{};
    bool immediate_is_signed{};

    std::uint64_t relative_target{};

    X86MemoryOperand memory{};
};

// Decoded instruction

struct X86Instruction
{
    std::uint64_t address{};

    std::uint8_t length{};

    std::array<std::byte, maximum_instruction_size> bytes{};

    X86Prefixes prefixes{};

    X86OpcodeMap opcode_map{X86OpcodeMap::primary};
    std::uint8_t opcode{};

    bool has_modrm{};
    std::uint8_t modrm{};

    bool has_sib{};
    std::uint8_t sib{};

    X86Mnemonic mnemonic{X86Mnemonic::invalid};

    std::array<X86Operand, 4> operands{};
    std::uint8_t operand_count{};
};

// Outcome of a linear decode operation. A decode error stops processing at
// the first instruction that could not be decoded; the decoder never guesses
// an instruction length or skips bytes to search for another boundary.
enum class X86DecodeStatus : std::uint8_t
{
    complete,
    instruction_limit_reached,
    decode_error,
    address_overflow
};

// Result of decoding as many complete instructions as possible from a byte
// range. `bytes_consumed` counts only bytes belonging to successfully decoded
// instructions. `stop_offset` is the next byte offset that was not consumed.
// `stop_address` is absent only when computing that address would overflow
// uint64_t. For the underlying diagnostic on `decode_error`, call
// decode_x86_64_instruction() on code.subspan(stop_offset) using stop_address.
struct X86DecodeReport
{
    std::vector<X86Instruction> instructions{};

    std::size_t bytes_consumed{};
    std::size_t stop_offset{};
    std::optional<std::uint64_t> stop_address{};

    X86DecodeStatus status{X86DecodeStatus::complete};

    [[nodiscard]]
    bool is_complete() const noexcept
    {
        return status == X86DecodeStatus::complete;
    }
};

// Public API

[[nodiscard]]
std::string_view x86_register_name(
    X86Register reg,
    std::uint8_t size_bits,
    bool high_byte = false
) noexcept;

[[nodiscard]]
std::string_view x86_mnemonic_name(
    X86Mnemonic mnemonic
) noexcept;

[[nodiscard]]
Result<X86Instruction> decode_x86_64_instruction(
    std::span<const std::byte> code,
    std::uint64_t address
);

// Decodes complete instructions until the input ends, the optional instruction
// limit is reached, or the first decode failure occurs. Unlike the Result-based
// convenience API below, this report preserves the successfully decoded prefix.
// It does not skip unsupported or malformed instructions because their length
// is not known safely unless their encoding has been recognized.
[[nodiscard]]
X86DecodeReport decode_x86_64_instructions_report(
    std::span<const std::byte> code,
    std::uint64_t starting_address,
    std::size_t max_instruction_count = 0
);

[[nodiscard]]
Result<std::vector<X86Instruction>> decode_x86_64_instructions(
    std::span<const std::byte> code,
    std::uint64_t starting_address,
    std::size_t max_instruction_count = 0
);

} // namespace e3fc::architecture::x86_64