#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "e3fc/ir/ir_types.hpp"

namespace e3fc::ir
{

enum class ByteOrder : std::uint8_t
{
    little_endian,
    big_endian,
};

struct BinaryIdentity
{
    std::string format;
    std::string hash_algorithm;
    std::string digest_hex;
    std::string display_name;
};

struct IRModuleMetadata
{
    std::string module_name;
    std::string architecture;
    std::string execution_environment;
    std::string abi;
    ByteOrder byte_order = ByteOrder::little_endian;
    std::optional<BinaryIdentity> binary;
};

struct IRSourceInstruction
{
    IRSourceInstructionId id;
    std::uint64_t virtual_address = 0;
    std::vector<std::uint8_t> bytes;
    std::optional<std::uint64_t> decoder_instruction_id;
    std::string section_name;
};

enum class IRVerificationStatus : std::uint8_t
{
    not_checked,
    verified_by_rule,
    solver_proved,
    solver_unknown,
    verification_failed,
};

enum class IRAssumptionKind : std::uint8_t
{
    abi,
    cpu_feature,
    operating_system,
    environment,
    user_supplied,
    analysis,
};

struct IRAssumption
{
    IRAssumptionKind kind = IRAssumptionKind::analysis;
    std::string description;
};

struct IRTransformationOrigin
{
    std::string pass_name;
    std::string pass_version;
    std::string rule_name;
    IRVerificationStatus verification = IRVerificationStatus::not_checked;
};

// Provenance is attached to both values and operations. Source instructions
// establish machine-code origin; parent operations and transformation data
// preserve derivation history as later passes rewrite the IR.
struct IRProvenance
{
    std::vector<IRSourceInstructionId> source_instructions;
    std::vector<IROperationId> parent_operations;
    std::optional<IRTransformationOrigin> transformation;
    std::vector<IRAssumption> assumptions;
};

} // namespace e3fc::ir
