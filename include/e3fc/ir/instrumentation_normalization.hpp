#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "e3fc/ir/ssa_builder.hpp"

namespace e3fc::ir
{

enum class IRInstrumentationFamily : std::uint8_t
{
    address_sanitizer,
    undefined_behavior_sanitizer,
};

enum class IRInstrumentationRole : std::uint8_t
{
    access_check,
    access_report,
    fake_stack_allocation,
    fake_stack_release,
    shadow_poisoning,
    shadow_unpoisoning,
    stack_lifetime,
    undefined_behavior_diagnostic,
};

enum class IRInstrumentationEvidenceStrength : std::uint8_t
{
    exact_runtime_symbol,
};

struct IRInstrumentationCallEvidence
{
    IRFunctionId caller;
    IROperationId call_operation;
    IRFunctionId runtime_function;
    std::string runtime_symbol;
    IRInstrumentationFamily family = IRInstrumentationFamily::address_sanitizer;
    IRInstrumentationRole role = IRInstrumentationRole::access_check;
    IRInstrumentationEvidenceStrength strength =
        IRInstrumentationEvidenceStrength::exact_runtime_symbol;
    bool source_intent_suppressible = false;
    bool suppressed_from_source_intent = false;
    std::string explanation;

    bool operator==(const IRInstrumentationCallEvidence&) const = default;
};

struct IRInstrumentationDiagnostic
{
    std::string message;
    std::optional<IRFunctionId> function;
    std::optional<IROperationId> operation;
    std::optional<IRSourceInstructionId> source_instruction;

    bool operator==(const IRInstrumentationDiagnostic&) const = default;
};

struct IRInstrumentationStatistics
{
    std::size_t functions_examined = 0;
    std::size_t operations_examined = 0;
    std::size_t call_operations_examined = 0;
    std::size_t direct_call_edges_matched = 0;
    std::size_t recognized_runtime_calls = 0;
    std::size_t address_sanitizer_calls = 0;
    std::size_t undefined_behavior_sanitizer_calls = 0;
    std::size_t source_intent_operations_hidden = 0;

    bool operator==(const IRInstrumentationStatistics&) const = default;
};

struct IRInstrumentationNormalizationResult
{
    // This is a projection over the original IR. No operation, value,
    // provenance record or source instruction is deleted or rewritten.
    std::vector<IRInstrumentationCallEvidence> recognized_calls;
    // M18 may consume this list for a source-intent view. Raw/faithful views
    // must ignore it and retain every original IR operation.
    std::vector<IROperationId> source_intent_hidden_operations;
    std::vector<IRInstrumentationDiagnostic> diagnostics;
    IRInstrumentationStatistics statistics;

    bool operator==(const IRInstrumentationNormalizationResult&) const = default;
};

struct IRInstrumentationFunctionInput
{
    const IRSSAFunctionResult* ssa = nullptr;
};

struct IRInstrumentationNormalizationOptions
{
    // When enabled, only exact, recognized runtime helpers whose role is
    // instrumentation-only and which have no result are omitted from the
    // source-intent projection. The original IR is always preserved.
    bool create_source_intent_projection = true;
    bool suppress_address_sanitizer_checks_and_reports = true;
    bool suppress_address_sanitizer_shadow_lifecycle = true;
    bool suppress_undefined_behavior_handlers = true;
    std::size_t maximum_function_count = 500'000;
    std::size_t maximum_call_edge_count = 4'000'000;
    std::size_t maximum_operation_count = 4'000'000;
};

struct IRInstrumentationVerificationReport
{
    std::vector<IRInstrumentationDiagnostic> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRInstrumentationNormalizer
{
public:
    // Recognizes exact sanitizer runtime symbols only through verified direct
    // call edges whose destination has symbol-seed provenance. It never
    // deletes or mutates IR. A source-intent projection is a separate view,
    // not a semantic-equivalence claim for the instrumented executable.
    [[nodiscard]] IRResult<IRInstrumentationNormalizationResult> analyze(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRInstrumentationFunctionInput> functions,
        const IRInstrumentationNormalizationOptions& options = {}) const;
};

class IRInstrumentationVerifier
{
public:
    [[nodiscard]] IRInstrumentationVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        std::span<const IRInstrumentationFunctionInput> functions,
        const IRInstrumentationNormalizationResult& result,
        const IRInstrumentationNormalizationOptions& options = {}) const;
};

[[nodiscard]] std::string_view to_string(IRInstrumentationFamily family) noexcept;
[[nodiscard]] std::string_view to_string(IRInstrumentationRole role) noexcept;

} // namespace e3fc::ir
