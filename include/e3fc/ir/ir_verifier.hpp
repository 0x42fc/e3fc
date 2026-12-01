#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "e3fc/ir/ir.hpp"

namespace e3fc::ir
{

enum class IRDiagnosticSeverity : std::uint8_t
{
    warning,
    error,
};

enum class IRDiagnosticCode : std::uint16_t
{
    invalid_id,
    invalid_type_reference,
    malformed_type,
    malformed_constant,
    malformed_value,
    malformed_operation,
    operand_count_mismatch,
    operand_type_mismatch,
    result_type_mismatch,
    invalid_effects,
    invalid_semantic_status,
    invalid_provenance,
    invalid_attribute,
};

struct IRDiagnostic
{
    IRDiagnosticSeverity severity = IRDiagnosticSeverity::error;
    IRDiagnosticCode code = IRDiagnosticCode::malformed_operation;
    std::string message;
    std::optional<IRValueId> value;
    std::optional<IROperationId> operation;
};

struct IRVerificationReport
{
    std::vector<IRDiagnostic> diagnostics;

    [[nodiscard]] bool has_errors() const noexcept;
    [[nodiscard]] bool succeeded() const noexcept;
    [[nodiscard]] std::size_t error_count() const noexcept;
    [[nodiscard]] std::size_t warning_count() const noexcept;
};

[[nodiscard]] std::string_view to_string(IRDiagnosticCode code) noexcept;

class IRVerifier
{
public:
    [[nodiscard]] IRVerificationReport verify(const IRModule& module) const;
};

} // namespace e3fc::ir
