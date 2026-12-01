#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "e3fc/ir/high_level_reconstruction.hpp"

namespace e3fc::ir
{

struct IRPseudocodeParameter
{
    IRValueId value;
    std::string name;

    bool operator==(const IRPseudocodeParameter&) const = default;
};

// Names supplied here are presentation metadata. They do not become evidence
// that the original source used the same identifiers unless explicitly stated.
struct IRPseudocodeFunctionMetadata
{
    std::optional<std::string> function_name;
    std::vector<IRPseudocodeParameter> parameters;
    bool source_signature_verified = false;
};

struct IRPseudocodeOptions
{
    bool prefer_simple_structured_control_flow = true;
    bool include_source_addresses = true;
    bool include_uncertainty_comments = true;
    std::size_t maximum_output_bytes = 16U * 1024U * 1024U;
    std::size_t maximum_expression_depth = 128U;
    std::size_t maximum_expression_visits = 2'000'000U;
    std::size_t maximum_statement_count = 2'000'000U;
    std::size_t maximum_block_count = 8192U;
};

struct IRPseudocodeSourceMapEntry
{
    std::size_t first_line = 0;
    std::size_t last_line = 0;
    std::optional<IRHIRExpressionId> expression;
    std::optional<IRHIRStatementId> statement;
    std::vector<IRSourceInstructionId> source_instructions;

    bool operator==(const IRPseudocodeSourceMapEntry&) const = default;
};

struct IRPseudocodeResult
{
    IRFunctionId function;
    std::string text;
    std::vector<IRPseudocodeSourceMapEntry> source_map;
    std::vector<std::string> diagnostics;
    std::size_t expressions_rendered = 0;
    std::size_t statements_rendered = 0;
    std::size_t structured_conditionals = 0;
    std::size_t structured_loops = 0;
    std::size_t unstructured_blocks = 0;
    bool has_unknown_types = false;
    bool has_unsupported_operations = false;
    bool control_flow_fully_structured = false;

    bool operator==(const IRPseudocodeResult&) const = default;
};

struct IRPseudocodeVerificationReport
{
    std::vector<std::string> diagnostics;

    [[nodiscard]] bool succeeded() const noexcept;
};

class IRPseudocodeGenerator
{
public:
    // Emits conservative C/C++-like pseudocode from an M18 HIR result.
    // It never mutates the IR/HIR inputs. Uncertain types and control flow are
    // represented explicitly; unsupported operations are retained as comments.
    [[nodiscard]] IRResult<IRPseudocodeResult> generate(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRHIRFunctionResult& hir,
        const IRPseudocodeFunctionMetadata& metadata = {},
        const IRPseudocodeOptions& options = {}) const;
};

class IRPseudocodeVerifier
{
public:
    // Re-renders with the same immutable inputs and checks both source-map
    // consistency and deterministic output integrity. This is not a proof of
    // equivalence to the original source program.
    [[nodiscard]] IRPseudocodeVerificationReport verify(
        const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRHIRFunctionResult& hir,
        const IRPseudocodeResult& result,
        const IRPseudocodeFunctionMetadata& metadata = {},
        const IRPseudocodeOptions& options = {}) const;
};

} // namespace e3fc::ir
