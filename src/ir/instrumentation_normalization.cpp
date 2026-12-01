#include "e3fc/ir/instrumentation_normalization.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace e3fc::ir
{

namespace
{

struct RuntimeSymbolDescription
{
    IRInstrumentationFamily family;
    IRInstrumentationRole role;
    bool suppressible;
    std::string_view explanation;
};

[[nodiscard]] bool has_numeric_suffix(
    std::string_view name,
    std::string_view prefix,
    std::uint32_t minimum,
    std::uint32_t maximum) noexcept
{
    if (!name.starts_with(prefix)) return false;
    const auto suffix = name.substr(prefix.size());
    if (suffix.empty() || suffix.size() > 2U) return false;
    std::uint32_t value = 0;
    for (const char character : suffix)
    {
        if (character < '0' || character > '9') return false;
        value = value * 10U + static_cast<std::uint32_t>(character - '0');
    }
    return value >= minimum && value <= maximum;
}

[[nodiscard]] std::optional<RuntimeSymbolDescription> classify_runtime_symbol(
    std::string_view name) noexcept
{
    constexpr RuntimeSymbolDescription asan_check{
        IRInstrumentationFamily::address_sanitizer,
        IRInstrumentationRole::access_check, true,
        "Exact AddressSanitizer access-check runtime symbol."};
    constexpr RuntimeSymbolDescription asan_report{
        IRInstrumentationFamily::address_sanitizer,
        IRInstrumentationRole::access_report, true,
        "Exact AddressSanitizer access-report runtime symbol."};
    constexpr RuntimeSymbolDescription fake_stack_allocate{
        IRInstrumentationFamily::address_sanitizer,
        IRInstrumentationRole::fake_stack_allocation, false,
        "AddressSanitizer fake-stack allocation; its returned pointer may feed application-frame accesses."};
    constexpr RuntimeSymbolDescription fake_stack_release{
        IRInstrumentationFamily::address_sanitizer,
        IRInstrumentationRole::fake_stack_release, true,
        "Exact AddressSanitizer fake-stack release helper."};
    constexpr RuntimeSymbolDescription poison{
        IRInstrumentationFamily::address_sanitizer,
        IRInstrumentationRole::shadow_poisoning, true,
        "Exact AddressSanitizer shadow-poisoning helper."};
    constexpr RuntimeSymbolDescription unpoison{
        IRInstrumentationFamily::address_sanitizer,
        IRInstrumentationRole::shadow_unpoisoning, true,
        "Exact AddressSanitizer shadow-unpoisoning helper."};
    constexpr RuntimeSymbolDescription stack_lifetime{
        IRInstrumentationFamily::address_sanitizer,
        IRInstrumentationRole::stack_lifetime, true,
        "Exact AddressSanitizer stack-lifetime instrumentation helper."};
    constexpr RuntimeSymbolDescription ubsan{
        IRInstrumentationFamily::undefined_behavior_sanitizer,
        IRInstrumentationRole::undefined_behavior_diagnostic, true,
        "Exact UndefinedBehaviorSanitizer diagnostic handler."};

    if (name == "__asan_report_error" || name == "__asan_report_load_n" ||
        name == "__asan_report_store_n" ||
        name == "__asan_report_load1" || name == "__asan_report_load2" ||
        name == "__asan_report_load4" || name == "__asan_report_load8" ||
        name == "__asan_report_load16" || name == "__asan_report_store1" ||
        name == "__asan_report_store2" || name == "__asan_report_store4" ||
        name == "__asan_report_store8" || name == "__asan_report_store16" ||
        name == "__asan_report_load1_noabort" || name == "__asan_report_load2_noabort" ||
        name == "__asan_report_load4_noabort" || name == "__asan_report_load8_noabort" ||
        name == "__asan_report_load16_noabort" || name == "__asan_report_store1_noabort" ||
        name == "__asan_report_store2_noabort" || name == "__asan_report_store4_noabort" ||
        name == "__asan_report_store8_noabort" || name == "__asan_report_store16_noabort")
        return asan_report;

    if (name == "__asan_loadN" || name == "__asan_storeN" ||
        name == "__asan_load1" || name == "__asan_load2" ||
        name == "__asan_load4" || name == "__asan_load8" ||
        name == "__asan_load16" || name == "__asan_store1" ||
        name == "__asan_store2" || name == "__asan_store4" ||
        name == "__asan_store8" || name == "__asan_store16" ||
        name == "__asan_load1_noabort" || name == "__asan_load2_noabort" ||
        name == "__asan_load4_noabort" || name == "__asan_load8_noabort" ||
        name == "__asan_load16_noabort" || name == "__asan_store1_noabort" ||
        name == "__asan_store2_noabort" || name == "__asan_store4_noabort" ||
        name == "__asan_store8_noabort" || name == "__asan_store16_noabort" ||
        name == "__asan_exp_load1" || name == "__asan_exp_load2" ||
        name == "__asan_exp_load4" || name == "__asan_exp_load8" ||
        name == "__asan_exp_load16" || name == "__asan_exp_store1" ||
        name == "__asan_exp_store2" || name == "__asan_exp_store4" ||
        name == "__asan_exp_store8" || name == "__asan_exp_store16")
        return asan_check;

    if (has_numeric_suffix(name, "__asan_stack_malloc_", 0U, 10U) ||
        has_numeric_suffix(name, "__asan_stack_malloc_always_", 0U, 10U))
        return fake_stack_allocate;
    if (has_numeric_suffix(name, "__asan_stack_free_", 0U, 10U))
        return fake_stack_release;

    if (name == "__asan_set_shadow_00") return unpoison;
    if (name == "__asan_set_shadow_f1" || name == "__asan_set_shadow_f2" ||
        name == "__asan_set_shadow_f3" || name == "__asan_set_shadow_f5" ||
        name == "__asan_set_shadow_f8")
        return poison;

    if (name == "__asan_alloca_poison" || name == "__asan_poison_stack_memory")
        return poison;
    if (name == "__asan_allocas_unpoison" || name == "__asan_unpoison_stack_memory")
        return unpoison;
    if (name == "__asan_poison_memory_region")
        return RuntimeSymbolDescription{IRInstrumentationFamily::address_sanitizer,
            IRInstrumentationRole::shadow_poisoning, false,
            "AddressSanitizer public memory-region poisoning API; retained because application code may call it deliberately."};
    if (name == "__asan_unpoison_memory_region")
        return RuntimeSymbolDescription{IRInstrumentationFamily::address_sanitizer,
            IRInstrumentationRole::shadow_unpoisoning, false,
            "AddressSanitizer public memory-region unpoisoning API; retained because application code may call it deliberately."};
    if (name == "__asan_handle_no_return") return stack_lifetime;

    constexpr std::array<std::string_view, 17> ubsan_handlers{
        "__ubsan_handle_type_mismatch_v1",
        "__ubsan_handle_pointer_overflow",
        "__ubsan_handle_add_overflow",
        "__ubsan_handle_sub_overflow",
        "__ubsan_handle_mul_overflow",
        "__ubsan_handle_negate_overflow",
        "__ubsan_handle_divrem_overflow",
        "__ubsan_handle_shift_out_of_bounds",
        "__ubsan_handle_out_of_bounds",
        "__ubsan_handle_builtin_unreachable",
        "__ubsan_handle_missing_return",
        "__ubsan_handle_nonnull_arg",
        "__ubsan_handle_nonnull_return_v1",
        "__ubsan_handle_function_type_mismatch",
        "__ubsan_handle_alignment_assumption",
        "__ubsan_handle_vla_bound_not_positive",
        "__ubsan_handle_load_invalid_value"};
    if (std::find(ubsan_handlers.begin(), ubsan_handlers.end(), name) != ubsan_handlers.end())
        return ubsan;

    return std::nullopt;
}

[[nodiscard]] bool symbol_has_acceptable_seed(const IRFunctionRecord& function) noexcept
{
    return function.primary_seed_kind == IRFunctionSeedKind::function_symbol ||
        function.primary_seed_kind == IRFunctionSeedKind::exported_symbol;
}

[[nodiscard]] const IRCallGraphEdge* find_unique_direct_edge(
    const IRFunctionDiscoveryResult& discovery,
    IRFunctionId caller,
    IRSourceInstructionId source,
    bool& ambiguous) noexcept
{
    const IRCallGraphEdge* found = nullptr;
    ambiguous = false;
    for (const auto& edge : discovery.call_graph_edges)
    {
        if (edge.source_function != caller || edge.call_instruction != source ||
            edge.kind != IRCallGraphEdgeKind::direct_call)
            continue;
        if (found != nullptr)
        {
            ambiguous = true;
            return nullptr;
        }
        found = &edge;
    }
    return found;
}

[[nodiscard]] bool should_suppress(
    const RuntimeSymbolDescription& description,
    const IRInstrumentationNormalizationOptions& options) noexcept
{
    if (!description.suppressible || !options.create_source_intent_projection) return false;
    switch (description.family)
    {
        case IRInstrumentationFamily::address_sanitizer:
            if (description.role == IRInstrumentationRole::access_check ||
                description.role == IRInstrumentationRole::access_report)
                return options.suppress_address_sanitizer_checks_and_reports;
            return options.suppress_address_sanitizer_shadow_lifecycle;
        case IRInstrumentationFamily::undefined_behavior_sanitizer:
            return options.suppress_undefined_behavior_handlers;
    }
    return false;
}

[[nodiscard]] IRResult<void> validate_inputs(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRInstrumentationFunctionInput> functions,
    const IRInstrumentationNormalizationOptions& options)
{
    if (options.maximum_function_count == 0U || options.maximum_call_edge_count == 0U ||
        options.maximum_operation_count == 0U)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M17 analysis budgets must be non-zero."});
    if (functions.size() > options.maximum_function_count ||
        discovery.call_graph_edges.size() > options.maximum_call_edge_count ||
        module.operations().size() > options.maximum_operation_count)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M17 function, call-edge or operation budget exceeded."});

    const IRCFGVerifier cfg_verifier;
    if (!cfg_verifier.verify(module, discovery).succeeded())
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M17 requires verified function-discovery and call-graph input."});

    std::set<std::uint32_t> seen_functions;
    const IRSSAVerifier ssa_verifier;
    for (const auto& input : functions)
    {
        if (input.ssa == nullptr || !input.ssa->function.valid())
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "Every M17 input requires a valid SSA function."});
        if (!seen_functions.insert(input.ssa->function.value()).second)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M17 received duplicate function SSA input."});
        if (discovery.find_function(input.ssa->function) == nullptr ||
            !ssa_verifier.verify(module, *input.ssa).succeeded())
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M17 requires SSA verified against the supplied module and discovery graph."});
    }
    return {};
}

} // namespace

IRResult<IRInstrumentationNormalizationResult> IRInstrumentationNormalizer::analyze(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRInstrumentationFunctionInput> functions,
    const IRInstrumentationNormalizationOptions& options) const
{
    if (const auto valid = validate_inputs(module, discovery, functions, options); !valid)
        return std::unexpected(valid.error());

    IRInstrumentationNormalizationResult result;
    std::set<std::uint32_t> seen_operations;
    for (const auto& input : functions)
    {
        const auto& ssa = *input.ssa;
        ++result.statistics.functions_examined;
        const auto* function = discovery.find_function(ssa.function);
        if (function == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M17 function disappeared after input validation."});

        for (const auto& block : ssa.blocks)
        {
            std::vector<IROperationId> ordered = block.phi_operations;
            ordered.insert(ordered.end(), block.operations.begin(), block.operations.end());
            for (const auto operation_id : ordered)
            {
                if (!seen_operations.insert(operation_id.value()).second) continue;
                const auto* operation = module.find_operation(operation_id);
                if (operation == nullptr)
                    return std::unexpected(IRError{IRErrorCode::invalid_operation,
                        "M17 encountered a missing SSA operation."});
                ++result.statistics.operations_examined;
                if (operation->opcode != IROpcode::call) continue;
                ++result.statistics.call_operations_examined;

                const IRCallGraphEdge* matched_edge = nullptr;
                bool ambiguous_match = false;
                for (const auto source : operation->provenance.source_instructions)
                {
                    bool source_ambiguous = false;
                    const auto* candidate = find_unique_direct_edge(
                        discovery, ssa.function, source, source_ambiguous);
                    if (source_ambiguous || (candidate != nullptr && matched_edge != nullptr))
                    {
                        ambiguous_match = true;
                        matched_edge = nullptr;
                        break;
                    }
                    if (candidate != nullptr) matched_edge = candidate;
                }
                if (ambiguous_match)
                {
                    result.diagnostics.push_back(IRInstrumentationDiagnostic{
                        "Call operation has ambiguous direct-call source provenance.",
                        ssa.function, operation_id, std::nullopt});
                    continue;
                }
                if (matched_edge == nullptr) continue;
                ++result.statistics.direct_call_edges_matched;
                if (matched_edge->resolution != IRCallTargetResolution::resolved_function ||
                    !matched_edge->destination_function.has_value())
                    continue;

                const auto* target = discovery.find_function(*matched_edge->destination_function);
                if (target == nullptr || !symbol_has_acceptable_seed(*target)) continue;
                const auto description = classify_runtime_symbol(target->name);
                if (!description.has_value()) continue;

                const bool suppressed = should_suppress(*description, options) &&
                    !operation->result.has_value() && operation->additional_results.empty();
                IRInstrumentationCallEvidence evidence;
                evidence.caller = ssa.function;
                evidence.call_operation = operation_id;
                evidence.runtime_function = target->id;
                evidence.runtime_symbol = target->name;
                evidence.family = description->family;
                evidence.role = description->role;
                evidence.source_intent_suppressible = description->suppressible &&
                    !operation->result.has_value() && operation->additional_results.empty();
                evidence.suppressed_from_source_intent = suppressed;
                evidence.explanation = std::string(description->explanation);
                if (description->suppressible &&
                    (operation->result.has_value() || !operation->additional_results.empty()))
                    evidence.explanation +=
                        " The call produces a value, so it is retained in the source-intent projection.";
                result.recognized_calls.push_back(std::move(evidence));
                ++result.statistics.recognized_runtime_calls;
                if (description->family == IRInstrumentationFamily::address_sanitizer)
                    ++result.statistics.address_sanitizer_calls;
                else
                    ++result.statistics.undefined_behavior_sanitizer_calls;
                if (suppressed)
                {
                    result.source_intent_hidden_operations.push_back(operation_id);
                    ++result.statistics.source_intent_operations_hidden;
                }
            }
        }
    }

    std::sort(result.source_intent_hidden_operations.begin(),
        result.source_intent_hidden_operations.end());
    return result;
}

bool IRInstrumentationVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRInstrumentationVerificationReport IRInstrumentationVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    std::span<const IRInstrumentationFunctionInput> functions,
    const IRInstrumentationNormalizationResult& result,
    const IRInstrumentationNormalizationOptions& options) const
{
    IRInstrumentationVerificationReport report;
    const auto expected = IRInstrumentationNormalizer{}.analyze(
        module, discovery, functions, options);
    if (!expected)
    {
        report.diagnostics.push_back(IRInstrumentationDiagnostic{
            "M17 input verification/recomputation failed: " + expected.error().message,
            std::nullopt, std::nullopt, std::nullopt});
        return report;
    }
    if (*expected != result)
        report.diagnostics.push_back(IRInstrumentationDiagnostic{
            "M17 result differs from independent recomputation.",
            std::nullopt, std::nullopt, std::nullopt});
    return report;
}

std::string_view to_string(IRInstrumentationFamily family) noexcept
{
    switch (family)
    {
        case IRInstrumentationFamily::address_sanitizer: return "address_sanitizer";
        case IRInstrumentationFamily::undefined_behavior_sanitizer:
            return "undefined_behavior_sanitizer";
    }
    return "unknown";
}

std::string_view to_string(IRInstrumentationRole role) noexcept
{
    switch (role)
    {
        case IRInstrumentationRole::access_check: return "access_check";
        case IRInstrumentationRole::access_report: return "access_report";
        case IRInstrumentationRole::fake_stack_allocation: return "fake_stack_allocation";
        case IRInstrumentationRole::fake_stack_release: return "fake_stack_release";
        case IRInstrumentationRole::shadow_poisoning: return "shadow_poisoning";
        case IRInstrumentationRole::shadow_unpoisoning: return "shadow_unpoisoning";
        case IRInstrumentationRole::stack_lifetime: return "stack_lifetime";
        case IRInstrumentationRole::undefined_behavior_diagnostic:
            return "undefined_behavior_diagnostic";
    }
    return "unknown";
}

} // namespace e3fc::ir
