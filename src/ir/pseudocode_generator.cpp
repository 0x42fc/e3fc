#include "e3fc/ir/pseudocode_generator.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace e3fc::ir
{

namespace
{

[[nodiscard]] bool is_identifier(std::string_view value) noexcept
{
    if (value.empty()) return false;
    const auto first = static_cast<unsigned char>(value.front());
    if (!(std::isalpha(first) != 0 || value.front() == '_')) return false;
    return std::all_of(value.begin() + 1, value.end(), [](char character)
    {
        const auto converted = static_cast<unsigned char>(character);
        return std::isalnum(converted) != 0 || character == '_';
    });
}

[[nodiscard]] std::string sanitize_identifier(std::string_view input, std::string fallback)
{
    std::string result;
    result.reserve(input.size());
    for (const char character : input)
    {
        const auto converted = static_cast<unsigned char>(character);
        result.push_back(std::isalnum(converted) != 0 || character == '_'
            ? character : '_');
    }
    if (result.empty()) result = std::move(fallback);
    if (std::isdigit(static_cast<unsigned char>(result.front())) != 0)
        result.insert(0U, "fn_");
    return result;
}

[[nodiscard]] std::string unique_identifier(
    std::string candidate,
    std::unordered_set<std::string>& used)
{
    if (used.insert(candidate).second) return candidate;
    for (std::size_t suffix = 2U; suffix < std::numeric_limits<std::uint32_t>::max(); ++suffix)
    {
        std::string alternative = candidate + "_" + std::to_string(suffix);
        if (used.insert(alternative).second) return alternative;
    }
    return "generated_name";
}

[[nodiscard]] std::string hex_u64(std::uint64_t value)
{
    std::ostringstream stream;
    stream << "0x" << std::hex << std::uppercase << value;
    return stream.str();
}

[[nodiscard]] std::string type_name(const IRModule& module, IRTypeId type_id, bool& unknown)
{
    const auto* type = module.find_type(type_id);
    if (type == nullptr)
    {
        unknown = true;
        return "unknown_type";
    }
    switch (type->kind)
    {
        case IRTypeKind::void_type:
            return "void";
        case IRTypeKind::bit_vector:
        {
            if (type->bit_width == 1U) return "bool";
            const auto prefix = type->signedness == IntegerSignedness::signed_integer
                ? "std::int" : (type->signedness == IntegerSignedness::unsigned_integer
                    ? "std::uint" : "bits<");
            if (type->signedness == IntegerSignedness::signless)
            {
                unknown = true;
                return "bits<" + std::to_string(type->bit_width) + ">";
            }
            if (type->bit_width == 8U || type->bit_width == 16U ||
                type->bit_width == 32U || type->bit_width == 64U)
                return std::string(prefix) + std::to_string(type->bit_width) + "_t";
            unknown = true;
            return "bits<" + std::to_string(type->bit_width) + ">";
        }
        case IRTypeKind::floating_point:
            switch (type->floating_format)
            {
                case FloatingPointFormat::ieee_binary16: unknown = true; return "fp16_t";
                case FloatingPointFormat::bfloat16: unknown = true; return "bfloat16_t";
                case FloatingPointFormat::ieee_binary32: return "float";
                case FloatingPointFormat::ieee_binary64: return "double";
                case FloatingPointFormat::x87_extended80: return "long double";
                case FloatingPointFormat::ieee_binary128: unknown = true; return "fp128_t";
                case FloatingPointFormat::custom:
                case FloatingPointFormat::none:
                    unknown = true;
                    return "fp_bits<" + std::to_string(type->bit_width) + ">";
            }
            break;
        case IRTypeKind::pointer:
            return "void*";
        case IRTypeKind::vector:
        {
            const auto element = type_name(module, type->element_type, unknown);
            return "vector<" + element + ", " + std::to_string(type->element_count) + ">";
        }
        case IRTypeKind::mask:
            unknown = true;
            return "mask<" + std::to_string(type->bit_width) + ">";
        case IRTypeKind::memory_state:
            unknown = true;
            return "/* memory-state-token */ void";
    }
    unknown = true;
    return "unknown_type";
}

[[nodiscard]] std::string literal_text(const BitVectorLiteral& literal)
{
    std::ostringstream stream;
    stream << "bits<" << literal.bit_width << ">{0x";
    if (literal.words.empty()) return stream.str() + "0}";
    stream << std::hex << std::uppercase;
    for (std::size_t index = literal.words.size(); index > 0U; --index)
    {
        if (index != literal.words.size()) stream << std::setw(16) << std::setfill('0');
        stream << literal.words[index - 1U];
    }
    stream << "}";
    return stream.str();
}

[[nodiscard]] std::string render_constant_literal(
    const IRModule& module, const IRHIRExpression& expression)
{
    if (!expression.constant.has_value()) return "/* missing constant bits */";
    const auto& literal = *expression.constant;
    const auto* type = module.find_type(expression.type);
    if (type != nullptr && type->kind == IRTypeKind::bit_vector &&
        literal.bit_width == type->bit_width && literal.bit_width <= 64U &&
        !literal.words.empty())
    {
        std::uint64_t raw = literal.words.front();
        const auto width = literal.bit_width;
        if (width == 1U) return raw == 0U ? "false" : "true";
        if (width == 8U || width == 16U || width == 32U || width == 64U)
        {
            const std::uint64_t mask = width == 64U
                ? std::numeric_limits<std::uint64_t>::max()
                : ((std::uint64_t{1} << width) - 1U);
            raw &= mask;
            if (type->signedness == IntegerSignedness::signed_integer)
            {
                const std::uint64_t sign_bit = std::uint64_t{1} << (width - 1U);
                if ((raw & sign_bit) == 0U)
                    return "std::int" + std::to_string(width) + "_t{" + std::to_string(raw) + "}";
                const std::uint64_t magnitude = ((~raw) & mask) + 1U;
                if (width == 64U && magnitude == sign_bit)
                    return "std::int64_t{(-9223372036854775807LL - 1LL)}";
                return "std::int" + std::to_string(width) + "_t{-" +
                    std::to_string(magnitude) + (width == 64U ? "LL}" : "}");
            }
            if (type->signedness == IntegerSignedness::unsigned_integer)
                return "std::uint" + std::to_string(width) + "_t{" +
                    std::to_string(raw) + (width == 64U ? "ULL}" : "U}");
        }
    }
    return literal_text(literal);
}

[[nodiscard]] std::string opcode_operator(IROpcode opcode)
{
    switch (opcode)
    {
        case IROpcode::add:
        case IROpcode::floating_add: return "+";
        case IROpcode::subtract:
        case IROpcode::floating_subtract: return "-";
        case IROpcode::multiply:
        case IROpcode::floating_multiply: return "*";
        case IROpcode::unsigned_divide:
        case IROpcode::signed_divide:
        case IROpcode::floating_divide: return "/";
        case IROpcode::unsigned_remainder:
        case IROpcode::signed_remainder: return "%";
        case IROpcode::bit_and: return "&";
        case IROpcode::bit_or: return "|";
        case IROpcode::bit_xor: return "^";
        case IROpcode::shift_left: return "<<";
        case IROpcode::logical_shift_right:
        case IROpcode::arithmetic_shift_right: return ">>";
        case IROpcode::equal: return "==";
        case IROpcode::not_equal: return "!=";
        case IROpcode::unsigned_less_than:
        case IROpcode::signed_less_than: return "<";
        case IROpcode::unsigned_less_equal:
        case IROpcode::signed_less_equal: return "<=";
        case IROpcode::bit_and_not: return "&~";
        default: return {};
    }
}

[[nodiscard]] std::vector<const IRHIRExpressionOperand*> value_operands(
    const IRHIRExpression& expression)
{
    std::vector<const IRHIRExpressionOperand*> result;
    for (const auto& operand : expression.operands)
    {
        if (!operand.is_memory_state_token) result.push_back(&operand);
    }
    return result;
}

[[nodiscard]] std::vector<const IRHIRExpressionOperand*> value_operands(
    const IRHIRStatement& statement)
{
    std::vector<const IRHIRExpressionOperand*> result;
    for (const auto& operand : statement.operands)
    {
        if (!operand.is_memory_state_token) result.push_back(&operand);
    }
    return result;
}

struct HIRIndex
{
    std::unordered_map<std::uint32_t, const IRHIRExpression*> expressions;
    std::unordered_map<std::uint32_t, const IRHIRStatement*> statements;
    std::unordered_map<std::uint32_t, const IRHIRBlock*> blocks;
};

[[nodiscard]] IRResult<HIRIndex> index_hir(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRHIRFunctionResult& hir,
    const IRPseudocodeFunctionMetadata& metadata,
    const IRPseudocodeOptions& options)
{
    HIRIndex index;
    if (discovery.find_function(hir.function) == nullptr)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M19 HIR references a function absent from function discovery."});
    if (hir.blocks.size() > options.maximum_block_count ||
        hir.statements.size() > options.maximum_statement_count)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M19 block or statement budget exceeded."});

    for (const auto& expression : hir.expressions)
    {
        if (expression.id == 0U || !index.expressions.emplace(expression.id, &expression).second)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M19 HIR has a zero or duplicate expression ID."});
        if (module.find_type(expression.type) == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_type,
                "M19 HIR expression references an unknown IR type."});
        if (expression.result_value.has_value() && module.find_value(*expression.result_value) == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_value,
                "M19 HIR expression references a missing result value."});
        if (expression.source_operation.has_value() && module.find_operation(*expression.source_operation) == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_operation,
                "M19 HIR expression references a missing source operation."});
    }
    for (const auto& expression : hir.expressions)
    {
        for (const auto& operand : expression.operands)
        {
            if (module.find_value(operand.value) == nullptr)
                return std::unexpected(IRError{IRErrorCode::invalid_value,
                    "M19 HIR expression operand references a missing IR value."});
            if (operand.expression.has_value() && !index.expressions.contains(*operand.expression))
                return std::unexpected(IRError{IRErrorCode::invalid_argument,
                    "M19 HIR expression operand references a missing HIR expression."});
        }
    }
    for (const auto& statement : hir.statements)
    {
        if (statement.id == 0U || !index.statements.emplace(statement.id, &statement).second)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M19 HIR has a zero or duplicate statement ID."});
        if (module.find_operation(statement.source_operation) == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_operation,
                "M19 HIR statement references a missing source operation."});
        if (statement.result_expression.has_value() && !index.expressions.contains(*statement.result_expression))
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M19 HIR statement references a missing result expression."});
        for (const auto& operand : statement.operands)
        {
            if (module.find_value(operand.value) == nullptr)
                return std::unexpected(IRError{IRErrorCode::invalid_value,
                    "M19 HIR statement references a missing operand value."});
            if (operand.expression.has_value() && !index.expressions.contains(*operand.expression))
                return std::unexpected(IRError{IRErrorCode::invalid_argument,
                    "M19 HIR statement references a missing operand expression."});
        }
    }
    for (const auto& block : hir.blocks)
    {
        if (!index.blocks.emplace(block.source_block.value(), &block).second)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M19 HIR contains duplicate block IDs."});
        if (discovery.control_flow_graph.find_block(block.source_block) == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M19 HIR block is absent from the discovered CFG."});
        for (const auto statement : block.statements)
        {
            if (!index.statements.contains(statement))
                return std::unexpected(IRError{IRErrorCode::invalid_argument,
                    "M19 HIR block references a missing statement."});
        }
        if (block.branch_condition.has_value() && !index.expressions.contains(*block.branch_condition))
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M19 HIR block references a missing branch expression."});
        for (const auto& successor : block.successors)
        {
            if (successor.block.has_value() && !index.blocks.contains(successor.block->value()))
            {
                // HIR block arrays are not necessarily ordered, so this is checked below.
                continue;
            }
        }
    }
    std::unordered_set<std::uint32_t> listed_statements;
    for (const auto& block : hir.blocks)
    {
        for (const auto statement : block.statements)
        {
            if (!listed_statements.insert(statement).second)
                return std::unexpected(IRError{IRErrorCode::invalid_argument,
                    "M19 HIR statement is listed in more than one block."});
        }
        for (const auto& successor : block.successors)
        {
            if (successor.block.has_value() && !index.blocks.contains(successor.block->value()))
                return std::unexpected(IRError{IRErrorCode::invalid_argument,
                    "M19 HIR successor references a missing block."});
        }
    }
    if (listed_statements.size() != hir.statements.size())
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M19 HIR has statements that are not assigned to a block."});

    std::unordered_set<std::uint32_t> parameter_values;
    std::unordered_set<std::string> parameter_names;
    for (const auto& parameter : metadata.parameters)
    {
        if (!parameter.value.valid() || module.find_value(parameter.value) == nullptr ||
            !parameter_values.insert(parameter.value.value()).second ||
            !is_identifier(parameter.name) || !parameter_names.insert(parameter.name).second)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M19 parameter metadata contains an invalid value, name, or duplicate."});
    }
    if (metadata.function_name.has_value() && !is_identifier(*metadata.function_name))
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M19 function name must be a valid C/C++ identifier."});
    return index;
}

class Renderer
{
public:
    Renderer(const IRModule& module,
        const IRFunctionDiscoveryResult& discovery,
        const IRHIRFunctionResult& hir,
        const IRPseudocodeFunctionMetadata& metadata,
        const IRPseudocodeOptions& options,
        HIRIndex index)
        : module_(module), discovery_(discovery), hir_(hir), metadata_(metadata),
          options_(options), index_(std::move(index))
    {
    }

    [[nodiscard]] IRResult<IRPseudocodeResult> run()
    {
        result_.function = hir_.function;
        prepare_names();
        const auto* function = discovery_.find_function(hir_.function);
        if (function == nullptr)
            return std::unexpected(IRError{IRErrorCode::invalid_argument,
                "M19 function disappeared during rendering."});
        const std::string function_name = metadata_.function_name.value_or(
            is_identifier(function->name) ? function->name : "sub_" + hex_u64(function->entry_address).substr(2U));
        const auto return_type = infer_return_type();

        line("#include <cstdint>");
        line("/* e3fc reconstructed pseudocode; this is not recovered original source text. */");
        if (!metadata_.source_signature_verified)
            line("/* Function/parameter names and types are hypotheses unless supported by external metadata. */");
        if (result_.has_unknown_types && options_.include_uncertainty_comments)
            line("/* One or more IR types have unresolved signedness or source-language representation. */");

        std::vector<std::string> parameters;
        std::unordered_set<std::uint32_t> mapped_values;
        for (const auto& parameter : metadata_.parameters)
        {
            const auto* value = module_.find_value(parameter.value);
            if (value == nullptr) continue;
            const auto type = type_name(module_, value->type, result_.has_unknown_types);
            parameters.push_back(type + " " + parameter.name);
            mapped_values.insert(parameter.value.value());
            names_[parameter.value.value()] = parameter.name;
        }
        for (const auto& expression : hir_.expressions)
        {
            if (expression.kind != IRHIRExpressionKind::input_value || !expression.result_value.has_value())
                continue;
            if (mapped_values.contains(expression.result_value->value())) continue;
            const auto name = expression_name(expression);
            const auto type = type_name(module_, expression.type, result_.has_unknown_types);
            parameters.push_back(type + " " + name);
            mapped_values.insert(expression.result_value->value());
        }
        std::string result_type_text = return_type.has_value()
            ? type_name(module_, *return_type, result_.has_unknown_types) : "void";
        if (return_type_conflict_)
        {
            result_type_text = "auto /* conflicting return-value types; declaration unresolved */";
            result_.diagnostics.push_back("Return values have incompatible IR types; the source return type was not selected.");
            result_.has_unknown_types = true;
        }
        line(result_type_text + " " + function_name + "(" + join(parameters, ", ") + ")");
        line("{");
        indent_ = 1U;
        if (!metadata_.source_signature_verified && !parameters.empty())
            line("/* Incoming machine values are shown as parameters; their source-level ABI roles are not proven. */");
        if (result_.has_unknown_types && options_.include_uncertainty_comments)
            line("/* Some types use abstract bit-width notation because source signedness/type is not established. */");
        emit_input_comments(mapped_values);

        if (hir_.blocks.empty())
        {
            line("/* No reconstructed basic blocks are available. */");
        }
        else
        {
            emit_blocks();
        }
        indent_ = 0U;
        line("}");
        if (failed_) return std::unexpected(IRError{IRErrorCode::invalid_argument, failure_message_});
        result_.control_flow_fully_structured = result_.unstructured_blocks == 0U;
        return std::move(result_);
    }

private:
    void line(const std::string& text, std::optional<IRPseudocodeSourceMapEntry> map = std::nullopt)
    {
        if (failed_) return;
        const std::string output = std::string(indent_ * 4U, ' ') + text + "\n";
        if (output.size() > options_.maximum_output_bytes ||
            result_.text.size() > options_.maximum_output_bytes - output.size())
        {
            failed_ = true;
            failure_message_ = "M19 output byte budget exceeded.";
            return;
        }
        result_.text += output;
        ++line_number_;
        if (map.has_value())
        {
            map->first_line = line_number_;
            map->last_line = line_number_;
            result_.source_map.push_back(std::move(*map));
        }
    }

    [[nodiscard]] static std::string join(const std::vector<std::string>& values, std::string_view separator)
    {
        std::string result;
        for (std::size_t index = 0; index < values.size(); ++index)
        {
            if (index != 0U) result += separator;
            result += values[index];
        }
        return result;
    }

    void prepare_names()
    {
        std::unordered_set<std::string> used;
        for (const auto& parameter : metadata_.parameters)
        {
            names_[parameter.value.value()] = parameter.name;
            used.insert(parameter.name);
        }
        for (const auto& expression : hir_.expressions)
        {
            if (!expression.result_value.has_value()) continue;
            const auto id = expression.result_value->value();
            if (names_.contains(id)) continue;
            std::string preferred;
            if (expression.kind == IRHIRExpressionKind::input_value)
                preferred = is_identifier(expression.source_name)
                    ? sanitize_identifier(expression.source_name, "input_" + std::to_string(id))
                    : "input_" + std::to_string(id);
            else
                preferred = is_identifier(expression.source_name)
                    ? sanitize_identifier(expression.source_name, "value_" + std::to_string(id))
                    : "value_" + std::to_string(id);
            names_[id] = unique_identifier(std::move(preferred), used);
        }
    }

    [[nodiscard]] std::string expression_name(const IRHIRExpression& expression) const
    {
        if (expression.result_value.has_value())
        {
            const auto found = names_.find(expression.result_value->value());
            if (found != names_.end()) return found->second;
        }
        return "expression_" + std::to_string(expression.id);
    }

    [[nodiscard]] std::optional<IRTypeId> infer_return_type()
    {
        std::optional<IRTypeId> inferred;
        bool saw_void_return = false;
        bool saw_value_return = false;
        for (const auto& statement : hir_.statements)
        {
            if (statement.kind != IRHIRStatementKind::return_statement) continue;
            const auto operands = value_operands(statement);
            if (operands.empty())
            {
                saw_void_return = true;
                continue;
            }
            saw_value_return = true;
            if (operands.size() != 1U) return_type_conflict_ = true;
            for (const auto* operand : operands)
            {
                const auto* value = module_.find_value(operand->value);
                if (value == nullptr) continue;
                if (!inferred.has_value()) inferred = value->type;
                else if (*inferred != value->type) return_type_conflict_ = true;
            }
        }
        if (saw_void_return && saw_value_return) return_type_conflict_ = true;
        return inferred;
    }

    void emit_input_comments(const std::unordered_set<std::uint32_t>& mapped_values)
    {
        for (const auto& expression : hir_.expressions)
        {
            if (expression.kind != IRHIRExpressionKind::external_value || !expression.result_value.has_value())
                continue;
            if (mapped_values.contains(expression.result_value->value())) continue;
            line("/* External value " + expression_name(expression) +
                " is not defined in this function's HIR. */");
            result_.has_unsupported_operations = true;
        }
    }

    [[nodiscard]] std::string operand_text(const IRHIRExpressionOperand& operand, std::size_t depth)
    {
        if (!operand.expression.has_value())
        {
            const auto found = names_.find(operand.value.value());
            if (found != names_.end()) return found->second;
            return "unknown_value_" + std::to_string(operand.value.value());
        }
        return render_expression(*operand.expression, depth + 1U);
    }

    [[nodiscard]] std::string render_expression(IRHIRExpressionId id, std::size_t depth)
    {
        if (++expression_visits_ > options_.maximum_expression_visits)
        {
            failed_ = true;
            failure_message_ = "M19 expression visit budget exceeded.";
            return "/* expression budget exceeded */";
        }
        const auto found = index_.expressions.find(id);
        if (found == index_.expressions.end()) return "/* missing expression */";
        const auto& expression = *found->second;
        if (depth > options_.maximum_expression_depth)
        {
            result_.has_unsupported_operations = true;
            return "/* expression depth limit */ " + expression_name(expression);
        }
        if (active_expressions_.contains(id))
        {
            result_.has_unsupported_operations = true;
            return "/* cyclic expression */ " + expression_name(expression);
        }
        ++result_.expressions_rendered;
        if (expression.kind == IRHIRExpressionKind::input_value ||
            expression.kind == IRHIRExpressionKind::external_value)
            return expression_name(expression);
        if (expression.kind == IRHIRExpressionKind::constant && expression.constant.has_value())
            return render_constant_literal(module_, expression);
        if (expression.kind == IRHIRExpressionKind::unknown_value)
        {
            result_.has_unsupported_operations = true;
            return "unknown_value(" + std::to_string(expression.result_value.has_value()
                ? expression.result_value->value() : id) + ")";
        }

        active_expressions_.insert(id);
        const auto operands = value_operands(expression);
        std::vector<std::string> rendered;
        rendered.reserve(operands.size());
        for (const auto* operand : operands) rendered.push_back(operand_text(*operand, depth));
        std::string output;
        const auto unary = [&]() -> std::string
        {
            if (rendered.empty()) return "/* missing unary operand */";
            if (expression.opcode == IROpcode::negate) return "(-" + rendered[0] + ")";
            if (expression.opcode == IROpcode::bit_not) return "(~" + rendered[0] + ")";
            return std::string(to_string(expression.opcode.value_or(IROpcode::nop))) + "(" + rendered[0] + ")";
        };
        if (expression.kind == IRHIRExpressionKind::copy)
        {
            output = rendered.empty() ? "/* missing copy operand */" : rendered.front();
        }
        else if (expression.kind == IRHIRExpressionKind::unary_operation)
        {
            output = unary();
        }
        else if (expression.kind == IRHIRExpressionKind::comparison ||
                 expression.kind == IRHIRExpressionKind::binary_operation)
        {
            const auto op = expression.opcode.has_value() ? opcode_operator(*expression.opcode) : std::string{};
            if (op == "&~" && rendered.size() == 2U)
                output = "(" + rendered[0] + " & ~(" + rendered[1] + "))";
            else if (!op.empty() && rendered.size() >= 2U)
                output = "(" + rendered[0] + " " + op + " " + rendered[1] + ")";
            else if (expression.opcode == IROpcode::rotate_left || expression.opcode == IROpcode::rotate_right ||
                     expression.opcode == IROpcode::rotate_carry_left ||
                     expression.opcode == IROpcode::rotate_carry_right ||
                     expression.opcode == IROpcode::concat || expression.opcode == IROpcode::insert_bits ||
                     expression.opcode == IROpcode::extract_bits || expression.opcode == IROpcode::bit_field_extract ||
                     expression.opcode == IROpcode::parallel_bit_deposit ||
                     expression.opcode == IROpcode::parallel_bit_extract)
                output = std::string(to_string(*expression.opcode)) + "(" + join(rendered, ", ") + ")";
            else
            {
                output = "unknown_operation_" + std::to_string(expression.source_operation.has_value()
                    ? expression.source_operation->value() : id) + "(" + join(rendered, ", ") + ")";
                result_.has_unsupported_operations = true;
            }
        }
        else if (expression.kind == IRHIRExpressionKind::select)
        {
            if (rendered.size() == 3U)
                output = "(" + rendered[0] + " ? " + rendered[1] + " : " + rendered[2] + ")";
            else
            {
                output = "select(" + join(rendered, ", ") + ")";
                result_.has_unsupported_operations = true;
            }
        }
        else if (expression.kind == IRHIRExpressionKind::phi)
        {
            output = "phi_merge(" + join(rendered, ", ") + ")";
            result_.has_unsupported_operations = true;
        }
        else if (expression.kind == IRHIRExpressionKind::cast)
        {
            const auto target_type = type_name(module_, expression.type, result_.has_unknown_types);
            if (rendered.size() == 1U) output = "static_cast<" + target_type + ">(" + rendered[0] + ")";
            else output = "cast<" + target_type + ">(" + join(rendered, ", ") + ")";
        }
        else if (expression.kind == IRHIRExpressionKind::memory_load)
        {
            const auto target_type = type_name(module_, expression.type, result_.has_unknown_types);
            output = rendered.empty() ? "/* load address unresolved */" :
                "(*reinterpret_cast<" + target_type + "*>(" + rendered.back() + "))";
        }
        else if (expression.kind == IRHIRExpressionKind::call_result)
        {
            output = render_call_expression(expression, rendered);
        }
        else if (expression.kind == IRHIRExpressionKind::intrinsic)
        {
            const auto* operation = expression.source_operation.has_value()
                ? module_.find_operation(*expression.source_operation) : nullptr;
            std::string name = "intrinsic";
            if (operation != nullptr)
            {
                if (const auto* attributes = std::get_if<IRIntrinsicAttributes>(&operation->attributes))
                    if (!attributes->intrinsic_name.empty()) name = sanitize_identifier(attributes->intrinsic_name, "intrinsic");
                if (const auto* attributes = std::get_if<IRVectorOperationAttributes>(&operation->attributes))
                    if (!attributes->intrinsic_name.empty()) name = sanitize_identifier(attributes->intrinsic_name, "intrinsic");
                if (const auto* attributes = std::get_if<IRAVXVectorOperationAttributes>(&operation->attributes))
                    if (!attributes->intrinsic_name.empty()) name = sanitize_identifier(attributes->intrinsic_name, "intrinsic");
            }
            output = name + "(" + join(rendered, ", ") + ")";
        }
        else if (expression.kind == IRHIRExpressionKind::state_value)
        {
            output = "machine_state_" + expression_name(expression);
            result_.has_unsupported_operations = true;
        }
        else
        {
            output = "unknown_operation_" + std::to_string(expression.source_operation.has_value()
                ? expression.source_operation->value() : id) + "(" + join(rendered, ", ") + ")";
            result_.has_unsupported_operations = true;
        }
        active_expressions_.erase(id);
        if (!expression.fully_represented || expression.semantic_status != IRSemanticStatus::exact)
        {
            result_.has_unsupported_operations = true;
            if (options_.include_uncertainty_comments)
                output = "/* " + std::string(to_string(expression.semantic_status)) +
                    (expression.fully_represented ? " semantics */ " : "; operands incomplete */ ") + output;
        }
        return output;
    }

    [[nodiscard]] std::string render_call_expression(
        const IRHIRExpression& expression, const std::vector<std::string>& rendered)
    {
        const auto* operation = expression.source_operation.has_value()
            ? module_.find_operation(*expression.source_operation) : nullptr;
        if (operation == nullptr || rendered.empty())
        {
            result_.has_unsupported_operations = true;
            return "unknown_call(" + join(rendered, ", ") + ")";
        }
        std::string callee = rendered.front();
        const auto non_memory_operands = value_operands(expression);
        if (!non_memory_operands.empty())
        {
            const auto* target_value = module_.find_value(non_memory_operands.front()->value);
            if (target_value != nullptr && target_value->constant.has_value() &&
                target_value->constant->bit_width <= 64U && !target_value->constant->words.empty())
            {
                const auto* target = discovery_.find_function_at(target_value->constant->words.front());
                if (target != nullptr && is_identifier(target->name)) callee = target->name;
            }
        }
        std::vector<std::string> arguments;
        if (rendered.size() > 1U) arguments.assign(rendered.begin() + 1, rendered.end());
        return callee + "(" + join(arguments, ", ") + ")";
    }

    [[nodiscard]] IRPseudocodeSourceMapEntry source_map_for(
        const IRProvenance& provenance,
        std::optional<IRHIRStatementId> statement = std::nullopt,
        std::optional<IRHIRExpressionId> expression = std::nullopt) const
    {
        IRPseudocodeSourceMapEntry entry;
        entry.statement = statement;
        entry.expression = expression;
        entry.source_instructions = provenance.source_instructions;
        return entry;
    }

    [[nodiscard]] std::string provenance_suffix(
        const std::vector<IRSourceInstructionId>& source_instructions) const
    {
        if (!options_.include_source_addresses || source_instructions.empty()) return {};
        std::vector<std::string> addresses;
        std::unordered_set<std::uint32_t> seen;
        for (const auto source_id : source_instructions)
        {
            if (!seen.insert(source_id.value()).second) continue;
            const auto* source = module_.find_source_instruction(source_id);
            if (source != nullptr) addresses.push_back(hex_u64(source->virtual_address));
        }
        if (addresses.empty()) return {};
        return " // source: " + join(addresses, ", ");
    }

    void collect_expression_sources(
        IRHIRExpressionId id,
        std::vector<IRSourceInstructionId>& sources,
        std::unordered_set<std::uint32_t>& visited) const
    {
        if (!visited.insert(id).second) return;
        const auto found = index_.expressions.find(id);
        if (found == index_.expressions.end()) return;
        const auto& expression = *found->second;
        sources.insert(sources.end(), expression.provenance.source_instructions.begin(),
            expression.provenance.source_instructions.end());
        for (const auto* operand : value_operands(expression))
            if (operand->expression.has_value())
                collect_expression_sources(*operand->expression, sources, visited);
    }

    [[nodiscard]] std::vector<std::string> rendered_statement_operands(const IRHIRStatement& statement)
    {
        std::vector<std::string> rendered;
        for (const auto* operand : value_operands(statement))
            rendered.push_back(operand_text(*operand, 0U));
        return rendered;
    }

    void emit_statement(const IRHIRStatement& statement)
    {
        const auto operands = rendered_statement_operands(statement);
        const auto* operation = module_.find_operation(statement.source_operation);
        std::vector<IRSourceInstructionId> statement_sources = statement.provenance.source_instructions;
        std::unordered_set<std::uint32_t> source_expression_visits;
        for (const auto* operand : value_operands(statement))
            if (operand->expression.has_value())
                collect_expression_sources(*operand->expression, statement_sources, source_expression_visits);
        if (statement.result_expression.has_value())
            collect_expression_sources(*statement.result_expression, statement_sources, source_expression_visits);
        const auto suffix = provenance_suffix(statement_sources);
        std::string text;
        switch (statement.kind)
        {
            case IRHIRStatementKind::memory_load:
            {
                if (statement.result_expression.has_value() && !operands.empty())
                {
                    const auto* expression = index_.expressions.at(*statement.result_expression);
                    const auto target_type = type_name(module_, expression->type, result_.has_unknown_types);
                    text = target_type + " " + expression_name(*expression) +
                        " = (*reinterpret_cast<" + target_type + "*>(" + operands.back() + "));";
                }
                else text = "/* memory load with unresolved address or result */";
                break;
            }
            case IRHIRStatementKind::memory_store:
                if (operands.size() >= 2U)
                {
                    const auto* data_value = module_.find_value(value_operands(statement).back()->value);
                    const auto data_type = data_value != nullptr
                        ? type_name(module_, data_value->type, result_.has_unknown_types) : "unknown_type";
                    text = "*reinterpret_cast<" + data_type + "*>(" + operands[0] + ") = " + operands[1] + ";";
                }
                else text = "/* incomplete memory store */";
                break;
            case IRHIRStatementKind::conditional_store:
                if (operands.size() >= 3U)
                {
                    const auto* data_value = module_.find_value(value_operands(statement)[1U]->value);
                    const auto data_type = data_value != nullptr
                        ? type_name(module_, data_value->type, result_.has_unknown_types) : "unknown_type";
                    text = "if (" + operands[2] + ") *reinterpret_cast<" +
                        data_type + "*>(" + operands[0] + ") = " + operands[1] + ";";
                }
                else text = "/* incomplete conditional store */";
                break;
            case IRHIRStatementKind::atomic_memory_operation:
                text = "/* atomic memory operation retained; exact source construct not reconstructed */ " +
                    std::string(operation != nullptr ? to_string(operation->opcode) : "atomic") +
                    "(" + join(operands, ", ") + ");";
                result_.has_unsupported_operations = true;
                break;
            case IRHIRStatementKind::call:
            {
                if (statement.result_expression.has_value())
                {
                    const auto* expression = index_.expressions.at(*statement.result_expression);
                    const auto type = type_name(module_, expression->type, result_.has_unknown_types);
                    text = type + " " + expression_name(*expression) + " = " +
                        render_expression(*statement.result_expression, 0U) + ";";
                }
                else if (!operands.empty())
                {
                    std::vector<std::string> arguments(operands.begin() + 1, operands.end());
                    text = operands.front() + "(" + join(arguments, ", ") + ");";
                }
                else text = "/* call with unresolved target */;";
                break;
            }
            case IRHIRStatementKind::return_statement:
                if (operands.empty()) text = "return;";
                else if (operands.size() == 1U) text = "return " + operands.front() + ";";
                else
                {
                    text = "return /* multiple return values not expressible as one C/C++ return */;";
                    result_.has_unsupported_operations = true;
                }
                break;
            case IRHIRStatementKind::architectural_state_write:
                text = "/* architectural state write retained: " +
                    std::string(operation != nullptr ? to_string(operation->opcode) : "unknown") +
                    "(" + join(operands, ", ") + ") */;";
                result_.has_unsupported_operations = true;
                break;
            case IRHIRStatementKind::intrinsic_effect:
            {
                std::string name = "intrinsic_effect";
                if (operation != nullptr)
                {
                    if (const auto* attributes = std::get_if<IRIntrinsicAttributes>(&operation->attributes))
                        if (!attributes->intrinsic_name.empty()) name = sanitize_identifier(attributes->intrinsic_name, name);
                }
                text = name + "(" + join(operands, ", ") + ");";
                break;
            }
            case IRHIRStatementKind::unknown_effect:
                text = "/* unknown effect retained";
                if (operation != nullptr)
                {
                    if (const auto* attributes = std::get_if<IRUnknownEffectAttributes>(&operation->attributes))
                        if (!attributes->reason.empty()) text += ": " + attributes->reason;
                }
                text += " */;";
                result_.has_unsupported_operations = true;
                break;
            case IRHIRStatementKind::other_effect:
                text = "/* effect retained: " +
                    std::string(operation != nullptr ? to_string(operation->opcode) : "unknown") +
                    "(" + join(operands, ", ") + ") */;";
                result_.has_unsupported_operations = true;
                break;
        }
        if (statement.semantic_status != IRSemanticStatus::exact && options_.include_uncertainty_comments)
            text = "/* " + std::string(to_string(statement.semantic_status)) + " semantics */ " + text;
        IRPseudocodeSourceMapEntry map = source_map_for(statement.provenance, statement.id);
        line(text + suffix, std::move(map));
        std::unordered_set<std::uint32_t> mapped_expressions;
        for (const auto* operand : value_operands(statement))
        {
            if (operand->expression.has_value())
                append_expression_source_map(*operand->expression, mapped_expressions);
        }
        if (statement.result_expression.has_value())
            append_expression_source_map(*statement.result_expression, mapped_expressions);
        ++result_.statements_rendered;
    }

    void append_expression_source_map(
        IRHIRExpressionId id, std::unordered_set<std::uint32_t>& visited)
    {
        if (!visited.insert(id).second) return;
        const auto found = index_.expressions.find(id);
        if (found == index_.expressions.end()) return;
        const auto& expression = *found->second;
        IRPseudocodeSourceMapEntry entry = source_map_for(expression.provenance,
            std::nullopt, expression.id);
        entry.first_line = line_number_;
        entry.last_line = line_number_;
        result_.source_map.push_back(std::move(entry));
        for (const auto* operand : value_operands(expression))
            if (operand->expression.has_value())
                append_expression_source_map(*operand->expression, visited);
    }

    [[nodiscard]] const IRHIRSuccessor* successor_of_kind(
        const IRHIRBlock& block, IRControlFlowEdgeKind kind) const
    {
        const auto found = std::find_if(block.successors.begin(), block.successors.end(),
            [kind](const IRHIRSuccessor& successor) { return successor.edge_kind == kind; });
        return found == block.successors.end() ? nullptr : &*found;
    }

    [[nodiscard]] bool simple_arm(
        IRBasicBlockId arm, IRBasicBlockId merge, IRBasicBlockId header) const
    {
        const auto found = index_.blocks.find(arm.value());
        if (found == index_.blocks.end()) return false;
        const auto& block = *found->second;
        if (block.terminator_kind == IRDecodedFlowKind::conditional_branch ||
            block.terminator_kind == IRDecodedFlowKind::indirect_branch ||
            block.terminator_kind == IRDecodedFlowKind::unknown_control_transfer ||
            block.successors.size() != 1U || !block.successors.front().block.has_value() ||
            *block.successors.front().block != merge ||
            block.successors.front().resolution != IRTargetResolution::resolved_block ||
            !block.successors.front().executable_by_dataflow)
            return false;
        for (const auto& candidate : hir_.blocks)
        {
            for (const auto& successor : candidate.successors)
            {
                if (successor.block == arm && candidate.source_block != header) return false;
            }
        }
        for (const auto& construct : hir_.control_constructs)
            if (construct.header == arm) return false;
        return true;
    }

    [[nodiscard]] const IRHIRControlConstruct* simple_conditional_construct(
        const IRHIRBlock& block) const
    {
        const auto found = std::find_if(hir_.control_constructs.begin(), hir_.control_constructs.end(),
            [&](const IRHIRControlConstruct& item)
            {
                return item.header == block.source_block && item.structurally_complete &&
                    item.condition.has_value() && item.merge_block.has_value() &&
                    (item.kind == IRHIRControlConstructKind::if_then ||
                     item.kind == IRHIRControlConstructKind::if_then_else);
            });
        if (found == hir_.control_constructs.end() ||
            !found->true_successor.has_value() || !found->false_successor.has_value()) return nullptr;
        const auto true_block = *found->true_successor;
        const auto false_block = *found->false_successor;
        const auto merge = *found->merge_block;
        const auto has_executable_edge = [&](IRBasicBlockId destination)
        {
            return std::any_of(block.successors.begin(), block.successors.end(),
                [&](const IRHIRSuccessor& edge)
                {
                    return edge.block == destination &&
                        edge.resolution == IRTargetResolution::resolved_block &&
                        edge.executable_by_dataflow;
                });
        };
        if (!has_executable_edge(true_block) || !has_executable_edge(false_block)) return nullptr;
        const bool true_empty = true_block == merge;
        const bool false_empty = false_block == merge;
        if (found->kind == IRHIRControlConstructKind::if_then_else)
        {
            if (true_empty || false_empty || !simple_arm(true_block, merge, block.source_block) ||
                !simple_arm(false_block, merge, block.source_block)) return nullptr;
            return &*found;
        }
        if (true_empty == false_empty) return nullptr;
        const auto arm = true_empty ? false_block : true_block;
        return simple_arm(arm, merge, block.source_block) ? &*found : nullptr;
    }

    [[nodiscard]] std::optional<IRBasicBlockId> simple_loop_body(
        const IRHIRBlock& block, const IRHIRControlConstruct& construct) const
    {
        if (!construct.structurally_complete || !construct.condition.has_value() ||
            !construct.loop_exit.has_value() || !construct.true_successor.has_value() ||
            !construct.false_successor.has_value() || construct.member_blocks.size() != 2U)
            return std::nullopt;
        const auto true_block = *construct.true_successor;
        const auto false_block = *construct.false_successor;
        const auto has_executable_edge = [&](IRBasicBlockId destination)
        {
            return std::any_of(block.successors.begin(), block.successors.end(),
                [&](const IRHIRSuccessor& edge)
                {
                    return edge.block == destination &&
                        edge.resolution == IRTargetResolution::resolved_block &&
                        edge.executable_by_dataflow;
                });
        };
        if (!has_executable_edge(true_block) || !has_executable_edge(false_block)) return std::nullopt;
        const bool true_inside = std::find(construct.member_blocks.begin(), construct.member_blocks.end(),
            true_block) != construct.member_blocks.end();
        const bool false_inside = std::find(construct.member_blocks.begin(), construct.member_blocks.end(),
            false_block) != construct.member_blocks.end();
        if (true_inside == false_inside) return std::nullopt;
        const auto body = true_inside ? true_block : false_block;
        const auto body_found = index_.blocks.find(body.value());
        if (body_found == index_.blocks.end()) return std::nullopt;
        const auto& body_block = *body_found->second;
        if (body_block.successors.size() != 1U || !body_block.successors.front().block.has_value() ||
            *body_block.successors.front().block != block.source_block ||
            body_block.successors.front().resolution != IRTargetResolution::resolved_block ||
            !body_block.successors.front().executable_by_dataflow ||
            body_block.terminator_kind == IRDecodedFlowKind::conditional_branch ||
            body_block.terminator_kind == IRDecodedFlowKind::indirect_branch ||
            body_block.terminator_kind == IRDecodedFlowKind::unknown_control_transfer)
            return std::nullopt;
        for (const auto& candidate : hir_.blocks)
        {
            for (const auto& successor : candidate.successors)
            {
                if (successor.block == body && candidate.source_block != block.source_block)
                    return std::nullopt;
            }
        }
        return body;
    }

    void emit_arm(IRBasicBlockId id)
    {
        const auto found = index_.blocks.find(id.value());
        if (found == index_.blocks.end()) return;
        for (const auto statement_id : found->second->statements)
        {
            const auto statement = index_.statements.find(statement_id);
            if (statement != index_.statements.end()) emit_statement(*statement->second);
        }
    }

    [[nodiscard]] bool emit_structured_conditional(const IRHIRBlock& block)
    {
        const auto* construct = simple_conditional_construct(block);
        if (construct == nullptr) return false;
        const auto true_block = *construct->true_successor;
        const auto false_block = *construct->false_successor;
        const auto merge = *construct->merge_block;
        const bool true_empty = true_block == merge;
        const auto condition = render_expression(*construct->condition, 0U);
        if (construct->kind == IRHIRControlConstructKind::if_then_else)
        {
            line("if (" + condition + ")");
            line("{");
            ++indent_;
            emit_arm(true_block);
            --indent_;
            line("}");
            line("else");
            line("{");
            ++indent_;
            emit_arm(false_block);
            --indent_;
            line("}");
            consumed_blocks_.insert(true_block.value());
            consumed_blocks_.insert(false_block.value());
            ++result_.structured_conditionals;
            return true;
        }
        const auto arm = true_empty ? false_block : true_block;
        line(true_empty ? "if (!(" + condition + "))" : "if (" + condition + ")");
        line("{");
        ++indent_;
        emit_arm(arm);
        --indent_;
        line("}");
        consumed_blocks_.insert(arm.value());
        ++result_.structured_conditionals;
        return true;
    }

    [[nodiscard]] bool emit_structured_loop(const IRHIRBlock& block)
    {
        const auto construct = std::find_if(hir_.control_constructs.begin(), hir_.control_constructs.end(),
            [&](const IRHIRControlConstruct& item)
            {
                return item.header == block.source_block &&
                    item.kind == IRHIRControlConstructKind::while_loop;
            });
        if (construct == hir_.control_constructs.end()) return false;
        const auto body = simple_loop_body(block, *construct);
        if (!body.has_value()) return false;
        const bool true_inside = std::find(construct->member_blocks.begin(), construct->member_blocks.end(),
            *construct->true_successor) != construct->member_blocks.end();
        auto condition = render_expression(*construct->condition, 0U);
        if (!true_inside) condition = "!(" + condition + ")";
        line("while (" + condition + ")");
        line("{");
        ++indent_;
        emit_arm(*body);
        --indent_;
        line("}");
        consumed_blocks_.insert(body->value());
        ++result_.structured_loops;
        return true;
    }

    [[nodiscard]] std::string block_label(IRBasicBlockId block) const
    {
        return "block_" + std::to_string(block.value());
    }

    void emit_fallback_terminator(const IRHIRBlock& block, std::optional<std::uint32_t> next_block)
    {
        if (block.terminator_kind == IRDecodedFlowKind::conditional_branch)
        {
            const auto* taken = successor_of_kind(block, IRControlFlowEdgeKind::conditional_taken);
            const auto* fallthrough = successor_of_kind(block, IRControlFlowEdgeKind::fallthrough);
            if (block.branch_condition.has_value() && taken != nullptr && fallthrough != nullptr &&
                taken->block.has_value() && fallthrough->block.has_value() &&
                taken->resolution == IRTargetResolution::resolved_block &&
                fallthrough->resolution == IRTargetResolution::resolved_block)
            {
                line("if (" + render_expression(*block.branch_condition, 0U) + ") goto " +
                    block_label(*taken->block) + "; else goto " + block_label(*fallthrough->block) + ";");
            }
            else
            {
                line("/* unresolved conditional branch; condition or destination is incomplete. */");
                result_.diagnostics.push_back("A conditional branch could not be rendered as a complete conditional transfer.");
            }
            ++result_.unstructured_blocks;
            return;
        }
        if (block.terminator_kind == IRDecodedFlowKind::direct_branch)
        {
            const auto found = std::find_if(block.successors.begin(), block.successors.end(),
                [](const IRHIRSuccessor& edge)
                {
                    return edge.edge_kind == IRControlFlowEdgeKind::direct_branch && edge.block.has_value() &&
                        edge.resolution == IRTargetResolution::resolved_block;
                });
            if (found != block.successors.end())
            {
                const bool is_next = next_block.has_value() && found->block->value() == *next_block;
                if (!is_next) line("goto " + block_label(*found->block) + ";");
            }
            else line("/* unresolved direct branch target retained in HIR. */");
            ++result_.unstructured_blocks;
            return;
        }
        if (block.terminator_kind == IRDecodedFlowKind::indirect_branch ||
            block.terminator_kind == IRDecodedFlowKind::unknown_control_transfer)
        {
            line("/* unresolved indirect/unknown control transfer; target not guessed. */");
            ++result_.unstructured_blocks;
            return;
        }
        if (block.terminator_kind == IRDecodedFlowKind::trap || block.terminator_kind == IRDecodedFlowKind::halt)
        {
            line(block.terminator_kind == IRDecodedFlowKind::trap
                ? "/* trap instruction */" : "/* halt instruction */");
            return;
        }
        if (block.terminator_kind == IRDecodedFlowKind::ordinary && block.successors.size() == 1U &&
            block.successors.front().block.has_value() &&
            (!next_block.has_value() || block.successors.front().block->value() != *next_block))
        {
            line("goto " + block_label(*block.successors.front().block) + ";");
            ++result_.unstructured_blocks;
        }
        const bool has_unresolved_edge = std::any_of(block.successors.begin(), block.successors.end(),
            [](const IRHIRSuccessor& successor)
            {
                if (successor.edge_kind == IRControlFlowEdgeKind::return_exit ||
                    successor.edge_kind == IRControlFlowEdgeKind::trap_exit ||
                    successor.edge_kind == IRControlFlowEdgeKind::halt_exit)
                    return false;
                return !successor.block.has_value() ||
                    successor.resolution != IRTargetResolution::resolved_block;
            });
        if (has_unresolved_edge)
        {
            line("/* block has one or more unresolved outgoing CFG edges. */");
            ++result_.unstructured_blocks;
        }
    }

    void prepare_label_targets()
    {
        std::unordered_map<std::uint32_t, std::size_t> positions;
        for (std::size_t index = 0; index < hir_.blocks.size(); ++index)
            positions.emplace(hir_.blocks[index].source_block.value(), index);
        for (std::size_t position = 0; position < hir_.blocks.size(); ++position)
        {
            const auto& block = hir_.blocks[position];
            if (simple_loop_construct_for_labels(block) || simple_conditional_construct(block) != nullptr)
                continue;
            const std::optional<std::uint32_t> next = position + 1U < hir_.blocks.size()
                ? std::optional<std::uint32_t>(hir_.blocks[position + 1U].source_block.value()) : std::nullopt;
            if (block.terminator_kind == IRDecodedFlowKind::conditional_branch)
            {
                for (const auto& successor : block.successors)
                    if (successor.block.has_value() &&
                        successor.resolution == IRTargetResolution::resolved_block)
                        label_targets_.insert(successor.block->value());
            }
            else if (block.terminator_kind == IRDecodedFlowKind::direct_branch)
            {
                for (const auto& successor : block.successors)
                {
                    if (successor.edge_kind == IRControlFlowEdgeKind::direct_branch &&
                        successor.block.has_value() &&
                        successor.resolution == IRTargetResolution::resolved_block &&
                        (!next.has_value() || successor.block->value() != *next))
                        label_targets_.insert(successor.block->value());
                }
            }
            else if (block.terminator_kind == IRDecodedFlowKind::ordinary && block.successors.size() == 1U)
            {
                const auto& successor = block.successors.front();
                if (successor.block.has_value() &&
                    successor.resolution == IRTargetResolution::resolved_block &&
                    (!next.has_value() || successor.block->value() != *next))
                    label_targets_.insert(successor.block->value());
            }
        }
    }

    [[nodiscard]] bool simple_loop_construct_for_labels(const IRHIRBlock& block) const
    {
        const auto construct = std::find_if(hir_.control_constructs.begin(), hir_.control_constructs.end(),
            [&](const IRHIRControlConstruct& item)
            {
                return item.header == block.source_block &&
                    item.kind == IRHIRControlConstructKind::while_loop;
            });
        return construct != hir_.control_constructs.end() &&
            simple_loop_body(block, *construct).has_value();
    }

    void emit_blocks()
    {
        prepare_label_targets();
        std::vector<std::uint32_t> order;
        order.reserve(hir_.blocks.size());
        for (const auto& block : hir_.blocks) order.push_back(block.source_block.value());
        for (std::size_t position = 0; position < hir_.blocks.size(); ++position)
        {
            const auto& block = hir_.blocks[position];
            const auto block_id = block.source_block.value();
            if (consumed_blocks_.contains(block_id)) continue;
            if (label_targets_.contains(block_id))
            {
                line(block_label(block.source_block) + ":");
                line(";");
            }
            for (const auto statement_id : block.statements)
            {
                const auto statement = index_.statements.find(statement_id);
                if (statement == index_.statements.end()) continue;
                emit_statement(*statement->second);
            }
            bool structured = false;
            if (options_.prefer_simple_structured_control_flow)
            {
                structured = emit_structured_loop(block);
                if (!structured) structured = emit_structured_conditional(block);
            }
            if (!structured)
            {
                const std::optional<std::uint32_t> next = position + 1U < order.size()
                    ? std::optional<std::uint32_t>(order[position + 1U]) : std::nullopt;
                emit_fallback_terminator(block, next);
            }
            const bool unresolved_edge = std::any_of(block.successors.begin(), block.successors.end(),
                [](const IRHIRSuccessor& successor)
                {
                    if (successor.edge_kind == IRControlFlowEdgeKind::return_exit ||
                        successor.edge_kind == IRControlFlowEdgeKind::trap_exit ||
                        successor.edge_kind == IRControlFlowEdgeKind::halt_exit)
                        return false;
                    return !successor.block.has_value() ||
                        successor.resolution != IRTargetResolution::resolved_block;
                });
            if (unresolved_edge && options_.include_uncertainty_comments)
                line("/* control-flow reconstruction incomplete for this block. */");
        }
        for (const auto& construct : hir_.control_constructs)
        {
            if (!construct.structurally_complete)
            {
                line("/* Unstructured region retained: " + construct.explanation + " */");
                ++result_.unstructured_blocks;
            }
        }
    }

    const IRModule& module_;
    const IRFunctionDiscoveryResult& discovery_;
    const IRHIRFunctionResult& hir_;
    const IRPseudocodeFunctionMetadata& metadata_;
    const IRPseudocodeOptions& options_;
    HIRIndex index_;
    IRPseudocodeResult result_;
    std::unordered_map<std::uint32_t, std::string> names_;
    std::unordered_set<std::uint32_t> active_expressions_;
    std::unordered_set<std::uint32_t> consumed_blocks_;
    std::unordered_set<std::uint32_t> label_targets_;
    std::size_t expression_visits_ = 0U;
    std::size_t line_number_ = 0U;
    std::size_t indent_ = 0U;
    bool return_type_conflict_ = false;
    bool failed_ = false;
    std::string failure_message_;
};

} // namespace

IRResult<IRPseudocodeResult> IRPseudocodeGenerator::generate(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRHIRFunctionResult& hir,
    const IRPseudocodeFunctionMetadata& metadata,
    const IRPseudocodeOptions& options) const
{
    if (options.maximum_output_bytes == 0U || options.maximum_expression_depth == 0U ||
        options.maximum_expression_visits == 0U || options.maximum_statement_count == 0U ||
        options.maximum_block_count == 0U)
        return std::unexpected(IRError{IRErrorCode::invalid_argument,
            "M19 resource limits must be non-zero."});
    auto index = index_hir(module, discovery, hir, metadata, options);
    if (!index) return std::unexpected(index.error());
    return Renderer(module, discovery, hir, metadata, options, std::move(*index)).run();
}

bool IRPseudocodeVerificationReport::succeeded() const noexcept
{
    return diagnostics.empty();
}

IRPseudocodeVerificationReport IRPseudocodeVerifier::verify(
    const IRModule& module,
    const IRFunctionDiscoveryResult& discovery,
    const IRHIRFunctionResult& hir,
    const IRPseudocodeResult& result,
    const IRPseudocodeFunctionMetadata& metadata,
    const IRPseudocodeOptions& options) const
{
    IRPseudocodeVerificationReport report;
    const auto expected = IRPseudocodeGenerator{}.generate(module, discovery, hir, metadata, options);
    if (!expected)
    {
        report.diagnostics.push_back("M19 source inputs are invalid: " + expected.error().message);
        return report;
    }
    if (*expected != result)
        report.diagnostics.push_back("M19 output or source map differs from deterministic regeneration.");
    if (result.text.empty() || result.text.back() != '\n')
        report.diagnostics.push_back("M19 output is empty or is not newline-terminated.");
    for (const auto& entry : result.source_map)
    {
        if (entry.first_line == 0U || entry.last_line < entry.first_line)
        {
            report.diagnostics.push_back("M19 source map contains an invalid line range.");
            break;
        }
    }
    return report;
}

} // namespace e3fc::ir
