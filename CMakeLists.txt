cmake_minimum_required(VERSION 3.20)

project(e3fc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)


# ============================================================
# IR library
# ============================================================

add_library(e3fc_ir STATIC

    src/ir/ir.cpp
    src/ir/ir_verifier.cpp
    src/ir/x86_64_state.cpp

    src/ir/function_discovery.cpp
    src/ir/x86_64_lifter.cpp
    src/ir/x86_64_legacy_fp_lifter.cpp
    src/ir/x86_64_avx_lifter.cpp

    src/ir/ssa.cpp
    src/ir/dataflow.cpp

    src/ir/abi_recovery.cpp
    src/ir/stack_frame_recovery.cpp
    src/ir/interprocedural.cpp

    src/ir/indirect_call_analysis.cpp

    src/ir/memory_points_to.cpp
    src/ir/mutable_memory_points_to.cpp
    src/ir/memory_object_analysis.cpp

    src/ir/instrumentation_normalization.cpp
    src/ir/high_level_reconstruction.cpp
    src/ir/pseudocode_generator.cpp
)

target_include_directories(e3fc_ir
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)


# ============================================================
# Main e3fc executable
# ============================================================

add_executable(e3fc

    src/main.cpp
    src/architecture/x86_64/decoder.cpp
)

target_link_libraries(e3fc
    PRIVATE
        e3fc_ir
)


# ============================================================
# Compiler warnings
# ============================================================

function(e3fc_apply_warnings target)

    if(MSVC)

        target_compile_options(${target} PRIVATE
            /W4
            /permissive-
        )

    else()

        target_compile_options(${target} PRIVATE
            -Wall
            -Wextra
            -Wpedantic
        )

    endif()

endfunction()

e3fc_apply_warnings(e3fc_ir)
e3fc_apply_warnings(e3fc)