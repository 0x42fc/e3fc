
#pragma once

#include <cstddef>
#include <cstdint>

namespace e3fc::formats::elf {

// Standard ELF dynamic entry tags.
enum class ElfDynamicTag : std::int64_t {
    null_entry             = 0,
    needed                 = 1,
    plt_relocation_size    = 2,
    plt_got                = 3,
    hash_table             = 4,
    string_table           = 5,
    symbol_table           = 6,
    rela_table             = 7,
    rela_table_size        = 8,
    rela_entry_size        = 9,
    string_table_size      = 10,
    symbol_entry_size      = 11,
    init_function          = 12,
    fini_function          = 13,
    shared_object_name     = 14,
    rpath                  = 15,
    symbolic               = 16,
    rel_table              = 17,
    rel_table_size         = 18,
    rel_entry_size         = 19,
    plt_relocation_type    = 20,
    debug                  = 21,
    text_relocations       = 22,
    plt_relocation_table   = 23,
    bind_now               = 24,
    init_array             = 25,
    fini_array             = 26,
    init_array_size        = 27,
    fini_array_size        = 28,
    runpath                = 29,
    flags                  = 30
};

// Represents one Elf64_Dyn entry.
struct Elf64DynamicEntry {
    // Identifies the dynamic entry type.
    std::int64_t tag = 0;

    // Raw 64-bit payload: interpreted as a value or virtual address.
    std::uint64_t value = 0;
};

static_assert(sizeof(Elf64DynamicEntry) == 16);
static_assert(offsetof(Elf64DynamicEntry, value) == 8);

} // namespace e3fc::formats::elf
