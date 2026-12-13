#pragma once

#include "kamerton/random_number_generation/random_number_generation.hpp"

namespace kamerton::kokkos::random_number_generation {

using ::kamerton::random_number_generation::construct_stream;
using ::kamerton::random_number_generation::generate_words;
using ::kamerton::random_number_generation::RandomInputError;
using ::kamerton::random_number_generation::RandomStream;
using ::kamerton::random_number_generation::uniform_fraction;
using ::kamerton::random_number_generation::WordOffset;

} // namespace kamerton::kokkos::random_number_generation
