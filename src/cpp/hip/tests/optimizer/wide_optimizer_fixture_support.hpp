#pragma once

#include <array>
#include <string>
#include <string_view>

#include "optimizer_state_test_support.hpp"

namespace kamerton::hip::optimizer::optimizer_state_test_support {

/** A 64-wide two-block model: every projection holds at least 4096 elements
 * and the 65-row expansions end in a partial q8 block. */
[[nodiscard]] inline configuration::AdmittedConfiguration
wide_fixture(configuration::OptimizerVariant variant) {
  std::string payload = fp32_optimizer_payload(true, 3U, variant);
  support::replace_once(payload, "\"block_count\":1", "\"block_count\":2");
  support::replace_once(payload, "\"input_width\":1", "\"input_width\":64");
  support::replace_once(payload, "\"model_width\":1", "\"model_width\":64");
  support::replace_once(payload, "\"intermediate_width\":1",
                        "\"intermediate_width\":65");
  return support::admit_payload(payload);
}

/** Exact kamerton_canonical parameter/state digests (asserted in
 * canonical-reference/tests/optimizer_update/test_wide_route_digests.py) and
 * deterministic cpp_hip transaction-generation identity for one published
 * optimizer candidate. */
struct CanonicalCandidateDigest final {
  std::string_view parameter_fp;
  std::string_view state_tp;
  std::string_view generation;
};

struct WideCanonicalDigests final {
  configuration::OptimizerVariant variant;
  std::string_view init_parameter_fp;
  std::string_view init_state_tp;
  CanonicalCandidateDigest step1;
  CanonicalCandidateDigest step2;
};

inline constexpr std::array wide_canonical_digests{
    WideCanonicalDigests{
        .variant = configuration::OptimizerVariant::adamw32,
        .init_parameter_fp =
            "703d4d792e47a29de0c7e67c28476095baaf692ee0bc3ba70152acd82773868a",
        .init_state_tp =
            "51da2f1e3955a508c6680c185241ef4b565ddfa33efb4c134310204ef8cd79fe",
        .step1 =
            {
                .parameter_fp = "2462fb7a69b86ed0378e355d3736f971bacd34edae2ab7"
                                "83f33c7754e7fd8c0a",
                .state_tp = "e62156a38d7b5e20673ae6d628a4d9d91fb7b310f570dc6ebf"
                            "36cc2374d43a1f",
                .generation = "c743c7725edc33938ecb08b7459d4a71f47bb1ae40469cdf"
                              "eac43bddd86897d5",
            },
        .step2 =
            {
                .parameter_fp = "9a053f7a2d3f4ec86b83a2db936f2d4a3153e158c6579a"
                                "7e00452a1e21fc8020",
                .state_tp = "d45c74f8b4e4fad041099312103320f34f46199cff9dec8ac4"
                            "8c149ff1586fcf",
                .generation = "98fcc51d0e6eb2f1930dacff0a1d690b919982517530a843"
                              "935ee0e965d146f1",
            },
    },
    WideCanonicalDigests{
        .variant = configuration::OptimizerVariant::hybrid_blockwise_adamw8bit,
        .init_parameter_fp =
            "703d4d792e47a29de0c7e67c28476095baaf692ee0bc3ba70152acd82773868a",
        .init_state_tp =
            "87d790415e17d75a01c0683c75babb009ef2796f6b68c76762eb093339acd621",
        .step1 =
            {
                .parameter_fp = "2462fb7a69b86ed0378e355d3736f971bacd34edae2ab7"
                                "83f33c7754e7fd8c0a",
                .state_tp = "69ed26ae094b9c47a1068bc51f868b180134481202a6a9de73"
                            "bf0d30df940d2f",
                .generation = "ed47dd49a3de12dc16b2fe51dfb2ee9d5cc64c65d1e0e799"
                              "71ca8a16f781f431",
            },
        .step2 =
            {
                .parameter_fp = "f36490c4cb4310c5481807de394ddc9d68018a4fedfd88"
                                "c1b0ef83611a50f57a",
                .state_tp = "b3be1b52f1df2698a8d56effcc7a8d13821198860b26008378"
                            "ddca17dd44b67e",
                .generation = "6b40fd22a0cf61ba4a093df462d9af6e3c1f669ca15134b6"
                              "e3ea0f9f425d0e52",
            },
    },
};

} // namespace kamerton::hip::optimizer::optimizer_state_test_support
