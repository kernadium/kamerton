#include "training/training_request.hpp"

#include <utility>

#include "kamerton/cryptography/sha256.hpp"

namespace kamerton::kokkos::runner::detail {

optimizer::OptimizerTransactionIdentity
transaction_identity(const configuration::AdmittedConfiguration &configuration,
                     contracts::protocol::ContentIdentity input,
                     contracts::protocol::ContentIdentity target,
                     contracts::protocol::ContentIdentity freeze) {
  // Phase-local role spellings and paths are not transaction semantics. The
  // exact original artifact contract, media type, byte count and SHA remain.
  input.name = "input";
  target.name = "target";
  freeze.name = "freeze_selection";
  JsonObject identity;
  append(
      identity, "domain",
      {.storage = std::string{"kamerton:cpp_kokkos:optimizer-transaction:v1"}});
  append(identity, "configuration_sha256",
         {.storage = configuration.configuration_sha256()});
  append(identity, "input", contracts::protocol::content_identity_json(input));
  append(identity, "target",
         contracts::protocol::content_identity_json(target));
  append(identity, "freeze_selection",
         contracts::protocol::content_identity_json(freeze));
  return optimizer::OptimizerTransactionIdentity(cryptography::sha256_hex(
      contracts::protocol::detail::canonicalize_protocol_json(
          {.storage = std::move(identity)})));
}

} // namespace kamerton::kokkos::runner::detail
