#include "../graph/graph_request.hpp"

namespace kamerton::kokkos::runner::detail {

GraphSources
read_training_sources(const configuration::AdmittedConfiguration &configuration,
                      const artifacts::ArtifactPayload &input,
                      const artifacts::ArtifactPayload &target) {
  const auto input_shape = source_shape(configuration, "input");
  const auto target_shape = source_shape(configuration, "target");
  const bool classes = workload(configuration).loss_identity() ==
                       configuration::LossIdentity::softmax_cross_entropy;
  const auto input_record = read_one_tensor(
      input, input_shape, contracts::ElementDataType::binary32, "input");
  const auto target_record =
      read_one_tensor(target, target_shape,
                      classes ? contracts::ElementDataType::unsigned32
                              : contracts::ElementDataType::binary32,
                      "target");
  GraphSources result{
      .input_shape = input_shape,
      .target_shape = target_shape,
      .input = upload_binary32(input_record),
      .target = backend::DeviceFloatStorage{},
  };
  if (classes) {
    result.target = upload_class_indices(
        target_record, static_cast<std::uint64_t>(
                           configuration.model_configuration().output_width()));
  } else {
    result.target = upload_binary32(target_record);
  }
  return result;
}

} // namespace kamerton::kokkos::runner::detail
