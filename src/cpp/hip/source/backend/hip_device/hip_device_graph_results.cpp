#include "hip_device_graph_results.hpp"

#include "../residual_graph/residual_graph_forward_internal.hpp"
#include "hip_device_result_storage_impl.hpp"

namespace kamerton::hip::backend::detail {

template class DeviceForwardResultStorage<DeviceResidualGraphForwardValues,
                                          DeviceResidualGraphForwardState>;
template class DeviceForwardResultStorage<
    DeviceInputProjectedResidualGraphForwardValues,
    DeviceInputProjectedResidualGraphForwardState>;
template class DeviceForwardResultStorage<
    DeviceFinalNormalizedResidualGraphForwardValues,
    DeviceFinalNormalizedResidualGraphForwardState>;
template class DeviceForwardResultStorage<
    DeviceOutputProjectedResidualGraphForwardValues,
    DeviceOutputProjectedResidualGraphForwardState>;
template class DeviceForwardResultStorage<DeviceGraphLossForwardValues,
                                          DeviceGraphLossForwardState>;

} // namespace kamerton::hip::backend::detail
