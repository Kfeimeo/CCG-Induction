// cuda_io.h on the CPU: lets the tests run the backend that wraps that
// interface on machines without a GPU.
#include "fake_cuda_io.hpp"

#include <exception>
#include <memory>

#include "ccgi/cuda/backend.hpp"
#include "cuda_io.h"

namespace ccgi::test {
long long fake_cuda_free_bytes = 8LL << 30;
int fake_cuda_live_batches = 0;
int fake_cuda_created_batches = 0;
}  // namespace ccgi::test

struct CudaBatchContext {
  ccgi::cuda::ForestTopology topology;
  std::unique_ptr<ccgi::cuda::DeviceBatch> batch;
};

std::string cudaIoGetDeviceInfo(std::string& /*errorOut*/) { return "GPU 0: stand-in (SM 0.0, 8192 MiB)"; }

long long cudaIoGetFreeMemoryBytes(std::string& /*errorOut*/) { return ccgi::test::fake_cuda_free_bytes; }

CudaBatchContext* cudaIoCreateBatch(int numSentences, int numNodes, int numInternalNodes, int numEdges,
                                    int numInEdges, int maxBottomLevel, int maxTopLevel, int numEdgeTypes,
                                    const int* sentRootNode, const int* bottomLevelStart, const int* bottomLevelEnd,
                                    const int* outEdgeOffset, const int* edgeParent, const int* edgeLeft,
                                    const int* edgeRight, const int* edgeSent, const int* edgeType,
                                    const int* topLevelStart, const int* topLevelEnd, const int* topOrderNodes,
                                    const int* inEdgeOffset, const int* inParent, const int* inSibling,
                                    const int* inEdgeId, std::string& /*errorOut*/) {
  const auto copy = [](const int* from, int count) {
    return std::vector<int>(from, from + count);
  };
  auto context = std::make_unique<CudaBatchContext>();
  ccgi::cuda::ForestTopology& t = context->topology;
  t.sentences = numSentences;
  t.nodes = numNodes;
  t.internal_nodes = numInternalNodes;
  t.edges = numEdges;
  t.in_edges = numInEdges;
  t.max_bottom_level = maxBottomLevel;
  t.max_top_level = maxTopLevel;
  t.edge_types = numEdgeTypes;
  t.sent_root_node = copy(sentRootNode, numSentences);
  t.bottom_level_start = copy(bottomLevelStart, maxBottomLevel + 1);
  t.bottom_level_end = copy(bottomLevelEnd, maxBottomLevel + 1);
  t.out_edge_offset = copy(outEdgeOffset, numInternalNodes + 1);
  t.edge_parent = copy(edgeParent, numEdges);
  t.edge_left = copy(edgeLeft, numEdges);
  t.edge_right = copy(edgeRight, numEdges);
  t.edge_sent = copy(edgeSent, numEdges);
  t.edge_type = copy(edgeType, numEdges);
  t.top_level_start = copy(topLevelStart, maxTopLevel + 1);
  t.top_level_end = copy(topLevelEnd, maxTopLevel + 1);
  t.top_order_nodes = copy(topOrderNodes, numInternalNodes);
  t.in_edge_offset = copy(inEdgeOffset, numInternalNodes + 1);
  t.in_parent = copy(inParent, numInEdges);
  t.in_sibling = copy(inSibling, numInEdges);
  t.in_edge_id = copy(inEdgeId, numInEdges);
  context->batch = ccgi::cuda::reference_backend().upload(t);
  ccgi::test::fake_cuda_live_batches += 1;
  ccgi::test::fake_cuda_created_batches += 1;
  return context.release();
}

bool cudaIoRunIteration(CudaBatchContext* /*ctx*/, const double* /*edgeWeights*/, double* /*sentLikelihoodsOut*/,
                        double* /*edgeLogCountsOut*/, double* /*timingOut*/, std::string& errorOut) {
  errorOut = "The stand-in only has weights by edge type";
  return false;
}

bool cudaIoRunTypeIteration(CudaBatchContext* ctx, const double* typeWeights, double* sentLikelihoodsOut,
                            double* typeLogCountsOut, double* timingOut, std::string& errorOut) {
  try {
    const auto types = static_cast<std::size_t>(ctx->topology.edge_types);
    std::array<double, 3> timing{};
    ctx->batch->run({typeWeights, types}, {sentLikelihoodsOut, static_cast<std::size_t>(ctx->topology.sentences)},
                    {typeLogCountsOut, types}, timing);
    if (timingOut != nullptr) {
      timingOut[0] = 1;
      timingOut[1] = 2;
      timingOut[2] = 3;
    }
    return true;
  } catch (const std::exception& error) {
    errorOut = error.what();
    return false;
  }
}

void cudaIoDestroyBatch(CudaBatchContext* ctx) {
  if (ctx != nullptr) {
    ccgi::test::fake_cuda_live_batches -= 1;
    delete ctx;
  }
}
