#include "cuda_io.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <vector>

struct CudaBatchContext {
  int numSentences = 0;
  int numNodes = 0;
  int numInternalNodes = 0;
  int numEdges = 0;
  int numInEdges = 0;
  int maxBottomLevel = 0;
  int maxTopLevel = 0;
  int numEdgeTypes = 0;

  std::vector<int> bottomLevelStart;
  std::vector<int> bottomLevelEnd;
  std::vector<int> topLevelStart;
  std::vector<int> topLevelEnd;

  int* d_sentRootNode = nullptr;
  int* d_outEdgeOffset = nullptr;
  int* d_edgeParent = nullptr;
  int* d_edgeLeft = nullptr;
  int* d_edgeRight = nullptr;
  int* d_edgeSent = nullptr;
  int* d_edgeType = nullptr;
  int* d_topOrderNodes = nullptr;
  int* d_inEdgeOffset = nullptr;
  int* d_inParent = nullptr;
  int* d_inSibling = nullptr;
  int* d_inEdgeId = nullptr;
};

namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpsPerBlock = kBlockSize / 32;
constexpr int kWarpThreshold = 1024;
constexpr double kLogBig = 40.0;

#define CUDA_ERR_CHECK(call, errStr)                                          \
  do {                                                                        \
    cudaError_t _status = (call);                                             \
    if (_status != cudaSuccess) {                                             \
      std::ostringstream _oss;                                                \
      _oss << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "         \
           << cudaGetErrorString(_status) << " (code " << _status << ")";     \
      (errStr) = _oss.str();                                                  \
      return false;                                                           \
    }                                                                         \
  } while (0)

struct CudaSharedWorkspace {
  bool initialized = false;

  size_t capSentences = 0;
  size_t capNodes = 0;
  size_t capInternalNodes = 0;
  size_t capEdges = 0;
  size_t capLogCountEdges = 0;
  size_t capEdgeTypes = 0;

  double* d_alpha = nullptr;
  double* d_beta = nullptr;
  double* d_edgeWeight = nullptr;
  double* d_edgeLogCount = nullptr;
  double* d_sentLL = nullptr;
  double* d_typeWeight = nullptr;
  double* d_typeLogCount = nullptr;

  double* h_edgeWeight = nullptr;
  double* h_edgeLogCount = nullptr;
  double* h_sentLL = nullptr;
  double* h_typeWeight = nullptr;
  double* h_typeLogCount = nullptr;

  cudaStream_t stream = nullptr;
  cudaEvent_t evStart = nullptr;
  cudaEvent_t evAfterH2D = nullptr;
  cudaEvent_t evAfterCompute = nullptr;
  cudaEvent_t evEnd = nullptr;

  bool ensureInit(std::string& errorOut) {
    if (initialized) {
      return true;
    }
    CUDA_ERR_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), errorOut);
    CUDA_ERR_CHECK(cudaEventCreate(&evStart), errorOut);
    CUDA_ERR_CHECK(cudaEventCreate(&evAfterH2D), errorOut);
    CUDA_ERR_CHECK(cudaEventCreate(&evAfterCompute), errorOut);
    CUDA_ERR_CHECK(cudaEventCreate(&evEnd), errorOut);
    initialized = true;
    return true;
  }

  static bool ensureDeviceDouble(double** ptr, size_t& cap, size_t needed, std::string& errorOut) {
    if (needed <= cap) {
      return true;
    }
    if (*ptr != nullptr) {
      cudaFree(*ptr);
      *ptr = nullptr;
      cap = 0;
    }
    CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(ptr), needed * sizeof(double)), errorOut);
    cap = needed;
    return true;
  }

  static bool ensurePinnedDouble(double** ptr, size_t capAfter, size_t oldCap, std::string& errorOut) {
    if (capAfter <= oldCap && *ptr != nullptr) {
      return true;
    }
    if (*ptr != nullptr) {
      cudaFreeHost(*ptr);
      *ptr = nullptr;
    }
    if (capAfter == 0) {
      return true;
    }
    CUDA_ERR_CHECK(cudaMallocHost(reinterpret_cast<void**>(ptr), capAfter * sizeof(double)), errorOut);
    return true;
  }

  bool ensureCapacity(
      size_t numSentences,
      size_t numNodes,
      size_t numInternalNodes,
      size_t numEdges,
      bool needPerEdgeLogCount,
      bool needHostEdgeBuffers,
      size_t numEdgeTypes,
      std::string& errorOut) {
    if (!ensureInit(errorOut)) {
      return false;
    }
    size_t oldSentCap = capSentences;
    if (!ensureDeviceDouble(&d_sentLL, capSentences, numSentences, errorOut) ||
        !ensurePinnedDouble(&h_sentLL, capSentences, oldSentCap, errorOut)) {
      return false;
    }
    if (!ensureDeviceDouble(&d_alpha, capNodes, numNodes, errorOut) ||
        !ensureDeviceDouble(&d_beta, capInternalNodes, numInternalNodes, errorOut)) {
      return false;
    }
    size_t oldEdgeCap = capEdges;
    if (!ensureDeviceDouble(&d_edgeWeight, capEdges, numEdges, errorOut)) {
      return false;
    }
    if (needHostEdgeBuffers) {
      if (!ensurePinnedDouble(&h_edgeWeight, capEdges, oldEdgeCap, errorOut)) {
        return false;
      }
    }
    if (needPerEdgeLogCount) {
      size_t oldLogCap = capLogCountEdges;
      if (!ensureDeviceDouble(&d_edgeLogCount, capLogCountEdges, numEdges, errorOut) ||
          !ensurePinnedDouble(&h_edgeLogCount, capLogCountEdges, oldLogCap, errorOut)) {
        return false;
      }
    }
    if (numEdgeTypes > capEdgeTypes) {
      size_t oldTypeCap = capEdgeTypes;
      if (!ensureDeviceDouble(&d_typeWeight, capEdgeTypes, numEdgeTypes, errorOut)) {
        return false;
      }
      capEdgeTypes = oldTypeCap;
      if (!ensureDeviceDouble(&d_typeLogCount, capEdgeTypes, numEdgeTypes, errorOut) ||
          !ensurePinnedDouble(&h_typeWeight, capEdgeTypes, oldTypeCap, errorOut) ||
          !ensurePinnedDouble(&h_typeLogCount, capEdgeTypes, oldTypeCap, errorOut)) {
        return false;
      }
    }
    return true;
  }
};

CudaSharedWorkspace g_ws;

__device__ __forceinline__ double neg_inf() {
  return -__longlong_as_double(0x7ff0000000000000LL);
}

__device__ __forceinline__ double log_add(double a, double b) {
  if (isnan(a) || isnan(b)) {
    return NAN;
  }
  const double ninf = neg_inf();
  if (a == ninf) {
    return b;
  }
  if (b == ninf) {
    return a;
  }
  double mx = (a > b) ? a : b;
  double mn = (a > b) ? b : a;
  if (mx - mn > kLogBig) {
    return mx;
  }
  return mx + log1p(exp(mn - mx));
}

__device__ __forceinline__ void atomicLogAddDouble(double* address, double val) {
  const double ninf = neg_inf();
  if (val == ninf) {
    return;
  }
  unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
  unsigned long long int old = *address_as_ull;
  unsigned long long int assumed;
  do {
    assumed = old;
    double old_val = __longlong_as_double(assumed);
    double new_val = log_add(old_val, val);
    unsigned long long int new_ull = __double_as_longlong(new_val);
    if (new_ull == assumed) {
      break;
    }
    old = atomicCAS(address_as_ull, assumed, new_ull);
  } while (assumed != old);
}

__global__ void expandEdgeWeightsKernel(
    int numEdges,
    const int* __restrict__ edgeType,
    const double* __restrict__ typeWeight,
    double* __restrict__ edgeWeight) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e < numEdges) {
    edgeWeight[e] = typeWeight[edgeType[e]];
  }
}

__global__ void initTypeLogCountsKernel(
    int numEdgeTypes,
    double* __restrict__ typeLogCount) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < numEdgeTypes) {
    typeLogCount[t] = neg_inf();
  }
}

__global__ void initNodesKernel(
    int numInternalNodes,
    int numNodes,
    double* __restrict__ alpha,
    double* __restrict__ beta) {
  int u = blockIdx.x * blockDim.x + threadIdx.x;
  if (u < numInternalNodes) {
    const double ninf = neg_inf();
    alpha[u] = ninf;
    beta[u] = ninf;
  } else if (u < numNodes) {
    alpha[u] = 0.0;
  }
}

__global__ void initRootsKernel(
    int numSentences,
    const int* __restrict__ sentRootNode,
    double* __restrict__ beta) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s < numSentences) {
    int r = sentRootNode[s];
    if (r >= 0) {
      beta[r] = 0.0;
    }
  }
}

__global__ void insideLevelThreadKernel(
    int start,
    int count,
    const int* __restrict__ outEdgeOffset,
    const int* __restrict__ edgeLeft,
    const int* __restrict__ edgeRight,
    const double* __restrict__ edgeWeight,
    double* __restrict__ alpha) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= count) {
    return;
  }
  int u = start + tid;
  int e0 = outEdgeOffset[u];
  int e1 = outEdgeOffset[u + 1];
  double acc = neg_inf();
  for (int e = e0; e < e1; ++e) {
    int l = edgeLeft[e];
    int r = edgeRight[e];
    double term = edgeWeight[e] + alpha[l] + (r >= 0 ? alpha[r] : 0.0);
    acc = log_add(acc, term);
  }
  alpha[u] = acc;
}

__global__ void insideLevelWarpKernel(
    int start,
    int count,
    const int* __restrict__ outEdgeOffset,
    const int* __restrict__ edgeLeft,
    const int* __restrict__ edgeRight,
    const double* __restrict__ edgeWeight,
    double* __restrict__ alpha) {
  int globalThread = blockIdx.x * blockDim.x + threadIdx.x;
  int warpId = globalThread >> 5;
  int lane = threadIdx.x & 31;
  if (warpId >= count) {
    return;
  }
  int u = start + warpId;
  int e0 = outEdgeOffset[u];
  int e1 = outEdgeOffset[u + 1];
  double acc = neg_inf();
  for (int e = e0 + lane; e < e1; e += 32) {
    int l = edgeLeft[e];
    int r = edgeRight[e];
    double term = edgeWeight[e] + alpha[l] + (r >= 0 ? alpha[r] : 0.0);
    acc = log_add(acc, term);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    double other = __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    acc = log_add(acc, other);
  }
  if (lane == 0) {
    alpha[u] = acc;
  }
}

__global__ void extractSentLLKernel(
    int numSentences,
    const int* __restrict__ sentRootNode,
    const double* __restrict__ alpha,
    double* __restrict__ sentLL) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= numSentences) {
    return;
  }
  int r = sentRootNode[s];
  sentLL[s] = (r >= 0) ? alpha[r] : neg_inf();
}

__global__ void outsideLevelThreadKernel(
    int start,
    int count,
    const int* __restrict__ topOrderNodes,
    const int* __restrict__ inEdgeOffset,
    const int* __restrict__ inParent,
    const int* __restrict__ inSibling,
    const int* __restrict__ inEdgeId,
    const double* __restrict__ edgeWeight,
    const double* __restrict__ alpha,
    double* __restrict__ beta) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= count) {
    return;
  }
  int u = topOrderNodes[start + tid];
  int k0 = inEdgeOffset[u];
  int k1 = inEdgeOffset[u + 1];
  double acc = beta[u];
  for (int k = k0; k < k1; ++k) {
    int p = inParent[k];
    int sib = inSibling[k];
    int e = inEdgeId[k];
    double term = beta[p] + edgeWeight[e] + (sib >= 0 ? alpha[sib] : 0.0);
    acc = log_add(acc, term);
  }
  beta[u] = acc;
}

__global__ void outsideLevelWarpKernel(
    int start,
    int count,
    const int* __restrict__ topOrderNodes,
    const int* __restrict__ inEdgeOffset,
    const int* __restrict__ inParent,
    const int* __restrict__ inSibling,
    const int* __restrict__ inEdgeId,
    const double* __restrict__ edgeWeight,
    const double* __restrict__ alpha,
    double* __restrict__ beta) {
  int globalThread = blockIdx.x * blockDim.x + threadIdx.x;
  int warpId = globalThread >> 5;
  int lane = threadIdx.x & 31;
  if (warpId >= count) {
    return;
  }
  int u = topOrderNodes[start + warpId];
  int k0 = inEdgeOffset[u];
  int k1 = inEdgeOffset[u + 1];
  double acc = (lane == 0) ? beta[u] : neg_inf();
  for (int k = k0 + lane; k < k1; k += 32) {
    int p = inParent[k];
    int sib = inSibling[k];
    int e = inEdgeId[k];
    double term = beta[p] + edgeWeight[e] + (sib >= 0 ? alpha[sib] : 0.0);
    acc = log_add(acc, term);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    double other = __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    acc = log_add(acc, other);
  }
  if (lane == 0) {
    beta[u] = acc;
  }
}

__global__ void edgeCountsKernel(
    int numEdges,
    const int* __restrict__ edgeParent,
    const int* __restrict__ edgeLeft,
    const int* __restrict__ edgeRight,
    const int* __restrict__ edgeSent,
    const double* __restrict__ edgeWeight,
    const double* __restrict__ alpha,
    const double* __restrict__ beta,
    const double* __restrict__ sentLL,
    double* __restrict__ edgeLogCount) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= numEdges) {
    return;
  }
  int p = edgeParent[e];
  int l = edgeLeft[e];
  int r = edgeRight[e];
  int s = edgeSent[e];
  double ll = sentLL[s];
  double term = beta[p] + edgeWeight[e] + alpha[l] + (r >= 0 ? alpha[r] : 0.0);
  const double ninf = neg_inf();
  edgeLogCount[e] = (term == ninf || ll == ninf) ? ninf : (term - ll);
}

__global__ void edgeCountsByTypeKernel(
    int numEdges,
    const int* __restrict__ edgeParent,
    const int* __restrict__ edgeLeft,
    const int* __restrict__ edgeRight,
    const int* __restrict__ edgeSent,
    const int* __restrict__ edgeType,
    const double* __restrict__ edgeWeight,
    const double* __restrict__ alpha,
    const double* __restrict__ beta,
    const double* __restrict__ sentLL,
    double* __restrict__ typeLogCount) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= numEdges) {
    return;
  }
  int p = edgeParent[e];
  int l = edgeLeft[e];
  int r = edgeRight[e];
  int s = edgeSent[e];
  double ll = sentLL[s];
  double term = beta[p] + edgeWeight[e] + alpha[l] + (r >= 0 ? alpha[r] : 0.0);
  const double ninf = neg_inf();
  double lc = (term == ninf || ll == ninf) ? ninf : (term - ll);
  if (lc == ninf) {
    return;
  }
  int t = edgeType[e];
#if __CUDA_ARCH__ >= 700
  unsigned int active = __activemask();
  unsigned int peers = __match_any_sync(active, t);
  int lane = threadIdx.x & 31;
  if (peers == (1u << lane)) {
    atomicLogAddDouble(&typeLogCount[t], lc);
  } else {
    int leader = __ffs(peers) - 1;
    double sum = ninf;
    unsigned int mask = peers;
    while (mask != 0u) {
      int src = __ffs(mask) - 1;
      double v = __shfl_sync(peers, lc, src);
      if (lane == leader) {
        sum = log_add(sum, v);
      }
      mask &= (mask - 1u);
    }
    if (lane == leader) {
      atomicLogAddDouble(&typeLogCount[t], sum);
    }
  }
#else
  atomicLogAddDouble(&typeLogCount[t], lc);
#endif
}

void launchInsideOutsideSequence(CudaBatchContext* ctx, CudaSharedWorkspace* ws) {
  if (ctx->numNodes > 0) {
    int gridNodes = (ctx->numNodes + kBlockSize - 1) / kBlockSize;
    initNodesKernel<<<gridNodes, kBlockSize, 0, ws->stream>>>(
        ctx->numInternalNodes, ctx->numNodes, ws->d_alpha, ws->d_beta);
  }
  if (ctx->numSentences > 0 && ctx->numInternalNodes > 0) {
    int gridSents = (ctx->numSentences + kBlockSize - 1) / kBlockSize;
    initRootsKernel<<<gridSents, kBlockSize, 0, ws->stream>>>(
        ctx->numSentences, ctx->d_sentRootNode, ws->d_beta);
  }

  for (int lvl = 1; lvl <= ctx->maxBottomLevel; ++lvl) {
    int start = ctx->bottomLevelStart[lvl];
    int count = ctx->bottomLevelEnd[lvl] - start;
    if (count <= 0) {
      continue;
    }
    if (count >= kWarpThreshold) {
      int grid = (count + kBlockSize - 1) / kBlockSize;
      insideLevelThreadKernel<<<grid, kBlockSize, 0, ws->stream>>>(
          start, count, ctx->d_outEdgeOffset, ctx->d_edgeLeft, ctx->d_edgeRight,
          ws->d_edgeWeight, ws->d_alpha);
    } else {
      int grid = (count + kWarpsPerBlock - 1) / kWarpsPerBlock;
      insideLevelWarpKernel<<<grid, kBlockSize, 0, ws->stream>>>(
          start, count, ctx->d_outEdgeOffset, ctx->d_edgeLeft, ctx->d_edgeRight,
          ws->d_edgeWeight, ws->d_alpha);
    }
  }

  if (ctx->numSentences > 0) {
    int gridSents = (ctx->numSentences + kBlockSize - 1) / kBlockSize;
    extractSentLLKernel<<<gridSents, kBlockSize, 0, ws->stream>>>(
        ctx->numSentences, ctx->d_sentRootNode, ws->d_alpha, ws->d_sentLL);
  }

  for (int d = 1; d <= ctx->maxTopLevel; ++d) {
    int start = ctx->topLevelStart[d];
    int count = ctx->topLevelEnd[d] - start;
    if (count <= 0) {
      continue;
    }
    if (count >= kWarpThreshold) {
      int grid = (count + kBlockSize - 1) / kBlockSize;
      outsideLevelThreadKernel<<<grid, kBlockSize, 0, ws->stream>>>(
          start, count, ctx->d_topOrderNodes, ctx->d_inEdgeOffset, ctx->d_inParent,
          ctx->d_inSibling, ctx->d_inEdgeId, ws->d_edgeWeight, ws->d_alpha, ws->d_beta);
    } else {
      int grid = (count + kWarpsPerBlock - 1) / kWarpsPerBlock;
      outsideLevelWarpKernel<<<grid, kBlockSize, 0, ws->stream>>>(
          start, count, ctx->d_topOrderNodes, ctx->d_inEdgeOffset, ctx->d_inParent,
          ctx->d_inSibling, ctx->d_inEdgeId, ws->d_edgeWeight, ws->d_alpha, ws->d_beta);
    }
  }
}

template <typename T>
bool allocAndCopyDevice(T** devPtr, const T* hostPtr, size_t count, std::string& errOut) {
  if (count == 0) {
    *devPtr = nullptr;
    return true;
  }
  CUDA_ERR_CHECK(cudaMalloc(reinterpret_cast<void**>(devPtr), count * sizeof(T)), errOut);
  if (hostPtr != nullptr) {
    CUDA_ERR_CHECK(
        cudaMemcpy(*devPtr, hostPtr, count * sizeof(T), cudaMemcpyHostToDevice), errOut);
  }
  return true;
}

bool initContextBuffers(
    CudaBatchContext* ctx,
    const int* sentRootNode,
    const int* outEdgeOffset,
    const int* edgeParent,
    const int* edgeLeft,
    const int* edgeRight,
    const int* edgeSent,
    const int* edgeType,
    const int* topOrderNodes,
    const int* inEdgeOffset,
    const int* inParent,
    const int* inSibling,
    const int* inEdgeId,
    std::string& errorOut) {
  if (!allocAndCopyDevice(&ctx->d_sentRootNode, sentRootNode, ctx->numSentences, errorOut) ||
      !allocAndCopyDevice(&ctx->d_outEdgeOffset, outEdgeOffset,
                          ctx->numInternalNodes > 0 ? ctx->numInternalNodes + 1 : 0, errorOut) ||
      !allocAndCopyDevice(&ctx->d_edgeParent, edgeParent, ctx->numEdges, errorOut) ||
      !allocAndCopyDevice(&ctx->d_edgeLeft, edgeLeft, ctx->numEdges, errorOut) ||
      !allocAndCopyDevice(&ctx->d_edgeRight, edgeRight, ctx->numEdges, errorOut) ||
      !allocAndCopyDevice(&ctx->d_edgeSent, edgeSent, ctx->numEdges, errorOut) ||
      (edgeType != nullptr &&
       !allocAndCopyDevice(&ctx->d_edgeType, edgeType, ctx->numEdges, errorOut)) ||
      !allocAndCopyDevice(&ctx->d_topOrderNodes, topOrderNodes, ctx->numInternalNodes, errorOut) ||
      !allocAndCopyDevice(&ctx->d_inEdgeOffset, inEdgeOffset,
                          ctx->numInternalNodes > 0 ? ctx->numInternalNodes + 1 : 0, errorOut) ||
      !allocAndCopyDevice(&ctx->d_inParent, inParent, ctx->numInEdges, errorOut) ||
      !allocAndCopyDevice(&ctx->d_inSibling, inSibling, ctx->numInEdges, errorOut) ||
      !allocAndCopyDevice(&ctx->d_inEdgeId, inEdgeId, ctx->numInEdges, errorOut)) {
    return false;
  }
  return true;
}

}  // namespace

std::string cudaIoGetDeviceInfo(std::string& errorOut) {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) {
    errorOut = std::string("Failed to query CUDA devices: ") + cudaGetErrorString(err);
    return "";
  }
  if (count <= 0) {
    errorOut = "No CUDA-capable GPU devices detected (cudaGetDeviceCount returned 0).";
    return "";
  }
  int device = 0;
  err = cudaGetDevice(&device);
  if (err != cudaSuccess) {
    device = 0;
  }
  cudaDeviceProp prop{};
  err = cudaGetDeviceProperties(&prop, device);
  if (err != cudaSuccess) {
    errorOut = std::string("Failed to query CUDA device properties: ") + cudaGetErrorString(err);
    return "";
  }
  std::ostringstream oss;
  oss << "GPU " << device << ": " << prop.name
      << " (SM " << prop.major << "." << prop.minor
      << ", " << (prop.totalGlobalMem >> 20) << " MiB)";
  return oss.str();
}

long long cudaIoGetFreeMemoryBytes(std::string& errorOut) {
  size_t freeB = 0;
  size_t totalB = 0;
  cudaError_t err = cudaMemGetInfo(&freeB, &totalB);
  if (err != cudaSuccess) {
    errorOut = std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(err);
    return -1;
  }
  return static_cast<long long>(freeB);
}

CudaBatchContext* cudaIoCreateBatch(
    int numSentences,
    int numNodes,
    int numInternalNodes,
    int numEdges,
    int numInEdges,
    int maxBottomLevel,
    int maxTopLevel,
    int numEdgeTypes,
    const int* sentRootNode,
    const int* bottomLevelStart,
    const int* bottomLevelEnd,
    const int* outEdgeOffset,
    const int* edgeParent,
    const int* edgeLeft,
    const int* edgeRight,
    const int* edgeSent,
    const int* edgeType,
    const int* topLevelStart,
    const int* topLevelEnd,
    const int* topOrderNodes,
    const int* inEdgeOffset,
    const int* inParent,
    const int* inSibling,
    const int* inEdgeId,
    std::string& errorOut) {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || count <= 0) {
    errorOut = (err != cudaSuccess)
        ? std::string("CUDA device unavailable: ") + cudaGetErrorString(err)
        : "No CUDA-capable GPU devices available.";
    return nullptr;
  }

  auto* ctx = new CudaBatchContext();
  ctx->numSentences = numSentences;
  ctx->numNodes = numNodes;
  ctx->numInternalNodes = numInternalNodes;
  ctx->numEdges = numEdges;
  ctx->numInEdges = numInEdges;
  ctx->maxBottomLevel = maxBottomLevel;
  ctx->maxTopLevel = maxTopLevel;
  ctx->numEdgeTypes = numEdgeTypes;

  if (maxBottomLevel >= 0) {
    ctx->bottomLevelStart.assign(bottomLevelStart, bottomLevelStart + maxBottomLevel + 1);
    ctx->bottomLevelEnd.assign(bottomLevelEnd, bottomLevelEnd + maxBottomLevel + 1);
  }
  if (maxTopLevel >= 0) {
    ctx->topLevelStart.assign(topLevelStart, topLevelStart + maxTopLevel + 1);
    ctx->topLevelEnd.assign(topLevelEnd, topLevelEnd + maxTopLevel + 1);
  }

  if (!initContextBuffers(
          ctx, sentRootNode, outEdgeOffset, edgeParent, edgeLeft, edgeRight, edgeSent,
          edgeType, topOrderNodes, inEdgeOffset, inParent, inSibling, inEdgeId, errorOut)) {
    cudaIoDestroyBatch(ctx);
    return nullptr;
  }
  return ctx;
}

bool cudaIoRunIteration(
    CudaBatchContext* ctx,
    const double* edgeWeights,
    double* sentLikelihoodsOut,
    double* edgeLogCountsOut,
    double* timingOut,
    std::string& errorOut) {
  if (ctx == nullptr) {
    errorOut = "Null CudaBatchContext handle";
    return false;
  }

  if (!g_ws.ensureCapacity(
          static_cast<size_t>(ctx->numSentences),
          static_cast<size_t>(ctx->numNodes),
          static_cast<size_t>(ctx->numInternalNodes),
          static_cast<size_t>(ctx->numEdges),
          /*needPerEdgeLogCount=*/true,
          /*needHostEdgeBuffers=*/true,
          /*numEdgeTypes=*/0,
          errorOut)) {
    return false;
  }

  if (ctx->numEdges > 0) {
    std::memcpy(g_ws.h_edgeWeight, edgeWeights, static_cast<size_t>(ctx->numEdges) * sizeof(double));
  }

  CUDA_ERR_CHECK(cudaEventRecord(g_ws.evStart, g_ws.stream), errorOut);
  if (ctx->numEdges > 0) {
    CUDA_ERR_CHECK(
        cudaMemcpyAsync(
            g_ws.d_edgeWeight,
            g_ws.h_edgeWeight,
            static_cast<size_t>(ctx->numEdges) * sizeof(double),
            cudaMemcpyHostToDevice,
            g_ws.stream),
        errorOut);
  }
  CUDA_ERR_CHECK(cudaEventRecord(g_ws.evAfterH2D, g_ws.stream), errorOut);

  launchInsideOutsideSequence(ctx, &g_ws);
  if (ctx->numEdges > 0) {
    int gridEdges = (ctx->numEdges + kBlockSize - 1) / kBlockSize;
    edgeCountsKernel<<<gridEdges, kBlockSize, 0, g_ws.stream>>>(
        ctx->numEdges, ctx->d_edgeParent, ctx->d_edgeLeft, ctx->d_edgeRight,
        ctx->d_edgeSent, g_ws.d_edgeWeight, g_ws.d_alpha, g_ws.d_beta,
        g_ws.d_sentLL, g_ws.d_edgeLogCount);
  }
  CUDA_ERR_CHECK(cudaGetLastError(), errorOut);
  CUDA_ERR_CHECK(cudaEventRecord(g_ws.evAfterCompute, g_ws.stream), errorOut);

  if (ctx->numSentences > 0) {
    CUDA_ERR_CHECK(
        cudaMemcpyAsync(
            g_ws.h_sentLL,
            g_ws.d_sentLL,
            static_cast<size_t>(ctx->numSentences) * sizeof(double),
            cudaMemcpyDeviceToHost,
            g_ws.stream),
        errorOut);
  }
  if (ctx->numEdges > 0) {
    CUDA_ERR_CHECK(
        cudaMemcpyAsync(
            g_ws.h_edgeLogCount,
            g_ws.d_edgeLogCount,
            static_cast<size_t>(ctx->numEdges) * sizeof(double),
            cudaMemcpyDeviceToHost,
            g_ws.stream),
        errorOut);
  }
  CUDA_ERR_CHECK(cudaEventRecord(g_ws.evEnd, g_ws.stream), errorOut);
  CUDA_ERR_CHECK(cudaStreamSynchronize(g_ws.stream), errorOut);

  if (ctx->numSentences > 0) {
    std::memcpy(sentLikelihoodsOut, g_ws.h_sentLL, static_cast<size_t>(ctx->numSentences) * sizeof(double));
  }
  if (ctx->numEdges > 0) {
    std::memcpy(edgeLogCountsOut, g_ws.h_edgeLogCount, static_cast<size_t>(ctx->numEdges) * sizeof(double));
  }

  if (timingOut != nullptr) {
    float h2dMs = 0.0f;
    float computeMs = 0.0f;
    float d2hMs = 0.0f;
    CUDA_ERR_CHECK(cudaEventElapsedTime(&h2dMs, g_ws.evStart, g_ws.evAfterH2D), errorOut);
    CUDA_ERR_CHECK(cudaEventElapsedTime(&computeMs, g_ws.evAfterH2D, g_ws.evAfterCompute), errorOut);
    CUDA_ERR_CHECK(cudaEventElapsedTime(&d2hMs, g_ws.evAfterCompute, g_ws.evEnd), errorOut);
    timingOut[0] = static_cast<double>(h2dMs);
    timingOut[1] = static_cast<double>(computeMs);
    timingOut[2] = static_cast<double>(d2hMs);
  }
  return true;
}

bool cudaIoRunTypeIteration(
    CudaBatchContext* ctx,
    const double* typeWeights,
    double* sentLikelihoodsOut,
    double* typeLogCountsOut,
    double* timingOut,
    std::string& errorOut) {
  if (ctx == nullptr) {
    errorOut = "Null CudaBatchContext handle";
    return false;
  }
  if (ctx->numEdges > 0 && ctx->d_edgeType == nullptr) {
    errorOut = "CudaBatchContext does not have d_edgeType initialized";
    return false;
  }

  if (!g_ws.ensureCapacity(
          static_cast<size_t>(ctx->numSentences),
          static_cast<size_t>(ctx->numNodes),
          static_cast<size_t>(ctx->numInternalNodes),
          static_cast<size_t>(ctx->numEdges),
          /*needPerEdgeLogCount=*/false,
          /*needHostEdgeBuffers=*/false,
          static_cast<size_t>(ctx->numEdgeTypes),
          errorOut)) {
    return false;
  }

  if (ctx->numEdgeTypes > 0) {
    std::memcpy(g_ws.h_typeWeight, typeWeights, static_cast<size_t>(ctx->numEdgeTypes) * sizeof(double));
  }

  CUDA_ERR_CHECK(cudaEventRecord(g_ws.evStart, g_ws.stream), errorOut);
  if (ctx->numEdgeTypes > 0) {
    CUDA_ERR_CHECK(
        cudaMemcpyAsync(
            g_ws.d_typeWeight,
            g_ws.h_typeWeight,
            static_cast<size_t>(ctx->numEdgeTypes) * sizeof(double),
            cudaMemcpyHostToDevice,
            g_ws.stream),
        errorOut);
  }
  CUDA_ERR_CHECK(cudaEventRecord(g_ws.evAfterH2D, g_ws.stream), errorOut);

  if (ctx->numEdgeTypes > 0) {
    int gridTypes = (ctx->numEdgeTypes + kBlockSize - 1) / kBlockSize;
    initTypeLogCountsKernel<<<gridTypes, kBlockSize, 0, g_ws.stream>>>(
        ctx->numEdgeTypes, g_ws.d_typeLogCount);
  }
  if (ctx->numEdges > 0) {
    int gridEdges = (ctx->numEdges + kBlockSize - 1) / kBlockSize;
    expandEdgeWeightsKernel<<<gridEdges, kBlockSize, 0, g_ws.stream>>>(
        ctx->numEdges, ctx->d_edgeType, g_ws.d_typeWeight, g_ws.d_edgeWeight);
  }

  launchInsideOutsideSequence(ctx, &g_ws);

  if (ctx->numEdges > 0) {
    int gridEdges = (ctx->numEdges + kBlockSize - 1) / kBlockSize;
    edgeCountsByTypeKernel<<<gridEdges, kBlockSize, 0, g_ws.stream>>>(
        ctx->numEdges, ctx->d_edgeParent, ctx->d_edgeLeft, ctx->d_edgeRight,
        ctx->d_edgeSent, ctx->d_edgeType, g_ws.d_edgeWeight, g_ws.d_alpha, g_ws.d_beta,
        g_ws.d_sentLL, g_ws.d_typeLogCount);
  }
  CUDA_ERR_CHECK(cudaGetLastError(), errorOut);
  CUDA_ERR_CHECK(cudaEventRecord(g_ws.evAfterCompute, g_ws.stream), errorOut);

  if (ctx->numSentences > 0) {
    CUDA_ERR_CHECK(
        cudaMemcpyAsync(
            g_ws.h_sentLL,
            g_ws.d_sentLL,
            static_cast<size_t>(ctx->numSentences) * sizeof(double),
            cudaMemcpyDeviceToHost,
            g_ws.stream),
        errorOut);
  }
  if (ctx->numEdgeTypes > 0) {
    CUDA_ERR_CHECK(
        cudaMemcpyAsync(
            g_ws.h_typeLogCount,
            g_ws.d_typeLogCount,
            static_cast<size_t>(ctx->numEdgeTypes) * sizeof(double),
            cudaMemcpyDeviceToHost,
            g_ws.stream),
        errorOut);
  }
  CUDA_ERR_CHECK(cudaEventRecord(g_ws.evEnd, g_ws.stream), errorOut);
  CUDA_ERR_CHECK(cudaStreamSynchronize(g_ws.stream), errorOut);

  if (ctx->numSentences > 0) {
    std::memcpy(sentLikelihoodsOut, g_ws.h_sentLL, static_cast<size_t>(ctx->numSentences) * sizeof(double));
  }
  if (ctx->numEdgeTypes > 0) {
    std::memcpy(typeLogCountsOut, g_ws.h_typeLogCount, static_cast<size_t>(ctx->numEdgeTypes) * sizeof(double));
  }

  if (timingOut != nullptr) {
    float h2dMs = 0.0f;
    float computeMs = 0.0f;
    float d2hMs = 0.0f;
    CUDA_ERR_CHECK(cudaEventElapsedTime(&h2dMs, g_ws.evStart, g_ws.evAfterH2D), errorOut);
    CUDA_ERR_CHECK(cudaEventElapsedTime(&computeMs, g_ws.evAfterH2D, g_ws.evAfterCompute), errorOut);
    CUDA_ERR_CHECK(cudaEventElapsedTime(&d2hMs, g_ws.evAfterCompute, g_ws.evEnd), errorOut);
    timingOut[0] = static_cast<double>(h2dMs);
    timingOut[1] = static_cast<double>(computeMs);
    timingOut[2] = static_cast<double>(d2hMs);
  }
  return true;
}

void cudaIoDestroyBatch(CudaBatchContext* ctx) {
  if (ctx == nullptr) {
    return;
  }
  if (ctx->d_inEdgeId != nullptr) cudaFree(ctx->d_inEdgeId);
  if (ctx->d_inSibling != nullptr) cudaFree(ctx->d_inSibling);
  if (ctx->d_inParent != nullptr) cudaFree(ctx->d_inParent);
  if (ctx->d_inEdgeOffset != nullptr) cudaFree(ctx->d_inEdgeOffset);
  if (ctx->d_topOrderNodes != nullptr) cudaFree(ctx->d_topOrderNodes);
  if (ctx->d_edgeType != nullptr) cudaFree(ctx->d_edgeType);
  if (ctx->d_edgeSent != nullptr) cudaFree(ctx->d_edgeSent);
  if (ctx->d_edgeRight != nullptr) cudaFree(ctx->d_edgeRight);
  if (ctx->d_edgeLeft != nullptr) cudaFree(ctx->d_edgeLeft);
  if (ctx->d_edgeParent != nullptr) cudaFree(ctx->d_edgeParent);
  if (ctx->d_outEdgeOffset != nullptr) cudaFree(ctx->d_outEdgeOffset);
  if (ctx->d_sentRootNode != nullptr) cudaFree(ctx->d_sentRootNode);

  delete ctx;
}
