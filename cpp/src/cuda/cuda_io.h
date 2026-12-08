#pragma once

#include <string>

struct CudaBatchContext;

std::string cudaIoGetDeviceInfo(std::string& errorOut);

long long cudaIoGetFreeMemoryBytes(std::string& errorOut);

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
    std::string& errorOut);

bool cudaIoRunIteration(
    CudaBatchContext* ctx,
    const double* edgeWeights,
    double* sentLikelihoodsOut,
    double* edgeLogCountsOut,
    double* timingOut,
    std::string& errorOut);

bool cudaIoRunTypeIteration(
    CudaBatchContext* ctx,
    const double* typeWeights,
    double* sentLikelihoodsOut,
    double* typeLogCountsOut,
    double* timingOut,
    std::string& errorOut);

void cudaIoDestroyBatch(CudaBatchContext* ctx);
