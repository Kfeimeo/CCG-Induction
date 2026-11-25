#include "cuda_io.h"

#include <jni.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

void throwJavaException(JNIEnv* env, const char* className, const std::string& msg) {
  jclass cls = env->FindClass(className);
  if (cls == nullptr) {
    cls = env->FindClass("java/lang/RuntimeException");
  }
  env->ThrowNew(cls, msg.c_str());
}

struct IntArrayPin {
  JNIEnv* env = nullptr;
  jintArray arr = nullptr;
  jint* ptr = nullptr;

  IntArrayPin(JNIEnv* e, jintArray a) : env(e), arr(a) {
    if (arr != nullptr && env->GetArrayLength(arr) > 0) {
      ptr = env->GetIntArrayElements(arr, nullptr);
    }
  }

  ~IntArrayPin() {
    if (ptr != nullptr) {
      env->ReleaseIntArrayElements(arr, ptr, JNI_ABORT);
    }
  }

  const int* data() const {
    return reinterpret_cast<const int*>(ptr);
  }
};

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL Java_CCGInduction_learning_cuda_CudaNativeBridge_getDeviceInfo(
    JNIEnv* env, jclass /*cls*/) {
  std::string err;
  std::string info = cudaIoGetDeviceInfo(err);
  if (!err.empty()) {
    throwJavaException(env, "java/lang/IllegalStateException", err);
    return nullptr;
  }
  return env->NewStringUTF(info.c_str());
}

JNIEXPORT jlong JNICALL Java_CCGInduction_learning_cuda_CudaNativeBridge_getFreeDeviceMemoryBytes(
    JNIEnv* env, jclass /*cls*/) {
  std::string err;
  long long freeB = cudaIoGetFreeMemoryBytes(err);
  if (!err.empty() || freeB < 0) {
    throwJavaException(env, "java/lang/IllegalStateException", err);
    return -1;
  }
  return static_cast<jlong>(freeB);
}

JNIEXPORT jlong JNICALL Java_CCGInduction_learning_cuda_CudaNativeBridge_createBatch(
    JNIEnv* env,
    jclass /*cls*/,
    jint numSentences,
    jint numNodes,
    jint numInternalNodes,
    jint numEdges,
    jint numInEdges,
    jint maxBottomLevel,
    jint maxTopLevel,
    jint numEdgeTypes,
    jintArray sentRootNode,
    jintArray bottomLevelStart,
    jintArray bottomLevelEnd,
    jintArray outEdgeOffset,
    jintArray edgeParent,
    jintArray edgeLeft,
    jintArray edgeRight,
    jintArray edgeSent,
    jintArray edgeType,
    jintArray topLevelStart,
    jintArray topLevelEnd,
    jintArray topOrderNodes,
    jintArray inEdgeOffset,
    jintArray inParent,
    jintArray inSibling,
    jintArray inEdgeId) {
  IntArrayPin pSentRoot(env, sentRootNode);
  IntArrayPin pBotStart(env, bottomLevelStart);
  IntArrayPin pBotEnd(env, bottomLevelEnd);
  IntArrayPin pOutOffset(env, outEdgeOffset);
  IntArrayPin pEdgeParent(env, edgeParent);
  IntArrayPin pEdgeLeft(env, edgeLeft);
  IntArrayPin pEdgeRight(env, edgeRight);
  IntArrayPin pEdgeSent(env, edgeSent);
  IntArrayPin pEdgeType(env, edgeType);
  IntArrayPin pTopStart(env, topLevelStart);
  IntArrayPin pTopEnd(env, topLevelEnd);
  IntArrayPin pTopOrder(env, topOrderNodes);
  IntArrayPin pInOffset(env, inEdgeOffset);
  IntArrayPin pInParent(env, inParent);
  IntArrayPin pInSibling(env, inSibling);
  IntArrayPin pInEdgeId(env, inEdgeId);

  if (env->ExceptionCheck()) {
    return 0;
  }

  std::string err;
  CudaBatchContext* ctx = cudaIoCreateBatch(
      numSentences,
      numNodes,
      numInternalNodes,
      numEdges,
      numInEdges,
      maxBottomLevel,
      maxTopLevel,
      numEdgeTypes,
      pSentRoot.data(),
      pBotStart.data(),
      pBotEnd.data(),
      pOutOffset.data(),
      pEdgeParent.data(),
      pEdgeLeft.data(),
      pEdgeRight.data(),
      pEdgeSent.data(),
      pEdgeType.data(),
      pTopStart.data(),
      pTopEnd.data(),
      pTopOrder.data(),
      pInOffset.data(),
      pInParent.data(),
      pInSibling.data(),
      pInEdgeId.data(),
      err);

  if (ctx == nullptr) {
    throwJavaException(env, "java/lang/IllegalStateException", err);
    return 0;
  }
  return static_cast<jlong>(reinterpret_cast<intptr_t>(ctx));
}

JNIEXPORT void JNICALL Java_CCGInduction_learning_cuda_CudaNativeBridge_runIteration(
    JNIEnv* env,
    jclass /*cls*/,
    jlong handle,
    jdoubleArray edgeWeights,
    jdoubleArray sentLikelihoodsOut,
    jdoubleArray edgeLogCountsOut,
    jdoubleArray timingOut) {
  auto* ctx = reinterpret_cast<CudaBatchContext*>(static_cast<intptr_t>(handle));
  if (ctx == nullptr) {
    throwJavaException(env, "java/lang/IllegalStateException", "Invalid CUDA batch handle (0)");
    return;
  }

  jsize nEdges = edgeWeights != nullptr ? env->GetArrayLength(edgeWeights) : 0;
  jsize nSents = sentLikelihoodsOut != nullptr ? env->GetArrayLength(sentLikelihoodsOut) : 0;
  std::vector<double> hostWeights(static_cast<size_t>(nEdges));
  std::vector<double> hostSentLL(static_cast<size_t>(nSents));
  std::vector<double> hostEdgeCounts(static_cast<size_t>(nEdges));
  double timing[3] = {0.0, 0.0, 0.0};

  if (nEdges > 0) {
    env->GetDoubleArrayRegion(edgeWeights, 0, nEdges, hostWeights.data());
  }

  std::string err;
  bool ok = cudaIoRunIteration(
      ctx,
      hostWeights.data(),
      hostSentLL.data(),
      hostEdgeCounts.data(),
      timing,
      err);
  if (!ok) {
    throwJavaException(env, "java/lang/IllegalStateException", err);
    return;
  }

  if (nSents > 0) {
    env->SetDoubleArrayRegion(sentLikelihoodsOut, 0, nSents, hostSentLL.data());
  }
  if (nEdges > 0) {
    env->SetDoubleArrayRegion(edgeLogCountsOut, 0, nEdges, hostEdgeCounts.data());
  }
  if (timingOut != nullptr && env->GetArrayLength(timingOut) >= 3) {
    env->SetDoubleArrayRegion(timingOut, 0, 3, timing);
  }
}

JNIEXPORT void JNICALL Java_CCGInduction_learning_cuda_CudaNativeBridge_runTypeIteration(
    JNIEnv* env,
    jclass /*cls*/,
    jlong handle,
    jdoubleArray typeWeights,
    jdoubleArray sentLikelihoodsOut,
    jdoubleArray typeLogCountsOut,
    jdoubleArray timingOut) {
  auto* ctx = reinterpret_cast<CudaBatchContext*>(static_cast<intptr_t>(handle));
  if (ctx == nullptr) {
    throwJavaException(env, "java/lang/IllegalStateException", "Invalid CUDA batch handle (0)");
    return;
  }

  jsize nTypes = typeWeights != nullptr ? env->GetArrayLength(typeWeights) : 0;
  jsize nSents = sentLikelihoodsOut != nullptr ? env->GetArrayLength(sentLikelihoodsOut) : 0;
  std::vector<double> hostTypeWeights(static_cast<size_t>(nTypes));
  std::vector<double> hostSentLL(static_cast<size_t>(nSents));
  std::vector<double> hostTypeCounts(static_cast<size_t>(nTypes));
  double timing[3] = {0.0, 0.0, 0.0};

  if (nTypes > 0) {
    env->GetDoubleArrayRegion(typeWeights, 0, nTypes, hostTypeWeights.data());
  }

  std::string err;
  bool ok = cudaIoRunTypeIteration(
      ctx,
      hostTypeWeights.data(),
      hostSentLL.data(),
      hostTypeCounts.data(),
      timing,
      err);
  if (!ok) {
    throwJavaException(env, "java/lang/IllegalStateException", err);
    return;
  }

  if (nSents > 0) {
    env->SetDoubleArrayRegion(sentLikelihoodsOut, 0, nSents, hostSentLL.data());
  }
  if (nTypes > 0) {
    env->SetDoubleArrayRegion(typeLogCountsOut, 0, nTypes, hostTypeCounts.data());
  }
  if (timingOut != nullptr && env->GetArrayLength(timingOut) >= 3) {
    env->SetDoubleArrayRegion(timingOut, 0, 3, timing);
  }
}

JNIEXPORT void JNICALL Java_CCGInduction_learning_cuda_CudaNativeBridge_destroyBatch(
    JNIEnv* /*env*/, jclass /*cls*/, jlong handle) {
  auto* ctx = reinterpret_cast<CudaBatchContext*>(static_cast<intptr_t>(handle));
  if (ctx != nullptr) {
    cudaIoDestroyBatch(ctx);
  }
}

}  // extern "C"
