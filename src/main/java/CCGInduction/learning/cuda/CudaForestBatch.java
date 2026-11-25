package CCGInduction.learning.cuda;

import CCGInduction.Configuration;
import CCGInduction.learning.CondOutcomePair;
import CCGInduction.learning.CountsArray;
import CCGInduction.learning.Distribution;
import CCGInduction.models.ArgumentModel;
import CCGInduction.models.Model;
import CCGInduction.utils.Math.Log;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Encoded parse forest batch (or shard/chunk) with deduplicated edge-type descriptors and GPU handle.
 */
public final class CudaForestBatch implements AutoCloseable {
  static final byte PROB_CONST = 0;
  static final byte PROB_PUNCT_EMIT = 1;
  static final byte PROB_LEX = 2;
  static final byte PROB_NONLEX = 3;

  private static final int PARALLEL_EDGE_THRESHOLD = 4096;
  private static ExecutorService sharedPool;
  private static int sharedPoolThreads = 0;

  static synchronized ExecutorService getSharedPool(int threads) {
    if (sharedPool == null || sharedPoolThreads != threads) {
      if (sharedPool != null) {
        sharedPool.shutdown();
      }
      sharedPool = Executors.newFixedThreadPool(threads, r -> {
        Thread t = new Thread(r, "ccg-cuda-host-worker");
        t.setDaemon(true);
        return t;
      });
      sharedPoolThreads = threads;
    }
    return sharedPool;
  }

  final long structureVersion;
  final boolean ignorePunctuation;
  final boolean softBracketConstraints;
  final boolean softEntityNConstraints;
  final Class<?> modelClass;
  final boolean isHdpModel;
  final boolean initialLexicalized;

  final int numSentences;
  final int numNodes;
  final int numInternalNodes;
  final int numEdges;
  final int numInEdges;
  final int maxBottomLevel;
  final int maxTopLevel;
  final int numEdgeTypes;

  // Topology arrays (kept for CPU inspection/re-upload, or released after permanent GPU upload)
  final int[] sentRootNode;
  int[] bottomLevelStart;
  int[] bottomLevelEnd;
  int[] outEdgeOffset;
  int[] edgeParent;
  int[] edgeLeft;
  int[] edgeRight;
  int[] edgeSent;
  int[] edgeType;
  int[] topLevelStart;
  int[] topLevelEnd;
  int[] topOrderNodes;
  int[] inEdgeOffset;
  int[] inParent;
  int[] inSibling;
  int[] inEdgeId;

  // Deduplicated edge-type descriptors (length = numEdgeTypes)
  final byte[] typeProbKind;
  final double[] typeStaticWeight;
  final int[] typeProb0;
  final int[] typeProb1;
  final int[] typeProb2;
  final int[] typeProb3;
  final int[] typeProb4;

  // Deduplicated prob parameters (indexed into model.Distributions by probDistIdx)
  final int numProbParams;
  final int[] probDistIdx;
  final CondOutcomePair[] probPair;

  // Deduplicated count slots (indexed into model.Distributions by countSlotDistIdx)
  final int numCountSlots;
  final int[] countSlotDistIdx;
  final CondOutcomePair[] countSlotPair;

  // Per-edge-type count slot CSR for normal (!lexicalTransition) mode
  final int[] typeNormalCountOffset;
  final int[] typeNormalCountSlots;

  // Per-edge-type count slot CSR for lexicalTransition mode
  final boolean[] typeLexAffected;
  final int[] typeLexCountOffset;
  final int[] typeLexCountSlots;

  // Optional post-lex normal counts for plain ArgumentModel when lexicalized changes from false -> true
  final int[] typePostLexNormalCountOffset;
  final int[] typePostLexNormalCountSlots;

  private volatile long cudaHandle;
  private boolean permanentOnDevice = false;

  CudaForestBatch(
      long structureVersion,
      boolean ignorePunctuation,
      boolean softBracketConstraints,
      boolean softEntityNConstraints,
      Class<?> modelClass,
      boolean isHdpModel,
      boolean initialLexicalized,
      int numSentences,
      int numNodes,
      int numInternalNodes,
      int numEdges,
      int numInEdges,
      int maxBottomLevel,
      int maxTopLevel,
      int numEdgeTypes,
      int[] sentRootNode,
      int[] bottomLevelStart,
      int[] bottomLevelEnd,
      int[] outEdgeOffset,
      int[] edgeParent,
      int[] edgeLeft,
      int[] edgeRight,
      int[] edgeSent,
      int[] edgeType,
      int[] topLevelStart,
      int[] topLevelEnd,
      int[] topOrderNodes,
      int[] inEdgeOffset,
      int[] inParent,
      int[] inSibling,
      int[] inEdgeId,
      byte[] typeProbKind,
      double[] typeStaticWeight,
      int[] typeProb0,
      int[] typeProb1,
      int[] typeProb2,
      int[] typeProb3,
      int[] typeProb4,
      int[] probDistIdx,
      CondOutcomePair[] probPair,
      int[] countSlotDistIdx,
      CondOutcomePair[] countSlotPair,
      int[] typeNormalCountOffset,
      int[] typeNormalCountSlots,
      boolean[] typeLexAffected,
      int[] typeLexCountOffset,
      int[] typeLexCountSlots,
      int[] typePostLexNormalCountOffset,
      int[] typePostLexNormalCountSlots) {
    this.structureVersion = structureVersion;
    this.ignorePunctuation = ignorePunctuation;
    this.softBracketConstraints = softBracketConstraints;
    this.softEntityNConstraints = softEntityNConstraints;
    this.modelClass = modelClass;
    this.isHdpModel = isHdpModel;
    this.initialLexicalized = initialLexicalized;
    this.numSentences = numSentences;
    this.numNodes = numNodes;
    this.numInternalNodes = numInternalNodes;
    this.numEdges = numEdges;
    this.numInEdges = numInEdges;
    this.maxBottomLevel = maxBottomLevel;
    this.maxTopLevel = maxTopLevel;
    this.numEdgeTypes = numEdgeTypes;
    this.sentRootNode = sentRootNode;
    this.bottomLevelStart = bottomLevelStart;
    this.bottomLevelEnd = bottomLevelEnd;
    this.outEdgeOffset = outEdgeOffset;
    this.edgeParent = edgeParent;
    this.edgeLeft = edgeLeft;
    this.edgeRight = edgeRight;
    this.edgeSent = edgeSent;
    this.edgeType = edgeType;
    this.topLevelStart = topLevelStart;
    this.topLevelEnd = topLevelEnd;
    this.topOrderNodes = topOrderNodes;
    this.inEdgeOffset = inEdgeOffset;
    this.inParent = inParent;
    this.inSibling = inSibling;
    this.inEdgeId = inEdgeId;
    this.typeProbKind = typeProbKind;
    this.typeStaticWeight = typeStaticWeight;
    this.typeProb0 = typeProb0;
    this.typeProb1 = typeProb1;
    this.typeProb2 = typeProb2;
    this.typeProb3 = typeProb3;
    this.typeProb4 = typeProb4;
    this.numProbParams = probDistIdx.length;
    this.probDistIdx = probDistIdx;
    this.probPair = probPair;
    this.numCountSlots = countSlotDistIdx.length;
    this.countSlotDistIdx = countSlotDistIdx;
    this.countSlotPair = countSlotPair;
    this.typeNormalCountOffset = typeNormalCountOffset;
    this.typeNormalCountSlots = typeNormalCountSlots;
    this.typeLexAffected = typeLexAffected;
    this.typeLexCountOffset = typeLexCountOffset;
    this.typeLexCountSlots = typeLexCountSlots;
    this.typePostLexNormalCountOffset = typePostLexNormalCountOffset;
    this.typePostLexNormalCountSlots = typePostLexNormalCountSlots;
  }

  boolean matches(long currentStructureVersion, Model<?> model) {
    return this.structureVersion == currentStructureVersion
        && this.ignorePunctuation == Configuration.ignorePunctuation
        && this.softBracketConstraints == Configuration.softBracketConstraints
        && this.softEntityNConstraints == Configuration.softEntityNConstraints
        && this.modelClass == model.getClass()
        && (this.isHdpModel || this.initialLexicalized == ArgumentModel.isLexicalized()
            || this.typePostLexNormalCountOffset != null);
  }

  long estimateDeviceTopologyBytes() {
    return 4L * numSentences
        + 12L * (numInternalNodes + 1)
        + 20L * numEdges
        + 12L * numInEdges;
  }

  boolean isUploaded() {
    return cudaHandle != 0L;
  }

  boolean isPermanentOnDevice() {
    return permanentOnDevice;
  }

  void setPermanentOnDevice(boolean permanent) {
    this.permanentOnDevice = permanent;
  }

  void ensureUploaded() {
    if (cudaHandle != 0L) {
      return;
    }
    if (edgeParent == null && numEdges > 0) {
      throw new IllegalStateException("Host topology arrays were already released and batch is not uploaded");
    }
    cudaHandle = CudaNativeBridge.createBatch(
        numSentences,
        numNodes,
        numInternalNodes,
        numEdges,
        numInEdges,
        maxBottomLevel,
        maxTopLevel,
        numEdgeTypes,
        sentRootNode,
        bottomLevelStart,
        bottomLevelEnd,
        outEdgeOffset,
        edgeParent,
        edgeLeft,
        edgeRight,
        edgeSent,
        edgeType,
        topLevelStart,
        topLevelEnd,
        topOrderNodes,
        inEdgeOffset,
        inParent,
        inSibling,
        inEdgeId);
  }

  /**
   * Releases per-edge and per-node host topology arrays after uploading to GPU VRAM,
   * reducing Java heap footprint of this batch to ~0 bytes per edge.
   */
  void releaseHostTopologyAfterUpload() {
    if (cudaHandle == 0L) {
      return;
    }
    this.permanentOnDevice = true;
    this.bottomLevelStart = null;
    this.bottomLevelEnd = null;
    this.outEdgeOffset = null;
    this.edgeParent = null;
    this.edgeLeft = null;
    this.edgeRight = null;
    this.edgeSent = null;
    this.edgeType = null;
    this.topLevelStart = null;
    this.topLevelEnd = null;
    this.topOrderNodes = null;
    this.inEdgeOffset = null;
    this.inParent = null;
    this.inSibling = null;
    this.inEdgeId = null;
  }

  void runGpuIteration(double[] edgeWeights, double[] sentLLOut, double[] edgeLogCountsOut, double[] timingOut) {
    ensureUploaded();
    CudaNativeBridge.runIteration(cudaHandle, edgeWeights, sentLLOut, edgeLogCountsOut, timingOut);
  }

  void runGpuTypeIteration(double[] typeWeights, double[] sentLLOut, double[] typeLogCountsOut, double[] timingOut) {
    ensureUploaded();
    CudaNativeBridge.runTypeIteration(cudaHandle, typeWeights, sentLLOut, typeLogCountsOut, timingOut);
  }

  void prepareTypeWeights(ArgumentModel model, double[] paramValues, double[] outTypeWeights) {
    ArrayList<Distribution> dists = model.Distributions;
    for (int i = 0; i < numProbParams; i++) {
      Double v = dists.get(probDistIdx[i]).P(probPair[i]);
      paramValues[i] = v == null ? Log.ZERO : v;
    }

    final boolean useTagEmission = !ArgumentModel.isLexicalized() || ArgumentModel.isLexicalTransition();
    for (int t = 0; t < numEdgeTypes; t++) {
      byte kind = typeProbKind[t];
      double w;
      switch (kind) {
        case PROB_CONST:
          w = typeStaticWeight[t];
          break;
        case PROB_PUNCT_EMIT:
          w = mul2(paramValues[typeProb0[t]], paramValues[typeProb1[t]]);
          break;
        case PROB_LEX:
          int emitIdx = useTagEmission ? typeProb1[t] : typeProb2[t];
          w = mul2(paramValues[typeProb0[t]], paramValues[emitIdx]);
          break;
        case PROB_NONLEX:
          w = mul3(paramValues[typeProb0[t]], paramValues[typeProb1[t]], paramValues[typeProb2[t]]);
          w = mul2(w, typeStaticWeight[t]);
          if (typeProb3[t] >= 0) {
            w = mul3(w, paramValues[typeProb3[t]], paramValues[typeProb4[t]]);
          }
          break;
        default:
          throw new IllegalStateException("Unknown typeProbKind: " + kind);
      }
      outTypeWeights[t] = w;
    }
  }

  void prepareEdgeWeights(ArgumentModel model, double[] paramValues, double[] outWeights)
      throws InterruptedException, ExecutionException {
    double[] typeWeights = new double[numEdgeTypes];
    prepareTypeWeights(model, paramValues, typeWeights);
    if (numEdges == 0) {
      return;
    }
    if (edgeType == null) {
      throw new IllegalStateException("edgeType array was released; use prepareTypeWeights instead");
    }

    final int threads = Math.max(1, Configuration.threadCount);
    if (threads == 1 || numEdges < PARALLEL_EDGE_THRESHOLD) {
      for (int e = 0; e < numEdges; e++) {
        outWeights[e] = typeWeights[edgeType[e]];
      }
      return;
    }

    ExecutorService pool = getSharedPool(threads);
    List<Callable<Void>> tasks = new ArrayList<>(threads);
    final int chunk = (numEdges + threads - 1) / threads;
    for (int t = 0; t < threads; t++) {
      final int start = t * chunk;
      final int end = Math.min(numEdges, start + chunk);
      if (start >= end) {
        break;
      }
      tasks.add(() -> {
        for (int e = start; e < end; e++) {
          outWeights[e] = typeWeights[edgeType[e]];
        }
        return null;
      });
    }
    for (Future<Void> f : pool.invokeAll(tasks)) {
      f.get();
    }
  }

  private static double mul2(double a, double b) {
    if (a == Log.ZERO || b == Log.ZERO) {
      return Log.ZERO;
    }
    return a + b;
  }

  private static double mul3(double a, double b, double c) {
    if (a == Log.ZERO || b == Log.ZERO || c == Log.ZERO) {
      return Log.ZERO;
    }
    return a + b + c;
  }

  void aggregateTypeCounts(ArgumentModel model, double[] typeLogCounts, CountsArray targetCounts) {
    if (numEdges == 0 || numCountSlots == 0 || numEdgeTypes == 0) {
      return;
    }
    final boolean lexTrans = ArgumentModel.isLexicalTransition();
    final boolean usePostLexNormal =
        !isHdpModel && !lexTrans && !initialLexicalized && ArgumentModel.isLexicalized()
            && typePostLexNormalCountOffset != null;

    final int[] baseOffset = usePostLexNormal ? typePostLexNormalCountOffset : typeNormalCountOffset;
    final int[] baseSlots = usePostLexNormal ? typePostLexNormalCountSlots : typeNormalCountSlots;

    final double[] slotAccum = new double[numCountSlots];
    Arrays.fill(slotAccum, Log.ZERO);

    if (!lexTrans) {
      for (int t = 0; t < numEdgeTypes; t++) {
        double lc = typeLogCounts[t];
        if (lc == Log.ZERO) {
          continue;
        }
        int s0 = baseOffset[t];
        int s1 = baseOffset[t + 1];
        for (int k = s0; k < s1; k++) {
          int slot = baseSlots[k];
          slotAccum[slot] = Log.sloppy_add(slotAccum[slot], lc);
        }
      }
    } else {
      for (int t = 0; t < numEdgeTypes; t++) {
        double lc = typeLogCounts[t];
        if (lc == Log.ZERO) {
          continue;
        }
        if (typeLexAffected[t]) {
          int s0 = typeLexCountOffset[t];
          int s1 = typeLexCountOffset[t + 1];
          for (int k = s0; k < s1; k++) {
            int slot = typeLexCountSlots[k];
            slotAccum[slot] = Log.sloppy_add(slotAccum[slot], lc);
          }
        } else {
          int s0 = baseOffset[t];
          int s1 = baseOffset[t + 1];
          for (int k = s0; k < s1; k++) {
            int slot = baseSlots[k];
            slotAccum[slot] = Log.sloppy_add(slotAccum[slot], lc);
          }
        }
      }
    }

    ArrayList<Distribution> dists = model.Distributions;
    for (int s = 0; s < numCountSlots; s++) {
      double v = slotAccum[s];
      if (v != Log.ZERO) {
        targetCounts.add(dists.get(countSlotDistIdx[s]), countSlotPair[s], v);
      }
    }
  }

  void aggregateCounts(ArgumentModel model, double[] edgeLogCounts, CountsArray targetCounts)
      throws InterruptedException, ExecutionException {
    if (numEdges == 0 || numCountSlots == 0 || numEdgeTypes == 0) {
      return;
    }
    if (edgeType == null) {
      throw new IllegalStateException("edgeType array was released; use aggregateTypeCounts instead");
    }

    final int threads = Math.max(1, Configuration.threadCount);
    final double[] typeLogCounts;
    if (threads == 1 || numEdges < PARALLEL_EDGE_THRESHOLD) {
      typeLogCounts = new double[numEdgeTypes];
      Arrays.fill(typeLogCounts, Log.ZERO);
      for (int e = 0; e < numEdges; e++) {
        double lc = edgeLogCounts[e];
        if (lc != Log.ZERO) {
          int t = edgeType[e];
          typeLogCounts[t] = Log.sloppy_add(typeLogCounts[t], lc);
        }
      }
    } else {
      ExecutorService pool = getSharedPool(threads);
      List<Callable<double[]>> tasks = new ArrayList<>(threads);
      final int chunk = (numEdges + threads - 1) / threads;
      for (int t = 0; t < threads; t++) {
        final int start = t * chunk;
        final int end = Math.min(numEdges, start + chunk);
        if (start >= end) {
          break;
        }
        tasks.add(() -> {
          double[] local = new double[numEdgeTypes];
          Arrays.fill(local, Log.ZERO);
          for (int e = start; e < end; e++) {
            double lc = edgeLogCounts[e];
            if (lc != Log.ZERO) {
              int et = edgeType[e];
              local[et] = Log.sloppy_add(local[et], lc);
            }
          }
          return local;
        });
      }
      List<Future<double[]>> futures = pool.invokeAll(tasks);
      typeLogCounts = new double[numEdgeTypes];
      Arrays.fill(typeLogCounts, Log.ZERO);
      for (Future<double[]> f : futures) {
        double[] local = f.get();
        for (int t = 0; t < numEdgeTypes; t++) {
          double v = local[t];
          if (v != Log.ZERO) {
            typeLogCounts[t] = Log.sloppy_add(typeLogCounts[t], v);
          }
        }
      }
    }

    aggregateTypeCounts(model, typeLogCounts, targetCounts);
  }

  public int getNumSentences() { return numSentences; }
  public int getNumNodes() { return numNodes; }
  public int getNumInternalNodes() { return numInternalNodes; }
  public int getNumEdges() { return numEdges; }
  public int getNumInEdges() { return numInEdges; }
  public int getMaxBottomLevel() { return maxBottomLevel; }
  public int getMaxTopLevel() { return maxTopLevel; }
  public int getNumProbParams() { return numProbParams; }
  public int getNumCountSlots() { return numCountSlots; }
  public int getNumEdgeTypes() { return numEdgeTypes; }

  @Override
  public synchronized void close() {
    if (cudaHandle != 0L) {
      long h = cudaHandle;
      cudaHandle = 0L;
      CudaNativeBridge.destroyBatch(h);
    }
  }

  @Override
  protected void finalize() throws Throwable {
    try {
      close();
    } finally {
      super.finalize();
    }
  }
}
