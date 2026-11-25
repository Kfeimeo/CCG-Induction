package CCGInduction.learning.cuda;

import CCGInduction.Configuration;
import CCGInduction.grammar.Grammar;
import CCGInduction.learning.CountsArray;
import CCGInduction.models.ArgumentModel;
import CCGInduction.models.Model;
import CCGInduction.parser.Chart;
import CCGInduction.parser.Charts;
import CCGInduction.parser.SerializableCharts;
import CCGInduction.utils.Logger;
import CCGInduction.utils.Math.Log;

import java.util.ArrayList;
import java.util.List;

/**
 * CUDA Inside-Outside driver mirroring {@link Model#InsideOutside(Charts, Model, double)}.
 * Automatically shards large chart collections into GPU-friendly chunks with a 3-tier
 * memory hierarchy (GPU VRAM resident -> Java Heap resident -> on-demand from SerializableCharts).
 */
public final class CudaInsideOutside {
  private static final int MAX_SENTENCES_PER_CHUNK = 200;
  private static final long VRAM_RESERVE_BYTES = 1_200L * 1024L * 1024L;
  private static final long HEAP_RESERVE_BYTES = 700L * 1024L * 1024L;

  private static final CudaTimingStats lastPhaseStats = new CudaTimingStats();
  private static final CudaTimingStats cumulativeStats = new CudaTimingStats();
  private static volatile String loggedDeviceInfo = null;

  private CudaInsideOutside() {}

  public static CudaTimingStats getLastPhaseStats() {
    return lastPhaseStats;
  }

  public static CudaTimingStats getCumulativeStats() {
    return cumulativeStats;
  }

  public static void resetCumulativeStats() {
    cumulativeStats.reset();
  }

  private static final class ChunkSlot implements AutoCloseable {
    final int startSent;
    final int endSent;
    CudaForestBatch batch;

    ChunkSlot(int startSent, int endSent, CudaForestBatch batch) {
      this.startSent = startSent;
      this.endSent = endSent;
      this.batch = batch;
    }

    @Override
    public void close() {
      if (batch != null) {
        batch.close();
      }
    }
  }

  private static final class CudaForestPlan implements AutoCloseable {
    final long structureVersion;
    final boolean ignorePunctuation;
    final boolean softBracketConstraints;
    final boolean softEntityNConstraints;
    final Class<?> modelClass;
    final boolean isHdpModel;
    final boolean initialLexicalized;

    final List<ChunkSlot> chunks;
    final int totalSentences;
    final int totalNodes;
    final int totalInternalNodes;
    final int totalEdges;
    final int totalInEdges;
    final int maxBottomLevel;
    final int maxTopLevel;
    final int maxProbParams;
    final int maxCountSlots;
    final int maxEdgeTypes;
    final int maxChunkSentences;
    final int vramResidentChunks;
    final int hostResidentChunks;
    final int streamingChunks;

    CudaForestPlan(
        long structureVersion,
        boolean ignorePunctuation,
        boolean softBracketConstraints,
        boolean softEntityNConstraints,
        Class<?> modelClass,
        boolean isHdpModel,
        boolean initialLexicalized,
        List<ChunkSlot> chunks,
        int totalSentences,
        int totalNodes,
        int totalInternalNodes,
        int totalEdges,
        int totalInEdges,
        int maxBottomLevel,
        int maxTopLevel,
        int maxProbParams,
        int maxCountSlots,
        int maxEdgeTypes,
        int maxChunkSentences,
        int vramResidentChunks,
        int hostResidentChunks,
        int streamingChunks) {
      this.structureVersion = structureVersion;
      this.ignorePunctuation = ignorePunctuation;
      this.softBracketConstraints = softBracketConstraints;
      this.softEntityNConstraints = softEntityNConstraints;
      this.modelClass = modelClass;
      this.isHdpModel = isHdpModel;
      this.initialLexicalized = initialLexicalized;
      this.chunks = chunks;
      this.totalSentences = totalSentences;
      this.totalNodes = totalNodes;
      this.totalInternalNodes = totalInternalNodes;
      this.totalEdges = totalEdges;
      this.totalInEdges = totalInEdges;
      this.maxBottomLevel = maxBottomLevel;
      this.maxTopLevel = maxTopLevel;
      this.maxProbParams = maxProbParams;
      this.maxCountSlots = maxCountSlots;
      this.maxEdgeTypes = maxEdgeTypes;
      this.maxChunkSentences = maxChunkSentences;
      this.vramResidentChunks = vramResidentChunks;
      this.hostResidentChunks = hostResidentChunks;
      this.streamingChunks = streamingChunks;
    }

    boolean matches(long currentStructureVersion, Model<?> model) {
      return this.structureVersion == currentStructureVersion
          && this.ignorePunctuation == Configuration.ignorePunctuation
          && this.softBracketConstraints == Configuration.softBracketConstraints
          && this.softEntityNConstraints == Configuration.softEntityNConstraints
          && this.modelClass == model.getClass()
          && (this.isHdpModel || this.initialLexicalized == ArgumentModel.isLexicalized());
    }

    @Override
    public void close() {
      for (ChunkSlot slot : chunks) {
        slot.close();
      }
    }
  }

  public static <G extends Grammar, C extends Chart<G>> void runInsideOutside(
      Charts<G, C> charts, Model<G> model, double threshold) throws Exception {
    if (Configuration.trainK != 1 || Configuration.viterbi) {
      throw new UnsupportedOperationException(
          "CUDA IO backend currently only supports trainK=1 and viterbi=false (got trainK="
              + Configuration.trainK + ", viterbi=" + Configuration.viterbi + ")");
    }
    if (!(model instanceof ArgumentModel)) {
      throw new UnsupportedOperationException(
          "CUDA IO backend currently only supports ArgumentModel / HDPArgumentModel (got "
              + model.getClass().getName() + ")");
    }

    String devInfo = CudaNativeBridge.requireAvailableDevice();
    if (!devInfo.equals(loggedDeviceInfo)) {
      loggedDeviceInfo = devInfo;
      Logger.logln("Using CUDA IO backend: " + devInfo);
    }

    Logger.timestamp("Inside-Outside");
    lastPhaseStats.reset();
    lastPhaseStats.phases = 1;

    ArgumentModel argModel = (ArgumentModel) model;
    CudaForestPlan plan = obtainOrEncodePlan(charts, argModel, lastPhaseStats);

    double[] paramValues = new double[Math.max(1, plan.maxProbParams)];
    double[] typeWeights = new double[Math.max(1, plan.maxEdgeTypes)];
    double[] sentLL = new double[Math.max(1, plan.maxChunkSentences)];
    double[] typeLogCounts = new double[Math.max(1, plan.maxEdgeTypes)];
    double[] gpuTimingMs = new double[3];

    @SuppressWarnings("unchecked")
    final SerializableCharts<G, C> sCharts =
        (charts instanceof SerializableCharts && ((SerializableCharts<?, ?>) charts).isReadFromMemory())
            ? (SerializableCharts<G, C>) charts
            : null;

    double spll = Log.ZERO;
    for (int iteration = 0; iteration <= Configuration.maxItr; ++iteration) {
      model.accumulatedCounts = new CountsArray();
      model.Distributions.forEach(model.accumulatedCounts::addDist);
      model.LL.clear();

      long iterWeightNs = 0L;
      long iterJniNs = 0L;
      long iterH2dNs = 0L;
      long iterGpuNs = 0L;
      long iterD2hNs = 0L;
      long iterAggNs = 0L;

      for (int cIdx = 0; cIdx < plan.chunks.size(); cIdx++) {
        ChunkSlot slot = plan.chunks.get(cIdx);
        CudaForestBatch batch = slot.batch;
        boolean transientBatch = false;
        if (batch == null) {
          long d0 = System.nanoTime();
          batch = CudaForestEncoder.encodeRange(sCharts, slot.startSent, slot.endSent, argModel);
          lastPhaseStats.forestDecodeEncodeNs += (System.nanoTime() - d0);
          transientBatch = true;
          if (batch.getNumProbParams() > paramValues.length) {
            paramValues = new double[batch.getNumProbParams()];
          }
          if (batch.getNumEdgeTypes() > typeWeights.length) {
            typeWeights = new double[batch.getNumEdgeTypes()];
            typeLogCounts = new double[batch.getNumEdgeTypes()];
          }
          if (batch.getNumSentences() > sentLL.length) {
            sentLL = new double[batch.getNumSentences()];
          }
        }

        try {
          long t0 = System.nanoTime();
          batch.prepareTypeWeights(argModel, paramValues, typeWeights);
          long t1 = System.nanoTime();
          iterWeightNs += (t1 - t0);

          long j0 = System.nanoTime();
          batch.runGpuTypeIteration(typeWeights, sentLL, typeLogCounts, gpuTimingMs);
          long j1 = System.nanoTime();
          iterJniNs += (j1 - j0);
          iterH2dNs += (long) (gpuTimingMs[0] * 1_000_000.0);
          iterGpuNs += (long) (gpuTimingMs[1] * 1_000_000.0);
          iterD2hNs += (long) (gpuTimingMs[2] * 1_000_000.0);

          for (int s = 0; s < batch.numSentences; s++) {
            if (batch.sentRootNode[s] >= 0) {
              double ll = sentLL[s];
              if (ll > Log.ONE || ll == Log.ZERO || Double.isNaN(ll)) {
                throw new Log.MathException(
                    "Inside P (" + ll + ") invalid for parseable sentence index " + (slot.startSent + s));
              }
              model.LL.add(ll);
            }
          }

          long c0 = System.nanoTime();
          batch.aggregateTypeCounts(argModel, typeLogCounts, model.accumulatedCounts);
          long c1 = System.nanoTime();
          iterAggNs += (c1 - c0);
        } finally {
          if (transientBatch || !batch.isPermanentOnDevice()) {
            batch.close();
          }
        }
      }

      long uDist0 = System.nanoTime();
      model.accumulatedCounts.updateDistributions();
      long uDist1 = System.nanoTime();
      iterAggNs += (uDist1 - uDist0);

      lastPhaseStats.weightPrepNs += iterWeightNs;
      lastPhaseStats.jniRoundTripNs += iterJniNs;
      lastPhaseStats.h2dTransferNs += iterH2dNs;
      lastPhaseStats.gpuComputeNs += iterGpuNs;
      lastPhaseStats.d2hTransferNs += iterD2hNs;
      lastPhaseStats.countAggNs += iterAggNs;

      if (iteration == 0) {
        lastPhaseStats.firstIterWeightPrepNs = iterWeightNs;
        lastPhaseStats.firstIterH2dNs = iterH2dNs;
        lastPhaseStats.firstIterGpuNs = iterGpuNs;
        lastPhaseStats.firstIterD2hNs = iterD2hNs;
        lastPhaseStats.firstIterJniNs = iterJniNs;
        lastPhaseStats.firstIterCountAggNs = iterAggNs;
      }
      lastPhaseStats.iterations++;

      double newLL = model.LL.prod();
      double v = Math.abs((spll - newLL) / spll);
      Logger.logln(String.format("\rnLL: %11.2f    (o-n)/o: %11.10f", (-1) * newLL, v));
      if (v < threshold || Log.equal(spll, newLL)) {
        Logger.logln("Converged to: " + threshold);
        break;
      }
      if (newLL == Log.ZERO) {
        Logger.logln("Could not parse any of the sentences");
        break;
      }
      spll = newLL;

      long u0 = System.nanoTime();
      model.update();
      long u1 = System.nanoTime();
      lastPhaseStats.modelUpdateNs += (u1 - u0);
    }

    if (!(charts instanceof SerializableCharts)) {
      plan.close();
    }

    cumulativeStats.addFrom(lastPhaseStats);
    Logger.logln(String.format(
        "CUDA Forest Stats: sents=%d nodes=%d internal=%d edges=%d inEdges=%d maxBotLvl=%d maxTopLvl=%d probParams=%d countSlots=%d edgeTypes=%d chunks=%d (vram=%d host=%d stream=%d)",
        plan.totalSentences, plan.totalNodes, plan.totalInternalNodes,
        plan.totalEdges, plan.totalInEdges, plan.maxBottomLevel, plan.maxTopLevel,
        plan.maxProbParams, plan.maxCountSlots, plan.maxEdgeTypes,
        plan.chunks.size(), plan.vramResidentChunks, plan.hostResidentChunks, plan.streamingChunks));
    Logger.logln(lastPhaseStats.formatSummary("phase"));
  }

  private static <G extends Grammar, C extends Chart<G>> CudaForestPlan obtainOrEncodePlan(
      Charts<G, C> charts, ArgumentModel model, CudaTimingStats stats) throws Exception {
    if (charts instanceof SerializableCharts && ((SerializableCharts<?, ?>) charts).isReadFromMemory()) {
      @SuppressWarnings("unchecked")
      SerializableCharts<G, C> sCharts = (SerializableCharts<G, C>) charts;
      Object cached = sCharts.getCudaForestCache();
      if (cached instanceof CudaForestPlan) {
        CudaForestPlan plan = (CudaForestPlan) cached;
        if (plan.matches(sCharts.getStructureVersion(), model)) {
          stats.reusedCachedForest = true;
          return plan;
        }
      }

      CudaForestPlan plan = buildShardedPlanFromSerializable(sCharts, model, stats);
      sCharts.setCudaForestCache(plan);
      return plan;
    }

    long t0 = System.nanoTime();
    CudaForestBatch batch = CudaForestEncoder.encode(charts, model);
    long t1 = System.nanoTime();
    batch.ensureUploaded();
    batch.setPermanentOnDevice(true);
    long t2 = System.nanoTime();
    stats.forestDecodeEncodeNs += (t1 - t0);
    stats.gpuBatchUploadNs += (t2 - t1);

    List<ChunkSlot> chunks = new ArrayList<>(1);
    chunks.add(new ChunkSlot(0, batch.getNumSentences(), batch));
    return new CudaForestPlan(
        0L,
        Configuration.ignorePunctuation,
        Configuration.softBracketConstraints,
        Configuration.softEntityNConstraints,
        model.getClass(),
        model instanceof CCGInduction.models.HDPArgumentModel,
        ArgumentModel.isLexicalized(),
        chunks,
        batch.getNumSentences(),
        batch.getNumNodes(),
        batch.getNumInternalNodes(),
        batch.getNumEdges(),
        batch.getNumInEdges(),
        batch.getMaxBottomLevel(),
        batch.getMaxTopLevel(),
        batch.getNumProbParams(),
        batch.getNumCountSlots(),
        batch.getNumEdgeTypes(),
        batch.getNumSentences(),
        1, 0, 0);
  }

  private static <G extends Grammar, C extends Chart<G>> CudaForestPlan buildShardedPlanFromSerializable(
      SerializableCharts<G, C> sCharts, ArgumentModel model, CudaTimingStats stats) throws Exception {
    final int total = sCharts.size();
    final int numChunks = Math.max(1, (total + MAX_SENTENCES_PER_CHUNK - 1) / MAX_SENTENCES_PER_CHUNK);
    final List<ChunkSlot> chunks = new ArrayList<>(numChunks);

    int totalNodes = 0;
    int totalInternal = 0;
    int totalEdges = 0;
    int totalInEdges = 0;
    int maxBotLvl = 0;
    int maxTopLvl = 0;
    int maxProbParams = 0;
    int maxCountSlots = 0;
    int maxEdgeTypes = 0;
    int maxChunkSentences = 0;
    int vramChunks = 0;
    int hostChunks = 0;
    int streamChunks = 0;

    for (int start = 0; start < total; start += MAX_SENTENCES_PER_CHUNK) {
      int end = Math.min(total, start + MAX_SENTENCES_PER_CHUNK);
      long t0 = System.nanoTime();
      CudaForestBatch chunk = CudaForestEncoder.encodeRange(sCharts, start, end, model);
      long t1 = System.nanoTime();
      stats.forestDecodeEncodeNs += (t1 - t0);

      totalNodes += chunk.getNumNodes();
      totalInternal += chunk.getNumInternalNodes();
      totalEdges += chunk.getNumEdges();
      totalInEdges += chunk.getNumInEdges();
      if (chunk.getMaxBottomLevel() > maxBotLvl) maxBotLvl = chunk.getMaxBottomLevel();
      if (chunk.getMaxTopLevel() > maxTopLvl) maxTopLvl = chunk.getMaxTopLevel();
      if (chunk.getNumProbParams() > maxProbParams) maxProbParams = chunk.getNumProbParams();
      if (chunk.getNumCountSlots() > maxCountSlots) maxCountSlots = chunk.getNumCountSlots();
      if (chunk.getNumEdgeTypes() > maxEdgeTypes) maxEdgeTypes = chunk.getNumEdgeTypes();
      if (chunk.getNumSentences() > maxChunkSentences) maxChunkSentences = chunk.getNumSentences();

      long neededVram = chunk.estimateDeviceTopologyBytes();
      long freeVram = CudaNativeBridge.getFreeDeviceMemoryBytes();
      if (freeVram - neededVram >= VRAM_RESERVE_BYTES) {
        long u0 = System.nanoTime();
        chunk.ensureUploaded();
        chunk.releaseHostTopologyAfterUpload();
        long u1 = System.nanoTime();
        stats.gpuBatchUploadNs += (u1 - u0);
        chunks.add(new ChunkSlot(start, end, chunk));
        vramChunks++;
      } else {
        Runtime rt = Runtime.getRuntime();
        long freeHeap = rt.maxMemory() - (rt.totalMemory() - rt.freeMemory());
        if (freeHeap < HEAP_RESERVE_BYTES) {
          System.gc();
          freeHeap = rt.maxMemory() - (rt.totalMemory() - rt.freeMemory());
        }
        if (freeHeap >= HEAP_RESERVE_BYTES) {
          chunk.setPermanentOnDevice(false);
          chunks.add(new ChunkSlot(start, end, chunk));
          hostChunks++;
        } else {
          chunk.close();
          chunks.add(new ChunkSlot(start, end, null));
          streamChunks++;
        }
      }
    }

    return new CudaForestPlan(
        sCharts.getStructureVersion(),
        Configuration.ignorePunctuation,
        Configuration.softBracketConstraints,
        Configuration.softEntityNConstraints,
        model.getClass(),
        model instanceof CCGInduction.models.HDPArgumentModel,
        ArgumentModel.isLexicalized(),
        chunks,
        total,
        totalNodes,
        totalInternal,
        totalEdges,
        totalInEdges,
        maxBotLvl,
        maxTopLvl,
        maxProbParams,
        maxCountSlots,
        maxEdgeTypes,
        maxChunkSentences,
        vramChunks,
        hostChunks,
        streamChunks);
  }
}
