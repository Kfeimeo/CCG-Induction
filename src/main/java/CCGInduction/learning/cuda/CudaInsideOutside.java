package CCGInduction.learning.cuda;

import CCGInduction.Configuration;
import CCGInduction.grammar.Grammar;
import CCGInduction.learning.CountsArray;
import CCGInduction.models.ArgumentModel;
import CCGInduction.models.HDPArgumentModel;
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
 * Processes stored charts in batches and accumulates counts across the corpus per iteration.
 */
public final class CudaInsideOutside {
  private static final long VRAM_RESERVE_BYTES = 1_200L * 1024L * 1024L;
  private static final long HEAP_RESERVE_BYTES = 700L * 1024L * 1024L;

  private static final CudaTimingStats lastPhaseStats = new CudaTimingStats();
  private static final CudaTimingStats cumulativeStats = new CudaTimingStats();
  private static volatile String loggedDeviceInfo = null;

  private CudaInsideOutside() {}

  private static final class ChunkSlot implements AutoCloseable {
    final int startSent;
    final int endSent;
    final CudaForestBatch batch;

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
    final int batchSentences;

    final List<ChunkSlot> chunks;
    final int totalSentences;
    long totalNodes;
    long totalInternalNodes;
    long totalEdges;
    long totalInEdges;
    int maxBottomLevel;
    int maxTopLevel;
    int maxProbParams;
    int maxCountSlots;
    int maxEdgeTypes;
    int maxChunkSentences;
    int vramResidentChunks;
    int hostResidentChunks;
    int streamingChunks;

    CudaForestPlan(long structureVersion, ArgumentModel model, int totalSentences, int numChunks) {
      this.structureVersion = structureVersion;
      this.ignorePunctuation = Configuration.ignorePunctuation;
      this.softBracketConstraints = Configuration.softBracketConstraints;
      this.softEntityNConstraints = Configuration.softEntityNConstraints;
      this.modelClass = model.getClass();
      this.isHdpModel = model instanceof HDPArgumentModel;
      this.initialLexicalized = ArgumentModel.isLexicalized();
      this.batchSentences = Configuration.cudaBatchSentences;
      this.chunks = new ArrayList<>(numChunks);
      this.totalSentences = totalSentences;
    }

    void recordBatch(CudaForestBatch batch) {
      totalNodes += batch.getNumNodes();
      totalInternalNodes += batch.getNumInternalNodes();
      totalEdges += batch.getNumEdges();
      totalInEdges += batch.getNumInEdges();
      maxBottomLevel = Math.max(maxBottomLevel, batch.getMaxBottomLevel());
      maxTopLevel = Math.max(maxTopLevel, batch.getMaxTopLevel());
      maxProbParams = Math.max(maxProbParams, batch.getNumProbParams());
      maxCountSlots = Math.max(maxCountSlots, batch.getNumCountSlots());
      maxEdgeTypes = Math.max(maxEdgeTypes, batch.getNumEdgeTypes());
      maxChunkSentences = Math.max(maxChunkSentences, batch.getNumSentences());
    }

    boolean matches(long currentStructureVersion, Model<?> model) {
      return this.structureVersion == currentStructureVersion
          && this.batchSentences == Configuration.cudaBatchSentences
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
      chunks.clear();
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
    SerializableCharts<G, C> storedCharts = charts instanceof SerializableCharts
        ? (SerializableCharts<G, C>) charts : null;
    if (storedCharts != null && !storedCharts.hasStoredCharts()) {
      storedCharts = null;
    }
    boolean cachePlan = storedCharts != null && !storedCharts.spillsToDisk();
    CudaForestPlan plan = obtainOrEncodePlan(charts, storedCharts, argModel, lastPhaseStats);
    boolean completed = false;
    try {
      runIterations(storedCharts, model, argModel, threshold, plan);
      completed = true;
    } finally {
      if (!cachePlan) {
        plan.close();
      } else if (!completed) {
        storedCharts.setCudaForestCache(null);
      }
    }

    cumulativeStats.addFrom(lastPhaseStats);
    Logger.logln(String.format(
        "CUDA Forest Stats: sents=%d nodes=%d internal=%d edges=%d inEdges=%d maxBotLvl=%d maxTopLvl=%d probParams=%d countSlots=%d edgeTypes=%d chunks=%d (vram=%d host=%d stream=%d)",
        plan.totalSentences, plan.totalNodes, plan.totalInternalNodes,
        plan.totalEdges, plan.totalInEdges, plan.maxBottomLevel, plan.maxTopLevel,
        plan.maxProbParams, plan.maxCountSlots, plan.maxEdgeTypes,
        plan.vramResidentChunks + plan.hostResidentChunks + plan.streamingChunks,
        plan.vramResidentChunks, plan.hostResidentChunks, plan.streamingChunks));
    Logger.logln(lastPhaseStats.formatSummary("phase"));
  }

  private static <G extends Grammar, C extends Chart<G>> void runIterations(
      SerializableCharts<G, C> storedCharts, Model<G> model, ArgumentModel argModel,
      double threshold, CudaForestPlan plan) throws Exception {

    double[] paramValues = new double[Math.max(1, plan.maxProbParams)];
    double[] typeWeights = new double[Math.max(1, plan.maxEdgeTypes)];
    double[] sentLL = new double[Math.max(1, plan.maxChunkSentences)];
    double[] typeLogCounts = new double[Math.max(1, plan.maxEdgeTypes)];
    double[] gpuTimingMs = new double[3];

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

      for (ChunkSlot slot : plan.chunks) {
        CudaForestBatch batch = slot.batch;
        if (batch == null) {
          long d0 = System.nanoTime();
          batch = CudaForestEncoder.encodeRange(storedCharts, slot.startSent, slot.endSent, argModel);
          lastPhaseStats.forestDecodeEncodeNs += (System.nanoTime() - d0);
          if (iteration == 0 && storedCharts.spillsToDisk()) {
            plan.recordBatch(batch);
          }
        }

        try {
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

          long t0 = System.nanoTime();
          batch.prepareTypeWeights(argModel, paramValues, typeWeights);
          iterWeightNs += (System.nanoTime() - t0);

          long j0 = System.nanoTime();
          batch.runGpuTypeIteration(typeWeights, sentLL, typeLogCounts, gpuTimingMs);
          iterJniNs += (System.nanoTime() - j0);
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
          if (!batch.isPermanentOnDevice()) {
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
  }

  private static <G extends Grammar, C extends Chart<G>> CudaForestPlan obtainOrEncodePlan(
      Charts<G, C> charts, SerializableCharts<G, C> storedCharts, ArgumentModel model,
      CudaTimingStats stats) throws Exception {
    if (storedCharts != null) {
      Object cached = storedCharts.getCudaForestCache();
      if (cached instanceof CudaForestPlan) {
        CudaForestPlan plan = (CudaForestPlan) cached;
        if (plan.matches(storedCharts.getStructureVersion(), model)) {
          stats.reusedCachedForest = true;
          return plan;
        }
      }

      // Release the old plan before allocating its replacement.
      storedCharts.setCudaForestCache(null);
      CudaForestPlan plan = buildShardedPlan(storedCharts, model, stats);
      if (!storedCharts.spillsToDisk()) {
        storedCharts.setCudaForestCache(plan);
      }
      return plan;
    }

    long t0 = System.nanoTime();
    CudaForestBatch batch = CudaForestEncoder.encode(charts, model);
    long t1 = System.nanoTime();
    try {
      batch.ensureUploaded();
      batch.setPermanentOnDevice(true);
      stats.forestDecodeEncodeNs += (t1 - t0);
      stats.gpuBatchUploadNs += (System.nanoTime() - t1);

      CudaForestPlan plan = new CudaForestPlan(0L, model, batch.getNumSentences(), 1);
      plan.chunks.add(new ChunkSlot(0, batch.getNumSentences(), batch));
      plan.recordBatch(batch);
      plan.vramResidentChunks++;
      return plan;
    } catch (RuntimeException | Error e) {
      batch.close();
      throw e;
    }
  }

  private static <G extends Grammar, C extends Chart<G>> CudaForestPlan buildShardedPlan(
      SerializableCharts<G, C> storedCharts, ArgumentModel model, CudaTimingStats stats) throws Exception {
    int total = storedCharts.size();
    int batchSize = Configuration.cudaBatchSentences;
    int numChunks = (int) ((total + (long) batchSize - 1) / batchSize);
    CudaForestPlan plan = new CudaForestPlan(storedCharts.getStructureVersion(), model, total, numChunks);
    try {
      for (int start = 0; start < total; ) {
        int end = start + Math.min(batchSize, total - start);
        CudaForestBatch batch = storedCharts.spillsToDisk()
            ? null : cacheBatch(storedCharts, model, stats, plan, start, end);
        if (batch == null) {
          plan.streamingChunks++;
        }
        plan.chunks.add(new ChunkSlot(start, end, batch));
        start = end;
      }
      return plan;
    } catch (Exception | Error e) {
      plan.close();
      throw e;
    }
  }

  private static <G extends Grammar, C extends Chart<G>> CudaForestBatch cacheBatch(
      SerializableCharts<G, C> storedCharts, ArgumentModel model, CudaTimingStats stats,
      CudaForestPlan plan, int start, int end) throws Exception {
    long t0 = System.nanoTime();
    CudaForestBatch batch = CudaForestEncoder.encodeRange(storedCharts, start, end, model);
    stats.forestDecodeEncodeNs += (System.nanoTime() - t0);
    plan.recordBatch(batch);
    try {
      long neededVram = batch.estimateDeviceTopologyBytes();
      long freeVram = CudaNativeBridge.getFreeDeviceMemoryBytes();
      if (freeVram - neededVram >= VRAM_RESERVE_BYTES) {
        long u0 = System.nanoTime();
        batch.ensureUploaded();
        batch.releaseHostTopologyAfterUpload();
        stats.gpuBatchUploadNs += (System.nanoTime() - u0);
        plan.vramResidentChunks++;
        return batch;
      }

      Runtime rt = Runtime.getRuntime();
      long freeHeap = rt.maxMemory() - (rt.totalMemory() - rt.freeMemory());
      if (freeHeap < HEAP_RESERVE_BYTES) {
        System.gc();
        freeHeap = rt.maxMemory() - (rt.totalMemory() - rt.freeMemory());
      }
      if (freeHeap >= HEAP_RESERVE_BYTES) {
        plan.hostResidentChunks++;
        return batch;
      }
      batch.close();
      return null;
    } catch (RuntimeException | Error e) {
      batch.close();
      throw e;
    }
  }
}
