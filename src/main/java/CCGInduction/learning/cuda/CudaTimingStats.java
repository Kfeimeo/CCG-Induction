package CCGInduction.learning.cuda;

/**
 * Detailed phase timing statistics for CUDA Inside-Outside execution.
 */
public final class CudaTimingStats {
  public long forestDecodeEncodeNs;
  public long gpuBatchUploadNs;
  public long weightPrepNs;
  public long h2dTransferNs;
  public long gpuComputeNs;
  public long d2hTransferNs;
  public long jniRoundTripNs;
  public long countAggNs;
  public long modelUpdateNs;
  public long firstIterWeightPrepNs;
  public long firstIterH2dNs;
  public long firstIterGpuNs;
  public long firstIterD2hNs;
  public long firstIterJniNs;
  public long firstIterCountAggNs;
  public int iterations;
  public int phases;
  public boolean reusedCachedForest;

  public void reset() {
    forestDecodeEncodeNs = 0L;
    gpuBatchUploadNs = 0L;
    weightPrepNs = 0L;
    h2dTransferNs = 0L;
    gpuComputeNs = 0L;
    d2hTransferNs = 0L;
    jniRoundTripNs = 0L;
    countAggNs = 0L;
    modelUpdateNs = 0L;
    firstIterWeightPrepNs = 0L;
    firstIterH2dNs = 0L;
    firstIterGpuNs = 0L;
    firstIterD2hNs = 0L;
    firstIterJniNs = 0L;
    firstIterCountAggNs = 0L;
    iterations = 0;
    phases = 0;
    reusedCachedForest = false;
  }

  public void addFrom(CudaTimingStats other) {
    forestDecodeEncodeNs += other.forestDecodeEncodeNs;
    gpuBatchUploadNs += other.gpuBatchUploadNs;
    weightPrepNs += other.weightPrepNs;
    h2dTransferNs += other.h2dTransferNs;
    gpuComputeNs += other.gpuComputeNs;
    d2hTransferNs += other.d2hTransferNs;
    jniRoundTripNs += other.jniRoundTripNs;
    countAggNs += other.countAggNs;
    modelUpdateNs += other.modelUpdateNs;
    if (phases == 0 && other.iterations > 0) {
      firstIterWeightPrepNs = other.firstIterWeightPrepNs;
      firstIterH2dNs = other.firstIterH2dNs;
      firstIterGpuNs = other.firstIterGpuNs;
      firstIterD2hNs = other.firstIterD2hNs;
      firstIterJniNs = other.firstIterJniNs;
      firstIterCountAggNs = other.firstIterCountAggNs;
    }
    iterations += other.iterations;
    phases += other.phases;
  }

  public String formatSummary(String label) {
    return String.format(
        "[CUDA IO Timing - %s] phases=%d iters=%d cached=%s | decode+encode=%.2f ms (gpuUpload=%.2f ms) | "
            + "weightPrep=%.2f ms | H2D=%.2f ms | GPU=%.2f ms | D2H=%.2f ms (jniWall=%.2f ms) | "
            + "countAgg=%.2f ms | modelUpdate=%.2f ms | firstIter(w=%.2f, h2d=%.2f, gpu=%.2f, d2h=%.2f, agg=%.2f ms)",
        label,
        phases,
        iterations,
        reusedCachedForest,
        forestDecodeEncodeNs / 1e6,
        gpuBatchUploadNs / 1e6,
        weightPrepNs / 1e6,
        h2dTransferNs / 1e6,
        gpuComputeNs / 1e6,
        d2hTransferNs / 1e6,
        jniRoundTripNs / 1e6,
        countAggNs / 1e6,
        modelUpdateNs / 1e6,
        firstIterWeightPrepNs / 1e6,
        firstIterH2dNs / 1e6,
        firstIterGpuNs / 1e6,
        firstIterD2hNs / 1e6,
        firstIterCountAggNs / 1e6);
  }
}
