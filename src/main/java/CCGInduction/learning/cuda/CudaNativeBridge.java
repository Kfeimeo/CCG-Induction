package CCGInduction.learning.cuda;

import java.io.File;

/**
 * JNI bridge for the CUDA Inside-Outside native library.
 */
public final class CudaNativeBridge {
  private static volatile boolean loaded = false;
  private static volatile Throwable loadError = null;
  private static final String LIB_BASE_NAME = "ccg_cuda_io";

  private CudaNativeBridge() {}

  public static synchronized void ensureLoaded() {
    if (loaded) {
      return;
    }
    if (loadError != null) {
      throw new IllegalStateException("CUDA IO native library failed to load: " + loadError.getMessage(), loadError);
    }

    String override = System.getProperty("ccg.cuda.lib");
    if (override != null && !override.trim().isEmpty()) {
      File f = new File(override.trim());
      try {
        if (!f.isFile()) {
          throw new UnsatisfiedLinkError("Configured -Dccg.cuda.lib file does not exist: " + f.getAbsolutePath());
        }
        System.load(f.getAbsolutePath());
        loaded = true;
        return;
      } catch (Throwable t) {
        loadError = t;
        throw new IllegalStateException("Failed to load CUDA IO native library from -Dccg.cuda.lib="
            + override + ": " + t.getMessage(), t);
      }
    }

    try {
      System.loadLibrary(LIB_BASE_NAME);
      loaded = true;
      return;
    } catch (UnsatisfiedLinkError firstErr) {
      String libFileName = System.mapLibraryName(LIB_BASE_NAME);
      String[] candidates = new String[] {
          "target/native/" + libFileName,
          "native/" + libFileName,
          libFileName
      };
      for (String candidate : candidates) {
        File f = new File(candidate);
        if (f.isFile()) {
          try {
            System.load(f.getAbsolutePath());
            loaded = true;
            return;
          } catch (Throwable t) {
            loadError = t;
            throw new IllegalStateException("Found native library at " + f.getAbsolutePath()
                + " but failed to load it: " + t.getMessage(), t);
          }
        }
      }
      loadError = firstErr;
      throw new IllegalStateException(
          "CUDA IO backend selected (ioBackend=cuda), but native library '" + libFileName
              + "' was not found in java.library.path or target/native/. "
              + "Build it with scripts/build_cuda_native.ps1 (Windows) or scripts/build_cuda_native.sh (Linux), "
              + "or pass -Djava.library.path=target/native.",
          firstErr);
    }
  }

  public static boolean isAvailable() {
    try {
      ensureLoaded();
      String info = getDeviceInfo();
      return info != null && !info.isEmpty();
    } catch (Throwable t) {
      return false;
    }
  }

  public static String requireAvailableDevice() {
    ensureLoaded();
    return getDeviceInfo();
  }

  public static native String getDeviceInfo();

  public static native long getFreeDeviceMemoryBytes();

  static native long createBatch(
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
      int[] inEdgeId);

  static native void runIteration(
      long handle,
      double[] edgeWeights,
      double[] sentLikelihoodsOut,
      double[] edgeLogCountsOut,
      double[] timingOut);

  static native void runTypeIteration(
      long handle,
      double[] typeWeights,
      double[] sentLikelihoodsOut,
      double[] typeLogCountsOut,
      double[] timingOut);

  static native void destroyBatch(long handle);
}
