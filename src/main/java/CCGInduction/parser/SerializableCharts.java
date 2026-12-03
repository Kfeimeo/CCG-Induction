package CCGInduction.parser;

import CCGInduction.Configuration;
import CCGInduction.grammar.Grammar;
import CCGInduction.utils.Logger;
import CCGInduction.data.Sentences;
import CCGInduction.models.Model;

import java.io.BufferedInputStream;
import java.io.ObjectInputStream;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.zip.GZIPInputStream;

/**
 * @author bisk1
 * A collection of charts which stores serialized charts in memory or on disk.
 * @param <G>
 * @param <T>
 */
public abstract class SerializableCharts<G extends Grammar, T extends Chart<G>>
    extends Charts<G, T> implements AutoCloseable {

  private final ArrayList<byte[]> saved = new ArrayList<>();
  private final boolean forceDisk;
  private volatile ChartSpill spill;
  private final AtomicInteger total = new AtomicInteger(0);
  private final AtomicInteger current_index = new AtomicInteger(0);
  private volatile boolean readingStoredCharts = false;
  private transient long structureVersion = 0;
  private transient AutoCloseable cudaForestCache = null;
  /**
   * Creates container for Chart objects which are serializable.  Data is pulled
   * from Sentences object
   * @param global_model
   *  Shared model
   * @param sents
   *  Data source
   */
  SerializableCharts(Model<G> global_model, Sentences sents) {
    super(global_model, sents);
    forceDisk = Configuration.chartSpillToDisk;
  }

  /**
   * Creates container for Chart objects which are serializable.  Takes a source
   * file and bounding sentence lengths for its creation.
   * @param global_model
   *  Shared model
   * @param shortest
   *  Shortest sentence to be included
   * @param longest
   *  Longest sentence to be included
   * @param file
   *  Source text file
   */
  SerializableCharts(Model<G> global_model, int shortest, int longest, String file) {
    super(global_model, shortest, longest, file);
    forceDisk = Configuration.chartSpillToDisk;
  }

  /**
   * Copy constructor
   * @param chartsToCopy
   *  Source charts
   */
  SerializableCharts(SerializableCharts<G, T> chartsToCopy) {
    super(chartsToCopy.model, chartsToCopy.sentences);
    forceDisk = chartsToCopy.forceDisk;
    try {
      addData(chartsToCopy);
    } catch (RuntimeException | Error e) {
      try {
        close();
      } catch (RuntimeException cleanup) {
        e.addSuppressed(cleanup);
      }
      throw e;
    }
    this.readingStoredCharts = true;
  }

  public void clear() {
    close();
    reset_index();
  }

  @Override
  public synchronized void close() {
    saved.clear();
    total.set(0);
    current_index.set(0);
    readingStoredCharts = false;
    invalidateCudaForestCache();
    if (spill != null) {
      try {
        spill.close();
      } catch (IOException e) {
        throw new UncheckedIOException(e);
      } finally {
        spill = null;
      }
    }
  }

  public boolean isReadFromMemory() {
    return readingStoredCharts && !spillsToDisk();
  }

  public boolean hasStoredCharts() {
    return readingStoredCharts;
  }

  public boolean spillsToDisk() {
    return spill != null || forceDisk;
  }

  public synchronized long getStructureVersion() {
    return structureVersion;
  }

  public synchronized AutoCloseable getCudaForestCache() {
    return cudaForestCache;
  }

  public synchronized void setCudaForestCache(AutoCloseable cache) {
    if (this.cudaForestCache != null && this.cudaForestCache != cache) {
      try {
        this.cudaForestCache.close();
      } catch (Exception ignored) {
      }
    }
    this.cudaForestCache = cache;
  }

  private synchronized void invalidateCudaForestCache() {
    structureVersion++;
    if (cudaForestCache != null) {
      try {
        cudaForestCache.close();
      } catch (Exception ignored) {
      }
      cudaForestCache = null;
    }
  }

  public T deserializeAt(int index) throws Exception {
    if (!readingStoredCharts || index < 0 || index >= this.total.get()) {
      return null;
    }
    Logger.percent(index);
    try (BufferedInputStream in = new BufferedInputStream(
        new GZIPInputStream(new ByteArrayInputStream(serializedAt(index))));
         ObjectInputStream ois = new ObjectInputStream(in)) {
      @SuppressWarnings("unchecked")
      T chart = (T) ois.readObject();
      return chart;
    }
  }

  @Override
  public T next() throws Exception {
    if (readingStoredCharts) {
      return deserializeAt(current_index.getAndIncrement());
    }
    return super.next();
  }

  /**
   * @return The number of stored charts
   */
  public int size() {  return this.total.get(); }

  /**
   * Specifies that moving forward, next() should deserialize stored charts.
   */
  synchronized void readStoredCharts() {
    this.readingStoredCharts = true;
  }

  @Override
  public void reset_index() {
    super.reset_index();
    this.current_index.set(0);
  }

  synchronized void appendChart(byte[] chart) throws IOException {
    Runtime heap = Runtime.getRuntime();
    long headroom = heap.maxMemory() - (heap.totalMemory() - heap.freeMemory());
    if (spill == null && (forceDisk || headroom < heap.maxMemory() / 4)) {
      ChartSpill file = new ChartSpill();
      try {
        for (byte[] previous : saved) {
          file.append(previous);
        }
      } catch (IOException | RuntimeException | Error failure) {
        try {
          file.close();
        } catch (IOException cleanup) {
          failure.addSuppressed(cleanup);
        }
        throw failure;
      }
      spill = file;
      saved.clear();
      Logger.logln("Storing compressed training charts on disk");
    }
    if (spill == null) {
      saved.add(chart);
    } else {
      spill.append(chart);
    }
    total.incrementAndGet();
    invalidateCudaForestCache();
  }

  private byte[] serializedAt(int index) throws IOException {
    return spill == null ? saved.get(index) : spill.read(index);
  }

  public synchronized void addData(SerializableCharts<G, T> moreCharts) {
    int count = moreCharts.size();
    try {
      for (int i = 0; i < count; i++) {
        appendChart(moreCharts.serializedAt(i));
      }
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }
}
