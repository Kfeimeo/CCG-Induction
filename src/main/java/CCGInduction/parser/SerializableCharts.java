package CCGInduction.parser;

import CCGInduction.Configuration;
import CCGInduction.grammar.Grammar;
import CCGInduction.utils.Logger;
import CCGInduction.data.Sentences;
import CCGInduction.models.Model;
import org.nustaq.serialization.FSTConfiguration;
import org.nustaq.serialization.FSTObjectInput;

import java.io.BufferedInputStream;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.Arrays;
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
  // Thread-local Fast Serialization configuration
  static final ThreadLocal<FSTConfiguration> conf = new ThreadLocal() {
    public FSTConfiguration initialValue() {
      return FSTConfiguration.createDefaultConfiguration();
    }};

  private byte[][] saved_data = new byte[0][0];
  private final boolean spillToDisk;
  private ChartSpill spill;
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
    spillToDisk = Configuration.chartSpillToDisk;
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
    spillToDisk = Configuration.chartSpillToDisk;
  }

  /**
   * Copy constructor
   * @param chartsToCopy
   *  Source charts
   */
  SerializableCharts(SerializableCharts<G, T> chartsToCopy) {
    super(chartsToCopy.model, chartsToCopy.sentences);
    spillToDisk = chartsToCopy.spillToDisk;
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
    saved_data = new byte[0][0];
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
    return readingStoredCharts && !spillToDisk;
  }

  public boolean hasStoredCharts() {
    return readingStoredCharts;
  }

  public boolean spillsToDisk() {
    return spillToDisk;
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
        new GZIPInputStream(new ByteArrayInputStream(serializedAt(index))))) {
      FSTObjectInput ois = conf.get().getObjectInput(in);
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

  /**
   * Adds data to the internally stored byte[] of serialized charts
   * @param new_data Data to incorporate
   */
  synchronized void addData(ArrayList<byte[]> new_data) {
    int offset = this.saved_data.length;
    this.saved_data = Arrays.copyOf(this.saved_data,
        this.saved_data.length + new_data.size());
    for (int i = 0; i < new_data.size(); ++i) {
      this.saved_data[offset + i] = new_data.get(i);
    }
    this.total.set(this.saved_data.length);
    invalidateCudaForestCache();
  }

  synchronized void appendToSpill(byte[] chart) throws IOException {
    if (spill == null) {
      spill = new ChartSpill();
    }
    spill.append(chart);
    total.incrementAndGet();
    invalidateCudaForestCache();
  }

  private byte[] serializedAt(int index) throws IOException {
    return spillToDisk ? spill.read(index) : saved_data[index];
  }

  /**
   * Merge parsed charts that have been serialized with the existing data
   * @param moreCharts Additional charts
   */
  public synchronized void addData(SerializableCharts<G, T> moreCharts) {
    int count = moreCharts.size();
    if (spillToDisk || moreCharts.spillToDisk) {
      try {
        if (spillToDisk) {
          for (int i = 0; i < count; i++) {
            appendToSpill(moreCharts.serializedAt(i));
          }
        } else {
          ArrayList<byte[]> data = new ArrayList<>(count);
          for (int i = 0; i < count; i++) {
            data.add(moreCharts.serializedAt(i));
          }
          addData(data);
        }
      } catch (IOException e) {
        throw new UncheckedIOException(e);
      }
      return;
    }
    int offset = this.saved_data.length;
    this.saved_data = Arrays.copyOf(this.saved_data,
        this.saved_data.length + moreCharts.saved_data.length);
    System.arraycopy(moreCharts.saved_data, 0,
        this.saved_data, offset, moreCharts.saved_data.length);
    this.total.set(this.saved_data.length);
    invalidateCudaForestCache();
  }

}
