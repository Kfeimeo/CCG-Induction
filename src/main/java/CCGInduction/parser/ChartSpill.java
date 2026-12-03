package CCGInduction.parser;

import java.io.EOFException;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;

/** Stores compressed charts in an append-only temporary file with an index for parallel reads. */
final class ChartSpill implements AutoCloseable {
  private final FileChannel file;
  private final ArrayList<Long> offsets = new ArrayList<>();

  ChartSpill() throws IOException {
    Path path = Files.createTempFile("ccg-training-charts-", ".bin");
    try {
      file = FileChannel.open(path, StandardOpenOption.READ, StandardOpenOption.WRITE,
          StandardOpenOption.DELETE_ON_CLOSE);
    } catch (IOException e) {
      try {
        Files.deleteIfExists(path);
      } catch (IOException cleanup) {
        e.addSuppressed(cleanup);
      }
      throw e;
    }
    offsets.add(0L);
  }

  // Appends are serialized by the owning SerializableCharts instance.
  void append(byte[] chart) throws IOException {
    file.position(offsets.get(offsets.size() - 1));
    ByteBuffer data = ByteBuffer.wrap(chart);
    while (data.hasRemaining()) {
      file.write(data);
    }
    offsets.add(file.position());
  }

  byte[] read(int index) throws IOException {
    long start = offsets.get(index);
    ByteBuffer data = ByteBuffer.allocate(Math.toIntExact(offsets.get(index + 1) - start));
    while (data.hasRemaining()) {
      if (file.read(data, start + data.position()) < 0) {
        throw new EOFException("Truncated chart spill file at chart " + index);
      }
    }
    return data.array();
  }

  @Override
  public void close() throws IOException {
    file.close();
  }
}
