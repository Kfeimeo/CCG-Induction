package CCGInduction.parser;

import CCGInduction.data.Sentence;
import CCGInduction.grammar.Binary;
import CCGInduction.grammar.Grammar;
import CCGInduction.grammar.Rule_Direction;
import CCGInduction.grammar.Rule_Type;
import CCGInduction.models.Model;

import java.util.List;

/**
 * Test helper in package CCGInduction.parser for constructing mixed in-memory Charts and Cells.
 */
public final class CudaTestChartHelper {
  private CudaTestChartHelper() {}

  public static <G extends Grammar> Cell<G> newCell(Chart<G> chart, int x, int y) {
    return new Cell<>(chart, x, y);
  }

  public static Binary newBinaryRule(
      long parent, long left, long right, Rule_Type type, int arity, Rule_Direction head) {
    return new Binary(parent, left, right, type, arity, head);
  }

  public static Charts<Grammar, Chart<Grammar>> wrapCharts(
      Model<Grammar> model, final List<Chart<Grammar>> list) {
    return new Charts<Grammar, Chart<Grammar>>(model, null) {
      private int idx = 0;

      @Override
      public Chart<Grammar> next() {
        if (idx >= list.size()) {
          return null;
        }
        return list.get(idx++);
      }

      @Override
      Chart<Grammar> createChart(Model<Grammar> global_model, Sentence sent) {
        return null;
      }

      @Override
      public void reset_index() {
        idx = 0;
      }
    };
  }
}
