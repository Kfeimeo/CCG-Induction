package CCGInduction.learning.cuda;

import CCGInduction.Configuration;
import CCGInduction.data.Tagset;
import CCGInduction.grammar.Binary;
import CCGInduction.grammar.Grammar;
import CCGInduction.grammar.Rule_Direction;
import CCGInduction.grammar.Rule_Type;
import CCGInduction.grammar.Unary;
import CCGInduction.learning.CondOutcomePair;
import CCGInduction.learning.CountsArray;
import CCGInduction.learning.Distribution;
import CCGInduction.models.ArgumentBackPointer;
import CCGInduction.models.ArgumentModel;
import CCGInduction.models.HDPArgumentModel;
import CCGInduction.models.Model;
import CCGInduction.parser.BackPointer;
import CCGInduction.parser.Chart;
import CCGInduction.parser.ChartItem;
import CCGInduction.parser.Charts;
import CCGInduction.parser.SerializableCharts;
import CCGInduction.utils.Math.Log;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Encodes a collection (or slice) of CCG parse forests into contiguous sparse integer CSR arrays
 * ordered by bottom-up and top-down topological levels, with deduplicated edge-type descriptors.
 */
public final class CudaForestEncoder {

  private CudaForestEncoder() {}

  private static final class IntVec {
    int[] data;
    int size = 0;

    IntVec(int cap) {
      data = new int[Math.max(4, cap)];
    }

    void clear() {
      size = 0;
    }

    void add(int v) {
      if (size == data.length) {
        data = Arrays.copyOf(data, data.length * 2);
      }
      data[size++] = v;
    }

    int[] toArray() {
      return Arrays.copyOf(data, size);
    }
  }

  private static final class SlotInterner {
    final IdentityHashMap<Distribution, Integer> distToIdx;
    final HashMap<CondOutcomePair, Integer>[] perDistMap;
    final IntVec slotDistVec = new IntVec(256);
    final ArrayList<CondOutcomePair> slotPair = new ArrayList<>();

    @SuppressWarnings("unchecked")
    SlotInterner(IdentityHashMap<Distribution, Integer> sharedDistToIdx, int numDists) {
      this.distToIdx = sharedDistToIdx;
      this.perDistMap = new HashMap[numDists];
      for (int i = 0; i < numDists; i++) {
        this.perDistMap[i] = new HashMap<>();
      }
    }

    int intern(Distribution dist, CondOutcomePair pair) {
      Integer dIdx = distToIdx.get(dist);
      if (dIdx == null) {
        throw new IllegalStateException("Distribution not registered in model.Distributions: " + dist);
      }
      int di = dIdx;
      HashMap<CondOutcomePair, Integer> map = perDistMap[di];
      Integer existing = map.get(pair);
      if (existing != null) {
        return existing;
      }
      int id = slotDistVec.size;
      map.put(pair, id);
      slotDistVec.add(di);
      slotPair.add(pair);
      return id;
    }

    void clearMaps() {
      Arrays.fill(perDistMap, null);
    }
  }

  /**
   * Key for deduplicating edge probability & count-slot descriptors.
   * Supports zero-allocation lookup via mutable buffer slices before allocating an immutable key.
   */
  private static final class EdgeTypeKey {
    byte probKind;
    long staticWeightBits;
    int p0, p1, p2, p3, p4;
    boolean lexAffected;
    int[] normSlots;
    int normLen;
    int[] lexSlots;
    int lexLen;
    int[] postLexSlots;
    int postLexLen;
    int hash;

    void setFromScratch(
        byte probKind,
        double staticWeight,
        int p0,
        int p1,
        int p2,
        int p3,
        int p4,
        boolean lexAffected,
        IntVec normVec,
        IntVec lexVec,
        IntVec postLexVec) {
      this.probKind = probKind;
      this.staticWeightBits = Double.doubleToLongBits(staticWeight);
      this.p0 = p0;
      this.p1 = p1;
      this.p2 = p2;
      this.p3 = p3;
      this.p4 = p4;
      this.lexAffected = lexAffected;
      this.normSlots = normVec.data;
      this.normLen = normVec.size;
      this.lexSlots = lexVec.data;
      this.lexLen = lexVec.size;
      if (postLexVec != null) {
        this.postLexSlots = postLexVec.data;
        this.postLexLen = postLexVec.size;
      } else {
        this.postLexSlots = null;
        this.postLexLen = 0;
      }
      this.hash = computeHash();
    }

    void setFromArrays(
        byte probKind,
        double staticWeight,
        int p0,
        int p1,
        int p2,
        int p3,
        int p4,
        boolean lexAffected,
        int[] normArr,
        int normLen,
        int[] lexArr,
        int lexLen,
        int[] postLexArr,
        int postLexLen) {
      this.probKind = probKind;
      this.staticWeightBits = Double.doubleToLongBits(staticWeight);
      this.p0 = p0;
      this.p1 = p1;
      this.p2 = p2;
      this.p3 = p3;
      this.p4 = p4;
      this.lexAffected = lexAffected;
      this.normSlots = normArr;
      this.normLen = normLen;
      this.lexSlots = lexArr;
      this.lexLen = lexLen;
      this.postLexSlots = postLexArr;
      this.postLexLen = postLexLen;
      this.hash = computeHash();
    }

    EdgeTypeKey freezeCopy() {
      EdgeTypeKey copy = new EdgeTypeKey();
      copy.probKind = this.probKind;
      copy.staticWeightBits = this.staticWeightBits;
      copy.p0 = this.p0;
      copy.p1 = this.p1;
      copy.p2 = this.p2;
      copy.p3 = this.p3;
      copy.p4 = this.p4;
      copy.lexAffected = this.lexAffected;
      copy.normSlots = Arrays.copyOf(this.normSlots, this.normLen);
      copy.normLen = this.normLen;
      copy.lexSlots = this.lexLen > 0 ? Arrays.copyOf(this.lexSlots, this.lexLen) : EMPTY_INTS;
      copy.lexLen = this.lexLen;
      if (this.postLexSlots != null) {
        copy.postLexSlots = this.postLexLen > 0 ? Arrays.copyOf(this.postLexSlots, this.postLexLen) : EMPTY_INTS;
        copy.postLexLen = this.postLexLen;
      }
      copy.hash = this.hash;
      return copy;
    }

    private int computeHash() {
      int h = probKind;
      h = h * 31 + (int) (staticWeightBits ^ (staticWeightBits >>> 32));
      h = h * 31 + p0;
      h = h * 31 + p1;
      h = h * 31 + p2;
      h = h * 31 + p3;
      h = h * 31 + p4;
      h = h * 31 + (lexAffected ? 1231 : 1237);
      for (int i = 0; i < normLen; i++) {
        h = h * 31 + normSlots[i];
      }
      for (int i = 0; i < lexLen; i++) {
        h = h * 31 + lexSlots[i];
      }
      for (int i = 0; i < postLexLen; i++) {
        h = h * 31 + postLexSlots[i];
      }
      return h;
    }

    @Override
    public int hashCode() {
      return hash;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (!(o instanceof EdgeTypeKey)) return false;
      EdgeTypeKey other = (EdgeTypeKey) o;
      if (hash != other.hash
          || probKind != other.probKind
          || staticWeightBits != other.staticWeightBits
          || p0 != other.p0
          || p1 != other.p1
          || p2 != other.p2
          || p3 != other.p3
          || p4 != other.p4
          || lexAffected != other.lexAffected
          || normLen != other.normLen
          || lexLen != other.lexLen
          || postLexLen != other.postLexLen) {
        return false;
      }
      for (int i = 0; i < normLen; i++) {
        if (normSlots[i] != other.normSlots[i]) return false;
      }
      for (int i = 0; i < lexLen; i++) {
        if (lexSlots[i] != other.lexSlots[i]) return false;
      }
      for (int i = 0; i < postLexLen; i++) {
        if (postLexSlots[i] != other.postLexSlots[i]) return false;
      }
      return true;
    }
  }

  private static final int[] EMPTY_INTS = new int[0];

  private static final class EdgeTypeInterner {
    HashMap<EdgeTypeKey, Integer> map = new HashMap<>(4096);
    final ArrayList<EdgeTypeKey> keys = new ArrayList<>(4096);
    final EdgeTypeKey lookupKey = new EdgeTypeKey();

    int internFromScratch(
        byte probKind,
        double staticWeight,
        int p0,
        int p1,
        int p2,
        int p3,
        int p4,
        boolean lexAffected,
        IntVec normVec,
        IntVec lexVec,
        IntVec postLexVec) {
      lookupKey.setFromScratch(
          probKind, staticWeight, p0, p1, p2, p3, p4, lexAffected, normVec, lexVec, postLexVec);
      Integer existing = map.get(lookupKey);
      if (existing != null) {
        return existing;
      }
      int id = keys.size();
      EdgeTypeKey frozen = lookupKey.freezeCopy();
      map.put(frozen, id);
      keys.add(frozen);
      return id;
    }

    int internRemapped(EdgeTypeKey src, int[] probRemap, int[] countRemap, IntVec tmpNorm, IntVec tmpLex, IntVec tmpPostLex) {
      int mp0 = src.p0 >= 0 ? probRemap[src.p0] : -1;
      int mp1 = src.p1 >= 0 ? probRemap[src.p1] : -1;
      int mp2 = src.p2 >= 0 ? probRemap[src.p2] : -1;
      int mp3 = src.p3 >= 0 ? probRemap[src.p3] : -1;
      int mp4 = src.p4 >= 0 ? probRemap[src.p4] : -1;

      tmpNorm.clear();
      for (int i = 0; i < src.normLen; i++) {
        tmpNorm.add(countRemap[src.normSlots[i]]);
      }
      tmpLex.clear();
      for (int i = 0; i < src.lexLen; i++) {
        tmpLex.add(countRemap[src.lexSlots[i]]);
      }
      if (tmpPostLex != null) {
        tmpPostLex.clear();
        for (int i = 0; i < src.postLexLen; i++) {
          tmpPostLex.add(countRemap[src.postLexSlots[i]]);
        }
      }
      return internFromScratch(
          src.probKind,
          Double.longBitsToDouble(src.staticWeightBits),
          mp0, mp1, mp2, mp3, mp4,
          src.lexAffected,
          tmpNorm,
          tmpLex,
          tmpPostLex);
    }

    void clearMap() {
      map = null;
    }
  }

  private static final class WorkerState {
    final int workerIdx;
    final SlotInterner probInterner;
    final SlotInterner countInterner;
    final EdgeTypeInterner typeInterner = new EdgeTypeInterner();
    final LocalRecorder recorder = new LocalRecorder();
    final IntVec edgeNormVec = new IntVec(16);
    final IntVec edgeLexVec = new IntVec(8);
    final IntVec edgePostLexVec;
    final IntVec postOrder = new IntVec(256);

    WorkerState(int workerIdx, IdentityHashMap<Distribution, Integer> distToIdx, int numDists, boolean isHdp) {
      this.workerIdx = workerIdx;
      this.probInterner = new SlotInterner(distToIdx, numDists);
      this.countInterner = new SlotInterner(distToIdx, numDists);
      this.edgePostLexVec = isHdp ? null : new IntVec(16);
    }
  }

  /**
   * Compact per-chart encoded representation (only 12 bytes per edge: edgeLeft, edgeRight, edgeType).
   */
  private static final class EncodedChart {
    boolean hasParse;
    int workerIdx;
    int numNodes;
    int numInternalNodes;
    int numEdges;
    int rootLocalId;

    int[] bottomLevel;
    int[] topLevel;

    int[] outOffset;
    int[] edgeLeft;
    int[] edgeRight;
    int[] edgeType;
  }

  private static final class LocalRecorder extends CountsArray {
    final ArrayList<Distribution> dists = new ArrayList<>(16);
    final ArrayList<CondOutcomePair> pairs = new ArrayList<>(16);

    void reset() {
      dists.clear();
      pairs.clear();
    }

    @Override
    public void add(Distribution d, CondOutcomePair pair, double v) {
      dists.add(d);
      pairs.add(pair);
    }
  }

  public static <G extends Grammar, C extends Chart<G>> CudaForestBatch encode(
      Charts<G, C> charts, ArgumentModel model) throws Exception {
    if (charts instanceof SerializableCharts && ((SerializableCharts<?, ?>) charts).isReadFromMemory()) {
      @SuppressWarnings("unchecked")
      SerializableCharts<G, C> sCharts = (SerializableCharts<G, C>) charts;
      return encodeRange(sCharts, 0, sCharts.size(), model);
    }

    final boolean isHdp = (model instanceof HDPArgumentModel);
    final boolean initialLex = ArgumentModel.isLexicalized();
    final long structVer = (charts instanceof SerializableCharts)
        ? ((SerializableCharts<?, ?>) charts).getStructureVersion()
        : 0L;

    final int numDists = model.Distributions.size();
    final IdentityHashMap<Distribution, Integer> sharedDistToIdx = new IdentityHashMap<>(numDists * 2);
    for (int i = 0; i < numDists; i++) {
      sharedDistToIdx.put(model.Distributions.get(i), i);
    }

    WorkerState[] workersState = new WorkerState[] {
        new WorkerState(0, sharedDistToIdx, numDists, isHdp)
    };
    charts.reset_index();
    List<EncodedChart> encodedCharts = new ArrayList<>();
    C chart;
    while ((chart = charts.next()) != null) {
      encodedCharts.add(encodeSingleChart(chart, model, isHdp, workersState[0]));
    }
    charts.reset_index();

    return buildGlobalBatch(
        encodedCharts,
        workersState,
        sharedDistToIdx,
        structVer,
        model,
        isHdp,
        initialLex);
  }

  public static <G extends Grammar, C extends Chart<G>> CudaForestBatch encodeRange(
      final SerializableCharts<G, C> sCharts,
      final int startSent,
      final int endSent,
      final ArgumentModel model) throws Exception {
    final boolean isHdp = (model instanceof HDPArgumentModel);
    final boolean initialLex = ArgumentModel.isLexicalized();
    final long structVer = sCharts.getStructureVersion();
    final int count = Math.max(0, endSent - startSent);

    final int numDists = model.Distributions.size();
    final IdentityHashMap<Distribution, Integer> sharedDistToIdx = new IdentityHashMap<>(numDists * 2);
    for (int i = 0; i < numDists; i++) {
      sharedDistToIdx.put(model.Distributions.get(i), i);
    }

    final EncodedChart[] array = new EncodedChart[count];
    final int threads = Math.min(Math.max(1, count), Math.max(1, Configuration.threadCount));
    final WorkerState[] workersState = new WorkerState[threads];
    for (int t = 0; t < threads; t++) {
      workersState[t] = new WorkerState(t, sharedDistToIdx, numDists, isHdp);
    }

    if (threads == 1 || count <= 1) {
      WorkerState ws = workersState[0];
      for (int i = 0; i < count; i++) {
        C chart = sCharts.deserializeAt(startSent + i);
        array[i] = encodeSingleChart(chart, model, isHdp, ws);
      }
    } else {
      final AtomicInteger cursor = new AtomicInteger(0);
      ExecutorService pool = CudaForestBatch.getSharedPool(threads);
      List<Callable<Void>> tasks = new ArrayList<>(threads);
      for (int t = 0; t < threads; t++) {
        final WorkerState ws = workersState[t];
        tasks.add(() -> {
          int localIdx;
          while ((localIdx = cursor.getAndIncrement()) < count) {
            C chart = sCharts.deserializeAt(startSent + localIdx);
            array[localIdx] = encodeSingleChart(chart, model, isHdp, ws);
          }
          return null;
        });
      }
      for (Future<Void> f : pool.invokeAll(tasks)) {
        f.get();
      }
    }

    List<EncodedChart> encodedCharts = new ArrayList<>(Arrays.asList(array));
    return buildGlobalBatch(
        encodedCharts,
        workersState,
        sharedDistToIdx,
        structVer,
        model,
        isHdp,
        initialLex);
  }

  @SuppressWarnings("unchecked")
  private static <G extends Grammar> EncodedChart encodeSingleChart(
      Chart<G> rawChart, ArgumentModel model, boolean isHdp, WorkerState ws) {
    EncodedChart ec = new EncodedChart();
    if (rawChart == null || !rawChart.success() || rawChart.TOP == null) {
      ec.hasParse = false;
      return ec;
    }

    rawChart.model = (Model<G>) model;
    final ChartItem<G> top = rawChart.TOP;
    final SlotInterner probInterner = ws.probInterner;
    final SlotInterner countInterner = ws.countInterner;
    final EdgeTypeInterner typeInterner = ws.typeInterner;
    final LocalRecorder recorder = ws.recorder;
    final IntVec edgeNormVec = ws.edgeNormVec;
    final IntVec edgeLexVec = ws.edgeLexVec;
    final IntVec edgePostLexVec = ws.edgePostLexVec;

    // Iterative post-order DFS from TOP with cycle detection
    IdentityHashMap<ChartItem<G>, Integer> nodeToDfsId = new IdentityHashMap<>();
    ArrayList<ChartItem<G>> dfsNodes = new ArrayList<>();
    ArrayList<Byte> state = new ArrayList<>(); // 1=visiting, 2=visited
    IntVec postOrder = ws.postOrder;
    postOrder.clear();

    int[] stackNode = new int[256];
    int[] stackStep = new int[256];
    int sp = 0;

    nodeToDfsId.put(top, 0);
    dfsNodes.add(top);
    state.add((byte) 1);
    stackNode[sp] = 0;
    stackStep[sp] = 0;
    sp++;

    while (sp > 0) {
      int u = stackNode[sp - 1];
      int step = stackStep[sp - 1];
      int ei = step >> 1;
      int side = step & 1;
      ChartItem<G> item = dfsNodes.get(u);
      ArrayList<BackPointer<G>> children = item.children;
      if (ei < children.size()) {
        BackPointer<G> bp = children.get(ei);
        ChartItem<G> child = (side == 0) ? bp.leftChild() : bp.rightChild();
        stackStep[sp - 1] = step + 1;
        if (child != null) {
          Integer cId = nodeToDfsId.get(child);
          if (cId != null) {
            if (state.get(cId) == 1) {
              throw new IllegalStateException("Cycle detected in parse forest!");
            }
          } else {
            int newId = dfsNodes.size();
            nodeToDfsId.put(child, newId);
            dfsNodes.add(child);
            state.add((byte) 1);
            if (sp == stackNode.length) {
              stackNode = Arrays.copyOf(stackNode, stackNode.length * 2);
              stackStep = Arrays.copyOf(stackStep, stackStep.length * 2);
            }
            stackNode[sp] = newId;
            stackStep[sp] = 0;
            sp++;
          }
        }
      } else {
        state.set(u, (byte) 2);
        postOrder.add(u);
        sp--;
      }
    }

    final int numNodes = dfsNodes.size();
    int[] botLvlDfs = new int[numNodes];
    int numInternal = 0;
    int numEdges = 0;

    for (int idx = 0; idx < postOrder.size; idx++) {
      int u = postOrder.data[idx];
      ChartItem<G> item = dfsNodes.get(u);
      if (item.children.isEmpty()) {
        botLvlDfs[u] = 0;
      } else {
        numInternal++;
        numEdges += item.children.size();
        int maxChildLvl = 0;
        for (BackPointer<G> bp : item.children) {
          int lId = nodeToDfsId.get(bp.leftChild());
          if (botLvlDfs[lId] > maxChildLvl) {
            maxChildLvl = botLvlDfs[lId];
          }
          if (bp.rightChild() != null) {
            int rId = nodeToDfsId.get(bp.rightChild());
            if (botLvlDfs[rId] > maxChildLvl) {
              maxChildLvl = botLvlDfs[rId];
            }
          }
        }
        botLvlDfs[u] = maxChildLvl + 1;
      }
    }

    int[] topLvlDfs = new int[numNodes];
    Arrays.fill(topLvlDfs, -1);
    topLvlDfs[0] = 0;
    for (int idx = postOrder.size - 1; idx >= 0; idx--) {
      int u = postOrder.data[idx];
      int d = topLvlDfs[u];
      if (d < 0) {
        throw new IllegalStateException("Unreachable node in postOrder");
      }
      ChartItem<G> item = dfsNodes.get(u);
      for (BackPointer<G> bp : item.children) {
        int lId = nodeToDfsId.get(bp.leftChild());
        if (d + 1 > topLvlDfs[lId]) {
          topLvlDfs[lId] = d + 1;
        }
        if (bp.rightChild() != null) {
          int rId = nodeToDfsId.get(bp.rightChild());
          if (d + 1 > topLvlDfs[rId]) {
            topLvlDfs[rId] = d + 1;
          }
        }
      }
    }

    int[] dfsToLocal = new int[numNodes];
    ChartItem<G>[] localItems = new ChartItem[numNodes];
    int intCursor = 0;
    int leafCursor = numInternal;
    for (int u = 0; u < numNodes; u++) {
      ChartItem<G> item = dfsNodes.get(u);
      int localId = item.children.isEmpty() ? leafCursor++ : intCursor++;
      dfsToLocal[u] = localId;
      localItems[localId] = item;
    }

    ec.workerIdx = ws.workerIdx;
    ec.hasParse = true;
    ec.numNodes = numNodes;
    ec.numInternalNodes = numInternal;
    ec.numEdges = numEdges;
    ec.rootLocalId = dfsToLocal[0];
    ec.bottomLevel = new int[numNodes];
    ec.topLevel = new int[numNodes];
    for (int u = 0; u < numNodes; u++) {
      int localId = dfsToLocal[u];
      ec.bottomLevel[localId] = botLvlDfs[u];
      ec.topLevel[localId] = topLvlDfs[u];
    }

    ec.outOffset = new int[numInternal + 1];
    ec.edgeLeft = new int[numEdges];
    ec.edgeRight = new int[numEdges];
    ec.edgeType = new int[numEdges];

    final long LEX_CONST = ArgumentModel.LEX;
    final long TRUE_CONST = ArgumentModel.getTrueConst();
    final long FALSE_CONST = ArgumentModel.getFalseConst();
    final long LEFT_CONST = ArgumentModel.getLeftConst();
    final long RIGHT_CONST = ArgumentModel.getRightConst();
    final boolean ignorePunct = Configuration.ignorePunctuation;

    int edgeIdx = 0;
    for (int u = 0; u < numInternal; u++) {
      ec.outOffset[u] = edgeIdx;
      ChartItem<Grammar> parent = (ChartItem<Grammar>) localItems[u];
      for (BackPointer<Grammar> bp : parent.children) {
        ArgumentBackPointer abp = (ArgumentBackPointer) bp;
        ec.edgeLeft[edgeIdx] = dfsToLocal[nodeToDfsId.get(bp.leftChild())];
        ec.edgeRight[edgeIdx] = bp.rightChild() != null ? dfsToLocal[nodeToDfsId.get(bp.rightChild())] : -1;

        byte probKind;
        double staticWeight = 0.0;
        int p0 = -1, p1 = -1, p2 = -1, p3 = -1, p4 = -1;

        if (!ignorePunct && (abp.rule.Type == Rule_Type.FW_PUNCT || abp.rule.Type == Rule_Type.BW_PUNCT)) {
          probKind = CudaForestBatch.PROB_PUNCT_EMIT;
          p0 = probInterner.intern(
              model.getPHasPunct(), new CondOutcomePair(TRUE_CONST, ArgumentModel.hasPunct_cond(abp)));
          long punctTag = (abp.rule.Type == Rule_Type.FW_PUNCT) ? abp.leftChild.tag() : abp.rightChild.tag();
          p1 = probInterner.intern(
              model.getPPunct(), new CondOutcomePair(punctTag, ArgumentModel.emitPunct_cond(parent, abp)));
        } else if (abp.Type() == LEX_CONST && Tagset.Punct(rawChart.sentence.get(parent.X).tag())) {
          probKind = CudaForestBatch.PROB_CONST;
          staticWeight = Log.ONE;
        } else if (abp.Type() == LEX_CONST) {
          probKind = CudaForestBatch.PROB_LEX;
          p0 = probInterner.intern(
              model.getPType(), new CondOutcomePair(abp.Type(), model.type_cond(parent)));
          p1 = probInterner.intern(
              model.getPTag(), new CondOutcomePair(parent.tag(), model.emit_cond(parent)));
          p2 = probInterner.intern(
              model.getPWord(), new CondOutcomePair(parent.word(), model.emitWord_cond(parent)));
        } else {
          probKind = CudaForestBatch.PROB_NONLEX;
          p0 = probInterner.intern(
              model.getPType(), new CondOutcomePair(abp.Type(), model.type_cond(parent)));
          p1 = probInterner.intern(
              model.getPComb(), new CondOutcomePair(abp.combinator(), model.comb_cond(parent, abp)));
          p2 = probInterner.intern(
              model.getPArg(), new CondOutcomePair(abp.Y(), model.arg_cond(parent, abp)));
          staticWeight = Log.mul(
              model.bracketProbability(parent.cell),
              model.entityProbability(parent.cell, parent.Category));
          if (!ignorePunct) {
            if (abp.rule instanceof Unary && abp.rule.Type == Rule_Type.TYPE_TOP) {
              long puncVal = ArgumentModel.punc(abp.leftChild().punc());
              p3 = probInterner.intern(
                  model.getPHasPunct(), new CondOutcomePair(FALSE_CONST, new CondOutcomePair(LEFT_CONST, puncVal)));
              p4 = probInterner.intern(
                  model.getPHasPunct(), new CondOutcomePair(FALSE_CONST, new CondOutcomePair(RIGHT_CONST, puncVal)));
            } else if (!(abp.rule instanceof Unary)) {
              long puncVal = (((Binary) abp.rule).head == Rule_Direction.Left)
                  ? ArgumentModel.punc(abp.rightChild().punc())
                  : ArgumentModel.punc(abp.leftChild().punc());
              p3 = probInterner.intern(
                  model.getPHasPunct(), new CondOutcomePair(FALSE_CONST, new CondOutcomePair(LEFT_CONST, puncVal)));
              p4 = probInterner.intern(
                  model.getPHasPunct(), new CondOutcomePair(FALSE_CONST, new CondOutcomePair(RIGHT_CONST, puncVal)));
            }
          }
        }

        edgeNormVec.clear();
        recorder.reset();
        model.countForEncoding(parent, bp, Log.ONE, recorder, ArgumentModel.isLexicalized(), false);
        for (int k = 0; k < recorder.dists.size(); k++) {
          edgeNormVec.add(countInterner.intern(recorder.dists.get(k), recorder.pairs.get(k)));
        }

        boolean lexAffected = !isHdp
            || (abp.Type() == LEX_CONST && !(!ignorePunct && (abp.rule.Type == Rule_Type.FW_PUNCT || abp.rule.Type == Rule_Type.BW_PUNCT)));
        edgeLexVec.clear();
        if (lexAffected) {
          recorder.reset();
          model.countForEncoding(parent, bp, Log.ONE, recorder, true, true);
          for (int k = 0; k < recorder.dists.size(); k++) {
            edgeLexVec.add(countInterner.intern(recorder.dists.get(k), recorder.pairs.get(k)));
          }
        }

        if (!isHdp) {
          edgePostLexVec.clear();
          recorder.reset();
          model.countForEncoding(parent, bp, Log.ONE, recorder, true, false);
          for (int k = 0; k < recorder.dists.size(); k++) {
            edgePostLexVec.add(countInterner.intern(recorder.dists.get(k), recorder.pairs.get(k)));
          }
        }

        ec.edgeType[edgeIdx] = typeInterner.internFromScratch(
            probKind, staticWeight, p0, p1, p2, p3, p4, lexAffected,
            edgeNormVec, edgeLexVec, edgePostLexVec);
        edgeIdx++;
      }
    }
    ec.outOffset[numInternal] = edgeIdx;
    return ec;
  }

  private static CudaForestBatch buildGlobalBatch(
      List<EncodedChart> charts,
      WorkerState[] workersState,
      IdentityHashMap<Distribution, Integer> sharedDistToIdx,
      long structureVersion,
      ArgumentModel model,
      boolean isHdp,
      boolean initialLex) {
    final int numSentences = charts.size();
    int totalNodes = 0;
    int totalInternal = 0;
    int totalEdges = 0;
    int maxBotLvl = 0;
    int maxTopLvl = 0;

    for (EncodedChart ec : charts) {
      if (!ec.hasParse) continue;
      totalNodes += ec.numNodes;
      totalInternal += ec.numInternalNodes;
      totalEdges += ec.numEdges;
      for (int u = 0; u < ec.numInternalNodes; u++) {
        if (ec.bottomLevel[u] > maxBotLvl) maxBotLvl = ec.bottomLevel[u];
        if (ec.topLevel[u] > maxTopLvl) maxTopLvl = ec.topLevel[u];
      }
    }

    // Merge worker-local prob/count/type interners into global interners
    final int numDists = model.Distributions.size();
    final Distribution[] distArr = model.Distributions.toArray(new Distribution[0]);
    final SlotInterner probInterner = new SlotInterner(sharedDistToIdx, numDists);
    final SlotInterner countInterner = new SlotInterner(sharedDistToIdx, numDists);
    final EdgeTypeInterner globalTypeInterner = new EdgeTypeInterner();
    final IntVec tmpNorm = new IntVec(16);
    final IntVec tmpLex = new IntVec(8);
    final IntVec tmpPostLex = isHdp ? null : new IntVec(16);

    final int[][] workerTypeRemap = new int[workersState.length][];
    for (int w = 0; w < workersState.length; w++) {
      SlotInterner wp = workersState[w].probInterner;
      wp.clearMaps();
      int wpSize = wp.slotDistVec.size;
      int[] pRemap = new int[wpSize];
      for (int i = 0; i < wpSize; i++) {
        pRemap[i] = probInterner.intern(distArr[wp.slotDistVec.data[i]], wp.slotPair.get(i));
      }

      SlotInterner wc = workersState[w].countInterner;
      wc.clearMaps();
      int wcSize = wc.slotDistVec.size;
      int[] cRemap = new int[wcSize];
      for (int i = 0; i < wcSize; i++) {
        cRemap[i] = countInterner.intern(distArr[wc.slotDistVec.data[i]], wc.slotPair.get(i));
      }

      EdgeTypeInterner wt = workersState[w].typeInterner;
      wt.clearMap();
      int wtSize = wt.keys.size();
      int[] tRemap = new int[wtSize];
      for (int i = 0; i < wtSize; i++) {
        tRemap[i] = globalTypeInterner.internRemapped(
            wt.keys.get(i), pRemap, cRemap, tmpNorm, tmpLex, tmpPostLex);
      }
      workerTypeRemap[w] = tRemap;
      workersState[w] = null;
    }
    probInterner.clearMaps();
    countInterner.clearMaps();
    globalTypeInterner.clearMap();

    final int numEdgeTypes = globalTypeInterner.keys.size();
    byte[] typeProbKind = new byte[numEdgeTypes];
    double[] typeStaticWeight = new double[numEdgeTypes];
    int[] typeProb0 = new int[numEdgeTypes];
    int[] typeProb1 = new int[numEdgeTypes];
    int[] typeProb2 = new int[numEdgeTypes];
    int[] typeProb3 = new int[numEdgeTypes];
    int[] typeProb4 = new int[numEdgeTypes];
    boolean[] typeLexAffected = new boolean[numEdgeTypes];

    int totalNormTypeSlots = 0;
    int totalLexTypeSlots = 0;
    int totalPostLexTypeSlots = 0;
    for (int t = 0; t < numEdgeTypes; t++) {
      EdgeTypeKey k = globalTypeInterner.keys.get(t);
      totalNormTypeSlots += k.normLen;
      totalLexTypeSlots += k.lexLen;
      totalPostLexTypeSlots += k.postLexLen;
    }

    int[] typeNormalCountOffset = new int[numEdgeTypes + 1];
    int[] typeNormalCountSlots = new int[totalNormTypeSlots];
    int[] typeLexCountOffset = new int[numEdgeTypes + 1];
    int[] typeLexCountSlots = new int[totalLexTypeSlots];
    int[] typePostLexNormalCountOffset = isHdp ? null : new int[numEdgeTypes + 1];
    int[] typePostLexNormalCountSlots = isHdp ? null : new int[totalPostLexTypeSlots];

    int normCur = 0;
    int lexCur = 0;
    int postLexCur = 0;
    for (int t = 0; t < numEdgeTypes; t++) {
      EdgeTypeKey k = globalTypeInterner.keys.get(t);
      typeProbKind[t] = k.probKind;
      typeStaticWeight[t] = Double.longBitsToDouble(k.staticWeightBits);
      typeProb0[t] = k.p0;
      typeProb1[t] = k.p1;
      typeProb2[t] = k.p2;
      typeProb3[t] = k.p3;
      typeProb4[t] = k.p4;
      typeLexAffected[t] = k.lexAffected;

      typeNormalCountOffset[t] = normCur;
      System.arraycopy(k.normSlots, 0, typeNormalCountSlots, normCur, k.normLen);
      normCur += k.normLen;

      typeLexCountOffset[t] = lexCur;
      if (k.lexLen > 0) {
        System.arraycopy(k.lexSlots, 0, typeLexCountSlots, lexCur, k.lexLen);
        lexCur += k.lexLen;
      }

      if (!isHdp) {
        typePostLexNormalCountOffset[t] = postLexCur;
        if (k.postLexLen > 0) {
          System.arraycopy(k.postLexSlots, 0, typePostLexNormalCountSlots, postLexCur, k.postLexLen);
          postLexCur += k.postLexLen;
        }
      }
    }
    typeNormalCountOffset[numEdgeTypes] = normCur;
    typeLexCountOffset[numEdgeTypes] = lexCur;
    if (!isHdp) {
      typePostLexNormalCountOffset[numEdgeTypes] = postLexCur;
    }

    // Count internal nodes per bottomLevel for contiguous global numbering 0..totalInternal-1
    int[] botCounts = new int[maxBotLvl + 1];
    for (EncodedChart ec : charts) {
      if (!ec.hasParse) continue;
      for (int u = 0; u < ec.numInternalNodes; u++) {
        botCounts[ec.bottomLevel[u]]++;
      }
    }
    int[] bottomLevelStart = new int[maxBotLvl + 1];
    int[] bottomLevelEnd = new int[maxBotLvl + 1];
    int[] botCursor = new int[maxBotLvl + 1];
    int acc = 0;
    for (int lvl = 0; lvl <= maxBotLvl; lvl++) {
      bottomLevelStart[lvl] = acc;
      botCursor[lvl] = acc;
      acc += botCounts[lvl];
      bottomLevelEnd[lvl] = acc;
    }

    int[][] localToGlobal = new int[numSentences][];
    int[] sentRootNode = new int[numSentences];
    Arrays.fill(sentRootNode, -1);
    int leafCursor = totalInternal;

    int[] topCounts = new int[maxTopLvl + 1];
    for (int s = 0; s < numSentences; s++) {
      EncodedChart ec = charts.get(s);
      if (!ec.hasParse) continue;
      int[] map = new int[ec.numNodes];
      for (int u = 0; u < ec.numInternalNodes; u++) {
        int lvl = ec.bottomLevel[u];
        map[u] = botCursor[lvl]++;
        topCounts[ec.topLevel[u]]++;
      }
      for (int u = ec.numInternalNodes; u < ec.numNodes; u++) {
        map[u] = leafCursor++;
      }
      localToGlobal[s] = map;
      sentRootNode[s] = map[ec.rootLocalId];
    }

    int[] topLevelStart = new int[maxTopLvl + 1];
    int[] topLevelEnd = new int[maxTopLvl + 1];
    int[] topCursor = new int[maxTopLvl + 1];
    int tAcc = 0;
    for (int d = 0; d <= maxTopLvl; d++) {
      topLevelStart[d] = tAcc;
      topCursor[d] = tAcc;
      tAcc += topCounts[d];
      topLevelEnd[d] = tAcc;
    }
    int[] topOrderNodes = new int[totalInternal];
    int[] globalToSent = new int[totalInternal];
    int[] globalToLocal = new int[totalInternal];
    for (int s = 0; s < numSentences; s++) {
      EncodedChart ec = charts.get(s);
      if (!ec.hasParse) continue;
      int[] map = localToGlobal[s];
      for (int u = 0; u < ec.numInternalNodes; u++) {
        int gNode = map[u];
        int d = ec.topLevel[u];
        topOrderNodes[topCursor[d]++] = gNode;
        globalToSent[gNode] = s;
        globalToLocal[gNode] = u;
      }
    }

    int[] outEdgeOffset = new int[totalInternal + 1];
    int[] edgeParent = new int[totalEdges];
    int[] edgeLeft = new int[totalEdges];
    int[] edgeRight = new int[totalEdges];
    int[] edgeSent = new int[totalEdges];
    int[] edgeType = new int[totalEdges];
    int[] inDegree = new int[totalInternal];

    int gEdge = 0;
    for (int gNode = 0; gNode < totalInternal; gNode++) {
      outEdgeOffset[gNode] = gEdge;
      int s = globalToSent[gNode];
      int u = globalToLocal[gNode];
      EncodedChart ec = charts.get(s);
      int[] map = localToGlobal[s];
      int[] tRemap = workerTypeRemap[ec.workerIdx];
      int e0 = ec.outOffset[u];
      int e1 = ec.outOffset[u + 1];
      for (int le = e0; le < e1; le++) {
        int gl = map[ec.edgeLeft[le]];
        int gr = ec.edgeRight[le] >= 0 ? map[ec.edgeRight[le]] : -1;
        edgeParent[gEdge] = gNode;
        edgeLeft[gEdge] = gl;
        edgeRight[gEdge] = gr;
        edgeSent[gEdge] = s;
        edgeType[gEdge] = tRemap[ec.edgeType[le]];

        if (gl < totalInternal) {
          inDegree[gl]++;
        }
        if (gr >= 0 && gr < totalInternal) {
          inDegree[gr]++;
        }
        gEdge++;
      }
    }
    outEdgeOffset[totalInternal] = gEdge;

    // Release per-chart intermediates before allocating incoming CSR arrays
    charts.clear();
    Arrays.fill(localToGlobal, null);

    int[] inEdgeOffset = new int[totalInternal + 1];
    int totalInEdges = 0;
    for (int u = 0; u < totalInternal; u++) {
      inEdgeOffset[u] = totalInEdges;
      totalInEdges += inDegree[u];
    }
    inEdgeOffset[totalInternal] = totalInEdges;

    int[] inCursor = Arrays.copyOf(inEdgeOffset, totalInternal);
    int[] inParent = new int[totalInEdges];
    int[] inSibling = new int[totalInEdges];
    int[] inEdgeId = new int[totalInEdges];

    for (int e = 0; e < totalEdges; e++) {
      int p = edgeParent[e];
      int l = edgeLeft[e];
      int r = edgeRight[e];
      if (l < totalInternal) {
        int idx = inCursor[l]++;
        inParent[idx] = p;
        inSibling[idx] = r;
        inEdgeId[idx] = e;
      }
      if (r >= 0 && r < totalInternal) {
        int idx = inCursor[r]++;
        inParent[idx] = p;
        inSibling[idx] = l;
        inEdgeId[idx] = e;
      }
    }

    return new CudaForestBatch(
        structureVersion,
        Configuration.ignorePunctuation,
        Configuration.softBracketConstraints,
        Configuration.softEntityNConstraints,
        model.getClass(),
        isHdp,
        initialLex,
        numSentences,
        totalNodes,
        totalInternal,
        totalEdges,
        totalInEdges,
        maxBotLvl,
        maxTopLvl,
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
        inEdgeId,
        typeProbKind,
        typeStaticWeight,
        typeProb0,
        typeProb1,
        typeProb2,
        typeProb3,
        typeProb4,
        probInterner.slotDistVec.toArray(),
        probInterner.slotPair.toArray(new CondOutcomePair[0]),
        countInterner.slotDistVec.toArray(),
        countInterner.slotPair.toArray(new CondOutcomePair[0]),
        typeNormalCountOffset,
        typeNormalCountSlots,
        typeLexAffected,
        typeLexCountOffset,
        typeLexCountSlots,
        typePostLexNormalCountOffset,
        typePostLexNormalCountSlots);
  }
}
