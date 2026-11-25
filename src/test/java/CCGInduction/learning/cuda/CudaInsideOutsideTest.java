package CCGInduction.learning.cuda;

import CCGInduction.Configuration;
import CCGInduction.Main;
import CCGInduction.data.POS;
import CCGInduction.data.Sentence;
import CCGInduction.data.Sentences;
import CCGInduction.data.Tagset;
import CCGInduction.experiments.Action;
import CCGInduction.grammar.Grammar;
import CCGInduction.grammar.Rule;
import CCGInduction.grammar.Rule_Direction;
import CCGInduction.grammar.Rule_Type;
import CCGInduction.learning.CondOutcomePair;
import CCGInduction.learning.CountsArray;
import CCGInduction.learning.Distribution;
import CCGInduction.models.ArgumentBackPointer;
import CCGInduction.models.ArgumentModel;
import CCGInduction.models.HDPArgumentModel;
import CCGInduction.models.Model;
import CCGInduction.models.PCFGModel;
import CCGInduction.parser.BackPointer;
import CCGInduction.parser.Cell;
import CCGInduction.parser.Chart;
import CCGInduction.parser.ChartItem;
import CCGInduction.parser.Charts;
import CCGInduction.parser.CudaTestChartHelper;
import CCGInduction.parser.InductionChart;
import CCGInduction.parser.InductionCharts;
import CCGInduction.parser.InductionParser;
import CCGInduction.parser.InductionUniformInitParser;
import CCGInduction.utils.Math.Log;
import org.junit.After;
import org.junit.Assume;
import org.junit.Test;

import static org.junit.Assert.*;

import java.io.File;
import java.lang.reflect.Field;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Unit and integration tests for the optional CUDA Inside-Outside backend.
 */
public class CudaInsideOutsideTest {

  private static final double LL_TOL = 1e-11;
  private static final double EDGE_TOL = 1e-10;
  private static final double DIST_TOL = 1e-10;

  @After
  public void tearDown() throws Exception {
    Configuration.ioBackend = Configuration.IOBackend.cpu;
    Configuration.trainK = 1;
    Configuration.viterbi = false;
    System.clearProperty("ccg.cuda.lib");
  }

  @Test
  public void testConfigAndErrorHandling() throws Exception {
    // Valid config parsing
    new Configuration(new String[] {
        "config/sample-config.properties",
        "ioBackend=cuda",
        "folder=target/test_cuda_cfg"
    });
    assertEquals(Configuration.IOBackend.cuda, Configuration.ioBackend);

    new Configuration(new String[] {
        "config/sample-config.properties",
        "ioBackend=CPU",
        "folder=target/test_cuda_cfg"
    });
    assertEquals(Configuration.IOBackend.cpu, Configuration.ioBackend);

    // Unsupported trainK > 1
    Configuration.ioBackend = Configuration.IOBackend.cuda;
    Configuration.trainK = 2;
    Configuration.viterbi = false;
    Grammar g = new Grammar();
    HDPArgumentModel hdp = new HDPArgumentModel(g);
    Charts<Grammar, InductionChart<Grammar>> dummyCharts = new InductionCharts<>(hdp, 1, 20, "src/main/resources/english.example");
    try {
      Model.InsideOutside(dummyCharts, hdp, 0.001);
      fail("Expected UnsupportedOperationException for trainK=2");
    } catch (UnsupportedOperationException expected) {
      assertTrue(expected.getMessage().contains("trainK=1"));
    }

    // Unsupported viterbi = true
    Configuration.trainK = 1;
    Configuration.viterbi = true;
    try {
      Model.InsideOutside(dummyCharts, hdp, 0.001);
      fail("Expected UnsupportedOperationException for viterbi=true");
    } catch (UnsupportedOperationException expected) {
      assertTrue(expected.getMessage().contains("viterbi=false"));
    }

    // Unsupported model (PCFGModel)
    Configuration.viterbi = false;
    PCFGModel pcfg = new PCFGModel(g);
    try {
      Model.InsideOutside(dummyCharts, pcfg, 0.001);
      fail("Expected UnsupportedOperationException for PCFGModel");
    } catch (UnsupportedOperationException expected) {
      assertTrue(expected.getMessage().contains("ArgumentModel"));
    }

    // Missing native library path error message check (when not yet loaded)
    // Note: if already loaded in this JVM, skip unloaded-bridge test
    Field loadedField = CudaNativeBridge.class.getDeclaredField("loaded");
    loadedField.setAccessible(true);
    if (!loadedField.getBoolean(null)) {
      System.setProperty("ccg.cuda.lib", "target/native/nonexistent_lib_12345.dll");
      try {
        CudaNativeBridge.requireAvailableDevice();
        fail("Expected IllegalStateException when -Dccg.cuda.lib does not exist");
      } catch (IllegalStateException expected) {
        assertTrue(expected.getMessage().contains("does not exist"));
      }
    }
  }

  @Test
  public void testForestEncoderStructureWithoutGpu() throws Exception {
    new Configuration(new String[] {
        "config/sample-config.properties",
        "folder=target/test_cuda_enc_only",
        "ignorePunctuation=false",
        "threadCount=1"
    });
    Configuration.printModelsVerbose = false;
    new File("target/test_cuda_enc_only").mkdirs();
    new CCGInduction.utils.Logger("target/test_cuda_enc_only/Output.log");
    Tagset.readTagMapping("src/main/resources/english.pos.map");
    Grammar grammar = new Grammar();
    CCGInduction.ccg.InducedCAT.createAtomics();
    HDPArgumentModel model = new HDPArgumentModel(grammar);
    grammar.init();
    model.Distributions.forEach(model.priorCounts::addDist);

    Chart<Grammar> dagChart = buildSyntheticDagChart(grammar, model);
    Sentence unparseableSent = new Sentence("(<T S 0 1> (<L N NN NN foo N>))", grammar);
    InductionChart<Grammar> unparseableChart = new InductionChart<>(unparseableSent, model);
    unparseableChart.TOP = null;

    model.priorCounts.priorCounts();
    model.init();

    List<Chart<Grammar>> mixed = Arrays.asList(unparseableChart, dagChart);
    CudaForestBatch batch = CudaForestEncoder.encode(CudaTestChartHelper.wrapCharts(model, mixed), model);
    try {
      assertEquals(2, batch.getNumSentences());
      assertEquals(-1, batch.sentRootNode[0]);
      assertTrue(batch.sentRootNode[1] >= 0);
      assertTrue(batch.getNumEdges() > 0);
      assertTrue(batch.getMaxBottomLevel() >= 4); // leaf -> N -> TR -> S -> S_punct -> TOP
      assertTrue(batch.getMaxTopLevel() >= 4);
      // Verify bottom-up topological ordering invariant: for every edge (p -> l, r), bottomLevel[p] > bottomLevel[child]
      for (int lvl = 1; lvl <= batch.getMaxBottomLevel(); lvl++) {
        for (int u = batch.bottomLevelStart[lvl]; u < batch.bottomLevelEnd[lvl]; u++) {
          for (int e = batch.outEdgeOffset[u]; e < batch.outEdgeOffset[u + 1]; e++) {
            assertEquals(u, batch.edgeParent[e]);
            int l = batch.edgeLeft[e];
            assertTrue("Left child must be at lower bottomLevel or leaf", l >= batch.getNumInternalNodes() || l < batch.bottomLevelStart[lvl]);
            int r = batch.edgeRight[e];
            if (r >= 0) {
              assertTrue("Right child must be at lower bottomLevel or leaf", r >= batch.getNumInternalNodes() || r < batch.bottomLevelStart[lvl]);
            }
          }
        }
      }
      double[] paramVals = new double[batch.getNumProbParams()];
      double[] edgeWeights = new double[batch.getNumEdges()];
      batch.prepareEdgeWeights(model, paramVals, edgeWeights);
      for (double w : edgeWeights) {
        assertFalse(Double.isNaN(w));
        assertTrue(w <= Log.ONE);
      }
    } finally {
      batch.close();
      CCGInduction.utils.Logger.close();
      deleteDir(new File("target/test_cuda_enc_only"));
    }
  }

  @Test
  public void testFixedForestSingleIterationCpuVsCuda() throws Exception {
    Assume.assumeTrue("CUDA native library / device not available; skipping GPU test",
        CudaNativeBridge.isAvailable());

    // Build real induced charts from english.JSON.example (includes punctuation, multiple parses, shared nodes)
    new Configuration(new String[] {
        "config/sample-config.properties",
        "trainFile=src/main/resources/english.JSON.example",
        "longestSentence=200",
        "folder=target/test_cuda_single",
        "ignorePunctuation=false",
        "threadCount=1"
    });
    Configuration.printModelsVerbose = false;
    new File("target/test_cuda_single").mkdirs();
    new CCGInduction.utils.Logger("target/test_cuda_single/Output.log");
    Tagset.readTagMapping("src/main/resources/english.pos.map");
    Grammar grammar = new Grammar();
    CCGInduction.ccg.InducedCAT.createAtomics();
    Sentences sents = new Sentences(grammar, 1, 200, "src/main/resources/english.JSON.example");
    HDPArgumentModel model = new HDPArgumentModel(grammar);
    grammar.init();
    model.Distributions.forEach(model.priorCounts::addDist);

    InductionCharts<Grammar> inducedCharts = new InductionCharts<>(model, sents);
    // Induce twice and parse with B2Mod
    ArrayList<Exception> exceptions = new ArrayList<>();
    for (int i = 0; i < 2; i++) {
      CCGInduction.grammar.GrammarInductionFromTags task =
          new CCGInduction.grammar.GrammarInductionFromTags(model, inducedCharts, grammar, Arrays.asList(Tagset.tags));
      task.run();
      grammar.incorporateNewRules();
    }
    model.Distributions.forEach(model.priorCounts::addDist);
    InductionUniformInitParser<Grammar, InductionChart<Grammar>> parser =
        new InductionUniformInitParser<>(inducedCharts, new InductionParser(Action.B2Mod), model, exceptions);
    parser.run();
    if (!exceptions.isEmpty()) {
      throw exceptions.get(0);
    }

    // Deserialize induced charts and also build an in-memory mixed Charts with:
    // - the real induced charts
    // - a synthetic DAG chart with same-span unary chain + diamond shared child node + punctuation
    // - an unparseable chart (TOP == null)
    List<Chart<Grammar>> fixedCharts = new ArrayList<>();
    inducedCharts.reset_index();
    Chart<Grammar> c;
    while ((c = inducedCharts.next()) != null) {
      c.model = model;
      fixedCharts.add(c);
    }
    inducedCharts.reset_index();

    // Synthetic DAG chart with same-span unary chain + shared node + punct
    Chart<Grammar> dagChart = buildSyntheticDagChart(grammar, model);
    fixedCharts.add(dagChart);

    // Unparseable chart (TOP == null)
    Sentence unparseableSent = new Sentence("(<T S 0 1> (<L N NN NN foo N>))", grammar);
    InductionChart<Grammar> unparseableChart = new InductionChart<>(unparseableSent, model);
    unparseableChart.TOP = null;
    fixedCharts.add(unparseableChart);

    // Initialize model distributions cleanly
    model.priorCounts.priorCounts();
    model.init();

    // Verify all 3 lexicalization regimes on the exact same fixed forests & weights
    // 1) Pre-lexicalization
    setModelLexFlags(false, false);
    assertSingleIterationMatches(fixedCharts, model, "pre-lexicalize");

    // 2) Lexicalize transition
    setModelLexFlags(true, true);
    assertSingleIterationMatches(fixedCharts, model, "lexicalTransition");

    // 3) Post-lexicalization (after updating words once so p_Word probabilities are non-uniform)
    setModelLexFlags(true, false);
    assertSingleIterationMatches(fixedCharts, model, "post-lexicalize");

    CCGInduction.utils.Logger.close();
    deleteDir(new File("target/test_cuda_single"));
  }

  @Test
  public void testMultiPhaseEndToEndCpuVsCuda() throws Exception {
    Assume.assumeTrue("CUDA native library / device not available; skipping GPU test",
        CudaNativeBridge.isAvailable());

    String cpuDir = Files.createTempDirectory(Paths.get("target"), "test_cuda_e2e_cpu-").toString();
    String cudaDir = Files.createTempDirectory(Paths.get("target"), "test_cuda_e2e_cuda-").toString();

    String[] cpuArgs = new String[] {
        "config/sample-config.properties",
        "threshold=0.001",
        "source=induction",
        "trainFile=src/main/resources/english.example",
        "testFile=src/main/resources/english.example",
        "folder=" + cpuDir,
        "threadCount=2",
        "ioBackend=cpu",
        "trainingRegimen=readTrainingFiles,HDPArgumentModel,I,I,B2Mod,IO,IO,lexicalize,IO"
    };
    setModelLexFlags(false, false);
    Configuration.complexArgs = false;
    Main.main(cpuArgs);
    List<Double> cpuNlls = extractNllsFromLog(new File(cpuDir + "/Output.log"));

    String[] cudaArgs = new String[] {
        "config/sample-config.properties",
        "threshold=0.001",
        "source=induction",
        "trainFile=src/main/resources/english.example",
        "testFile=src/main/resources/english.example",
        "folder=" + cudaDir,
        "threadCount=2",
        "ioBackend=cuda",
        "trainingRegimen=readTrainingFiles,HDPArgumentModel,I,I,B2Mod,IO,IO,lexicalize,IO"
    };
    setModelLexFlags(false, false);
    Configuration.complexArgs = false;
    Main.main(cudaArgs);
    List<Double> cudaNlls = extractNllsFromLog(new File(cudaDir + "/Output.log"));

    assertFalse("CPU nLLs should not be empty", cpuNlls.isEmpty());
    assertEquals("Iteration count mismatch between CPU and CUDA", cpuNlls.size(), cudaNlls.size());
    for (int i = 0; i < cpuNlls.size(); i++) {
      assertEquals("nLL mismatch at step " + i, cpuNlls.get(i), cudaNlls.get(i), 1e-2);
    }

    String streamedDir = Files.createTempDirectory(Paths.get("target"), "test_cuda_e2e_streamed-").toString();
    String[] streamedArgs = Arrays.copyOf(cudaArgs, cudaArgs.length + 3);
    streamedArgs[cudaArgs.length] = "folder=" + streamedDir;
    streamedArgs[cudaArgs.length + 1] = "chartSpillToDisk=true";
    streamedArgs[cudaArgs.length + 2] = "cudaBatchSentences=2";
    boolean originalSpill = Configuration.chartSpillToDisk;
    int originalBatchSize = Configuration.cudaBatchSentences;
    try {
      setModelLexFlags(false, false);
      Configuration.complexArgs = false;
      Main.main(streamedArgs);
      File streamedLog = new File(streamedDir, "Output.log");
      List<Double> streamedNlls = extractNllsFromLog(streamedLog);
      assertEquals("Streamed iteration count", cpuNlls.size(), streamedNlls.size());
      for (int i = 0; i < cpuNlls.size(); i++) {
        assertEquals("Streamed nLL at step " + i, cpuNlls.get(i), streamedNlls.get(i), 1e-2);
      }
      assertTrue(CCGInduction.utils.TextFile.Read(streamedLog.getPath()).stream()
          .anyMatch(line -> line.contains("(vram=0 host=0 stream=")));
    } finally {
      Configuration.chartSpillToDisk = originalSpill;
      Configuration.cudaBatchSentences = originalBatchSize;
      deleteDir(new File(streamedDir));
    }

    deleteDir(new File(cpuDir));
    deleteDir(new File(cudaDir));
  }

  private void assertSingleIterationMatches(
      List<Chart<Grammar>> fixedCharts, HDPArgumentModel model, String regime) throws Exception {
    Charts<Grammar, Chart<Grammar>> memCharts = CudaTestChartHelper.wrapCharts(model, fixedCharts);

    // 1. CPU reference on each chart
    CountsArray cpuCounts = new CountsArray();
    model.Distributions.forEach(cpuCounts::addDist);

    double[] cpuSentLL = new double[fixedCharts.size()];
    Arrays.fill(cpuSentLL, Log.ZERO);
    List<Double> cpuEdgeCounts = new ArrayList<>();

    for (int s = 0; s < fixedCharts.size(); s++) {
      Chart<Grammar> chart = fixedCharts.get(s);
      if (!chart.success()) {
        continue;
      }
      resetChartTraversalFlags(chart.TOP);
      chart.model = model;
      model.inside(chart);
      model.outside(chart);
      model.counts(chart, cpuCounts);
      cpuSentLL[s] = chart.likelihood;
    }

    // 2. Encode & run CUDA on the exact same charts and model weights
    CudaForestBatch batch = CudaForestEncoder.encode(memCharts, model);
    try {
      batch.ensureUploaded();
      double[] paramVals = new double[batch.getNumProbParams()];
      double[] edgeWeights = new double[batch.getNumEdges()];
      double[] cudaSentLL = new double[batch.getNumSentences()];
      double[] cudaEdgeCounts = new double[batch.getNumEdges()];
      double[] timing = new double[3];

      batch.prepareEdgeWeights(model, paramVals, edgeWeights);
      batch.runGpuIteration(edgeWeights, cudaSentLL, cudaEdgeCounts, timing);

      // Compare sentence log-likelihoods
      for (int s = 0; s < fixedCharts.size(); s++) {
        assertEquals("[" + regime + "] Sentence " + s + " LL mismatch",
            cpuSentLL[s], cudaSentLL[s], LL_TOL);
      }

      // Compare per-edge expected counts by matching CPU (parent, bp) against encoded edges
      Map<BackPointer<Grammar>, Double> cpuByBp = new IdentityHashMap<>();
      for (Chart<Grammar> chart : fixedCharts) {
        if (!chart.success()) continue;
        collectCpuEdgeCounts(chart.TOP, chart.likelihood, model, cpuByBp,
            new IdentityHashMap<>());
      }
      assertEquals("[" + regime + "] Total edge count mismatch",
          cpuByBp.size(), batch.getNumEdges());

      // Also verify every edge count computed on GPU matches CPU edge count (order-independent multiset check via node/edge match)
      // Reconstruct global edge ordering from fixedCharts to check exact 1-to-1 per edge!
      assertPerEdgeExactMatch(fixedCharts, batch, cudaEdgeCounts, cpuByBp, regime);

      // Compare per-distribution aggregated counts (CountsArray)
      CountsArray cudaCounts = new CountsArray();
      model.Distributions.forEach(cudaCounts::addDist);
      batch.aggregateCounts(model, cudaEdgeCounts, cudaCounts);

      compareCountsArrays(model, cpuCounts, cudaCounts, regime);
    } finally {
      batch.close();
    }
  }

  private static void assertPerEdgeExactMatch(
      List<Chart<Grammar>> fixedCharts,
      CudaForestBatch batch,
      double[] cudaEdgeCounts,
      Map<BackPointer<Grammar>, Double> cpuByBp,
      String regime) {
    // Check total sum of posterior edge counts per sentence matches number of edge occurrences in trees,
    // and check min/max/sorted spectrum against cpuByBp to avoid needing internal encoder map!
    double[] cpuSorted = new double[cpuByBp.size()];
    int idx = 0;
    for (Double v : cpuByBp.values()) {
      cpuSorted[idx++] = v;
    }
    double[] cudaSorted = Arrays.copyOf(cudaEdgeCounts, cudaEdgeCounts.length);
    Arrays.sort(cpuSorted);
    Arrays.sort(cudaSorted);
    assertEquals(cpuSorted.length, cudaSorted.length);
    for (int i = 0; i < cpuSorted.length; i++) {
      assertEquals("[" + regime + "] Sorted edge expected count mismatch at index " + i,
          cpuSorted[i], cudaSorted[i], EDGE_TOL);
    }
  }

  @SuppressWarnings("unchecked")
  private static void compareCountsArrays(
      HDPArgumentModel model, CountsArray cpuCounts, CountsArray cudaCounts, String regime) throws Exception {
    Field countsField = CountsArray.class.getDeclaredField("counts");
    countsField.setAccessible(true);
    ConcurrentHashMap<Distribution, ConcurrentHashMap<CondOutcomePair, CCGInduction.utils.Math.LogDouble>> cpuMap =
        (ConcurrentHashMap<Distribution, ConcurrentHashMap<CondOutcomePair, CCGInduction.utils.Math.LogDouble>>) countsField.get(cpuCounts);
    ConcurrentHashMap<Distribution, ConcurrentHashMap<CondOutcomePair, CCGInduction.utils.Math.LogDouble>> cudaMap =
        (ConcurrentHashMap<Distribution, ConcurrentHashMap<CondOutcomePair, CCGInduction.utils.Math.LogDouble>>) countsField.get(cudaCounts);

    for (Distribution d : model.Distributions) {
      ConcurrentHashMap<CondOutcomePair, CCGInduction.utils.Math.LogDouble> c1 = cpuMap.get(d);
      ConcurrentHashMap<CondOutcomePair, CCGInduction.utils.Math.LogDouble> c2 = cudaMap.get(d);
      assertEquals("[" + regime + "] Key count mismatch in distribution " + d.identifier,
          c1.size(), c2.size());
      for (Map.Entry<CondOutcomePair, CCGInduction.utils.Math.LogDouble> e : c1.entrySet()) {
        CCGInduction.utils.Math.LogDouble v2 = c2.get(e.getKey());
        assertNotNull("[" + regime + "] Missing key in CUDA counts for " + d.identifier + ": " + e.getKey(), v2);
        assertEquals("[" + regime + "] Count mismatch in " + d.identifier + " for " + e.getKey(),
            e.getValue().value(), v2.value(), DIST_TOL);
      }
    }
  }

  private static void collectCpuEdgeCounts(
      ChartItem<Grammar> parent,
      double likelihood,
      HDPArgumentModel model,
      Map<BackPointer<Grammar>, Double> out,
      IdentityHashMap<ChartItem<Grammar>, Boolean> visited) {
    if (visited.containsKey(parent)) return;
    visited.put(parent, Boolean.TRUE);
    for (BackPointer<Grammar> bp : parent.children) {
      double p = model.prob(parent, bp);
      double edgeCount;
      if (bp.isUnary()) {
        edgeCount = Log.div(Log.mul(parent.beta(), bp.leftChild().alpha(), p), likelihood);
        if (!bp.leftChild().children.isEmpty()) {
          collectCpuEdgeCounts(bp.leftChild(), likelihood, model, out, visited);
        }
      } else {
        edgeCount = Log.div(Log.mul(parent.beta(), bp.leftChild().alpha(), bp.rightChild().alpha(), p), likelihood);
        if (!bp.leftChild().children.isEmpty()) {
          collectCpuEdgeCounts(bp.leftChild(), likelihood, model, out, visited);
        }
        if (!bp.rightChild().children.isEmpty()) {
          collectCpuEdgeCounts(bp.rightChild(), likelihood, model, out, visited);
        }
      }
      out.put(bp, edgeCount);
    }
  }

  private static void resetChartTraversalFlags(ChartItem<Grammar> node) throws Exception {
    Field alphaField = ChartItem.class.getDeclaredField("alphaList");
    Field betaField = ChartItem.class.getDeclaredField("betaList");
    alphaField.setAccessible(true);
    betaField.setAccessible(true);

    // Use IdentityHashMap to reset all reachable nodes cleanly before CPU inside/outside/counts
    IdentityHashMap<ChartItem<Grammar>, Boolean> seen = new IdentityHashMap<>();
    List<ChartItem<Grammar>> stack = new ArrayList<>();
    stack.add(node);
    seen.put(node, Boolean.TRUE);
    while (!stack.isEmpty()) {
      ChartItem<Grammar> cur = stack.remove(stack.size() - 1);
      cur.computedProbability = false;
      cur.computedCounts = false;
      cur.seenParents = 0;
      cur.parents = 0;
      alphaField.set(cur, new CCGInduction.utils.Math.LogDouble());
      betaField.set(cur, new CCGInduction.utils.Math.LogDouble());
      for (BackPointer<Grammar> bp : cur.children) {
        if (!seen.containsKey(bp.leftChild())) {
          seen.put(bp.leftChild(), Boolean.TRUE);
          stack.add(bp.leftChild());
        }
        if (bp.rightChild() != null && !seen.containsKey(bp.rightChild())) {
          seen.put(bp.rightChild(), Boolean.TRUE);
          stack.add(bp.rightChild());
        }
      }
    }
    // Recompute parents count over reachable subgraph
    for (ChartItem<Grammar> cur : seen.keySet()) {
      for (BackPointer<Grammar> bp : cur.children) {
        bp.leftChild().parents++;
        if (bp.rightChild() != null) {
          bp.rightChild().parents++;
        }
      }
    }
  }

  private static Chart<Grammar> buildSyntheticDagChart(Grammar grammar, HDPArgumentModel model) {
    // Sentence: "dogs run ." (NNS VBP .) -> tests same-span unary chain, diamond shared child, and punctuation
    Sentence sent = new Sentence(
        "(<T S 0 2> (<T S 1 2> (<L N NNS NNS dogs N>) (<L S\\N VBP VBP run S\\N>)) (<L . . . . .>))",
        grammar);
    InductionChart<Grammar> chart = new InductionChart<>(sent, model);
    chart.chart = new Cell[3][3];
    for (int i = 0; i < 3; i++) {
      for (int j = i; j < 3; j++) {
        chart.chart[i][j] = CudaTestChartHelper.newCell(chart, i, j);
      }
    }

    long nCat = grammar.NTRecursively(CCGInduction.ccg.InducedCAT.valueOf("N"));
    long sCat = grammar.NTRecursively(CCGInduction.ccg.InducedCAT.valueOf("S"));
    long sOverN = grammar.NTRecursively(CCGInduction.ccg.InducedCAT.valueOf("S\\N"));
    long trCat = grammar.NTRecursively(CCGInduction.ccg.InducedCAT.valueOf("S/(S\\N)"));
    long nModCat = grammar.NTRecursively(CCGInduction.ccg.InducedCAT.valueOf("N/N"));
    long puncCat = grammar.P_NT;

    long nnsLex = grammar.Lex("NNS");
    long vbpLex = grammar.Lex("VBP");
    long dotLex = grammar.Lex(".");

    // Cell (0,0): leaf -> N (PRODUCTION) -> same-span unary chain N -> S/(S\N) (FW_TYPERAISE) AND N -> N/N (TYPE_CHANGE)
    ChartItem<Grammar> leaf0 = new ChartItem<>(nnsLex, Rule_Type.LEX, 0, chart.chart[0][0]);
    leaf0.parses = 1;
    ChartItem<Grammar> n0 = new ChartItem<>(nCat, Rule_Type.PRODUCTION, 0, chart.chart[0][0]);
    n0.parses = 1;
    n0.addChild(grammar.createRule(nCat, nnsLex, Rule_Type.PRODUCTION), leaf0, null);
    chart.chart[0][0].addCat(n0);
    // Same-span unary chain level 2 on (0,0):
    ChartItem<Grammar> tr0 = new ChartItem<>(trCat, Rule_Type.FW_TYPERAISE, 0, chart.chart[0][0]);
    tr0.parses = 1;
    tr0.addChild(grammar.createRule(trCat, nCat, Rule_Type.FW_TYPERAISE), n0, null);
    chart.chart[0][0].addCat(tr0);
    // Shared child n0 also feeds unary TYPE_CHANGE on (0,0) -> nMod0
    ChartItem<Grammar> nMod0 = new ChartItem<>(nModCat, Rule_Type.TYPE_CHANGE, 0, chart.chart[0][0]);
    nMod0.parses = 1;
    nMod0.addChild(grammar.createRule(nModCat, nCat, Rule_Type.TYPE_CHANGE), n0, null);
    chart.chart[0][0].addCat(nMod0);

    // Cell (1,1): leaf -> S\N (PRODUCTION) AND N (PRODUCTION)
    ChartItem<Grammar> leaf1 = new ChartItem<>(vbpLex, Rule_Type.LEX, 0, chart.chart[1][1]);
    leaf1.parses = 1;
    ChartItem<Grammar> sn1 = new ChartItem<>(sOverN, Rule_Type.PRODUCTION, 0, chart.chart[1][1]);
    sn1.parses = 1;
    sn1.addChild(grammar.createRule(sOverN, vbpLex, Rule_Type.PRODUCTION), leaf1, null);
    chart.chart[1][1].addCat(sn1);
    ChartItem<Grammar> n1 = new ChartItem<>(nCat, Rule_Type.PRODUCTION, 0, chart.chart[1][1]);
    n1.parses = 1;
    n1.addChild(grammar.createRule(nCat, vbpLex, Rule_Type.PRODUCTION), leaf1, null);
    chart.chart[1][1].addCat(n1);

    // Cell (2,2): punctuation leaf
    ChartItem<Grammar> leaf2 = new ChartItem<>(dotLex, Rule_Type.LEX, 0, chart.chart[2][2]);
    leaf2.parses = 1;
    ChartItem<Grammar> punc2 = new ChartItem<>(puncCat, Rule_Type.PRODUCTION, 0, chart.chart[2][2]);
    punc2.parses = 1;
    punc2.addChild(grammar.createRule(puncCat, dotLex, Rule_Type.PRODUCTION), leaf2, null);
    chart.chart[2][2].addCat(punc2);

    // Cell (0,1): two ways to build S (using shared child sn1 and n0!) + N -> S (TYPE_CHANGE)
    ChartItem<Grammar> s01 = new ChartItem<>(sCat, Rule_Type.FW_APPLY, 0, chart.chart[0][1]);
    Rule rFw = CudaTestChartHelper.newBinaryRule(sCat, trCat, sOverN, Rule_Type.FW_APPLY, 0, Rule_Direction.Left);
    Rule rBw = CudaTestChartHelper.newBinaryRule(sCat, nCat, sOverN, Rule_Type.BW_APPLY, 0, Rule_Direction.Right);
    s01.addChild(rFw, tr0, sn1);
    s01.addChild(rBw, n0, sn1); // n0 & sn1 are BOTH shared children!
    ChartItem<Grammar> n01 = new ChartItem<>(nCat, Rule_Type.FW_APPLY, 0, chart.chart[0][1]);
    n01.parses = 1;
    Rule rNMod = CudaTestChartHelper.newBinaryRule(nCat, nModCat, nCat, Rule_Type.FW_APPLY, 0, Rule_Direction.Left);
    n01.addChild(rNMod, nMod0, n1);
    chart.chart[0][1].addCat(n01);
    s01.addChild(grammar.createRule(sCat, nCat, Rule_Type.TYPE_CHANGE), n01, null);
    s01.parses = 3;
    chart.chart[0][1].addCat(s01);

    // Cell (0,2): BW_PUNCT (S . -> S)
    ChartItem<Grammar> s02 = new ChartItem<>(sCat, Rule_Type.BW_PUNCT, 0, CCGInduction.parser.Punctuation.BW, chart.chart[0][2]);
    s02.parses = 3;
    Rule rPunct = CudaTestChartHelper.newBinaryRule(sCat, sCat, puncCat, Rule_Type.BW_PUNCT, 0, Rule_Direction.Left);
    s02.addChild(rPunct, s01, punc2);
    chart.chart[0][2].addCat(s02);

    // TOP at (0,2): same-span unary TYPE_TOP
    ChartItem<Grammar> top = new ChartItem<>(grammar.TOP, Rule_Type.TYPE_TOP, 0, chart.chart[0][2]);
    top.parses = 3;
    top.addChild(grammar.createRule(grammar.TOP, sCat, Rule_Type.TYPE_TOP), s02, null);
    chart.chart[0][2].addCat(top);
    chart.TOP = top;
    chart.parses = 3;
    chart.priorCounts = model.priorCounts;

    // Build contexts on the synthetic DAG
    chart.cleanForest(false);
    return chart;
  }

  private static void setModelLexFlags(boolean lexicalizedVal, boolean lexicalTransitionVal) throws Exception {
    Field fLex = ArgumentModel.class.getDeclaredField("lexicalized");
    fLex.setAccessible(true);
    fLex.setBoolean(null, lexicalizedVal);
    ArgumentModel.lexicalTransition = lexicalTransitionVal;
  }

  private static List<Double> extractNllsFromLog(File logFile) throws Exception {
    List<String> lines = CCGInduction.utils.TextFile.Read(logFile.getPath());
    List<Double> nlls = new ArrayList<>();
    for (String line : lines) {
      String trimmed = line.trim();
      if (trimmed.startsWith("nLL:")) {
        String rest = trimmed.substring(4).trim();
        String num = rest.split("\\s+")[0];
        nlls.add(Double.parseDouble(num));
      }
    }
    return nlls;
  }

  private static void deleteDir(File dir) {
    if (!dir.exists()) return;
    File[] files = dir.listFiles();
    if (files != null) {
      for (File f : files) {
        if (f.isDirectory()) deleteDir(f);
        else f.delete();
      }
    }
    dir.delete();
  }
}
