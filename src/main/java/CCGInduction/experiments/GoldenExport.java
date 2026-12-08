package CCGInduction.experiments;

import CCGInduction.Configuration;
import CCGInduction.ccg.InducedCAT;
import CCGInduction.data.LexicalToken;
import CCGInduction.data.Sentence;
import CCGInduction.data.Sentences;
import CCGInduction.data.Tagset;
import CCGInduction.grammar.Binary;
import CCGInduction.grammar.Grammar;
import CCGInduction.data.POS;
import CCGInduction.grammar.Rule;
import CCGInduction.models.ArgumentModel;
import CCGInduction.models.Model;
import CCGInduction.parser.InductionParser;
import CCGInduction.parser.Parser;
import CCGInduction.utils.IntPair;
import CCGInduction.parser.BackPointer;
import CCGInduction.parser.Chart;
import CCGInduction.parser.ChartItem;
import CCGInduction.parser.CoarseToFineChart;
import CCGInduction.utils.Logger;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;

import java.io.File;
import java.io.IOException;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Runs an unsupervised induction experiment exactly like {@link CCGInduction.Main}
 * and additionally writes reference ("golden") data that an independent
 * re-implementation can be validated against:
 *
 * <ul>
 *   <li><code>forest.N.ACTION.jsonl</code> - the packed parse forest of every
 *       training sentence after each parse action</li>
 *   <li><code>io.N.init.jsonl</code>, <code>io.N.jsonl</code> - sentence
 *       likelihood and per-item inside/outside scores, right after model
 *       initialisation and after each Inside-Outside action</li>
 *   <li><code>nll.jsonl</code> - full precision corpus log-likelihood of every
 *       EM iteration</li>
 *   <li><code>categories.jsonl</code> - properties of every induced category</li>
 *   <li><code>run/</code> - the normal human readable experiment output</li>
 * </ul>
 *
 * All records are emitted in a canonical order (sentences by id, chart items
 * and back-pointers sorted) so two runs can be compared independent of thread
 * scheduling and hash iteration order.
 *
 * Usage: <code>java -cp CCGInduction.jar CCGInduction.experiments.GoldenExport config.properties outDir</code>
 */
public class GoldenExport {
  private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().serializeNulls().create();

  private final File outDir;
  private final UnsupervisedInduction experiment;
  private int stage = 0;
  private int ioIteration = 0;
  private Writer nll;

  private GoldenExport(UnsupervisedInduction experiment, File outDir) {
    this.experiment = experiment;
    this.outDir = outDir;
  }

  public static void main(String[] args) throws Exception {
    if (args.length != 2) {
      System.err.println("usage: GoldenExport <config.properties> <outDir>");
      System.err.println("       GoldenExport --static <outDir>");
      System.exit(1);
    }
    File outDir = new File(args[1]);
    if (args[0].equals("--static")) {
      //noinspection ResultOfMethodCallIgnored
      outDir.mkdirs();
      GoldenStatic.export(outDir);
      return;
    }
    Configuration config = new Configuration(new String[] {args[0]});
    Configuration.Folder = new File(outDir, "run").getPath();
    //noinspection ResultOfMethodCallIgnored
    new File(Configuration.Folder).mkdirs();
    new Logger(Configuration.Folder + "/Output.log");
    Configuration.print();
    if (Configuration.source != Training.induction) {
      throw new IllegalArgumentException("GoldenExport only supports source=induction");
    }
    UnsupervisedInduction experiment = new UnsupervisedInduction(config);
    try {
      new GoldenExport(experiment, outDir).run();
    } finally {
      try {
        experiment.close();
      } finally {
        Logger.close();
      }
    }
  }

  private void run() throws Exception {
    nll = writer("nll.jsonl");
    Model.likelihoodListener = ll -> {
      Map<String, Object> rec = new LinkedHashMap<>();
      rec.put("stage", stage);
      rec.put("iter", ioIteration++);
      rec.put("ll", ll);
      try {
        nll.write(GSON.toJson(rec));
        nll.write('\n');
      } catch (IOException e) {
        throw new RuntimeException(e);
      }
    };
    try {
      for (Action action : Configuration.trainingRegimen) {
        ++stage;
        ioIteration = 0;
        Logger.logln("Performing:", action.toString());
        Logger.timestamp("Performing " + action);
        if (action == Action.IO && !experiment.model.initialized()) {
          // Mirrors the first-run branch of UnsupervisedInduction.perform(IO) so
          // the freshly initialised model can be observed before EM changes it.
          Logger.logln("Initializing Model");
          experiment.model.priorCounts.priorCounts();
          experiment.model.init();
          experiment.grammar().print("Grammar.gz");
          experiment.model.print("Init");
          dumpCharts("io." + stage + ".init.jsonl", true);
        }
        experiment.perform(action);
        switch (action) {
          case readTrainingFiles:
            dumpSentences();
            break;
          case ArgumentModel: case HDPArgumentModel: case PCFGModel: case AAAI12Model:
          case I: case IOneToken:
            dumpGrammar("grammar." + stage + "." + action + ".jsonl");
            break;
          case B0: case B1: case B1Mod: case B1ModTR: case B2: case B2Mod: case B2ModTR:
          case B3Mod_B2TR_B0Else:
            dumpCharts("forest." + stage + "." + action + ".jsonl", false);
            dumpGrammar("grammar." + stage + "." + action + ".jsonl");
            break;
          case IO:
            dumpCharts("io." + stage + ".jsonl", true);
            break;
          default:
            break;
        }
      }
      dumpCategories();
      dumpCombinations();
    } finally {
      Model.likelihoodListener = null;
      nll.close();
    }
  }

  private Writer writer(String name) throws IOException {
    return Files.newBufferedWriter(new File(outDir, name).toPath(), StandardCharsets.UTF_8);
  }

  /** The training corpus as the reader produced it, and the tag set it left behind. */
  private void dumpSentences() throws IOException {
    Grammar grammar = experiment.grammar();
    Sentences sentences = experiment.training_sentences;
    //noinspection StatementWithEmptyBody
    while (sentences.next() != null) ;
    sentences.reset_index();
    try (Writer w = writer("sentences.jsonl")) {
      Sentence sentence;
      while ((sentence = sentences.next()) != null) {
        ArrayList<Object> tokens = new ArrayList<>();
        for (LexicalToken token : sentence.sentence_wP) {
          Map<String, Object> rec = new LinkedHashMap<>();
          rec.put("raw", grammar.Words.get(token.rawWord()));
          rec.put("word", token.word(grammar));
          rec.put("wordId", Long.toString(token.word()));
          rec.put("lemma", token.lemma(grammar));
          rec.put("coarse", String.valueOf(token.coarse()));
          rec.put("fine", String.valueOf(token.fine()));
          rec.put("universal", String.valueOf(token.universal()));
          rec.put("induced", String.valueOf(token.induced()));
          rec.put("tag", String.valueOf(token.tag()));
          rec.put("punct", Tagset.Punct(token.tag()));
          rec.put("fbid", token.FBid());
          tokens.add(rec);
        }
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("id", sentence.id);
        rec.put("length", sentence.length());
        rec.put("lengthNoPunct", sentence.length_noP());
        rec.put("firstWord", sentence.firstWord);
        rec.put("lastWord", sentence.lastWord);
        rec.put("question", sentence.isQuestion());
        rec.put("statement", sentence.isStatement());
        rec.put("tags", sentence.asTags());
        rec.put("tokens", tokens);
        w.write(GSON.toJson(rec));
        w.write('\n');
      }
    }
    sentences.reset_index();
    try (Writer w = writer("tagset.txt")) {
      w.write(Tagset.serialize());
    }
  }

  /** One line per successfully parsed training sentence, ordered by sentence id. */
  private void dumpCharts(String name, boolean insideOutside) throws Exception {
    Model<Grammar> model = experiment.model;
    ArrayList<String[]> lines = new ArrayList<>();
    int total = experiment.charts.size();
    for (int index = 0; index < total; ++index) {
      CoarseToFineChart<Grammar> chart = experiment.charts.deserializeAt(index);
      if (chart == null || !chart.success())
        continue;
      if (insideOutside) {
        model.inside(chart);
        model.outside(chart);
      }
      lines.add(new String[] {
          String.format("%09d", chart.sentence.id), GSON.toJson(chartRecord(chart, model.grammar, insideOutside))});
    }
    lines.sort((a, b) -> a[0].equals(b[0]) ? a[1].compareTo(b[1]) : a[0].compareTo(b[0]));
    try (Writer w = writer(name)) {
      for (String[] line : lines) {
        w.write(line[1]);
        w.write('\n');
      }
    }
  }

  private static String itemKey(ChartItem<Grammar> item, Grammar grammar) {
    return String.format("%04d|%04d|%04d|%s|%s|%d|%s", item.Y - item.X, item.X, item.Y,
        grammar.prettyCat(item.Category), item.type(), item.arity(), item.punc());
  }

  private static String ruleKey(Rule rule, Grammar grammar) {
    if (rule instanceof Binary) {
      Binary b = (Binary) rule;
      return b.Type + " " + grammar.prettyCat(b.A) + " -> " + grammar.prettyCat(b.B) + " "
          + grammar.prettyCat(b.C) + " " + b.arity + " " + b.head;
    }
    return rule.Type + " " + grammar.prettyCat(rule.A) + " -> " + grammar.prettyCat(rule.B);
  }

  private static Map<String, Object> chartRecord(Chart<Grammar> chart, Grammar grammar, boolean insideOutside) {
    // Collect the forest reachable from TOP. Every production owns a private
    // copy of its LEX leaf (see Grammar.LexChartItem); those copies are equal
    // in every respect but identity, so they are merged into one record.
    IdentityHashMap<ChartItem<Grammar>, String> keys = new IdentityHashMap<>();
    ArrayList<ChartItem<Grammar>> stack = new ArrayList<>();
    TreeMap<String, ChartItem<Grammar>> unique = new TreeMap<>();
    stack.add(chart.TOP);
    keys.put(chart.TOP, itemKey(chart.TOP, grammar));
    while (!stack.isEmpty()) {
      ChartItem<Grammar> item = stack.remove(stack.size() - 1);
      ChartItem<Grammar> previous = unique.put(keys.get(item), item);
      if (previous != null && !(previous.children.isEmpty() && item.children.isEmpty()))
        throw new IllegalStateException("Duplicate chart item " + keys.get(item));
      for (BackPointer<Grammar> bp : item.children) {
        for (ChartItem<Grammar> child : children(bp)) {
          if (!keys.containsKey(child)) {
            keys.put(child, itemKey(child, grammar));
            stack.add(child);
          }
        }
      }
    }
    ArrayList<ChartItem<Grammar>> items = new ArrayList<>(unique.values());
    HashMap<String, Integer> indexByKey = new HashMap<>();
    for (int i = 0; i < items.size(); ++i)
      indexByKey.put(keys.get(items.get(i)), i);
    IdentityHashMap<ChartItem<Grammar>, Integer> index = new IdentityHashMap<>();
    for (Map.Entry<ChartItem<Grammar>, String> entry : keys.entrySet())
      index.put(entry.getKey(), indexByKey.get(entry.getValue()));

    ArrayList<Object> itemRecords = new ArrayList<>();
    for (ChartItem<Grammar> item : items) {
      Map<String, Object> rec = new LinkedHashMap<>();
      rec.put("x", item.X);
      rec.put("y", item.Y);
      rec.put("cat", grammar.prettyCat(item.Category));
      rec.put("type", String.valueOf(item.type()));
      rec.put("arity", item.arity());
      rec.put("punc", String.valueOf(item.punc()));
      if (insideOutside) {
        rec.put("alpha", item.alpha());
        // A merged LEX leaf has one outside score per copy; only its parents' are meaningful
        if (!item.children.isEmpty())
          rec.put("beta", item.beta());
      }
      HashSet<String> seen = new HashSet<>();
      ArrayList<Object[]> bps = new ArrayList<>();
      for (BackPointer<Grammar> bp : item.children) {
        List<ChartItem<Grammar>> kids = children(bp);
        Object[] entry = new Object[] {
            ruleKey(bp.rule, grammar), index.get(kids.get(0)), kids.size() > 1 ? index.get(kids.get(1)) : -1};
        bps.add(entry);
        if (!seen.add(entry[0] + "|" + entry[1] + "|" + entry[2]))
          throw new IllegalStateException("Duplicate back-pointer in " + keys.get(item));
      }
      bps.sort((a, b) -> {
        int c = ((String) a[0]).compareTo((String) b[0]);
        if (c == 0) c = Integer.compare((Integer) a[1], (Integer) b[1]);
        if (c == 0) c = Integer.compare((Integer) a[2], (Integer) b[2]);
        return c;
      });
      ArrayList<Object> bpRecords = new ArrayList<>();
      for (Object[] entry : bps) {
        Map<String, Object> bpRec = new LinkedHashMap<>();
        bpRec.put("rule", entry[0]);
        bpRec.put("l", entry[1]);
        if ((Integer) entry[2] >= 0)
          bpRec.put("r", entry[2]);
        bpRecords.add(bpRec);
      }
      rec.put("bps", bpRecords);
      itemRecords.add(rec);
    }

    Map<String, Object> rec = new LinkedHashMap<>();
    rec.put("id", chart.sentence.id);
    rec.put("tags", chart.sentence.asTags());
    rec.put("words", chart.sentence.toString(grammar));
    rec.put("parses", chart.parses);
    if (insideOutside)
      rec.put("ll", chart.likelihood);
    rec.put("top", index.get(chart.TOP));
    rec.put("items", itemRecords);
    return rec;
  }

  private static List<ChartItem<Grammar>> children(BackPointer<Grammar> bp) {
    ArrayList<ChartItem<Grammar>> kids = new ArrayList<>(2);
    kids.add(bp.leftChild());
    if (!bp.isUnary())
      kids.add(bp.rightChild());
    return kids;
  }

  /** Structural properties of every category the grammar knows, sorted by name. */
  /**
   * The lexicon (categories per tag) and every rule of the grammar. Before the
   * first parse this is a function of the tag sequences alone.
   */
  private void dumpGrammar(String name) throws IOException {
    Grammar grammar = experiment.grammar();
    ArrayList<String> lines = new ArrayList<>();
    for (POS tag : grammar.LexCats.keySet()) {
      ArrayList<String> cats = new ArrayList<>();
      for (InducedCAT cat : grammar.LexCats.get(tag).keySet())
        cats.add(cat.toString());
      Collections.sort(cats);
      Map<String, Object> rec = new LinkedHashMap<>();
      rec.put("kind", "lexicon");
      rec.put("tag", tag.toString());
      rec.put("cats", cats);
      lines.add(GSON.toJson(rec));
    }
    for (IntPair children : grammar.Rules.keySet()) {
      for (Rule rule : grammar.Rules.get(children).keySet()) {
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("kind", "rule");
        rec.put("type", rule.Type.toString());
        rec.put("a", grammar.prettyCat(rule.A));
        rec.put("aId", Long.toString(rule.A));
        rec.put("b", grammar.prettyCat(rule.B));
        rec.put("bId", Long.toString(rule.B));
        if (rule instanceof Binary) {
          Binary binary = (Binary) rule;
          rec.put("c", grammar.prettyCat(binary.C));
          rec.put("cId", Long.toString(binary.C));
          rec.put("arity", binary.arity);
          rec.put("head", binary.head.toString());
        } else {
          rec.put("check", grammar.unaryCheck(rule.A, rule.B).toString());
        }
        lines.add(GSON.toJson(rec));
      }
    }
    Collections.sort(lines);
    try (Writer w = writer(name)) {
      for (String line : lines) {
        w.write(line);
        w.write('\n');
      }
    }
  }

  private static final Action[] PARSE_ACTIONS = {Action.B0, Action.B1, Action.B1Mod, Action.B1ModTR,
      Action.B2, Action.B2Mod, Action.B2ModTR, Action.B3Mod_B2TR_B0Else};

  /**
   * How every ordered pair of the final grammar's categories combines under
   * each parse action: one record per action and left category, listing the
   * right categories that yield a rule. Runs on a copy of the grammar.
   */
  private void dumpCombinations() throws IOException {
    ArrayList<InducedCAT> cats = new ArrayList<>(experiment.grammar().Categories.values());
    cats.sort((x, y) -> x.toString().compareTo(y.toString()));
    try (Writer w = writer("combine.jsonl")) {
      for (Action action : PARSE_ACTIONS) {
        Model<Grammar> model = new ArgumentModel(experiment.grammar().copy());
        InductionParser<Grammar> parser = new InductionParser<>(action);
        for (InducedCAT left : cats) {
          ArrayList<Object> results = new ArrayList<>();
          for (InducedCAT right : cats) {
            Map<String, Object> res = new LinkedHashMap<>();
            res.put("right", right.toString());
            Binary rule;
            try {
              rule = parser.induceRule(model, action, left.copy(), right.copy());
            } catch (Parser.FailedParsingAssertion e) {
              // Pairs the parser gives up on (the sentence then fails to parse).
              res.put("type", "FAILED");
              results.add(res);
              continue;
            }
            if (rule == null)
              continue;
            res.put("type", rule.Type.toString());
            res.put("parent", model.grammar.prettyCat(rule.A));
            res.put("parentId", Long.toString(rule.A));
            res.put("arity", rule.arity);
            res.put("head", rule.head.toString());
            // The same triple read as a treebank production.
            String supervised;
            try {
              Binary again = parser.createSupervisedRule(model, model.grammar.Categories.get(rule.A).copy(),
                  left.copy(), right.copy());
              supervised = again.Type + " " + again.arity + " " + again.head;
            } catch (Parser.FailedParsingAssertion e) {
              supervised = "FAILED";
            } catch (RuntimeException e) {
              supervised = "EXCEPTION " + e.getClass().getSimpleName();
            }
            res.put("supervised", supervised);
            results.add(res);
          }
          Map<String, Object> rec = new LinkedHashMap<>();
          rec.put("action", action.toString());
          rec.put("left", left.toString());
          rec.put("results", results);
          w.write(GSON.toJson(rec));
          w.write('\n');
        }
      }
    }
  }

  private void dumpCategories() throws IOException {
    ArrayList<String> lines = new ArrayList<>();
    for (InducedCAT cat : experiment.grammar().Categories.values()) {
      String name = cat.toString();
      // Not every printed category is accepted by the reader (e.g. the empty
      // name); record that instead of failing so the port can match it.
      InducedCAT parsed = null;
      boolean readable = true;
      try {
        parsed = InducedCAT.valueOf(name);
      } catch (RuntimeException e) {
        readable = false;
      }
      Map<String, Object> rec = new LinkedHashMap<>();
      rec.put("cat", name);
      rec.put("id", Long.toString(experiment.grammar().NT(cat)));
      rec.put("readable", readable);
      rec.put("reparsed", parsed == null ? null : parsed.toString());
      rec.put("reparsedEqual", cat.equals(parsed));
      rec.put("atomic", InducedCAT.atomic(cat));
      rec.put("arity", cat.arity);
      rec.put("modifier", cat.modifier);
      rec.put("compositionArity", cat.composition_arity);
      rec.put("hasConj", cat.has_conj);
      rec.put("depth", cat.depth());
      rec.put("numberOfArguments", cat.numberOfArguments());
      rec.put("numberOfNomArguments", cat.numberOfNomArguments());
      rec.put("result", cat.Res == null ? null : cat.Res.toString());
      rec.put("argument", cat.Arg == null ? null : cat.Arg.toString());
      rec.put("direction", cat.D == null ? null : cat.D.toString());
      lines.add(GSON.toJson(rec));
    }
    Collections.sort(lines);
    try (Writer w = writer("categories.jsonl")) {
      for (String line : lines) {
        w.write(line);
        w.write('\n');
      }
    }
  }
}
