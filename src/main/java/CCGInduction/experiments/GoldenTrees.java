package CCGInduction.experiments;

import CCGInduction.Configuration;
import CCGInduction.ccg.CCGcat;
import CCGInduction.ccg.CoNLLDependency;
import CCGInduction.data.JSON.JSONFormat;
import CCGInduction.data.Sentence;
import CCGInduction.data.Tagset;
import CCGInduction.grammar.Binary;
import CCGInduction.grammar.Grammar;
import CCGInduction.grammar.Rule;
import CCGInduction.grammar.Tree;
import CCGInduction.models.HDPArgumentModel;
import CCGInduction.parser.Chart;
import CCGInduction.parser.InductionChart;
import CCGInduction.parser.InductionParser;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;

import java.io.File;
import java.io.IOException;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Reference data for reading derivations in AUTO format and extracting their
 * dependencies: for every line of golden/data/trees.auto (the derivations of
 * ChartTest and TreeTest plus parses the golden experiments produced) the
 * tree as the reader builds it, its CCG dependencies, and its CoNLL
 * dependencies under each convention for coordination, and the chart a
 * supervised parse makes of it.
 *
 * The derivations are read one after the other into the same grammar, as
 * the tests do; a derivation that cannot be read is recorded as such.
 */
final class GoldenTrees {
  private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().serializeNulls().create();
  private static final CoNLLDependency[] STYLES = {
      CoNLLDependency.X1_CC___X1_X2, CoNLLDependency.X1_CC___CC_X2, CoNLLDependency.X1_X2___X2_CC,
      CoNLLDependency.X2_X1___X2_CC, CoNLLDependency.CC_X1___CC_X2};

  private GoldenTrees() {}

  static void export(File file) throws IOException {
    Tagset.readTagMapping("src/main/resources/english.pos.map");
    new Configuration("golden/configs/sample.properties");
    Grammar grammar = new Grammar();
    HDPArgumentModel model = new HDPArgumentModel(grammar);
    InductionParser<Grammar> parser = new InductionParser<>(Action.Supervised);
    try (Writer w = Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8)) {
      for (String auto : Files.readAllLines(new File("golden/data/trees.auto").toPath(), StandardCharsets.UTF_8)) {
        if (auto.trim().isEmpty())
          continue;
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("auto", auto);
        try {
          Sentence sentence = new Sentence(auto, grammar);
          JSONFormat.createFromSentence(sentence, grammar);
          rec.put("tags", sentence.asTags());
          rec.put("words", sentence.toString(grammar));
          Tree<Grammar> tree = new Tree<>(auto, model, parser);
          rec.put("tree", tree.toString(model, 0));
          ArrayList<Object> nodes = new ArrayList<>();
          nodes(tree, grammar, nodes);
          rec.put("nodes", nodes);
          rec.put("parg", dependencies(() -> {
            Chart.featureStructure(tree, CCGcat.DepType.CCG, model);
            return JSONFormat.pargString(Chart.CCGdependencies(tree, sentence), sentence.JSON);
          }));
          Map<String, Object> conll = new LinkedHashMap<>();
          for (CoNLLDependency style : STYLES) {
            Configuration.CONLL_DEPENDENCIES = style;
            // A fresh tree: extracting CoNLL dependencies moves the heads
            Tree<Grammar> fresh = new Tree<>(auto, model, parser);
            conll.put(style.toString(), dependencies(() -> {
              Chart.featureStructure(fresh, CCGcat.DepType.CoNLL, model);
              return JSONFormat.conllString(Chart.CoNLLdependencies(fresh, sentence), sentence.JSON);
            }));
          }
          rec.put("conll", conll);
          // The derivation as the chart of a supervised parse
          sentence.AUTOparse = auto;
          InductionChart<Grammar> chart = new InductionChart<>(sentence, model);
          parser.parse(model, chart);
          rec.put("forest", GoldenExport.chartRecord(chart, grammar, false));
          rec.put("status", "ok");
        } catch (Throwable problem) {
          rec.put("status", "exception");
        }
        w.write(GSON.toJson(rec));
        w.write('\n');
      }
    }
  }

  private interface Extraction {
    String run() throws Exception;
  }

  private static String dependencies(Extraction extraction) {
    try {
      return extraction.run();
    } catch (Throwable problem) {
      return "exception";
    }
  }

  /** The nodes of a tree, parents before children. */
  private static void nodes(Tree<Grammar> tree, Grammar grammar, ArrayList<Object> out) {
    Map<String, Object> rec = new LinkedHashMap<>();
    rec.put("x", tree.X);
    rec.put("y", tree.Y);
    rec.put("cat", grammar.prettyCat(tree.parentCategory));
    rec.put("type", String.valueOf(tree.type));
    rec.put("arity", tree.arity);
    rec.put("head", tree.headIndex);
    rec.put("rule", ruleKey(tree.rule, grammar));
    out.add(rec);
    if (tree.leftChild != null)
      nodes(tree.leftChild, grammar, out);
    if (tree.rightChild != null)
      nodes(tree.rightChild, grammar, out);
  }

  private static String ruleKey(Rule rule, Grammar grammar) {
    if (rule == null)
      return null;
    if (rule instanceof Binary) {
      Binary b = (Binary) rule;
      return b.Type + " " + grammar.prettyCat(b.A) + " -> " + grammar.prettyCat(b.B) + " "
          + grammar.prettyCat(b.C) + " " + b.arity + " " + b.head;
    }
    return rule.Type + " " + grammar.prettyCat(rule.A) + " -> " + grammar.prettyCat(rule.B);
  }
}
