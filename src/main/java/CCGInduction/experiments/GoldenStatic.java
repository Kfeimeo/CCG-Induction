package CCGInduction.experiments;

import CCGInduction.Configuration;
import CCGInduction.ccg.CCGCategoryUtilities;
import CCGInduction.ccg.InducedCAT;
import CCGInduction.data.JSON.JSONFormat;
import CCGInduction.grammar.NF;
import CCGInduction.grammar.Normal_Form;
import CCGInduction.grammar.Rule_Type;
import CCGInduction.learning.DoubleArray;
import CCGInduction.utils.Hash;
import CCGInduction.utils.Math.Log;
import CCGInduction.utils.Math.LogDouble;
import CCGInduction.utils.Math.Sample;
import CCGInduction.utils.TextFile;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;

import java.io.File;
import java.io.IOException;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.Supplier;

/**
 * Reference values for the building blocks that do not depend on an
 * experiment: log-space arithmetic, string hashing, number formatting and the
 * JSON sentence format. Written by <code>GoldenExport --static outDir</code>.
 *
 * Doubles are stored as the text {@link Double#toString(double)} produces, so
 * infinities survive and the files double as a reference for that format.
 */
final class GoldenStatic {
  private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().serializeNulls().create();

  private GoldenStatic() {}

  static void export(File outDir) throws IOException {
    math(new File(outDir, "math.jsonl"));
    hashes(new File(outDir, "hash.jsonl"));
    doubles(new File(outDir, "doubles.jsonl"));
    json(new File(outDir, "json.jsonl"));
    normalForms(new File(outDir, "nf.jsonl"));
    categories(new File(outDir, "cats.jsonl"));
    GoldenCCGcat.export(new File(outDir, "ccgcat.jsonl"));
    GoldenTrees.export(new File(outDir, "trees.jsonl"));
  }

  /**
   * The normal form filters as truth tables. Binary: one record per form and
   * parent rule type; bit ((((b*T + c)*4 + parentArity)*4 + leftArity)*4 +
   * rightArity) tells whether children built by rule types b and c may be
   * combined. Unary: bit (previous*T + current).
   */
  private static void normalForms(File file) throws IOException {
    Rule_Type[] types = Rule_Type.values();
    java.lang.reflect.Method binary;
    try {
      binary = NF.class.getDeclaredMethod("binaryNF", Rule_Type.class, int.class, Rule_Type.class, int.class,
          Rule_Type.class, int.class);
      binary.setAccessible(true);
    } catch (ReflectiveOperationException e) {
      throw new IllegalStateException(e);
    }
    Normal_Form saved = Configuration.NF;
    try (Writer w = writer(file)) {
      for (Normal_Form form : Normal_Form.values()) {
        Configuration.NF = form;
        StringBuilder unary = new StringBuilder();
        for (Rule_Type previous : types)
          for (Rule_Type current : types)
            unary.append(NF.unaryNF(previous, current) ? '1' : '0');
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("kind", "unary");
        rec.put("form", form.toString());
        rec.put("bits", unary.toString());
        w.write(GSON.toJson(rec));
        w.write('\n');
        for (Rule_Type a : types) {
          StringBuilder bits = new StringBuilder();
          for (Rule_Type b : types)
            for (Rule_Type c : types)
              for (int aa = 0; aa < 4; ++aa)
                for (int ba = 0; ba < 4; ++ba)
                  for (int ca = 0; ca < 4; ++ca) {
                    try {
                      bits.append((Boolean) binary.invoke(null, a, aa, b, ba, c, ca) ? '1' : '0');
                    } catch (ReflectiveOperationException e) {
                      throw new IllegalStateException(e);
                    }
                  }
          rec = new LinkedHashMap<>();
          rec.put("kind", "binary");
          rec.put("form", form.toString());
          rec.put("parent", a.toString());
          rec.put("bits", bits.toString());
          w.write(GSON.toJson(rec));
          w.write('\n');
        }
      }
    } finally {
      Configuration.NF = saved;
    }
  }

  private static final String[] CATEGORY_STRINGS = {
      "N", "S", "NP", "PP", "conj", ",", ".", ":", ";", "LRB", "RRB", "TOP", "M", "QP", "LCP",
      "S/S", "S\\S", "N/N", "N\\N", "S/.S", "N/.N", "S\\.S", "S\\N", "S/N", "(S\\N)/N", "(S/N)\\N",
      "(S\\N)\\(S\\N)", "(S\\N)/(S\\N)", "(S\\N)\\.(S\\N)", "((S\\N)/(S\\N))/N", "(S\\N)/PP", "PP/N",
      "(N\\N)/N", "(N\\.N)/N", "(N/N)\\N", "(N/.N)/.(N/.N)", "(N/N)/(N/N)", "((S\\N)\\(S\\N))/N",
      "((S\\N)/N)/N", "(S/S)/N", "(S/.S)/N", "S/(S\\N)", "S\\(S/N)", "(S\\N)/S", "((S\\N)/S)/N",
      "S[dcl]", "S[dcl]\\NP", "(S[dcl]\\NP)/NP", "(S[b]\\NP)/(S[adj]\\NP)", "NP[nb]/N", "N[num]",
      "(S[dcl]\\NP)/(S[b]\\NP)", "((S\\NP)\\(S\\NP))/NP", "(S\\NP)\\(S\\NP)", "(NP\\NP)/NP", "NP\\NP",
      "S[dcl]/S[dcl]", "(S/S)/NP", "S[conj]", "N[conj]", "(S\\N)[conj]", "S\\N[conj]", "NP[conj]",
      "(S[dcl]\\NP)[conj]", "S[dcl][conj]", "(N/N)[conj]", "(S\\N)/N[conj]", "((S\\N)/N)[conj]",
      "(S[dcl]\\NP~SB)/(S[b]\\NP)", "NP/N", "NP\\N", "(NP/N)/(NP/N)", "(S[to]\\NP)/(S[b]\\NP)",
      "S[em]/S[dcl]", "((S[dcl]\\NP)/PP)/NP", "(S\\NP)/(S\\NP)", "PP/NP", "(NP\\NP)/(S[dcl]\\NP)",
      "X", "S/", "(S", "S)", "", "]", "[conj]", "N[", "S\\", "(S\\N", "S\\N)", "()", "/N", "S//N", "(S)/N",
      "((S\\N))/N", "S/N/N", "S[dcl", "N]", "(N)", "S/.(N)", "conj\\conj", "(S\\N)\\conj", ",\\,"};

  private static String describe(InducedCAT cat) {
    return cat == null ? null : cat + " " + cat.hashCode() + " " + cat.modifier + " " + cat.composition_arity;
  }

  /**
   * Reading and comparing categories. The strings are read in order in a JVM
   * that has parsed no category before, which fixes the ids of the feature
   * atoms and with them the hash codes.
   */
  private static void categories(File file) throws IOException {
    ArrayList<InducedCAT> cats = new ArrayList<>();
    try (Writer w = writer(file)) {
      for (String text : CATEGORY_STRINGS) {
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("kind", "parse");
        rec.put("in", text);
        InducedCAT cat;
        try {
          cat = InducedCAT.valueOf(text);
          rec.put("status", cat == null ? "null" : "ok");
        } catch (RuntimeException e) {
          cat = null;
          rec.put("status", "exception");
        }
        if (cat != null) {
          cats.add(cat);
          rec.put("string", cat.toString());
          rec.put("hash", cat.hashCode());
          rec.put("arity", cat.arity);
          rec.put("modifier", cat.modifier);
          rec.put("hasConj", cat.has_conj);
          rec.put("hasFeat", cat.hasFeat());
          rec.put("feature", cat.CCGbank_feature == null ? null : cat.CCGbank_feature.toString());
          rec.put("atomic", InducedCAT.atomic(cat));
          rec.put("depth", cat.depth());
          rec.put("numberOfArguments", cat.numberOfArguments());
          rec.put("numberOfNomArguments", cat.numberOfNomArguments());
          ArrayList<String> arguments = new ArrayList<>();
          for (int i = 1; i <= cat.numberOfArguments(); ++i)
            arguments.add(cat.Arg(i) + " " + cat.Mod(i));
          rec.put("arguments", arguments);
        }
        w.write(GSON.toJson(rec));
        w.write('\n');
      }
      for (String text : CATEGORY_STRINGS) {
        if (text.isEmpty())
          continue;
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("kind", "text");
        rec.put("in", text);
        rec.put("simplify", CCGCategoryUtilities.simplifyCCG(text));
        rec.put("dropArgNoFeats", CCGCategoryUtilities.dropArgNoFeats(text));
        rec.put("noFeats", CCGCategoryUtilities.noFeats(text));
        rec.put("cleanSemantics", CCGCategoryUtilities.cleanSemanticsFromCategory(text));
        w.write(GSON.toJson(rec));
        w.write('\n');
      }
      Action[] actions = {Action.B2, Action.Supervised};
      for (InducedCAT left : cats) {
        StringBuilder equal = new StringBuilder(), noConj = new StringBuilder(), soft = new StringBuilder(),
            softNP = new StringBuilder(), softNoConj = new StringBuilder();
        ArrayList<Object> compositions = new ArrayList<>();
        for (InducedCAT right : cats) {
          equal.append(left.equals(right) ? '1' : '0');
          noConj.append(left.equalsWithoutConj(right) ? '1' : '0');
          soft.append(CCGCategoryUtilities.softEquality(left, right) ? '1' : '0');
          softNP.append(CCGCategoryUtilities.softNPEquality(left, right) ? '1' : '0');
          softNoConj.append(CCGCategoryUtilities.softEqualityNoConj(left, right) ? '1' : '0');
          for (Action action : actions) {
            InducedCAT fw = InducedCAT.GenComp(left, right, Rule_Type.FW_COMPOSE, 1, 100, action);
            InducedCAT bw = InducedCAT.GenComp(left, right, Rule_Type.BW_COMPOSE, 1, 100, action);
            if (fw != null || bw != null) {
              Map<String, Object> res = new LinkedHashMap<>();
              res.put("right", right.toString());
              res.put("action", action.toString());
              res.put("fw", describe(fw));
              res.put("bw", describe(bw));
              compositions.add(res);
            }
          }
        }
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("kind", "pairs");
        rec.put("left", left.toString());
        rec.put("equal", equal.toString());
        rec.put("equalWithoutConj", noConj.toString());
        rec.put("soft", soft.toString());
        rec.put("softNP", softNP.toString());
        rec.put("softNoConj", softNoConj.toString());
        rec.put("compositions", compositions);
        w.write(GSON.toJson(rec));
        w.write('\n');
      }
    }
  }

  private static Writer writer(File file) throws IOException {
    return Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8);
  }

  private static String call(Supplier<Double> function) {
    try {
      return Double.toString(function.get());
    } catch (Log.MathException e) {
      return "MathException";
    }
  }

  private static void record(Writer w, String fn, String out, double... args) throws IOException {
    Map<String, Object> rec = new LinkedHashMap<>();
    rec.put("fn", fn);
    ArrayList<String> argStrings = new ArrayList<>();
    for (double arg : args)
      argStrings.add(Double.toString(arg));
    rec.put("args", argStrings);
    rec.put("out", out);
    w.write(GSON.toJson(rec));
    w.write('\n');
  }

  private static void math(File file) throws IOException {
    double[] grid = new double[] {
        Log.ZERO, -1e300, -800.0, -745.2, -100.0, -41.0, -40.0, -39.999, -25.0, -20.0, -15.0, -3.5, -1.0,
        -0.6931471805599453, -1e-3, -1e-9, -1e-12, -1e-13, 0.0, 1e-13, 1e-9, 0.5, 1.0, 2.0, 10.0, 39.0, 41.0,
        700.0, Double.NaN};
    Random random = new Random(20261208L);
    try (Writer w = writer(file)) {
      for (double a : grid) {
        for (double b : grid) {
          record(w, "add", call(() -> Log.add(a, b)), a, b);
          record(w, "div", call(() -> Log.div(a, b)), a, b);
          record(w, "mul", call(() -> Log.mul(a, b)), a, b);
          record(w, "subtract", call(() -> Log.subtract(a, b)), a, b);
          record(w, "equal", Boolean.toString(Log.equal(a, b)), a, b);
        }
        record(w, "one", Boolean.toString(Log.One(a)), a);
        record(w, "digamma", call(() -> Sample.digamma(a)), a);
      }
      for (int i = 0; i < 400; ++i) {
        double a = -50 * random.nextDouble(), b = -50 * random.nextDouble();
        record(w, "add", call(() -> Log.add(a, b)), a, b);
        record(w, "subtract", call(() -> Log.subtract(Math.max(a, b), Math.min(a, b))), Math.max(a, b), Math.min(a, b));
        record(w, "equal", Boolean.toString(Log.equal(a, a * (1 + 2e-8 * random.nextDouble()))), a, a);
        double x = 12 * random.nextDouble() - 9;
        record(w, "digamma", call(() -> Sample.digamma(x)), x);
      }
      for (int n = 0; n <= 6; ++n) {
        double[] values = new double[n];
        for (int i = 0; i < n; ++i)
          values[i] = i == 3 ? Log.ZERO : -30 * random.nextDouble();
        record(w, "sum", call(() -> Log.sum(values)), values);
        LogDouble accumulator = new LogDouble();
        DoubleArray array = new DoubleArray();
        for (double value : values) {
          accumulator.add(value);
          array.add(value);
        }
        record(w, "logDouble", call(accumulator::value), values);
        record(w, "prod", call(array::prod), values);
      }
      record(w, "sum", call(() -> Log.sum(new double[] {Log.ZERO, Log.ZERO})), Log.ZERO, Log.ZERO);
      record(w, "sum", call(() -> Log.sum(new double[] {Math.log(0.25), Math.log(0.75)})), Math.log(0.25), Math.log(0.75));
    }
  }

  private static void hashes(File file) throws IOException {
    ArrayList<String> strings = new ArrayList<>();
    List<String> vocab = TextFile.Read("src/test/java/CCGInduction/utils/vocab.txt.gz");
    for (int i = 0; i < vocab.size(); i += Math.max(1, vocab.size() / 500))
      strings.add(vocab.get(i).trim().toLowerCase());
    strings.add("");
    strings.add("UNK:NN");
    strings.add("X-YEAR-X");
    strings.add("café");
    strings.add("«»“”");
    strings.add("中文");
    strings.add("😀");
    try (Writer w = writer(file)) {
      for (String string : strings) {
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("s", string);
        rec.put("h", Long.toString(Hash.hash(string)));
        w.write(GSON.toJson(rec));
        w.write('\n');
      }
    }
  }

  private static void doubles(File file) throws IOException {
    ArrayList<Double> values = new ArrayList<>();
    for (double d : new double[] {0.0, -0.0, 1.0, -1.0, 0.1, 0.001, 9.999e-4, 1e-3, 1e7, 9999999.0, 1.0E7 + 1,
        123456.789, 1.0204405243692E13, 2500.0, -20.0, 0.9, 1e-5, 5e-324, Double.MIN_NORMAL, Double.MAX_VALUE,
        Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 100.0, 1e21, 1e22, 1e23, 0.3, 2.0 / 3,
        4.35, 1.0E-4, 12345678.0, 0.00123, 1234567.0, 1.5E300})
      values.add(d);
    Random random = new Random(8122026L);
    for (int i = 0; i < 1500; ++i)
      values.add(Double.longBitsToDouble(random.nextLong()));
    for (int i = 0; i < 1500; ++i)
      values.add((random.nextDouble() - 0.5) * Math.pow(10, random.nextInt(24) - 12));
    for (int i = 0; i < 500; ++i)
      values.add(Math.rint(random.nextDouble() * 1e6) / Math.pow(10, random.nextInt(9)));
    try (Writer w = writer(file)) {
      for (double value : values) {
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("bits", Long.toHexString(Double.doubleToRawLongBits(value)));
        rec.put("s", Double.toString(value));
        w.write(GSON.toJson(rec));
        w.write('\n');
      }
    }
  }

  private static void json(File file) throws IOException {
    try (Writer w = writer(file)) {
      for (String line : TextFile.Read("src/main/resources/english.JSON.example")) {
        if (line.trim().isEmpty())
          continue;
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("kind", "roundtrip");
        rec.put("in", line);
        rec.put("out", JSONFormat.deSerialize(line).toString());
        w.write(GSON.toJson(rec));
        w.write('\n');
      }
      for (JSONFormat sentence : JSONFormat.readCoNLL("src/main/resources/english.example", true)) {
        Map<String, Object> rec = new LinkedHashMap<>();
        rec.put("kind", "conll");
        rec.put("lengthNoPunct", sentence.length_noP());
        rec.put("out", sentence.toString());
        w.write(GSON.toJson(rec));
        w.write('\n');
      }
    }
  }
}
