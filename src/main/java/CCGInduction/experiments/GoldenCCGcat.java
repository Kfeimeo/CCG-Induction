package CCGInduction.experiments;

import CCGInduction.Configuration;
import CCGInduction.ccg.CCGcat;
import CCGInduction.ccg.CoNLLDependency;
import CCGInduction.ccg.DepList;
import CCGInduction.ccg.HeadWordList;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;

import java.io.File;
import java.io.IOException;
import java.io.Writer;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Reference data for {@link CCGcat}, the feature structures that turn a
 * derivation into dependencies. Each record is one step of a scripted or
 * random derivation: the operation, its arguments, and a complete dump of the
 * result and of the arguments as the operation left them (the operations
 * modify their arguments).
 *
 * A dump shows every field of every reachable object. Objects are numbered in
 * the order they are met ("o"), and an object met again is printed as its
 * number only, so that shared structure is part of the reference. Category
 * ids and head ids are renumbered per record in order of appearance, since
 * only their equality matters.
 */
final class GoldenCCGcat {
  private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().serializeNulls().create();
  private static final Pattern HEAD_INDEX = Pattern.compile("_(-?\\d+)");

  private GoldenCCGcat() {}

  static void export(File file) throws IOException {
    try (Writer w = Files.newBufferedWriter(file.toPath(), StandardCharsets.UTF_8)) {
      CoNLLDependency before = Configuration.CONLL_DEPENDENCIES;
      try {
        lexicalCategories(new Env(w, "lexical"));
        testsuite(new Env(w, "testsuite"));
        relativePronouns(new Env(w, "relpron"));
        inducedCategories(new Env(w, "induced"));
        for (CoNLLDependency style : CoNLLDependency.values()) {
          coordination(new Env(w, "coordination." + style).dependencies("CoNLL", style));
        }
        coordination(new Env(w, "coordination.CCG"));
        random(w);
      } finally {
        Configuration.CONLL_DEPENDENCIES = before;
      }
    }
  }

  // ------------------------------------------------------------ scenarios

  private static final String[] LEXICAL = {
      "N", "S", "NP", "conj", "PP", ",", "N[num]", "S[dcl]", "N/N", "N\\N", "S/S", "S\\S", "NP/N", "NP[nb]/N",
      "S\\N", "S/N", "S\\NP", "S[dcl]\\NP", "S[ng]\\NP", "S[adj]\\NP", "(S\\N)/N", "(S/N)/N", "(S\\N)\\N",
      "((S\\N)/N)/N", "(S[dcl]\\NP)/NP", "((S[dcl]\\NP)/NP)/NP", "(S\\N)/(S\\N)", "(S\\N)\\(S\\N)", "(S/N)/(S/N)",
      "(S\\N)/(S/N)", "(S/N)\\(S\\N)", "(S[dcl]\\NP)/(S[ng]\\NP)", "(S[dcl]\\NP)/(S[b]\\NP)", "(S\\NP)\\(S\\NP)",
      "(S\\NP)/(S\\NP)", "(N/N)/(N/N)", "(N\\N)\\(N\\N)", "(N/N)\\(N/N)", "((S\\NP)\\(S\\NP))/((S\\NP)\\(S\\NP))",
      "(S[adj]\\NP)/(S[adj]\\NP)", "(N\\N)/(S\\N)", "(N\\N)/(S/N)", "(N/N)\\(S\\N)", "(N/N)/(S/N)",
      "(NP\\NP)/(S\\NP)", "(NP\\NP)/(S/NP)", "(NP\\NP)/(S[dcl]\\NP)", "(NP\\NP)/(S[dcl]/NP)", "(NP\\NP)/NP",
      "(N\\N)/N", "((S\\NP)\\(S\\NP))/NP", "((S\\NP)\\(S\\NP))/(S[ng]\\NP)", "((S\\N)\\(S\\N))/N", "(S/S)/N",
      "(S\\S)/S", "(S/S)/(S/S)", "S/(S\\NP)", "S\\(S/NP)", "(S\\NP)\\((S\\NP)/NP)", "N[conj]", "(S\\N)/N[conj]",
      "S\\NP/NP", "S/N/N", "S\\N\\N", "(S\\N)/(N/N)", "((N/N)/(N/N))/((N/N)/(N/N))", "(S[to]\\NP)/(S[b]\\NP)",
      "((S\\N)/(S\\N))/N", "(conj\\conj)/conj", "(N/N)\\N", "(S\\S)\\(S\\S)", "(PP/N)", "((S\\N)/PP)/N"};

  private static void lexicalCategories(Env e) throws IOException {
    for (String cat : LEXICAL) {
      e.lex("x", "word", cat);
    }
  }

  /** The script of CCGcatTest.testsuite. */
  private static void testsuite(Env e) throws IOException {
    e.lex("a", "eat", "S/N");
    e.lex("b", "very", "(N/N)/(N/N)");
    e.op("c", "compose", "a", "b");
    e.lex("d", "spicy", "N/N");
    e.lex("e", "food", "N");
    e.op("f", "apply", "c", "d");
    e.op("g", "apply", "f", "e");
    e.lex("conj", "but", "conj");
    e.lex("a2", "cook", "S/N");
    e.lex("b2", "rather", "(N/N)/(N/N)");
    e.op("c2", "compose", "a2", "b2");
    e.op("CCright", "conjunction", "c2", "conj");
    e.op("out", "coordinate", "c", "CCright");
    e.op("x", "apply", "out", "d");
    e.op("y", "apply", "x", "e");

    e.lex("likes", "likes", "(S[dcl]\\NP)/(S[ng]\\NP)");
    e.lex("sleeps", "sleeps", "S[dcl]\\NP");
    e.lex("sleeping", "sleeping", "S[ng]\\NP");
    e.lex("dreaming", "dreaming", "S[ng]\\NP");
    e.lex("gives", "gives", "((S[dcl]\\NP)/NP)/NP");
    e.lex("writes", "writes", "(S[dcl]\\NP)/NP");
    e.lex("reading", "reading", "(S[ng]\\NP)/NP");
    e.lex("reads", "reads", "(S[dcl]\\NP)/NP");
    e.lex("john", "John", "NP");
    e.op("john2", "typeRaise", "john", "S", "FW");
    e.lex("mary", "Mary", "NP");
    e.op("mary2", "typeRaise", "mary", "(S\\NP)/NP", "BW");
    e.op("mary3", "typeRaise", "mary", "S", "FW");
    e.lex("sue", "Sue", "NP");
    e.op("sue2", "typeRaise", "sue", "(S\\NP)/NP", "BW");
    e.lex("flowers", "flowers", "NP");
    e.op("flowers2", "typeRaise", "flowers", "S\\NP", "BW");
    e.lex("books", "books", "NP");
    e.op("books2", "typeRaise", "books", "S\\NP", "BW");
    e.lex("well", "well", "(S\\NP)\\(S\\NP)");
    e.lex("very1", "very", "(N/N)/(N/N)");
    e.lex("very", "very", "((S\\NP)\\(S\\NP))/((S\\NP)\\(S\\NP))");
    e.lex("fast", "fast", "(S\\NP)\\(S\\NP)");
    e.lex("happily", "happily", "(S\\NP)\\(S\\NP)");
    e.lex("on", "on", "(NP\\NP)/NP");
    e.lex("without", "without", "((S\\NP)\\(S\\NP))/(S[ng]\\NP)");
    e.lex("and", "and", "conj");

    e.op("andMary", "conjunction", "mary", "and");
    e.op("johnmary", "coordinate", "andMary", "john");
    e.op("johnsleeps", "apply", "sleeps", "john");
    e.op("john2sleeps", "apply", "john2", "sleeps");
    e.op("onflowers", "apply", "on", "flowers");
    e.op("booksOnFlowers", "apply", "onflowers", "books");
    e.op("readsBooksOnFlowers", "apply", "reads", "booksOnFlowers");
    e.op("sleepsWell", "apply", "well", "sleeps");
    e.op("johnsleepsWell", "apply", "sleepsWell", "john");
    e.op("veryWell", "apply", "very", "well");
    e.op("sleepsVeryWell", "apply", "veryWell", "sleeps");
    e.op("johnsleepsVeryWell", "apply", "sleepsVeryWell", "john");
    e.op("readsVeryWell", "compose", "veryWell", "reads");
    e.op("maryflowers", "compose", "flowers2", "mary2");
    e.op("givesmaryflowers", "apply", "maryflowers", "gives");
    e.op("john2givesmaryflowers", "apply", "john2", "givesmaryflowers");
    e.lex("with", "with", "((S\\NP)\\(S\\NP))/NP");
    e.op("withJohn", "apply", "with", "john");
    e.op("readingwithJohn", "compose", "withJohn", "reading");
    e.op("writesAndreads", "coordinate", "writes", "reads");
    e.op("writesAndreadsbooks", "apply", "writesAndreads", "books");
    e.op("johnwritesandreads", "compose", "john2", "writesAndreads");
    e.op("johnwritesandreadsbooks", "apply", "johnwritesandreads", "books");
    e.op("suebooks", "compose", "books2", "sue2");
    e.op("suebooksandmaryflowers", "coordinate", "suebooks", "maryflowers");
    e.op("givessuebooksandmaryflowers", "apply", "suebooksandmaryflowers", "gives");
    e.op("wellandFast", "coordinate", "well", "fast");
    e.op("writeswellandFast", "compose", "wellandFast", "writes");
    e.op("johnmary2", "coordinate", "john", "mary");
    e.op("johnmarywritesandreadsbooks", "apply", "writesAndreadsbooks", "johnmary");
    e.op("withoutdreaming", "apply", "without", "dreaming");
    e.op("sleepsWithoutDreaming", "apply", "withoutdreaming", "sleeps");
    e.op("marySleepsWithoutDreaming", "apply", "sleepsWithoutDreaming", "mary");
    e.op("withoutreading", "compose", "without", "reading");
    e.op("writeswithoutreading", "substitute", "withoutreading", "writes");
    e.op("writeswithoutreadingbooks", "apply", "writeswithoutreading", "books");
    e.op("marywriteswithoutreadingbooks", "apply", "writeswithoutreadingbooks", "mary");

    e.lex("which", "which", "(NP\\NP)/(S/NP)");
    e.op("johnwrites", "compose", "john2", "writes");
    e.op("whichjohnwrites", "apply", "which", "johnwrites");
    e.op("whichJohnWritesAndReads", "apply", "which", "johnwritesandreads");
    e.op("booksWhichJohnWritesAndReads", "apply", "whichJohnWritesAndReads", "books");
    e.op("readsbooksWhichJohnWritesAndReads", "apply", "reads", "booksWhichJohnWritesAndReads");
    e.op("likesreading", "compose", "likes", "reading");
    e.op("marylikesreading", "compose", "mary3", "likesreading");
    e.op("whichmarylikesreading", "apply", "which", "marylikesreading");
    e.op("bookswhichmarylikesreading", "apply", "whichmarylikesreading", "books");
    e.op("writesbookswhichmarylikesreading", "apply", "writes", "bookswhichmarylikesreading");
    e.op("wellfast", "compose", "well", "fast");
    e.op("wellfasthappily", "compose", "wellfast", "happily");
    e.op("writeswellfast", "compose", "wellfast", "writes");
    e.op("writeswellfasthappily", "compose", "wellfasthappily", "writes");
    e.op("sleepingwellfasthappily", "apply", "wellfasthappily", "sleeping");
    e.op("likessleepingwellfasthappily", "apply", "likes", "sleepingwellfasthappily");
    e.op("johnlikessleeping2", "apply", "likessleepingwellfasthappily", "john");
    e.op("likessleeping", "apply", "likes", "sleeping");
    e.op("johnlikessleeping", "apply", "likessleeping", "john");

    e.lex("veryN", "very", "(N/N)/(N/N)");
    e.lex("big", "BIG", "N/N");
    e.lex("red", "red", "N/N");
    e.lex("book", "book", "N");
    e.op("bigred", "compose", "big", "red");
    e.op("verybigred", "apply", "veryN", "bigred");
    e.op("verybigredbook", "apply", "verybigred", "book");
    e.op("wellfastB", "compose", "well", "fast");
    e.op("verywellfast", "apply", "very", "wellfastB");
    e.op("sleepverywellfast", "apply", "verywellfast", "sleeps");
  }

  /** The script of CCGcatTest.testsuiteRelPronCCGbank. */
  private static void relativePronouns(Env e) throws IOException {
    e.lex("sleeps", "sleeps", "S\\N");
    e.lex("writes", "writes", "(S\\N)/N");
    e.lex("likes", "likes", "(S\\N)/(S\\N)");
    e.lex("reading", "reading", "(S\\N)/N");
    e.lex("reads", "reads", "(S\\N)/N");
    e.lex("john", "John", "N");
    e.op("john2", "typeRaise", "john", "S", "FW");
    e.lex("mary", "Mary", "N");
    e.op("mary3", "typeRaise", "mary", "S", "FW");
    e.lex("books", "books", "N");
    e.op("johnsleeps", "apply", "sleeps", "john");
    e.op("john2sleeps", "apply", "john2", "sleeps");
    e.lex("which", "which", "(N\\N)/(S/N)");
    e.op("johnwrites", "compose", "john2", "writes");
    e.op("whichjohnwrites", "apply", "which", "johnwrites");
    e.op("booksWhichJohnWrites", "apply", "whichjohnwrites", "books");
    e.op("readsbooksWhichJohnWrites", "apply", "reads", "booksWhichJohnWrites");
    e.op("likesreading", "compose", "likes", "reading");
    e.op("marylikesreading", "compose", "mary3", "likesreading");
    e.op("whichmarylikesreading", "apply", "which", "marylikesreading");
    e.op("bookswhichmarylikesreading", "apply", "whichmarylikesreading", "books");
    e.op("writesbookswhichmarylikesreading", "apply", "writes", "bookswhichmarylikesreading");
  }

  /** The script of CCGcatTest.testsuiteInducedCats, and the unary rules of the parser. */
  private static void inducedCategories(Env e) throws IOException {
    e.lex("sleepsCCGbank", "sleepsWSJ", "S\\N");
    e.lex("whoCCGbank", "whoWSJ", "(N\\N)/(S\\N)");
    e.op("whosleepsCCGbank", "apply", "whoCCGbank", "sleepsCCGbank");
    e.lex("johnCCGbank", "JohnWSJ", "N");
    e.op("johnwhosleepsCCGbank", "apply", "whosleepsCCGbank", "johnCCGbank");
    e.lex("john", "John", "N");
    e.lex("sleeps", "sleeps", "S\\N");
    e.lex("who1sbj", "who1sbj", "(N\\N)/(S\\N)");
    e.op("whosleeps1", "apply", "who1sbj", "sleeps");
    e.op("johnwhosleeps1", "apply", "whosleeps1", "john");

    e.lex("aux", "will", "(S\\N)/(S\\N)");
    e.op("willsleep", "apply", "aux", "sleeps");
    e.op("johnwillsleep", "apply", "willsleep", "john");
    e.op("raised", "typeRaiseTo", "john", "S/(S\\N)");
    e.op("raisedBack", "typeRaiseTo", "john", "S\\(S/N)");
    e.op("topic", "typeRaiseTo", "john", "S/(S/NP)");
    e.op("notRaised", "typeRaiseTo", "john", "S/S");
    e.op("notRaised2", "typeRaiseTo", "john", "(S/N)\\(N/N)");
    e.op("raisedSleeps", "apply", "raised", "sleeps");
    e.op("changed", "typeChange", "sleeps", "N\\N");
    e.op("setHeads", "setHeads", "changed", "sleeps");
    e.op("johnChanged", "apply", "changed", "john");
    e.op("top", "typeChange", "johnwillsleep", "TOP");
    e.lex("comma", ",", ",");
    e.op("punct", "punctuation", "johnwillsleep", "comma");
    e.lex("toSleep", "sleep", "S[to]\\NP");
    e.op("np", "typeChange", "toSleep", "NP\\NP");
    e.lex("running", "running", "S[ng]\\NP");
    e.op("adverbial", "typeChange", "running", "(S\\NP)\\(S\\NP)");
    e.lex("declarative", "runs", "S[dcl]\\NP");
    e.op("notShared", "typeChange", "declarative", "NP\\NP");
    e.lex("object", "saw", "S[dcl]/NP");
    e.op("reduced", "typeChange", "object", "NP\\NP");
    e.lex("noun", "dogs", "N");
    e.op("bare", "typeChange", "noun", "NP");
  }

  private static void coordination(Env e) throws IOException {
    e.lex("john", "John", "N");
    e.lex("and", "and", "conj");
    e.lex("mary", "Mary", "N");
    e.lex("or", "or", "conj");
    e.lex("sue", "Sue", "N");
    e.lex("eat", "eat", "(S\\N)/N");
    e.lex("drink", "drink", "(S\\N)/N");
    e.lex("soup", "soup", "N");
    e.lex("red", "red", "N/N");
    e.lex("green", "green", "N/N");
    e.lex("quickly", "quickly", "(S\\N)\\(S\\N)");
    e.lex("quietly", "quietly", "(S\\N)\\(S\\N)");
    e.lex("sleep", "sleep", "S\\N");
    // John and Mary or Sue
    e.op("andMary", "conjunction", "mary", "and");
    e.op("johnAndMary", "coordinate", "john", "andMary");
    e.op("orSue", "conjunction", "sue", "or");
    e.op("three", "coordinate", "johnAndMary", "orSue");
    // the conjunct as it enters the chart: X[conj] is rewritten to X
    e.op("andMaryX", "typeChange", "andMary", "N");
    e.op("setHeads", "setHeads", "andMaryX", "andMary");
    e.op("setConjHeads", "setConjHeads", "andMaryX", "andMary");
    e.op("johnAndMaryX", "coordinate", "john", "andMaryX");
    // eat and drink soup
    e.op("andDrink", "conjunction", "drink", "and");
    e.op("eatAndDrink", "coordinate", "eat", "andDrink");
    e.op("eatAndDrinkSoup", "apply", "eatAndDrink", "soup");
    e.op("sentence", "apply", "eatAndDrinkSoup", "three");
    // red and green soup
    e.op("andGreen", "conjunction", "green", "and");
    e.op("redAndGreen", "coordinate", "red", "andGreen");
    e.op("redAndGreenSoup", "apply", "redAndGreen", "soup");
    // sleep quickly and quietly
    e.op("andQuietly", "conjunction", "quietly", "and");
    e.op("quicklyAndQuietly", "coordinate", "quickly", "andQuietly");
    e.op("sleepQuicklyAndQuietly", "apply", "quicklyAndQuietly", "sleep");
    e.op("all", "apply", "sleepQuicklyAndQuietly", "johnAndMary");
    // mismatched conjuncts
    e.op("mismatch", "coordinate", "john", "andDrink");
    e.op("substitution", "substitute", "eat", "drink");
  }

  private static final String[] POOL = {
      "N", "N", "N", "S", "NP", "N/N", "N/N", "N\\N", "S\\N", "S\\N", "S/N", "(S\\N)/N", "(S\\N)/N", "(S/N)/N",
      "((S\\N)/N)/N", "(S\\N)/(S\\N)", "(S\\N)\\(S\\N)", "(S\\N)\\(S\\N)", "(N/N)/(N/N)", "(N\\N)/(S\\N)",
      "(N\\N)/(S/N)", "(N\\N)/N", "((S\\N)\\(S\\N))/N", "S/S", "S\\S", "(S/S)/N", "(S\\N)/S", "(S\\N)/(S/N)",
      "NP[nb]/N", "S[dcl]\\NP", "(S[dcl]\\NP)/NP", "(S[dcl]\\NP)/(S[ng]\\NP)", "S[ng]\\NP", "(S[ng]\\NP)/NP",
      "(S\\NP)\\(S\\NP)", "((S\\NP)\\(S\\NP))/NP", "((S\\NP)\\(S\\NP))/(S[ng]\\NP)", "(NP\\NP)/(S[dcl]/NP)",
      "(NP\\NP)/(S[dcl]\\NP)", "(NP\\NP)/NP", "(S[adj]\\NP)/(S[adj]\\NP)", "S[adj]\\NP"};
  private static final String[] RAISED = {
      "S/(S\\N)", "S\\(S/N)", "S/(S\\NP)", "S\\(S/NP)", "(S\\N)\\((S\\N)/N)", "(S\\NP)\\((S\\NP)/NP)", "S/(S/NP)",
      "(S\\N)/((S\\N)\\N)", "S/S"};
  private static final String[] CHANGED = {
      "N", "NP", "S", "N\\N", "N/N", "NP\\NP", "S/S", "S\\N", "(S\\N)\\(S\\N)", "(S\\NP)\\(S\\NP)", "TOP",
      "(N\\N)/N", "S[dcl]\\NP"};

  /** Random derivation steps: most do not combine, the others exercise combinations no script covers. */
  private static void random(Writer w) throws IOException {
    Random random = new Random(20240607L);
    CoNLLDependency[] styles = CoNLLDependency.values();
    for (int episode = 0; episode < 160; episode++) {
      Env e = new Env(w, "random." + episode);
      if (episode % 2 == 1) {
        e.dependencies("CoNLL", styles[(episode / 2) % styles.length]);
      }
      ArrayList<String> names = new ArrayList<>();
      for (int i = 0; i < 7; i++) {
        String name = "w" + i;
        e.lex(name, name, POOL[random.nextInt(POOL.length)]);
        names.add(name);
      }
      e.lex("and", "and", "conj");
      for (int step = 0; step < 40; step++) {
        String name = "v" + step;
        String first = names.get(random.nextInt(names.size()));
        String second = names.get(random.nextInt(names.size()));
        boolean made;
        int choice = random.nextInt(20);
        if (choice < 7) {
          made = e.op(name, "apply", first, second);
        } else if (choice < 12) {
          made = e.op(name, "compose", first, second);
        } else if (choice < 14) {
          made = e.op(name, "coordinate", first, second);
        } else if (choice < 15) {
          if (e.values.get(first).heads() == null) {
            continue;  // the Java code stops the process on this one
          }
          made = e.op(name, "conjunction", first, "and");
        } else if (choice < 16) {
          made = e.op(name, "substitute", first, second);
        } else if (choice < 18) {
          made = e.op(name, "typeRaiseTo", first, RAISED[random.nextInt(RAISED.length)]);
        } else if (choice < 19) {
          made = e.op(name, "typeChange", first, CHANGED[random.nextInt(CHANGED.length)]);
        } else {
          made = e.op(name, "punctuation", first, second);
        }
        if (made) {
          names.add(name);
        }
      }
    }
  }

  // ---------------------------------------------------------- interpreter

  private static final class Env {
    final Writer w;
    final String scenario;
    final Map<String, CCGcat> values = new HashMap<>();
    CCGcat.DepType depType = CCGcat.DepType.CCG;
    CoNLLDependency style = CoNLLDependency.None;
    int index = 0;

    Env(Writer w, String scenario) {
      this.w = w;
      this.scenario = scenario;
    }

    Env dependencies(String type, CoNLLDependency conll) {
      depType = CCGcat.DepType.valueOf(type);
      style = conll;
      return this;
    }

    void lex(String name, String word, String cat) throws IOException {
      Map<String, Object> rec = header(name, "lex", word, cat, Integer.toString(index));
      CCGcat made;
      try {
        made = CCGcat.lexCat(word, cat, index++);
      } catch (RuntimeException ex) {
        rec.put("status", "exception");
        rec.put("exception", ex.getClass().getSimpleName());
        rec.put("result", null);
        rec.put("indexed", null);
        rec.put("inputs", new ArrayList<>());
        write(rec);
        return;
      }
      values.put(name, made);
      rec.put("status", "ok");
      Dumper dumper = new Dumper();
      rec.put("result", dumper.cat(made));
      rec.put("indexed", dumper.indexed(made));
      rec.put("inputs", new ArrayList<>());
      write(rec);
    }

    /** Runs one operation; true if it made a category. */
    boolean op(String name, String op, String... args) throws IOException {
      Map<String, Object> rec = header(name, op, args);
      Configuration.CONLL_DEPENDENCIES = style;
      CCGcat first = values.get(args[0]);
      CCGcat second = args.length > 1 ? values.get(args[1]) : null;
      CCGcat made = null;
      String status;
      try {
        switch (op) {
          case "apply":
            made = CCGcat.apply(first, second);
            break;
          case "compose":
            made = CCGcat.compose(first, second);
            break;
          case "coordinate":
            made = CCGcat.coordinate(first, second, depType);
            break;
          case "conjunction":
            made = CCGcat.conjunction(first, second, depType);
            break;
          case "substitute":
            made = CCGcat.substitute(first, second, depType);
            break;
          case "punctuation":
            made = CCGcat.punctuation(first, second);
            break;
          case "typeRaiseTo":
            made = CCGcat.typeRaiseTo(first, args[1]);
            break;
          case "typeChange":
            made = CCGcat.typeChangingRule(first, args[1]);
            break;
          case "typeRaise":
            made = typeRaise(first, args[1], args[2].equals("FW") ? 0 : 1);
            break;
          case "setHeads":
            first.setHeads(second.heads());
            break;
          case "setConjHeads":
            first.setConjHeads(second.conjHeads());
            break;
          default:
            throw new IllegalArgumentException(op);
        }
        status = made != null || op.startsWith("set") ? "ok" : "null";
      } catch (RuntimeException ex) {
        status = "exception";
        rec.put("exception", ex.getClass().getSimpleName());
        made = null;
      }
      rec.put("status", status);
      Dumper dumper = new Dumper();
      rec.put("result", made == null ? null : dumper.cat(made));
      rec.put("indexed", made == null ? null : dumper.indexed(made));
      ArrayList<Object> inputs = new ArrayList<>();
      if (!status.equals("null")) {
        inputs.add(dumper.cat(first));
        if (second != null) {
          inputs.add(dumper.cat(second));
        }
      }
      rec.put("inputs", inputs);
      write(rec);
      if (made != null) {
        values.put(name, made);
      }
      return made != null;
    }

    private Map<String, Object> header(String name, String op, String... args) {
      Map<String, Object> rec = new LinkedHashMap<>();
      rec.put("scenario", scenario);
      rec.put("name", name);
      rec.put("op", op);
      rec.put("args", args);
      rec.put("depType", depType.toString());
      rec.put("conll", style.toString());
      return rec;
    }

    private void write(Map<String, Object> rec) throws IOException {
      w.write(GSON.toJson(rec));
      w.write('\n');
    }
  }

  private static CCGcat typeRaise(CCGcat cat, String target, int direction) {
    try {
      Method method = CCGcat.class.getDeclaredMethod("typeRaise", String.class, int.class);
      method.setAccessible(true);
      return (CCGcat) method.invoke(cat, target, direction);
    } catch (java.lang.reflect.InvocationTargetException e) {
      if (e.getCause() instanceof RuntimeException) {
        throw (RuntimeException) e.getCause();
      }
      throw new IllegalStateException(e);
    } catch (ReflectiveOperationException e) {
      throw new IllegalStateException(e);
    }
  }

  // --------------------------------------------------------------- dumps

  private static final class Dumper {
    private final IdentityHashMap<Object, Integer> objects = new IdentityHashMap<>();
    private final Map<Integer, Integer> ids = new HashMap<>();
    private final Map<Integer, Integer> headIds = new HashMap<>();

    private static Object get(Object target, String field) {
      try {
        Field f = target.getClass().getDeclaredField(field);
        f.setAccessible(true);
        return f.get(target);
      } catch (ReflectiveOperationException e) {
        throw new IllegalStateException(e);
      }
    }

    private static int renumber(Map<Integer, Integer> map, int value) {
      Integer known = map.get(value);
      if (known == null) {
        known = map.size();
        map.put(value, known);
      }
      return known;
    }

    /** The object's number if it was met before, otherwise null after numbering it. */
    private Map<String, Object> seen(Object object) {
      Integer known = objects.get(object);
      Map<String, Object> rec = new LinkedHashMap<>();
      if (known != null) {
        rec.put("o", known);
        return rec;
      }
      objects.put(object, objects.size());
      return null;
    }

    Object cat(CCGcat cat) {
      if (cat == null) {
        return null;
      }
      Map<String, Object> rec = seen(cat);
      if (rec != null) {
        return rec;
      }
      rec = new LinkedHashMap<>();
      rec.put("o", objects.get(cat));
      rec.put("id", renumber(ids, (Integer) get(cat, "id")));
      rec.put("head", renumber(headIds, (Integer) get(cat, "headId")));
      rec.put("cat", get(cat, "catString"));
      rec.put("dir", get(cat, "argDir"));
      rec.put("extracted", get(cat, "extracted"));
      rec.put("bounded", get(cat, "bounded"));
      rec.put("heads", heads((HeadWordList) get(cat, "heads")));
      rec.put("conjHeads", heads((HeadWordList) get(cat, "conjHeads")));
      rec.put("deps", deps((DepList) get(cat, "dependencies")));
      rec.put("filled", deps((DepList) get(cat, "filledDependencies")));
      rec.put("arg", cat((CCGcat) get(cat, "argument")));
      rec.put("res", cat((CCGcat) get(cat, "result")));
      return rec;
    }

    /** catStringIndexed with the head ids renumbered like the dump. */
    String indexed(CCGcat cat) {
      Matcher matcher = HEAD_INDEX.matcher(cat.catStringIndexed());
      StringBuffer out = new StringBuffer();
      while (matcher.find()) {
        matcher.appendReplacement(out, "_" + renumber(headIds, Integer.parseInt(matcher.group(1))));
      }
      matcher.appendTail(out);
      return out.toString();
    }

    private Object heads(HeadWordList list) {
      if (list == null) {
        return null;
      }
      List<Object> out = new ArrayList<>();
      for (HeadWordList node = list; node != null; node = (HeadWordList) get(node, "next")) {
        Map<String, Object> rec = seen(node);
        if (rec != null) {
          out.add(rec);  // the rest of the list is shared with one printed earlier
          break;
        }
        rec = new LinkedHashMap<>();
        rec.put("o", objects.get(node));
        rec.put("word", get(node, "headWord"));
        rec.put("cat", get(node, "lexCat"));
        rec.put("index", get(node, "index"));
        out.add(rec);
      }
      return out;
    }

    private Object deps(DepList list) {
      if (list == null) {
        return null;
      }
      List<Object> out = new ArrayList<>();
      for (DepList node = list; node != null; node = node.next()) {
        Map<String, Object> rec = seen(node);
        if (rec != null) {
          out.add(rec);
          break;
        }
        rec = new LinkedHashMap<>();
        rec.put("o", objects.get(node));
        rec.put("rel", node.rel());
        rec.put("headWord", get(node, "headWord"));
        rec.put("headCat", node.headCat);
        rec.put("headIndex", node.headIndex);
        rec.put("argWord", node.argWord);
        rec.put("argCat", node.argCat);
        rec.put("argPos", node.argPos);
        rec.put("argIndex", node.argIndex);
        rec.put("extracted", node.extracted);
        rec.put("bounded", node.bounded);
        rec.put("modifier", node.modifier);
        rec.put("dir", node.argDir());
        out.add(rec);
      }
      return out;
    }
  }
}
