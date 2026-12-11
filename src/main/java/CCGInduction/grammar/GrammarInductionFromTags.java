package CCGInduction.grammar;

import CCGInduction.Configuration;
import CCGInduction.parser.InductionChart;
import CCGInduction.parser.InductionCharts;
import CCGInduction.ccg.Direction;
import CCGInduction.ccg.InducedCAT;
import CCGInduction.data.POS;
import CCGInduction.data.Sentence;
import CCGInduction.data.Sentences;
import CCGInduction.data.Tagset;
import CCGInduction.models.Model;
import CCGInduction.utils.IntPair;
import CCGInduction.utils.Mapper;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

import static CCGInduction.grammar.GrammarInductionUtils.*;

/**
 * Class for inducing categories from a local context
 * @author bisk1
 */
public class GrammarInductionFromTags extends Mapper<Grammar, InductionChart<Grammar>> {

  private final Grammar grammar;
  private final Set<POS> tagsToInduce;
  /**
   * Iterates through sentences and induces new categories from local contexts
   * @param shared_charts
   *  Charts over which we induce.  Here charts are assumed to have only a
   *  sentence.
   * @param global_grammar
   *  Shared grammar object for maintaining categories
   */
  public GrammarInductionFromTags(Model<Grammar> model, InductionCharts<Grammar> shared_charts,
                                  Grammar global_grammar, List<POS> tags) {
    super(model, shared_charts, new ArrayList<>());
    this.grammar = global_grammar;
    tagsToInduce = new HashSet<>(tags);
  }

  @Override
  public synchronized void setup() {
    if (setup.get())
      return;
    collectSeeds(grammar);
  }

  private static void collectSeeds(Grammar grammar) {
    for (POS tag : Tagset.tags()) {
      if(!Tagset.Punct(tag)) {
        ConcurrentHashMap<InducedCAT, Boolean> cats = grammar.LexCats.get(tag);
        cats.clear();
        grammar.newLexCats.get(tag).clear();
        // Collect what survived
        IntPair ip = new IntPair(grammar.Lex(tag.toString()));
        for (Rule r : grammar.getRules(ip)) {
          Unary u = (Unary) r;
          if (!Configuration.induceValidOnly || grammar.firstPrepare // firstPrepare means we haven't parsed yet
              || grammar.unaryCheck.get(new IntPair(u.A, u.B)).equals(valid.Valid)
              || u.A == grammar.S_NT) {
            cats.put(grammar.Categories.get(u.A), true);
          }
        }
      }
    }
  }

  @Override
  public void map(InductionChart chart) throws Exception {
    // Build all contexts. These are triples in the case of the intermediate
    // COLON
    try {
      Sentence sent = chart.sentence;
      for (int i = 0; i < sent.length_noP() - 1; i++) {
        POS curT = sent.getNP(i).tag();
        POS nextT = sent.getNP(i + 1).tag();
        if (allowsPair(curT, nextT, i)) {
          if (tagsToInduce.contains(curT) && sent.getNP(i).manualCategories(grammar) == null) {
            if (!grammar.LexCats.containsKey(nextT))
              System.err.println(nextT);
            seeds(grammar, sent.getNP(i + 1)).stream().filter(R -> !useCFG(R)).forEach(R -> induceRight(curT, R));
          }
          if (tagsToInduce.contains(nextT) && sent.getNP(i + 1).manualCategories(grammar) == null) {
            seeds(grammar, sent.getNP(i)).stream().filter(L -> !useCFG(L) || Tagset.CONJ(nextT)).forEach(L -> induceLeft(L, nextT));
          }
        }
      }
    } catch (Exception e) {
      System.err.println("Failed to Induce " + chart.sentence.asTags());
      throw e;
    }
  }

  private static Set<InducedCAT> seeds(Grammar grammar, CCGInduction.data.LexicalToken token) {
    String[] fixed = token.manualCategories(grammar);
    if (fixed == null) return grammar.LexCats.get(token.tag()).keySet();
    Set<InducedCAT> categories = new HashSet<>();
    for (String category : fixed) categories.add(InducedCAT.valueOf(category));
    return categories;
  }

  private static boolean allowsPair(POS left, POS right, int leftIndex) {
    return !Tagset.CONJ(right) && (!Tagset.CONJ(left) || leftIndex == 0);
  }

  public static void induceOneTokenAtATime(Grammar grammar, Sentences sentences,
                                            Set<POS> protectedTags, int rounds) {
    collectSeeds(grammar);
    try {
      Sentence sentence;
      while ((sentence = sentences.next()) != null) {
        int length = sentence.length_noP();
        for (int i = 0; i < length; i++) {
          POS tag = sentence.getNP(i).tag();
          if (Tagset.Punct(tag) || protectedTags.contains(tag) || sentence.getNP(i).manualCategories(grammar) != null) continue;
          POS left = i > 0 ? sentence.getNP(i - 1).tag() : null;
          POS right = i + 1 < length ? sentence.getNP(i + 1).tag() : null;
          Set<InducedCAT> leftSeeds = left != null && allowsPair(left, tag, i - 1)
              ? seeds(grammar, sentence.getNP(i - 1)) : Collections.emptySet();
          Set<InducedCAT> rightSeeds = right != null && allowsPair(tag, right, i)
              ? seeds(grammar, sentence.getNP(i + 1)) : Collections.emptySet();
          Set<InducedCAT> induced = induceToken(tag, grammar.LexCats.get(tag).keySet(),
              leftSeeds, rightSeeds, rounds);
          for (InducedCAT cat : induced) grammar.newLexCats.get(tag).put(cat, true);
        }
      }
    } finally {
      sentences.reset_index();
    }
  }

  // Neighbours remain at their seed categories even when they share the target POS.
  private static Set<InducedCAT> induceToken(POS tag, Set<InducedCAT> seeds,
                                              Set<InducedCAT> leftSeeds, Set<InducedCAT> rightSeeds,
                                              int rounds) {
    Set<InducedCAT> local = new HashSet<>(seeds);
    for (int round = 0; round < rounds; round++) {
      ConcurrentHashMap<InducedCAT, Boolean> added = new ConcurrentHashMap<>();
      for (InducedCAT neighbor : leftSeeds)
        if (!useCFG(neighbor)) extendLeft(neighbor, tag, local, added);
      for (InducedCAT neighbor : rightSeeds)
        if (!useCFG(neighbor)) extendRight(tag, neighbor, local, added);
      added.keySet().removeIf(cat -> !validCategory(cat));
      if (!local.addAll(added.keySet())) break;
    }
    local.removeAll(seeds);
    return local;
  }

  private void induceLeft(InducedCAT L, POS R) {
    if (!Tagset.Punct(R)) {
      extendLeft(L, R, grammar.LexCats.get(R).keySet(), grammar.newLexCats.get(R));
    }
  }

  private static void extendLeft(InducedCAT L, POS R, Set<InducedCAT> C_j,
                                 ConcurrentHashMap<InducedCAT, Boolean> newC_j) {
    if (C_j.isEmpty()) {
      Left_Modify(newC_j, L); // return new modifier X\X
    } else if (!useCFG(L)) {
      // If j isn't a conjuction or punctuation
      // X\Y c_j\L
      // X\X
      C_j.stream().filter(c_j -> !useCFG(c_j) || Tagset.CONJ(R)).forEach(
        c_j -> {
          if (!Tagset.CONJ(R)) {
            Left_Arg(newC_j, L, c_j); // X\Y c_j\L
          }
          Left_Modify(newC_j, L); // X\X
      });
    }
  }

  private void induceRight(POS L, InducedCAT R) {
    if (!Tagset.Punct(L)) {
      extendRight(L, R, grammar.LexCats.get(L).keySet(), grammar.newLexCats.get(L));
    }
  }

  private static void extendRight(POS L, InducedCAT R, Set<InducedCAT> C_i,
                                  ConcurrentHashMap<InducedCAT, Boolean> newC_i) {
    // We are new but R isn't, lets modify him
    if (C_i.isEmpty()) {
      Right_Modify(newC_i, R);
      // We've all been around the block
    } else if (!useCFG(R)) {
      // If i isn't a conjunction or punctuation
      C_i.stream().filter(c_i -> !useCFG(c_i) || Tagset.CONJ(L)).forEach(
        c_i -> {
          if (!Tagset.CONJ(L)) {
            Right_Arg(newC_i, c_i, R);
          }
          Right_Modify(newC_i, R);
      });
    }
  }

  private static boolean useCFG(InducedCAT cat) {
    return cat.D.equals(Direction.None) && (InducedCAT.CONJ(cat) || InducedCAT.PUNC(cat.atom));
  }


}
