package CCGInduction.grammar;

import CCGInduction.ccg.InducedCAT;
import CCGInduction.data.POS;
import CCGInduction.data.Sentences;
import CCGInduction.data.Tagset;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.Set;

import static org.junit.Assert.*;

public class OneTokenInductionTest {
  @Rule public TemporaryFolder folder = new TemporaryFolder();

  private Set<InducedCAT> verbCategories(int rounds, String... tags) throws Exception {
    Tagset.readTagMapping("src/main/resources/english.pos.map");
    InducedCAT.createAtomics();
    Grammar grammar = new Grammar();
    grammar.init();
    Path input = folder.newFile().toPath();
    StringBuilder tokens = new StringBuilder();
    for (int i = 0; i < tags.length; i++)
      tokens.append(i + 1).append("\tw\t_\t").append(tags[i]).append('\t')
          .append(tags[i]).append("\tX\n");
    Files.write(input, tokens.toString().getBytes(StandardCharsets.UTF_8));
    Sentences sentences = new Sentences(grammar, 1, 10, input.toString());
    GrammarInductionFromTags.induceOneTokenAtATime(grammar, sentences, Collections.emptySet(), rounds);
    return grammar.newLexCats.get(new POS("VB")).keySet();
  }

  @Test public void onlyTheSameOccurrenceCanAccumulateArgumentsAcrossRounds() throws Exception {
    InducedCAT n = new InducedCAT(InducedCAT.N);
    InducedCAT s = new InducedCAT(InducedCAT.S);
    InducedCAT transitive = s.backward(n).forward(n);
    // The two VB occurrences each see N on only one side.
    Set<InducedCAT> split = verbCategories(3, "NN", "VB", "VB", "NN");
    assertTrue(split.contains(s.backward(n)));
    assertTrue(split.contains(s.forward(n)));
    assertFalse(split.contains(transitive));
    // A single occurrence with both neighbours can combine them on its second round.
    assertFalse(verbCategories(1, "NN", "VB", "NN").contains(transitive));
    assertTrue(verbCategories(2, "NN", "VB", "NN").contains(transitive));
  }
}
