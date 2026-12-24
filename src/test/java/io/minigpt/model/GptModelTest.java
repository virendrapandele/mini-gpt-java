package io.minigpt.model;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertThrows;

import io.minigpt.text.CharTokenizer;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.stream.IntStream;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class GptModelTest {
    private static final CharTokenizer TOKENIZER = new CharTokenizer("abcdefgh");
    private static final GptConfig CONFIG = new GptConfig(TOKENIZER.size(), 8, 16, 2, 2);

    @Rule public final TemporaryFolder folder = new TemporaryFolder();

    private final GptModel model = new GptModel(CONFIG, 1);
    private final TextGenerator generator = new TextGenerator(new Checkpoint(model, TOKENIZER));

    @Test
    public void laterTokensNeverAffectEarlierPredictions() {
        float[] a = model.forward(new int[] {1, 2, 3, 4}, 4).data();
        float[] b = model.forward(new int[] {1, 2, 3, 7}, 4).data();
        int three = 3 * CONFIG.vocabSize();
        assertArrayEquals(Arrays.copyOf(a, three), Arrays.copyOf(b, three), 0f);
        assertNotEquals(a[three], b[three], 0f);
    }

    @Test
    public void sequencesInABatchAreIndependent() {
        float[] alone = model.forward(new int[] {5, 6, 7}, 3).data();
        float[] batch = model.forward(new int[] {1, 2, 3, 5, 6, 7}, 3).data();
        assertArrayEquals(alone, Arrays.copyOfRange(batch, alone.length, batch.length), 1e-6f);
    }

    @Test
    public void checkpointRoundTripKeepsOutputsIdentical() throws IOException {
        Path file = folder.getRoot().toPath().resolve("nested/model.bin");
        new Checkpoint(model, TOKENIZER).save(file);
        Checkpoint loaded = Checkpoint.load(file);
        int[] tokens = {1, 2, 3};
        assertEquals(CONFIG, loaded.model().config());
        assertArrayEquals(
                model.forward(tokens, 3).data(), loaded.model().forward(tokens, 3).data(), 0f);
    }

    @Test
    public void rejectsAFileThatIsNotACheckpoint() throws IOException {
        Path file = folder.newFile().toPath();
        Files.writeString(file, "not a model");
        assertThrows(IOException.class, () -> Checkpoint.load(file));
    }

    @Test
    public void generatesPastTheContextLengthAndRepeatsWithTheSameSeed() {
        SamplingOptions options = new SamplingOptions(30, 1.0, 0, 5);
        String text = generator.generate("abc", options);
        assertEquals(30, text.length());
        assertEquals(text, generator.generate("abc", options));
        assertNotEquals(text, generator.generate("abc", new SamplingOptions(30, 1.0, 0, 6)));
    }

    @Test
    public void concurrentRequestsMatchSequentialOnes() {
        List<String> parallel = IntStream.range(0, 16).parallel()
                .mapToObj(i -> generator.generate("ab", new SamplingOptions(20, 1.0, 0, i))).toList();
        for (int i = 0; i < 16; i++) {
            assertEquals(generator.generate("ab", new SamplingOptions(20, 1.0, 0, i)), parallel.get(i));
        }
    }

    @Test
    public void samplingRespectsTopKAndZeroTemperature() {
        float[] logits = {0.1f, 2f, 1.9f, -1f};
        Random random = new Random(3);
        Set<Integer> seen = new HashSet<>();
        for (int i = 0; i < 200; i++) {
            seen.add(TextGenerator.sample(logits, new SamplingOptions(1, 1.0, 2, 0), random));
            assertEquals(1, TextGenerator.sample(logits, new SamplingOptions(1, 0, 0, 0), random));
        }
        assertEquals(Set.of(1, 2), seen);
    }

    @Test
    public void rejectsInvalidSamplingOptions() {
        assertThrows(IllegalArgumentException.class, () -> new SamplingOptions(0, 1, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> new SamplingOptions(1, Double.NaN, 0, 0));
        assertThrows(IllegalArgumentException.class, () -> new SamplingOptions(1, 1, -1, 0));
    }
}
