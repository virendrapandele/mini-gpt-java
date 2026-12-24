package io.minigpt.train;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import io.minigpt.model.Checkpoint;
import io.minigpt.model.GptConfig;
import io.minigpt.model.GptModel;
import io.minigpt.model.SamplingOptions;
import io.minigpt.model.TextGenerator;
import io.minigpt.text.CharTokenizer;
import java.io.IOException;
import java.nio.file.Path;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class TrainerTest {
    @Rule public final TemporaryFolder folder = new TemporaryFolder();

    @Test
    public void learnsASimplePattern() throws IOException {
        String text = "java is fun. ".repeat(100);
        Checkpoint checkpoint = newCheckpoint(text);
        Path file = folder.getRoot().toPath().resolve("model.bin");
        double loss = new Trainer(
                checkpoint, text, new TrainingOptions(200, 8, 5e-3, 50, 1), line -> {}).run(file);

        assertTrue("loss was " + loss, loss < 0.2);
        String output = new TextGenerator(Checkpoint.load(file))
                .generate("java is", new SamplingOptions(18, 0, 0, 0));
        assertEquals(" fun. java is fun.", output);
    }

    @Test
    public void rejectsTextThatIsTooShort() {
        Checkpoint checkpoint = newCheckpoint("short");
        TrainingOptions options = new TrainingOptions(1, 1, 1e-3, 1, 1);
        assertThrows(IllegalArgumentException.class,
                () -> new Trainer(checkpoint, "short", options, line -> {}));
    }

    private static Checkpoint newCheckpoint(String text) {
        CharTokenizer tokenizer = new CharTokenizer(text);
        return new Checkpoint(
                new GptModel(new GptConfig(tokenizer.size(), 16, 32, 2, 1), 1), tokenizer);
    }
}
