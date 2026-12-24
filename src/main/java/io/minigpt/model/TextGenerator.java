package io.minigpt.model;

import io.minigpt.tensor.Tensor;
import java.util.Arrays;
import java.util.Random;

/** Generates text one token at a time. Safe to call from many threads at once. */
public final class TextGenerator {
    private final Checkpoint checkpoint;

    public TextGenerator(Checkpoint checkpoint) {
        this.checkpoint = checkpoint;
    }

    /** Receives each piece of text as it is produced. An exception thrown here stops generation. */
    @FunctionalInterface
    public interface TokenListener<E extends Exception> {
        void onToken(String text) throws E;
    }

    public String generate(String prompt, SamplingOptions options) {
        StringBuilder text = new StringBuilder();
        this.<RuntimeException>stream(prompt, options, text::append);
        return text.toString();
    }

    public <E extends Exception> void stream(
            String prompt, SamplingOptions options, TokenListener<E> listener) throws E {
        if (prompt.isEmpty()) throw new IllegalArgumentException("prompt must not be empty");
        int[] promptIds = checkpoint.tokenizer().encode(prompt);
        int[] ids = Arrays.copyOf(promptIds, promptIds.length + options.maxTokens());
        Random random = new Random(options.seed());
        for (int length = promptIds.length; length < ids.length; length++) {
            ids[length] = sample(nextLogits(ids, length), options, random);
            listener.onToken(checkpoint.tokenizer().decode(ids[length]));
        }
    }

    private float[] nextLogits(int[] ids, int length) {
        int from = Math.max(0, length - checkpoint.model().config().contextLength());
        int[] window = Arrays.copyOfRange(ids, from, length);
        Tensor logits =
                Tensor.withoutGradients(() -> checkpoint.model().forward(window, window.length));
        int vocab = logits.cols();
        return Arrays.copyOfRange(logits.data(), (window.length - 1) * vocab, window.length * vocab);
    }

    static int sample(float[] logits, SamplingOptions options, Random random) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
        if (options.temperature() == 0) return best;

        float cutoff = Float.NEGATIVE_INFINITY;
        if (options.topK() > 0 && options.topK() < logits.length) {
            float[] sorted = logits.clone();
            Arrays.sort(sorted);
            cutoff = sorted[sorted.length - options.topK()];
        }
        double[] weights = new double[logits.length];
        double total = 0;
        for (int i = 0; i < logits.length; i++) {
            if (logits[i] >= cutoff) {
                weights[i] = Math.exp((logits[i] - logits[best]) / options.temperature());
                total += weights[i];
            }
        }
        double r = random.nextDouble() * total;
        for (int i = 0; i < weights.length; i++) {
            r -= weights[i];
            if (r < 0) return i;
        }
        return best;
    }
}
