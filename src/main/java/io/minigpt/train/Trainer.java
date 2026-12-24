package io.minigpt.train;

import io.minigpt.model.Checkpoint;
import io.minigpt.model.GptModel;
import io.minigpt.tensor.Ops;
import io.minigpt.tensor.Tensor;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Random;
import java.util.function.Consumer;

/** Trains a model to predict the next character and keeps the version that validates best. */
public final class Trainer {
    private static final double WEIGHT_DECAY = 0.1;
    private static final double MAX_GRAD_NORM = 1.0;
    private static final double VALIDATION_SHARE = 0.1;
    private static final int EVAL_BATCHES = 20;

    private final Checkpoint checkpoint;
    private final TrainingOptions options;
    private final Consumer<String> log;
    private final int[] trainData;
    private final int[] validationData;

    public Trainer(Checkpoint checkpoint, String text, TrainingOptions options, Consumer<String> log) {
        this.checkpoint = checkpoint;
        this.options = options;
        this.log = log;
        int[] ids = checkpoint.tokenizer().encode(text);
        int split = (int) (ids.length * (1 - VALIDATION_SHARE));
        trainData = Arrays.copyOfRange(ids, 0, split);
        validationData = Arrays.copyOfRange(ids, split, ids.length);
        int needed = checkpoint.model().config().contextLength() + 2;
        if (validationData.length < needed) {
            throw new IllegalArgumentException("Text is too short: need about " + needed * 10 + " characters");
        }
    }

    /** Runs training, saves the best model to {@code output} and returns its validation loss. */
    public double run(Path output) throws IOException {
        GptModel model = checkpoint.model();
        AdamW optimizer = new AdamW(model.parameters(), WEIGHT_DECAY);
        Random random = new Random(options.seed());
        double best = Double.MAX_VALUE;
        long start = System.nanoTime();
        for (int step = 1; step <= options.steps(); step++) {
            Tensor loss = loss(model, trainData, random);
            loss.backward();
            optimizer.step(learningRate(step), MAX_GRAD_NORM);

            if (step % options.evalEvery() == 0 || step == options.steps()) {
                double validation = validationLoss(model);
                boolean improved = validation < best;
                if (improved) {
                    best = validation;
                    checkpoint.save(output);
                }
                log.accept(String.format("step %5d  train %.3f  validation %.3f  %.0fs%s",
                        step, loss.data()[0], validation, (System.nanoTime() - start) / 1e9,
                        improved ? "  saved" : ""));
            }
        }
        return best;
    }

    /** Linear warm-up, then cosine decay to a tenth of the peak rate. */
    double learningRate(int step) {
        int warmup = Math.max(1, Math.min(100, options.steps() / 10));
        if (step <= warmup) return options.learningRate() * step / warmup;
        double progress = (double) (step - warmup) / Math.max(1, options.steps() - warmup);
        return options.learningRate() * (0.1 + 0.45 * (1 + Math.cos(Math.PI * progress)));
    }

    private double validationLoss(GptModel model) {
        Random fixed = new Random(1234); // the same batches every time, so scores are comparable
        double total = 0;
        for (int i = 0; i < EVAL_BATCHES; i++) {
            total += Tensor.withoutGradients(() -> loss(model, validationData, fixed)).data()[0];
        }
        return total / EVAL_BATCHES;
    }

    private Tensor loss(GptModel model, int[] data, Random random) {
        int time = model.config().contextLength();
        int[] inputs = new int[options.batchSize() * time];
        int[] targets = new int[inputs.length];
        for (int b = 0; b < options.batchSize(); b++) {
            int from = random.nextInt(data.length - time);
            System.arraycopy(data, from, inputs, b * time, time);
            System.arraycopy(data, from + 1, targets, b * time, time);
        }
        return Ops.crossEntropy(model.forward(inputs, time), targets);
    }
}
