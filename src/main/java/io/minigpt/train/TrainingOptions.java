package io.minigpt.train;

/** Hyperparameters for one training run. */
public record TrainingOptions(
        int steps, int batchSize, double learningRate, int evalEvery, long seed) {
    public TrainingOptions {
        if (steps < 1 || batchSize < 1 || evalEvery < 1 || !(learningRate > 0)) {
            throw new IllegalArgumentException("Training options must be positive");
        }
    }
}
