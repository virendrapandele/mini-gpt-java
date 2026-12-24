package io.minigpt.model;

/** The shape of a model. */
public record GptConfig(int vocabSize, int contextLength, int width, int heads, int layers) {
    public GptConfig {
        if (vocabSize < 1 || contextLength < 1 || width < 1 || heads < 1 || layers < 1) {
            throw new IllegalArgumentException("Every model dimension must be positive");
        }
        if (width % heads != 0) throw new IllegalArgumentException("width must be divisible by heads");
    }
}
