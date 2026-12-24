package io.minigpt.model;

/**
 * How to pick the next token.
 *
 * @param maxTokens how many tokens to generate
 * @param temperature 0 always takes the likeliest token; higher values are more surprising
 * @param topK only sample from the K likeliest tokens; 0 turns this off
 * @param seed the same seed and options always give the same text
 */
public record SamplingOptions(int maxTokens, double temperature, int topK, long seed) {
    public static final int MAX_TOKENS_LIMIT = 1000;

    public SamplingOptions {
        if (maxTokens < 1 || maxTokens > MAX_TOKENS_LIMIT) {
            throw new IllegalArgumentException("maxTokens must be between 1 and " + MAX_TOKENS_LIMIT);
        }
        if (!(temperature >= 0 && temperature <= 2)) {
            throw new IllegalArgumentException("temperature must be between 0 and 2");
        }
        if (topK < 0) throw new IllegalArgumentException("topK must be 0 or more");
    }
}
