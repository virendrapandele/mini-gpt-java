package io.minigpt.server;

import io.minigpt.model.SamplingOptions;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ThreadLocalRandom;

/** A validated request body for the generate endpoints. */
record GenerateRequest(String prompt, SamplingOptions options) {
    private static final int MAX_PROMPT_LENGTH = 2000;
    private static final Set<String> FIELDS =
            Set.of("prompt", "maxTokens", "temperature", "topK", "seed");

    static GenerateRequest parse(String body) {
        Map<String, Object> json = Json.parseObject(body);
        for (String key : json.keySet()) {
            if (!FIELDS.contains(key)) throw new IllegalArgumentException("Unknown field '" + key + "'");
        }
        if (!(json.get("prompt") instanceof String prompt) || prompt.isEmpty()) {
            throw new IllegalArgumentException("prompt is required and must be a non-empty string");
        }
        if (prompt.length() > MAX_PROMPT_LENGTH) {
            throw new IllegalArgumentException(
                    "prompt must be at most " + MAX_PROMPT_LENGTH + " characters");
        }
        SamplingOptions options = new SamplingOptions(
                wholeNumber(json, "maxTokens", 200),
                number(json, "temperature", 0.8),
                wholeNumber(json, "topK", 40),
                wholeNumber(json, "seed", ThreadLocalRandom.current().nextInt(Integer.MAX_VALUE)));
        return new GenerateRequest(prompt, options);
    }

    private static double number(Map<String, Object> json, String name, double fallback) {
        Object value = json.get(name);
        if (value == null) return fallback;
        if (value instanceof Double d) return d;
        throw new IllegalArgumentException(name + " must be a number");
    }

    private static int wholeNumber(Map<String, Object> json, String name, int fallback) {
        double value = number(json, name, fallback);
        if (value != (int) value) throw new IllegalArgumentException(name + " must be a whole number");
        return (int) value;
    }
}
