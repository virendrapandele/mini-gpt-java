package io.minigpt.text;

import java.util.Arrays;

/** Maps each distinct character to an id. */
public final class CharTokenizer {
    private final char[] vocabulary;

    /** Builds the vocabulary from every distinct character in {@code text}. */
    public CharTokenizer(String text) {
        if (text.isEmpty()) throw new IllegalArgumentException("Vocabulary text is empty");
        StringBuilder distinct = new StringBuilder();
        text.chars().distinct().sorted().forEach(c -> distinct.append((char) c));
        vocabulary = distinct.toString().toCharArray();
    }

    /**
     * @throws IllegalArgumentException if the text has a character the model never saw in training
     */
    public int[] encode(String text) {
        int[] ids = new int[text.length()];
        for (int i = 0; i < ids.length; i++) {
            ids[i] = Arrays.binarySearch(vocabulary, text.charAt(i));
            if (ids[i] < 0) {
                throw new IllegalArgumentException(
                        "Unsupported character at position " + i + ": '" + text.charAt(i) + "'");
            }
        }
        return ids;
    }

    public String decode(int... ids) {
        StringBuilder s = new StringBuilder(ids.length);
        for (int id : ids) s.append(vocabulary[id]);
        return s.toString();
    }

    public int size() {
        return vocabulary.length;
    }

    public String vocabulary() {
        return new String(vocabulary);
    }
}
