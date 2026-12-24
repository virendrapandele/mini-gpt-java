package io.minigpt.text;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

import org.junit.Test;

public class CharTokenizerTest {
    private final CharTokenizer tokenizer = new CharTokenizer("hello world");

    @Test
    public void decodeReversesEncode() {
        assertEquals("low hero", tokenizer.decode(tokenizer.encode("low hero")));
        assertEquals(8, tokenizer.size());
    }

    @Test
    public void reportsTheUnsupportedCharacter() {
        IllegalArgumentException e =
                assertThrows(IllegalArgumentException.class, () -> tokenizer.encode("he#"));
        assertTrue(e.getMessage(), e.getMessage().contains("position 2: '#'"));
    }
}
