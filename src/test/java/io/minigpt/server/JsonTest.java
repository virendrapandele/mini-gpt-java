package io.minigpt.server;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

import java.util.Map;
import org.junit.Test;

public class JsonTest {
    @Test
    public void parsesEverySupportedType() {
        Map<String, Object> json = Json.parseObject(
                " {\"s\":\"a\\n\\u0041\\\"\", \"n\": -1.5e2, \"t\":true, \"z\":null} ");
        assertEquals("a\nA\"", json.get("s"));
        assertEquals(-150.0, json.get("n"));
        assertEquals(true, json.get("t"));
        assertEquals(4, json.size());
    }

    @Test
    public void writtenTextReadsBackUnchanged() {
        String tricky = "quote \" slash \\ newline \n tab \t bell \u0007 \u0939";
        assertEquals(tricky, Json.parseObject(Json.write(Map.of("k", tricky))).get("k"));
    }

    @Test
    public void rejectsMalformedInput() {
        for (String bad : new String[] {"", "{", "[]", "{\"a\"}", "{\"a\":}", "{\"a\":01}", "{\"a\":1,}",
            "{\"a\":1} x", "{\"a\":[1]}", "{\"a\":\"\\x\"}", "{\"a\":\"\\u12\"}", "{\"a\":\"b"}) {
            assertThrows(bad, IllegalArgumentException.class, () -> Json.parseObject(bad));
        }
    }
}
