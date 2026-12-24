package io.minigpt.server;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Reads and writes the flat JSON objects this API uses: string keys with string, number, boolean or
 * null values. Nested objects and arrays are rejected.
 */
final class Json {
    private final String text;
    private int pos;

    private Json(String text) {
        this.text = text;
    }

    static Map<String, Object> parseObject(String text) {
        Json json = new Json(text);
        Map<String, Object> result = json.object();
        json.skipSpace();
        if (json.pos != text.length()) throw json.error("unexpected text after the object");
        return result;
    }

    static String write(Map<String, ?> object) {
        StringBuilder out = new StringBuilder("{");
        object.forEach((key, value) -> {
            if (out.length() > 1) out.append(',');
            quote(key, out);
            out.append(':');
            if (value instanceof Number || value instanceof Boolean || value == null) out.append(value);
            else quote(value.toString(), out);
        });
        return out.append('}').toString();
    }

    private static void quote(String s, StringBuilder out) {
        out.append('"');
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                case '\n' -> out.append("\\n");
                case '\r' -> out.append("\\r");
                case '\t' -> out.append("\\t");
                default -> {
                    if (c < 0x20 || Character.isSurrogate(c)) out.append(String.format("\\u%04x", (int) c));
                    else out.append(c);
                }
            }
        }
        out.append('"');
    }

    private Map<String, Object> object() {
        Map<String, Object> result = new LinkedHashMap<>();
        expect('{');
        if (peek() == '}') {
            pos++;
            return result;
        }
        while (true) {
            String key = string();
            expect(':');
            result.put(key, value());
            if (peek() == ',') {
                pos++;
            } else {
                expect('}');
                return result;
            }
        }
    }

    private Object value() {
        char c = peek();
        if (c == '"') return string();
        if (c == '{' || c == '[') throw error("nested values are not supported");
        int start = pos;
        while (pos < text.length() && ",} \t\r\n".indexOf(text.charAt(pos)) < 0) pos++;
        String token = text.substring(start, pos);
        return switch (token) {
            case "true" -> true;
            case "false" -> false;
            case "null" -> null;
            default -> {
                if (!token.matches("-?(0|[1-9]\\d*)(\\.\\d+)?([eE][+-]?\\d+)?")) {
                    throw error("invalid value");
                }
                yield Double.valueOf(token);
            }
        };
    }

    private String string() {
        expect('"');
        StringBuilder out = new StringBuilder();
        while (pos < text.length()) {
            char c = text.charAt(pos++);
            if (c == '"') return out.toString();
            if (c < 0x20) throw error("control characters must be escaped");
            out.append(c == '\\' ? escape() : c);
        }
        throw error("unterminated string");
    }

    private char escape() {
        if (pos >= text.length()) throw error("unterminated string");
        char c = text.charAt(pos++);
        return switch (c) {
            case '"', '\\', '/' -> c;
            case 'n' -> '\n';
            case 'r' -> '\r';
            case 't' -> '\t';
            case 'b' -> '\b';
            case 'f' -> '\f';
            case 'u' -> {
                String hex = text.substring(pos, Math.min(text.length(), pos + 4));
                if (!hex.matches("[0-9a-fA-F]{4}")) throw error("invalid unicode escape");
                pos += 4;
                yield (char) Integer.parseInt(hex, 16);
            }
            default -> throw error("invalid escape");
        };
    }

    private char peek() {
        skipSpace();
        if (pos >= text.length()) throw error("unexpected end");
        return text.charAt(pos);
    }

    private void expect(char expected) {
        if (peek() != expected) throw error("expected '" + expected + "'");
        pos++;
    }

    private void skipSpace() {
        while (pos < text.length() && " \t\r\n".indexOf(text.charAt(pos)) >= 0) pos++;
    }

    private IllegalArgumentException error(String message) {
        return new IllegalArgumentException("Invalid JSON at position " + pos + ": " + message);
    }
}
