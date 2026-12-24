package io.minigpt.server;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import io.minigpt.model.Checkpoint;
import io.minigpt.model.GptConfig;
import io.minigpt.model.GptModel;
import io.minigpt.text.CharTokenizer;
import java.io.IOException;
import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpRequest.BodyPublishers;
import java.net.http.HttpResponse;
import java.net.http.HttpResponse.BodyHandlers;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

/** Calls a real server over HTTP. */
public class ApiServerTest {
    private final HttpClient client = HttpClient.newHttpClient();
    private ApiServer server;

    @Before
    public void startServer() throws IOException {
        server = newServer(4, 16);
    }

    @After
    public void stopServer() {
        server.close();
    }

    @Test
    public void generatesTheSameTextForTheSameSeed() throws Exception {
        String body = "{\"prompt\":\"abc\",\"maxTokens\":12,\"seed\":9}";
        HttpResponse<String> first = post("/api/v1/generate", body);
        assertEquals(200, first.statusCode());
        var json = Json.parseObject(first.body());
        assertEquals(12, ((String) json.get("text")).length());
        assertEquals(json.get("text"),
                Json.parseObject(post("/api/v1/generate", body).body()).get("text"));
        assertTrue(get("/metrics").body().contains("\"tokensGenerated\":24"));
    }

    @Test
    public void streamsOneEventPerTokenAndThenDone() throws Exception {
        HttpResponse<String> response =
                post("/api/v1/generate/stream", "{\"prompt\":\"abc\",\"maxTokens\":5}");
        assertEquals(200, response.statusCode());
        assertEquals(5, response.body().split("event: token", -1).length - 1);
        assertTrue(response.body().contains("event: done"));
    }

    @Test
    public void explainsInvalidRequests() throws Exception {
        assertError(400, "prompt is required", "{}");
        assertError(400, "Invalid JSON", "{oops");
        assertError(400, "maxTokens must be between", "{\"prompt\":\"a\",\"maxTokens\":5000}");
        assertError(400, "maxTokens must be a whole number", "{\"prompt\":\"a\",\"maxTokens\":1.5}");
        assertError(400, "Unknown field 'tokens'", "{\"prompt\":\"a\",\"tokens\":5}");
        assertError(400, "Unsupported character", "{\"prompt\":\"\u0939\"}");
        assertError(413, "too large", "{\"prompt\":\"" + "a".repeat(20_000) + "\"}");
    }

    @Test
    public void unknownPathsAndWrongMethods() throws Exception {
        assertEquals(404, get("/nope").statusCode());
        assertEquals(405, get("/api/v1/generate").statusCode());
        assertEquals(200, get("/health").statusCode());
        assertTrue(get("/").body().contains("Mini GPT"));
        assertTrue(get("/api/v1/model").body().contains("\"vocabularySize\":8"));
    }

    @Test
    public void rejectsRequestsWhenFullAndFreesTheSlotAfterADisconnect() throws Exception {
        try (ApiServer small = newServer(1, 256)) {
            HttpRequest slow = request(small, "/api/v1/generate/stream",
                    "{\"prompt\":\"abc\",\"maxTokens\":1000}");
            String quick = "{\"prompt\":\"abc\",\"maxTokens\":1}";
            HttpResponse<InputStream> open = client.send(slow, BodyHandlers.ofInputStream());
            open.body().read();
            assertEquals(429, client.send(request(small, "/api/v1/generate", quick),
                    BodyHandlers.ofString()).statusCode());

            open.body().close();
            int status = 429;
            for (int i = 0; i < 50 && status == 429; i++) {
                Thread.sleep(20);
                status = client.send(request(small, "/api/v1/generate", quick),
                        BodyHandlers.ofString()).statusCode();
            }
            assertEquals(200, status);
        }
    }

    private static ApiServer newServer(int maxConcurrent, int width) throws IOException {
        CharTokenizer tokenizer = new CharTokenizer("abcdefgh");
        GptModel model = new GptModel(new GptConfig(tokenizer.size(), 64, width, 2, 2), 1);
        ApiServer server = new ApiServer(new Checkpoint(model, tokenizer), 0, maxConcurrent);
        server.start();
        return server;
    }

    private void assertError(int status, String message, String body) throws Exception {
        for (String path : new String[] {"/api/v1/generate", "/api/v1/generate/stream"}) {
            HttpResponse<String> response = post(path, body);
            assertEquals(response.body(), status, response.statusCode());
            assertTrue(response.body(), response.body().contains(message));
        }
    }

    private HttpResponse<String> post(String path, String body) throws Exception {
        return client.send(request(server, path, body), BodyHandlers.ofString());
    }

    private HttpResponse<String> get(String path) throws Exception {
        return client.send(HttpRequest.newBuilder(uri(server, path)).build(), BodyHandlers.ofString());
    }

    private static HttpRequest request(ApiServer server, String path, String body) {
        return HttpRequest.newBuilder(uri(server, path)).POST(BodyPublishers.ofString(body)).build();
    }

    private static URI uri(ApiServer server, String path) {
        return URI.create("http://localhost:" + server.port() + path);
    }
}
