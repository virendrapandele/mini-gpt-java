package io.minigpt.server;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import io.minigpt.model.Checkpoint;
import io.minigpt.model.GptConfig;
import io.minigpt.model.TextGenerator;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Semaphore;
import java.util.concurrent.atomic.LongAdder;

/**
 * HTTP API for text generation. Each request gets its own virtual thread.
 *
 * <p>Generation is CPU-bound, so only a fixed number run at once. Requests over that limit get a 429
 * straight away instead of queueing and slowing everyone down.
 */
public final class ApiServer implements AutoCloseable {
    private static final int MAX_BODY_BYTES = 16 * 1024;
    private static final int SHUTDOWN_SECONDS = 2;

    private final Checkpoint checkpoint;
    private final TextGenerator generator;
    private final Semaphore slots;
    private final HttpServer http;
    private final ExecutorService executor = Executors.newVirtualThreadPerTaskExecutor();
    private final LongAdder completed = new LongAdder();
    private final LongAdder rejected = new LongAdder();
    private final LongAdder tokens = new LongAdder();
    private final byte[] page;

    /** Use port 0 to let the operating system pick a free one. */
    public ApiServer(Checkpoint checkpoint, int port, int maxConcurrent) throws IOException {
        if (maxConcurrent < 1) throw new IllegalArgumentException("maxConcurrent must be at least 1");
        this.checkpoint = checkpoint;
        this.generator = new TextGenerator(checkpoint);
        this.slots = new Semaphore(maxConcurrent);
        this.page = resource("/web/index.html");
        this.http = HttpServer.create(new InetSocketAddress(port), 0);
        http.setExecutor(executor);
        route("GET", "/", this::home);
        route("GET", "/health", e -> sendJson(e, 200, Map.of("status", "UP")));
        route("GET", "/metrics", this::metrics);
        route("GET", "/api/v1/model", this::describeModel);
        route("POST", "/api/v1/generate", this::generate);
        route("POST", "/api/v1/generate/stream", this::stream);
    }

    public void start() {
        http.start();
    }

    public int port() {
        return http.getAddress().getPort();
    }

    /** Stops taking requests and gives running ones a moment to finish. */
    @Override
    public void close() {
        http.stop(SHUTDOWN_SECONDS);
        executor.shutdownNow();
    }

    private void home(HttpExchange exchange) throws IOException {
        send(exchange, 200, "text/html; charset=utf-8", page);
    }

    private void metrics(HttpExchange exchange) throws IOException {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("requestsCompleted", completed.sum());
        body.put("requestsRejected", rejected.sum());
        body.put("tokensGenerated", tokens.sum());
        sendJson(exchange, 200, body);
    }

    private void describeModel(HttpExchange exchange) throws IOException {
        GptConfig c = checkpoint.model().config();
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("parameters", checkpoint.model().parameterCount());
        body.put("vocabularySize", c.vocabSize());
        body.put("contextLength", c.contextLength());
        body.put("width", c.width());
        body.put("heads", c.heads());
        body.put("layers", c.layers());
        sendJson(exchange, 200, body);
    }

    private void generate(HttpExchange exchange) throws IOException {
        GenerateRequest request = readRequest(exchange);
        withSlot(() -> {
            long start = System.nanoTime();
            String text = generator.generate(request.prompt(), request.options());
            tokens.add(text.length());
            Map<String, Object> body = new LinkedHashMap<>();
            body.put("text", text);
            body.put("tokens", text.length());
            body.put("seed", request.options().seed());
            body.put("durationMs", (System.nanoTime() - start) / 1_000_000);
            sendJson(exchange, 200, body);
        });
    }

    /** Sends each token as a server-sent event. A client that disconnects stops the generation. */
    private void stream(HttpExchange exchange) throws IOException {
        GenerateRequest request = readRequest(exchange);
        checkpoint.tokenizer().encode(request.prompt()); // report bad input before the 200 goes out
        withSlot(() -> {
            exchange.getResponseHeaders().set("Content-Type", "text/event-stream; charset=utf-8");
            exchange.getResponseHeaders().set("Cache-Control", "no-cache");
            exchange.sendResponseHeaders(200, 0);
            OutputStream out = exchange.getResponseBody();
            generator.<IOException>stream(request.prompt(), request.options(), piece -> {
                tokens.increment();
                writeEvent(out, "token", Map.of("text", piece));
            });
            writeEvent(out, "done", Map.of("seed", request.options().seed()));
        });
    }

    private static void writeEvent(OutputStream out, String name, Map<String, ?> data)
            throws IOException {
        String event = "event: " + name + "\ndata: " + Json.write(data) + "\n\n";
        out.write(event.getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    private void withSlot(IoAction action) throws IOException {
        if (!slots.tryAcquire()) {
            rejected.increment();
            throw new ApiException(429, "The server is busy, please try again shortly");
        }
        try {
            action.run();
            completed.increment();
        } finally {
            slots.release();
        }
    }

    private static GenerateRequest readRequest(HttpExchange exchange) throws IOException {
        byte[] body = exchange.getRequestBody().readNBytes(MAX_BODY_BYTES + 1);
        if (body.length > MAX_BODY_BYTES) throw new ApiException(413, "Request body is too large");
        return GenerateRequest.parse(new String(body, StandardCharsets.UTF_8));
    }

    private void route(String method, String path, Handler handler) {
        http.createContext(path, exchange -> {
            try (exchange) {
                try {
                    // HttpServer matches prefixes, so check the exact path here.
                    if (!exchange.getRequestURI().getPath().equals(path)) {
                        throw new ApiException(404, "Not found");
                    }
                    if (!exchange.getRequestMethod().equals(method)) {
                        exchange.getResponseHeaders().set("Allow", method);
                        throw new ApiException(405, "Use " + method + " for this endpoint");
                    }
                    handler.handle(exchange);
                } catch (ApiException e) {
                    sendError(exchange, e.status, e.getMessage());
                } catch (IllegalArgumentException e) {
                    sendError(exchange, 400, e.getMessage());
                } catch (RuntimeException e) {
                    System.getLogger(ApiServer.class.getName())
                            .log(System.Logger.Level.ERROR, "Request failed", e);
                    sendError(exchange, 500, "Internal server error");
                }
            }
        });
    }

    private static void sendError(HttpExchange exchange, int status, String message)
            throws IOException {
        if (exchange.getResponseCode() != -1) return; // the response has already started
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("status", status);
        body.put("error", message);
        sendJson(exchange, status, body);
    }

    private static void sendJson(HttpExchange exchange, int status, Map<String, ?> body)
            throws IOException {
        send(exchange, status, "application/json", Json.write(body).getBytes(StandardCharsets.UTF_8));
    }

    private static void send(HttpExchange exchange, int status, String type, byte[] body)
            throws IOException {
        exchange.getResponseHeaders().set("Content-Type", type);
        exchange.sendResponseHeaders(status, body.length);
        exchange.getResponseBody().write(body);
    }

    private static byte[] resource(String name) throws IOException {
        try (InputStream in = ApiServer.class.getResourceAsStream(name)) {
            if (in == null) throw new IOException("Missing resource " + name);
            return in.readAllBytes();
        }
    }

    @FunctionalInterface
    private interface Handler {
        void handle(HttpExchange exchange) throws IOException;
    }

    @FunctionalInterface
    private interface IoAction {
        void run() throws IOException;
    }

    private static final class ApiException extends RuntimeException {
        private static final long serialVersionUID = 1L;
        private final int status;

        ApiException(int status, String message) {
            super(message);
            this.status = status;
        }
    }
}
