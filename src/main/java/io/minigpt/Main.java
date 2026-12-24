package io.minigpt;

import io.minigpt.model.Checkpoint;
import io.minigpt.model.GptConfig;
import io.minigpt.model.GptModel;
import io.minigpt.model.SamplingOptions;
import io.minigpt.model.TextGenerator;
import io.minigpt.server.ApiServer;
import io.minigpt.text.CharTokenizer;
import io.minigpt.train.Trainer;
import io.minigpt.train.TrainingOptions;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;

/** Command-line entry point: {@code train}, {@code generate} or {@code serve}. */
public final class Main {
    private static final String DEFAULT_MODEL = "models/shakespeare.bin";
    private static final String USAGE = """
            Usage:
              train     --data FILE --out FILE --steps N --batch N --lr X --context N --width N --heads N --layers N --seed N
              generate  --prompt TEXT --model FILE --tokens N --temperature X --top-k N --seed N
              serve     --model FILE --port N --max-concurrent N
            Every option has a default, so "serve" works on its own.""";

    private Main() {}

    public static void main(String[] args) {
        try {
            run(args);
        } catch (IllegalArgumentException | IOException e) {
            System.err.println("Error: " + e.getMessage());
            System.exit(1);
        }
    }

    private static void run(String[] args) throws IOException {
        String command = args.length == 0 ? "" : args[0];
        switch (command) {
            case "train" -> train(new Options(args, Set.of("data", "out", "steps", "batch", "lr",
                    "context", "width", "heads", "layers", "seed")));
            case "generate" -> generate(new Options(args, Set.of("prompt", "model", "tokens",
                    "temperature", "top-k", "seed")));
            case "serve" -> serve(new Options(args, Set.of("model", "port", "max-concurrent")));
            default -> throw new IllegalArgumentException("unknown command '" + command + "'\n" + USAGE);
        }
    }

    private static void train(Options o) throws IOException {
        String text = Files.readString(Path.of(o.text("data", "data/shakespeare.txt")));
        CharTokenizer tokenizer = new CharTokenizer(text);
        GptConfig config = new GptConfig(tokenizer.size(), o.integer("context", 64),
                o.integer("width", 128), o.integer("heads", 4), o.integer("layers", 3));
        GptModel model = new GptModel(config, o.integer("seed", 42));
        TrainingOptions options = new TrainingOptions(o.integer("steps", 4000),
                o.integer("batch", 16), o.decimal("lr", 2e-3), 250, o.integer("seed", 42));
        System.out.printf("Training %,d parameters on %,d characters%n",
                model.parameterCount(), text.length());
        Path out = Path.of(o.text("out", DEFAULT_MODEL));
        double best = new Trainer(new Checkpoint(model, tokenizer), text, options, System.out::println)
                .run(out);
        System.out.printf("Best validation loss %.3f, saved to %s%n", best, out);
    }

    private static void generate(Options o) throws IOException {
        TextGenerator generator =
                new TextGenerator(Checkpoint.load(Path.of(o.text("model", DEFAULT_MODEL))));
        SamplingOptions options = new SamplingOptions(o.integer("tokens", 300),
                o.decimal("temperature", 0.8), o.integer("top-k", 40),
                o.integer("seed", (int) (System.nanoTime() & 0xFFFFFF)));
        String prompt = o.text("prompt", "ROMEO:");
        System.out.print(prompt);
        generator.<RuntimeException>stream(prompt, options, piece -> {
            System.out.print(piece);
            System.out.flush();
        });
        System.out.println();
    }

    private static void serve(Options o) throws IOException {
        Checkpoint checkpoint = Checkpoint.load(Path.of(o.text("model", DEFAULT_MODEL)));
        int concurrent = o.integer("max-concurrent", Runtime.getRuntime().availableProcessors());
        ApiServer server = new ApiServer(checkpoint, o.integer("port", 8080), concurrent);
        Runtime.getRuntime().addShutdownHook(new Thread(server::close));
        server.start();
        System.out.println("Mini GPT is listening on http://localhost:" + server.port());
    }

    /** Parses {@code --name value} pairs and rejects names the command doesn't know. */
    private static final class Options {
        private final Map<String, String> values = new HashMap<>();

        Options(String[] args, Set<String> allowed) {
            for (int i = 1; i < args.length; i += 2) {
                String name = args[i].startsWith("--") ? args[i].substring(2) : "";
                if (!allowed.contains(name)) {
                    throw new IllegalArgumentException("unknown option '" + args[i] + "'\n" + USAGE);
                }
                if (i + 1 == args.length) {
                    throw new IllegalArgumentException("missing value for " + args[i]);
                }
                values.put(name, args[i + 1]);
            }
        }

        String text(String name, String fallback) {
            return values.getOrDefault(name, fallback);
        }

        int integer(String name, int fallback) {
            String value = values.get(name);
            try {
                return value == null ? fallback : Integer.parseInt(value);
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("--" + name + " must be a whole number", e);
            }
        }

        double decimal(String name, double fallback) {
            String value = values.get(name);
            try {
                return value == null ? fallback : Double.parseDouble(value);
            } catch (NumberFormatException e) {
                throw new IllegalArgumentException("--" + name + " must be a number", e);
            }
        }
    }
}
