package io.minigpt.model;

import io.minigpt.tensor.Tensor;
import io.minigpt.text.CharTokenizer;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

/** A trained model together with the tokenizer it was trained with. */
public record Checkpoint(GptModel model, CharTokenizer tokenizer) {
    private static final int MAGIC = 0x4D475054; // "MGPT"
    private static final int VERSION = 1;

    /** Writes to a temporary file first, so a crash never leaves a half-written model behind. */
    public void save(Path path) throws IOException {
        Path target = path.toAbsolutePath();
        Files.createDirectories(target.getParent());
        Path temp = Files.createTempFile(target.getParent(), "checkpoint", ".tmp");
        try {
            try (DataOutputStream out =
                    new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(temp)))) {
                GptConfig c = model.config();
                out.writeInt(MAGIC);
                out.writeInt(VERSION);
                out.writeUTF(tokenizer.vocabulary());
                out.writeInt(c.contextLength());
                out.writeInt(c.width());
                out.writeInt(c.heads());
                out.writeInt(c.layers());
                for (Tensor t : model.parameters()) {
                    for (float v : t.data()) out.writeFloat(v);
                }
            }
            Files.move(temp, target, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(temp);
        }
    }

    public static Checkpoint load(Path path) throws IOException {
        try (DataInputStream in =
                new DataInputStream(new BufferedInputStream(Files.newInputStream(path)))) {
            if (in.readInt() != MAGIC) throw new IOException("Not a mini GPT checkpoint: " + path);
            int version = in.readInt();
            if (version != VERSION) throw new IOException("Unsupported checkpoint version " + version);
            CharTokenizer tokenizer = new CharTokenizer(in.readUTF());
            GptConfig config = new GptConfig(
                    tokenizer.size(), in.readInt(), in.readInt(), in.readInt(), in.readInt());
            GptModel model = new GptModel(config, 0);
            for (Tensor t : model.parameters()) {
                float[] data = t.data();
                for (int i = 0; i < data.length; i++) data[i] = in.readFloat();
            }
            return new Checkpoint(model, tokenizer);
        }
    }
}
