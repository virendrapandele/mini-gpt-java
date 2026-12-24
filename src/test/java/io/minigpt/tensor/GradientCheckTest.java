package io.minigpt.tensor;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;

import java.util.Random;
import java.util.function.Supplier;
import org.junit.Test;

/** Compares every hand-written backward pass with a numerical estimate of the same gradient. */
public class GradientCheckTest {
    private static final float STEP = 1e-2f;
    private static final double TOLERANCE = 2e-3;

    private final Random random = new Random(7);

    @Test
    public void matmul() {
        Tensor a = param(3, 5);
        Tensor b = param(5, 6);
        check(() -> Ops.matmul(a, b), 6, a, b);
    }

    @Test
    public void addUsingTheSameInputTwice() {
        Tensor a = param(3, 4);
        check(() -> Ops.add(a, a), 4, a);
    }

    @Test
    public void addBias() {
        Tensor a = param(3, 4);
        Tensor bias = param(1, 4);
        check(() -> Ops.addBias(a, bias), 4, a, bias);
    }

    @Test
    public void embeddingWithARepeatedId() {
        Tensor table = param(5, 4);
        check(() -> Ops.embedding(table, new int[] {1, 3, 1}), 4, table);
    }

    @Test
    public void gelu() {
        Tensor a = param(3, 4);
        check(() -> Ops.gelu(a), 4, a);
    }

    @Test
    public void layerNorm() {
        Tensor a = param(3, 6);
        Tensor gain = param(1, 6);
        Tensor bias = param(1, 6);
        check(() -> Ops.layerNorm(a, gain, bias), 6, a, gain, bias);
    }

    @Test
    public void causalAttentionWithTwoHeadsAndTwoSequences() {
        Tensor q = param(8, 6);
        Tensor k = param(8, 6);
        Tensor v = param(8, 6);
        check(() -> Ops.causalAttention(q, k, v, 2, 4), 6, q, k, v);
    }

    @Test
    public void inferenceRecordsNoGraph() {
        Tensor a = param(2, 2);
        assertFalse(Tensor.withoutGradients(() -> Ops.matmul(a, a)).requiresGrad());
    }

    private Tensor param(int rows, int cols) {
        return Tensor.randomParameter(rows, cols, 0.8, random);
    }

    private void check(Supplier<Tensor> op, int cols, Tensor... params) {
        Tensor mix = Tensor.constant(cols, 4, param(cols, 4).data());
        Supplier<Tensor> loss = () -> {
            Tensor y = Ops.matmul(op.get(), mix);
            int[] targets = new int[y.rows()];
            for (int i = 0; i < targets.length; i++) targets[i] = i % 4;
            return Ops.crossEntropy(y, targets);
        };
        loss.get().backward();
        for (int p = 0; p < params.length; p++) {
            float[] data = params[p].data();
            for (int i = 0; i < data.length; i++) {
                float original = data[i];
                data[i] = original + STEP;
                double up = loss.get().data()[0];
                data[i] = original - STEP;
                double down = loss.get().data()[0];
                data[i] = original;
                assertEquals("input " + p + ", element " + i,
                        (up - down) / (2 * STEP), params[p].grad()[i], TOLERANCE);
            }
        }
    }
}
