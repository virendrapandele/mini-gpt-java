package io.minigpt.tensor;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.function.Supplier;

/**
 * A row-major matrix that remembers how it was computed, so gradients can flow back through it.
 *
 * <p>Each operation in {@link Ops} records its inputs and a backward step. {@link #backward()} sorts
 * that graph topologically and applies the chain rule from the loss to every parameter.
 */
public final class Tensor {
    private static final ThreadLocal<Boolean> RECORDING = ThreadLocal.withInitial(() -> true);

    private final int rows;
    private final int cols;
    private final float[] data;
    private final boolean requiresGrad;
    private float[] grad;
    private List<Tensor> inputs = List.of();
    private Runnable backwardStep;

    private Tensor(int rows, int cols, float[] data, boolean requiresGrad) {
        if (data.length != rows * cols) {
            throw new IllegalArgumentException(
                    "Expected " + rows + "x" + cols + " values but got " + data.length);
        }
        this.rows = rows;
        this.cols = cols;
        this.data = data;
        this.requiresGrad = requiresGrad;
    }

    public static Tensor constant(int rows, int cols, float... data) {
        return new Tensor(rows, cols, data, false);
    }

    public static Tensor parameter(int rows, int cols, float... data) {
        return new Tensor(rows, cols, data, true);
    }

    /** A trainable matrix with values drawn from a normal distribution. */
    public static Tensor randomParameter(int rows, int cols, double std, Random random) {
        float[] values = new float[rows * cols];
        for (int i = 0; i < values.length; i++) values[i] = (float) (random.nextGaussian() * std);
        return new Tensor(rows, cols, values, true);
    }

    /** Runs {@code body} without recording a graph, which is what inference needs. */
    public static <T> T withoutGradients(Supplier<T> body) {
        boolean previous = RECORDING.get();
        RECORDING.set(false);
        try {
            return body.get();
        } finally {
            RECORDING.set(previous);
        }
    }

    static Tensor result(int rows, int cols, float[] data, Tensor... inputs) {
        boolean tracked = false;
        if (RECORDING.get()) {
            for (Tensor t : inputs) tracked |= t.requiresGrad;
        }
        Tensor out = new Tensor(rows, cols, data, tracked);
        if (tracked) out.inputs = List.of(inputs);
        return out;
    }

    void onBackward(Runnable step) {
        if (requiresGrad) backwardStep = step;
    }

    /** Computes gradients of this 1x1 tensor with respect to every parameter it depends on. */
    public void backward() {
        if (data.length != 1) throw new IllegalStateException("backward() needs a scalar");
        List<Tensor> order = topologicalOrder();
        grad()[0] = 1f;
        for (int i = order.size() - 1; i >= 0; i--) {
            Tensor t = order.get(i);
            if (t.backwardStep != null) t.backwardStep.run();
        }
    }

    private List<Tensor> topologicalOrder() {
        List<Tensor> order = new ArrayList<>();
        Set<Tensor> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        Set<Tensor> expanded = Collections.newSetFromMap(new IdentityHashMap<>());
        Deque<Tensor> stack = new ArrayDeque<>();
        stack.push(this);
        while (!stack.isEmpty()) {
            Tensor t = stack.peek();
            if (expanded.add(t)) {
                for (Tensor in : t.inputs) {
                    if (in.requiresGrad && !expanded.contains(in)) stack.push(in);
                }
            } else {
                stack.pop();
                if (seen.add(t)) order.add(t);
            }
        }
        return order;
    }

    public int rows() {
        return rows;
    }

    public int cols() {
        return cols;
    }

    public int size() {
        return data.length;
    }

    /** The live backing array, not a copy. */
    public float[] data() {
        return data;
    }

    /** The live gradient array, created on first use. */
    public float[] grad() {
        if (grad == null) grad = new float[data.length];
        return grad;
    }

    public boolean requiresGrad() {
        return requiresGrad;
    }

    public void zeroGrad() {
        if (grad != null) java.util.Arrays.fill(grad, 0f);
    }
}
