package io.minigpt.tensor;

import java.util.function.IntConsumer;
import java.util.stream.IntStream;

/** Low-level array loops. They are written so the JIT compiler can vectorise the inner loop. */
final class Kernels {
    private static final int PARALLEL_THRESHOLD = 200_000;
    private static final int BLOCK = 128;

    private Kernels() {}

    /** Runs {@code body} for 0..n-1, in parallel only when the total work is worth the overhead. */
    static void forEach(int n, long work, IntConsumer body) {
        if (n > 1 && work > PARALLEL_THRESHOLD) {
            IntStream.range(0, n).parallel().forEach(body);
        } else {
            for (int i = 0; i < n; i++) body.accept(i);
        }
    }

    /** out += a (n x k) * b (k x m). */
    static void multiplyAdd(float[] a, float[] b, float[] out, int n, int k, int m) {
        int chunk = 16;
        int chunks = (n + chunk - 1) / chunk;
        forEach(chunks, (long) n * k * m, c -> {
            int from = c * chunk;
            int to = Math.min(n, from + chunk);
            for (int p0 = 0; p0 < k; p0 += BLOCK) {
                int p1 = Math.min(k, p0 + BLOCK);
                for (int i = from; i < to; i++) {
                    rowTimesMatrix(a, i * k, b, p0, p1, m, out, i * m);
                }
            }
        });
    }

    private static void rowTimesMatrix(
            float[] a, int aOff, float[] b, int p0, int p1, int m, float[] out, int outOff) {
        int p = p0;
        for (; p + 3 < p1; p += 4) {
            axpy4(a[aOff + p], a[aOff + p + 1], a[aOff + p + 2], a[aOff + p + 3], b, p * m, m, out, outOff);
        }
        for (; p < p1; p++) {
            axpy(a[aOff + p], b, p * m, out, outOff, m);
        }
    }

    private static void axpy4(
            float x0, float x1, float x2, float x3, float[] b, int off, int m, float[] out, int outOff) {
        int o1 = off + m;
        int o2 = o1 + m;
        int o3 = o2 + m;
        for (int j = 0; j < m; j++) {
            out[outOff + j] += x0 * b[off + j] + x1 * b[o1 + j] + x2 * b[o2 + j] + x3 * b[o3 + j];
        }
    }

    /** y += s * x over {@code n} elements. */
    static void axpy(float s, float[] x, int xOff, float[] y, int yOff, int n) {
        for (int j = 0; j < n; j++) y[yOff + j] += s * x[xOff + j];
    }

    static float[] transpose(float[] a, int rows, int cols) {
        float[] t = new float[a.length];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) t[j * rows + i] = a[i * cols + j];
        }
        return t;
    }
}
