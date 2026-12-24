package io.minigpt.tensor;

import static io.minigpt.tensor.Kernels.axpy;
import static io.minigpt.tensor.Kernels.forEach;
import static io.minigpt.tensor.Kernels.multiplyAdd;
import static io.minigpt.tensor.Kernels.transpose;

/** The differentiable operations a GPT needs, each with a hand-derived backward pass. */
public final class Ops {
    private static final float LAYER_NORM_EPS = 1e-5f;
    private static final double GELU_SCALE = Math.sqrt(2.0 / Math.PI);

    private Ops() {}

    /** Matrix product of a (n x k) and b (k x m). */
    public static Tensor matmul(Tensor a, Tensor b) {
        require(a.cols() == b.rows(), "matmul: inner dimensions differ");
        int n = a.rows();
        int k = a.cols();
        int m = b.cols();
        float[] y = new float[n * m];
        multiplyAdd(a.data(), b.data(), y, n, k, m);
        Tensor out = Tensor.result(n, m, y, a, b);
        out.onBackward(() -> {
            if (a.requiresGrad()) multiplyAdd(out.grad(), transpose(b.data(), k, m), a.grad(), n, m, k);
            if (b.requiresGrad()) multiplyAdd(transpose(a.data(), n, k), out.grad(), b.grad(), k, n, m);
        });
        return out;
    }

    /** Elementwise sum of two tensors with the same shape. */
    public static Tensor add(Tensor a, Tensor b) {
        require(a.rows() == b.rows() && a.cols() == b.cols(), "add: shapes differ");
        float[] y = a.data().clone();
        axpy(1f, b.data(), 0, y, 0, y.length);
        Tensor out = Tensor.result(a.rows(), a.cols(), y, a, b);
        out.onBackward(() -> {
            if (a.requiresGrad()) axpy(1f, out.grad(), 0, a.grad(), 0, y.length);
            if (b.requiresGrad()) axpy(1f, out.grad(), 0, b.grad(), 0, y.length);
        });
        return out;
    }

    /** Adds the 1 x m row {@code bias} to every row of {@code a}. */
    public static Tensor addBias(Tensor a, Tensor bias) {
        require(bias.rows() == 1 && bias.cols() == a.cols(), "addBias: shapes differ");
        int m = a.cols();
        float[] y = a.data().clone();
        for (int i = 0; i < a.rows(); i++) axpy(1f, bias.data(), 0, y, i * m, m);
        Tensor out = Tensor.result(a.rows(), m, y, a, bias);
        out.onBackward(() -> {
            if (a.requiresGrad()) axpy(1f, out.grad(), 0, a.grad(), 0, y.length);
            if (bias.requiresGrad()) {
                for (int i = 0; i < a.rows(); i++) axpy(1f, out.grad(), i * m, bias.grad(), 0, m);
            }
        });
        return out;
    }

    /** Picks one row of {@code table} per id. */
    public static Tensor embedding(Tensor table, int[] ids) {
        int m = table.cols();
        float[] y = new float[ids.length * m];
        for (int i = 0; i < ids.length; i++) System.arraycopy(table.data(), ids[i] * m, y, i * m, m);
        Tensor out = Tensor.result(ids.length, m, y, table);
        out.onBackward(() -> {
            for (int i = 0; i < ids.length; i++) axpy(1f, out.grad(), i * m, table.grad(), ids[i] * m, m);
        });
        return out;
    }

    /** GELU activation, using the tanh approximation from GPT-2. */
    public static Tensor gelu(Tensor x) {
        int m = x.cols();
        float[] y = new float[x.size()];
        float[] slope = new float[x.size()];
        forEach(x.rows(), x.size() * 20L, i -> {
            for (int j = i * m; j < (i + 1) * m; j++) {
                double v = x.data()[j];
                double t = Math.tanh(GELU_SCALE * (v + 0.044715 * v * v * v));
                y[j] = (float) (0.5 * v * (1 + t));
                slope[j] = (float) (0.5 * (1 + t)
                        + 0.5 * v * (1 - t * t) * GELU_SCALE * (1 + 3 * 0.044715 * v * v));
            }
        });
        Tensor out = Tensor.result(x.rows(), m, y, x);
        out.onBackward(() -> {
            float[] gx = x.grad();
            float[] gy = out.grad();
            for (int j = 0; j < gy.length; j++) gx[j] += gy[j] * slope[j];
        });
        return out;
    }

    /** Normalises each row to zero mean and unit variance, then scales and shifts it. */
    public static Tensor layerNorm(Tensor x, Tensor gain, Tensor bias) {
        int n = x.rows();
        int m = x.cols();
        float[] normalised = new float[n * m];
        float[] inverseStd = new float[n];
        float[] y = new float[n * m];
        for (int i = 0; i < n; i++) {
            int o = i * m;
            float mean = 0;
            for (int j = 0; j < m; j++) mean += x.data()[o + j];
            mean /= m;
            float variance = 0;
            for (int j = 0; j < m; j++) {
                float d = x.data()[o + j] - mean;
                variance += d * d;
            }
            float inv = (float) (1 / Math.sqrt(variance / m + LAYER_NORM_EPS));
            inverseStd[i] = inv;
            for (int j = 0; j < m; j++) {
                float z = (x.data()[o + j] - mean) * inv;
                normalised[o + j] = z;
                y[o + j] = z * gain.data()[j] + bias.data()[j];
            }
        }
        Tensor out = Tensor.result(n, m, y, x, gain, bias);
        out.onBackward(() -> {
            float[] gy = out.grad();
            float[] gx = x.grad();
            float[] gGain = gain.grad();
            float[] gBias = bias.grad();
            float[] gz = new float[m];
            for (int i = 0; i < n; i++) {
                int o = i * m;
                float mean = 0;
                float projection = 0;
                for (int j = 0; j < m; j++) {
                    gGain[j] += gy[o + j] * normalised[o + j];
                    gBias[j] += gy[o + j];
                    gz[j] = gy[o + j] * gain.data()[j];
                    mean += gz[j];
                    projection += gz[j] * normalised[o + j];
                }
                mean /= m;
                projection /= m;
                for (int j = 0; j < m; j++) {
                    gx[o + j] += inverseStd[i] * (gz[j] - mean - projection * normalised[o + j]);
                }
            }
        });
        return out;
    }

    /**
     * Masked multi-head self-attention over sequences stacked along the rows.
     *
     * <p>Row {@code s * time + t} holds step t of sequence s. A step can only look at itself and at
     * earlier steps, which is what lets the model be trained to predict the next token.
     */
    public static Tensor causalAttention(Tensor q, Tensor k, Tensor v, int heads, int time) {
        int n = q.rows();
        int width = q.cols();
        require(width % heads == 0, "attention: width must be divisible by heads");
        require(n % time == 0, "attention: rows must be a multiple of the sequence length");
        int headWidth = width / heads;
        int jobs = n / time * heads;
        float scale = (float) (1 / Math.sqrt(headWidth));
        long work = (long) n * time * width * 2;
        float[] y = new float[n * width];
        float[][] weights = new float[jobs][];

        forEach(jobs, work, job -> {
            int row = job / heads * time;
            int col = job % heads * headWidth;
            float[] keysT = transpose(slice(k.data(), row, col, time, headWidth, width), time, headWidth);
            float[] a = new float[time * time];
            for (int i = 0; i < time; i++) {
                int qo = (row + i) * width + col;
                for (int p = 0; p < headWidth; p++) {
                    axpy(q.data()[qo + p] * scale, keysT, p * time, a, i * time, i + 1);
                }
                softmaxPrefix(a, i * time, i + 1);
                int yo = (row + i) * width + col;
                for (int j = 0; j <= i; j++) {
                    axpy(a[i * time + j], v.data(), (row + j) * width + col, y, yo, headWidth);
                }
            }
            weights[job] = a;
        });

        Tensor out = Tensor.result(n, width, y, q, k, v);
        out.onBackward(() -> {
            float[] gy = out.grad();
            float[] gq = q.grad();
            float[] gk = k.grad();
            float[] gv = v.grad();
            forEach(jobs, work, job -> {
                int row = job / heads * time;
                int col = job % heads * headWidth;
                float[] a = weights[job];
                float[] valuesT =
                        transpose(slice(v.data(), row, col, time, headWidth, width), time, headWidth);
                float[] g = new float[time];
                for (int i = 0; i < time; i++) {
                    int yo = (row + i) * width + col;
                    java.util.Arrays.fill(g, 0f);
                    for (int p = 0; p < headWidth; p++) axpy(gy[yo + p], valuesT, p * time, g, 0, i + 1);
                    float expected = 0;
                    for (int j = 0; j <= i; j++) expected += a[i * time + j] * g[j];
                    for (int j = 0; j <= i; j++) {
                        int other = (row + j) * width + col;
                        float weight = a[i * time + j];
                        float gScore = weight * (g[j] - expected) * scale;
                        axpy(weight, gy, yo, gv, other, headWidth);
                        axpy(gScore, k.data(), other, gq, yo, headWidth);
                        axpy(gScore, q.data(), yo, gk, other, headWidth);
                    }
                }
            });
        });
        return out;
    }

    /** Mean negative log-likelihood of {@code targets}, one per row of {@code logits}. */
    public static Tensor crossEntropy(Tensor logits, int[] targets) {
        int n = logits.rows();
        int m = logits.cols();
        require(targets.length == n, "crossEntropy: one target per row is required");
        float[] p = logits.data().clone();
        double loss = 0;
        for (int i = 0; i < n; i++) {
            softmaxPrefix(p, i * m, m);
            loss -= Math.log(Math.max(p[i * m + targets[i]], 1e-30));
        }
        Tensor out = Tensor.result(1, 1, new float[] {(float) (loss / n)}, logits);
        out.onBackward(() -> {
            float g = out.grad()[0] / n;
            float[] gl = logits.grad();
            axpy(g, p, 0, gl, 0, p.length);
            for (int i = 0; i < n; i++) gl[i * m + targets[i]] -= g;
        });
        return out;
    }

    private static void softmaxPrefix(float[] a, int off, int n) {
        float max = Float.NEGATIVE_INFINITY;
        for (int j = 0; j < n; j++) max = Math.max(max, a[off + j]);
        float sum = 0;
        for (int j = 0; j < n; j++) {
            float e = (float) Math.exp(a[off + j] - max);
            a[off + j] = e;
            sum += e;
        }
        for (int j = 0; j < n; j++) a[off + j] /= sum;
    }

    private static float[] slice(float[] a, int row, int col, int rows, int cols, int stride) {
        float[] s = new float[rows * cols];
        for (int i = 0; i < rows; i++) System.arraycopy(a, (row + i) * stride + col, s, i * cols, cols);
        return s;
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
