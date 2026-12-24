package io.minigpt.train;

import io.minigpt.tensor.Tensor;
import java.util.List;

/** Adam with decoupled weight decay and gradient-norm clipping. */
public final class AdamW {
    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.99;
    private static final double EPS = 1e-8;

    private final List<Tensor> parameters;
    private final List<float[]> mean;
    private final List<float[]> variance;
    private final double weightDecay;
    private int step;

    public AdamW(List<Tensor> parameters, double weightDecay) {
        this.parameters = parameters;
        this.weightDecay = weightDecay;
        mean = parameters.stream().map(p -> new float[p.size()]).toList();
        variance = parameters.stream().map(p -> new float[p.size()]).toList();
    }

    /** Applies one update from the stored gradients, then clears them. */
    public void step(double learningRate, double maxGradNorm) {
        step++;
        double squared = 0;
        for (Tensor p : parameters) for (float g : p.grad()) squared += (double) g * g;
        float clip = (float) Math.min(1, maxGradNorm / (Math.sqrt(squared) + 1e-6));
        float rate = (float) (learningRate * Math.sqrt(1 - Math.pow(BETA2, step))
                / (1 - Math.pow(BETA1, step)));
        for (int i = 0; i < parameters.size(); i++) {
            Tensor p = parameters.get(i);
            // Biases and normalisation weights are single rows; decaying them hurts training.
            float decay = p.rows() > 1 ? (float) (learningRate * weightDecay) : 0f;
            update(p.data(), p.grad(), mean.get(i), variance.get(i), clip, rate, decay);
            p.zeroGrad();
        }
    }

    private static void update(
            float[] w, float[] grad, float[] m, float[] v, float clip, float rate, float decay) {
        float b1 = (float) BETA1;
        float b2 = (float) BETA2;
        float eps = (float) EPS;
        for (int j = 0; j < w.length; j++) {
            float g = grad[j] * clip;
            m[j] = b1 * m[j] + (1 - b1) * g;
            v[j] = b2 * v[j] + (1 - b2) * g * g;
            w[j] -= decay * w[j] + rate * m[j] / ((float) Math.sqrt(v[j]) + eps);
        }
    }
}
