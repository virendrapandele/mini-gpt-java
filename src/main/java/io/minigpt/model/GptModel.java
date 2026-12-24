package io.minigpt.model;

import io.minigpt.tensor.Ops;
import io.minigpt.tensor.Tensor;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/** A decoder-only transformer with pre-normalisation, laid out like GPT-2. */
public final class GptModel {
    private static final double INIT_STD = 0.02;

    private final GptConfig config;
    private final List<Tensor> parameters = new ArrayList<>();
    private final Tensor tokenEmbedding;
    private final Tensor positionEmbedding;
    private final List<Block> blocks = new ArrayList<>();
    private final Norm finalNorm;
    private final Linear head;

    public GptModel(GptConfig config, long seed) {
        this.config = config;
        Random random = new Random(seed);
        tokenEmbedding = register(
                Tensor.randomParameter(config.vocabSize(), config.width(), INIT_STD, random));
        positionEmbedding = register(
                Tensor.randomParameter(config.contextLength(), config.width(), INIT_STD, random));
        for (int i = 0; i < config.layers(); i++) blocks.add(new Block(random));
        finalNorm = new Norm();
        head = new Linear(config.width(), config.vocabSize(), INIT_STD, random);
    }

    /**
     * Scores every possible next token at every step.
     *
     * @param tokens sequences of length {@code time}, one after another
     * @return one row of vocabulary logits per input token
     */
    public Tensor forward(int[] tokens, int time) {
        if (time < 1 || time > config.contextLength()) {
            throw new IllegalArgumentException("Sequence length must be 1.." + config.contextLength());
        }
        int[] positions = new int[tokens.length];
        for (int i = 0; i < positions.length; i++) positions[i] = i % time;
        Tensor x = Ops.add(
                Ops.embedding(tokenEmbedding, tokens), Ops.embedding(positionEmbedding, positions));
        for (Block block : blocks) x = block.apply(x, time);
        return head.apply(finalNorm.apply(x));
    }

    public GptConfig config() {
        return config;
    }

    /** All trainable tensors, always in the same order. */
    public List<Tensor> parameters() {
        return Collections.unmodifiableList(parameters);
    }

    public long parameterCount() {
        return parameters.stream().mapToLong(Tensor::size).sum();
    }

    private Tensor register(Tensor t) {
        parameters.add(t);
        return t;
    }

    private final class Linear {
        private final Tensor weight;
        private final Tensor bias;

        Linear(int in, int out, double std, Random random) {
            weight = register(Tensor.randomParameter(in, out, std, random));
            bias = register(Tensor.parameter(1, out, new float[out]));
        }

        Tensor apply(Tensor x) {
            return Ops.addBias(Ops.matmul(x, weight), bias);
        }
    }

    private final class Norm {
        private final Tensor gain;
        private final Tensor bias;

        Norm() {
            float[] ones = new float[config.width()];
            Arrays.fill(ones, 1f);
            gain = register(Tensor.parameter(1, ones.length, ones));
            bias = register(Tensor.parameter(1, ones.length, new float[ones.length]));
        }

        Tensor apply(Tensor x) {
            return Ops.layerNorm(x, gain, bias);
        }
    }

    /** Attention lets tokens exchange information; the feed-forward part then processes each one. */
    private final class Block {
        private final Norm attentionNorm;
        private final Linear query;
        private final Linear key;
        private final Linear value;
        private final Linear attentionOut;
        private final Norm feedForwardNorm;
        private final Linear expand;
        private final Linear contract;

        Block(Random random) {
            int w = config.width();
            // Smaller init on residual outputs keeps the signal stable as layers are added (GPT-2).
            double residualStd = INIT_STD / Math.sqrt(2.0 * config.layers());
            attentionNorm = new Norm();
            query = new Linear(w, w, INIT_STD, random);
            key = new Linear(w, w, INIT_STD, random);
            value = new Linear(w, w, INIT_STD, random);
            attentionOut = new Linear(w, w, residualStd, random);
            feedForwardNorm = new Norm();
            expand = new Linear(w, 4 * w, INIT_STD, random);
            contract = new Linear(4 * w, w, residualStd, random);
        }

        Tensor apply(Tensor x, int time) {
            Tensor h = attentionNorm.apply(x);
            Tensor attended = Ops.causalAttention(
                    query.apply(h), key.apply(h), value.apply(h), config.heads(), time);
            x = Ops.add(x, attentionOut.apply(attended));
            return Ops.add(x, contract.apply(Ops.gelu(expand.apply(feedForwardNorm.apply(x)))));
        }
    }
}
