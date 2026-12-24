#ifndef TRANSFORMER_HPP
#define TRANSFORMER_HPP

#include "engine_core.hpp"
#include <vector>
#include <cmath>
#include <random>
#include <cassert>

struct TransformerConfig {
    size_t vocabSize  = 512;
    size_t blockSize  = 64;
    size_t nLayer     = 4;
    size_t nHead      = 4;
    size_t nEmbd      = 128;
};

class Embedding {
public:
    TensorPtr weight;

    Embedding(size_t numEmbeddings, size_t embdDim, std::mt19937& rng) {
        weight = Tensor::create(numEmbeddings, embdDim, true);
        weight->initNormal(0.02f, rng);
    }

    TensorPtr forward(const std::vector<uint32_t>& indices) const {
        const size_t T = indices.size();
        const size_t C = weight->cols;
        auto out = Tensor::create(T, C, weight->requiresGrad);

        for (size_t t = 0; t < T; ++t) {
            uint32_t idx = indices[t];
            assert(idx < weight->rows);
            for (size_t c = 0; c < C; ++c) {
                out->at(t, c) = weight->at(idx, c);
            }
        }

        if (out->requiresGrad) {
            auto w = weight;
            out->parents = { w };
            Tensor* outPtr = out.get();
            out->backwardFn = [w, outPtr, indices, T, C]() {
                if (!w->requiresGrad) return;
                for (size_t t = 0; t < T; ++t) {
                    uint32_t idx = indices[t];
                    for (size_t c = 0; c < C; ++c) {
                        w->g(idx, c) += outPtr->g(t, c);
                    }
                }
            };
        }
        return out;
    }

    std::vector<TensorPtr> parameters() const { return { weight }; }
};

class Linear {
public:
    TensorPtr weight;

    Linear(size_t inFeatures, size_t outFeatures, std::mt19937& rng) {
        weight = Tensor::create(inFeatures, outFeatures, true);
        weight->initXavier(inFeatures, outFeatures, rng);
    }

    TensorPtr forward(const TensorPtr& x) const {
        return Ops::matmul(x, weight);
    }

    std::vector<TensorPtr> parameters() const { return { weight }; }
};

class CausalSelfAttention {
private:
    size_t nHead;
    size_t nEmbd;
    size_t headDim;
    Linear wQ, wK, wV, wOut;

public:
    CausalSelfAttention(const TransformerConfig& cfg, std::mt19937& rng)
        : nHead(cfg.nHead),
          nEmbd(cfg.nEmbd),
          headDim(cfg.nEmbd / cfg.nHead),
          wQ(cfg.nEmbd, cfg.nEmbd, rng),
          wK(cfg.nEmbd, cfg.nEmbd, rng),
          wV(cfg.nEmbd, cfg.nEmbd, rng),
          wOut(cfg.nEmbd, cfg.nEmbd, rng) {
        assert(cfg.nEmbd % cfg.nHead == 0);
    }

    TensorPtr forward(const TensorPtr& x) const {
        const size_t T = x->rows;
        const size_t C = x->cols;

        TensorPtr Q = wQ.forward(x);
        TensorPtr K = wK.forward(x);
        TensorPtr V = wV.forward(x);

        auto attnOut = Tensor::create(T, C, Q->requiresGrad || K->requiresGrad || V->requiresGrad);
        const float scale = 1.0f / std::sqrt(static_cast<float>(headDim));
        auto attnWeightsCache = std::make_shared<std::vector<float>>(nHead * T * T, 0.0f);

        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int64_t hi = 0; hi < static_cast<int64_t>(nHead); ++hi) {
            const size_t h = static_cast<size_t>(hi);
            std::vector<float> scores(T, 0.0f);
            const size_t offset = h * headDim;
            float* probsBase = &(*attnWeightsCache)[h * T * T];

            for (size_t t = 0; t < T; ++t) {
                float maxScore = -1e9f;
                for (size_t s = 0; s <= t; ++s) {
                    float dot = 0.0f;
                    for (size_t d = 0; d < headDim; ++d) {
                        dot += Q->at(t, offset + d) * K->at(s, offset + d);
                    }
                    float sc = dot * scale;
                    scores[s] = sc;
                    if (sc > maxScore) maxScore = sc;
                }

                float sumExp = 0.0f;
                for (size_t s = 0; s <= t; ++s) {
                    float e = std::exp(scores[s] - maxScore);
                    probsBase[t * T + s] = e;
                    sumExp += e;
                }
                float invSum = 1.0f / sumExp;
                for (size_t s = 0; s <= t; ++s) {
                    probsBase[t * T + s] *= invSum;
                }

                for (size_t d = 0; d < headDim; ++d) {
                    float acc = 0.0f;
                    for (size_t s = 0; s <= t; ++s) {
                        acc += probsBase[t * T + s] * V->at(s, offset + d);
                    }
                    attnOut->at(t, offset + d) = acc;
                }
            }
        }

        if (attnOut->requiresGrad) {
            attnOut->parents = { Q, K, V };
            Tensor* attnPtr = attnOut.get();
            size_t H = nHead, HD = headDim;
            attnOut->backwardFn = [Q, K, V, attnPtr, attnWeightsCache, T, H, HD, scale]() {
                #ifdef _OPENMP
                #pragma omp parallel for schedule(static)
                #endif
                for (int64_t hi = 0; hi < static_cast<int64_t>(H); ++hi) {
                    const size_t h = static_cast<size_t>(hi);
                    std::vector<float> dP(T, 0.0f);
                    const size_t offset = h * HD;
                    const float* probsBase = &(*attnWeightsCache)[h * T * T];

                    for (size_t t = 0; t < T; ++t) {
                        float dotPdP = 0.0f;
                        for (size_t s = 0; s <= t; ++s) {
                            float p = probsBase[t * T + s];
                            float acc = 0.0f;
                            for (size_t d = 0; d < HD; ++d) {
                                float dOut = attnPtr->g(t, offset + d);
                                acc += dOut * V->at(s, offset + d);
                                if (V->requiresGrad) {
                                    V->g(s, offset + d) += p * dOut;
                                }
                            }
                            dP[s] = acc;
                            dotPdP += p * acc;
                        }

                        for (size_t s = 0; s <= t; ++s) {
                            float p = probsBase[t * T + s];
                            float dScore = p * (dP[s] - dotPdP) * scale;
                            for (size_t d = 0; d < HD; ++d) {
                                if (Q->requiresGrad) Q->g(t, offset + d) += dScore * K->at(s, offset + d);
                                if (K->requiresGrad) K->g(s, offset + d) += dScore * Q->at(t, offset + d);
                            }
                        }
                    }
                }
            };
        }

        return wOut.forward(attnOut);
    }

    std::vector<TensorPtr> parameters() const {
        std::vector<TensorPtr> p;
        for (auto* layer : { &wQ, &wK, &wV, &wOut }) {
            auto lp = layer->parameters();
            p.insert(p.end(), lp.begin(), lp.end());
        }
        return p;
    }
};

class FeedForward {
private:
    Linear fc1;
    Linear fc2;

public:
    FeedForward(const TransformerConfig& cfg, std::mt19937& rng)
        : fc1(cfg.nEmbd, cfg.nEmbd * 4, rng),
          fc2(cfg.nEmbd * 4, cfg.nEmbd, rng) {}

    TensorPtr forward(const TensorPtr& x) const {
        auto h = Ops::gelu(fc1.forward(x));
        return fc2.forward(h);
    }

    std::vector<TensorPtr> parameters() const {
        auto p1 = fc1.parameters();
        auto p2 = fc2.parameters();
        p1.insert(p1.end(), p2.begin(), p2.end());
        return p1;
    }
};

class TransformerBlock {
private:
    TensorPtr norm1Gamma;
    TensorPtr norm2Gamma;
    CausalSelfAttention attn;
    FeedForward ffn;

public:
    TransformerBlock(const TransformerConfig& cfg, std::mt19937& rng)
        : attn(cfg, rng), ffn(cfg, rng) {
        norm1Gamma = Tensor::create(1, cfg.nEmbd, true);
        norm2Gamma = Tensor::create(1, cfg.nEmbd, true);
        std::fill(norm1Gamma->data.begin(), norm1Gamma->data.end(), 1.0f);
        std::fill(norm2Gamma->data.begin(), norm2Gamma->data.end(), 1.0f);
    }

    TensorPtr forward(const TensorPtr& x) const {
        auto h1 = Ops::add(x, attn.forward(Ops::rmsNorm(x, norm1Gamma)));
        auto h2 = Ops::add(h1, ffn.forward(Ops::rmsNorm(h1, norm2Gamma)));
        return h2;
    }

    std::vector<TensorPtr> parameters() const {
        std::vector<TensorPtr> p = { norm1Gamma, norm2Gamma };
        auto ap = attn.parameters();
        auto fp = ffn.parameters();
        p.insert(p.end(), ap.begin(), ap.end());
        p.insert(p.end(), fp.begin(), fp.end());
        return p;
    }
};

class MiniGPT {
private:
    TransformerConfig cfg;
    std::mt19937 rng;
    Embedding wte;
    Embedding wpe;
    std::vector<TransformerBlock> blocks;
    TensorPtr finalNormGamma;
    Linear lmHead;

public:
    MiniGPT(const TransformerConfig& config, uint32_t seed = 42)
        : cfg(config),
          rng(seed),
          wte(config.vocabSize, config.nEmbd, rng),
          wpe(config.blockSize, config.nEmbd, rng),
          lmHead(config.nEmbd, config.vocabSize, rng) {
        for (size_t i = 0; i < cfg.nLayer; ++i) {
            blocks.emplace_back(cfg, rng);
        }
        finalNormGamma = Tensor::create(1, cfg.nEmbd, true);
        std::fill(finalNormGamma->data.begin(), finalNormGamma->data.end(), 1.0f);
    }

    TensorPtr forward(const std::vector<uint32_t>& tokenIds) const {
        const size_t T = tokenIds.size();
        assert(T > 0 && T <= cfg.blockSize);

        std::vector<uint32_t> posIds(T);
        for (size_t t = 0; t < T; ++t) posIds[t] = static_cast<uint32_t>(t);

        auto x = Ops::add(wte.forward(tokenIds), wpe.forward(posIds));
        for (const auto& block : blocks) {
            x = block.forward(x);
        }
        x = Ops::rmsNorm(x, finalNormGamma);
        return lmHead.forward(x);
    }

    std::vector<TensorPtr> parameters() const {
        std::vector<TensorPtr> p;
        auto addParams = [&](const std::vector<TensorPtr>& src) {
            p.insert(p.end(), src.begin(), src.end());
        };
        addParams(wte.parameters());
        addParams(wpe.parameters());
        for (const auto& b : blocks) addParams(b.parameters());
        p.push_back(finalNormGamma);
        addParams(lmHead.parameters());
        return p;
    }

    size_t parameterCount() const {
        size_t total = 0;
        for (const auto& p : parameters()) total += p->size();
        return total;
    }

    const TransformerConfig& config() const { return cfg; }
};

#endif

