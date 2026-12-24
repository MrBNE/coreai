#ifndef ENGINE_CORE_HPP
#define ENGINE_CORE_HPP

#include <vector>
#include <memory>
#include <functional>
#include <cmath>
#include <random>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

struct Tensor : public std::enable_shared_from_this<Tensor> {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<float> data;
    std::vector<float> grad;

    std::function<void()> backwardFn;
    std::vector<std::shared_ptr<Tensor>> parents;
    bool requiresGrad = false;
    bool visited = false;

    std::vector<float> m;
    std::vector<float> v;

    Tensor(size_t r, size_t c, bool reqGrad = false)
        : rows(r), cols(c), data(r * c, 0.0f), grad(r * c, 0.0f), requiresGrad(reqGrad) {}

    static std::shared_ptr<Tensor> create(size_t r, size_t c, bool reqGrad = false) {
        return std::make_shared<Tensor>(r, c, reqGrad);
    }

    inline size_t size() const { return data.size(); }
    inline float& at(size_t r, size_t c) { return data[r * cols + c]; }
    inline const float& at(size_t r, size_t c) const { return data[r * cols + c]; }
    inline float& g(size_t r, size_t c) { return grad[r * cols + c]; }
    inline const float& g(size_t r, size_t c) const { return grad[r * cols + c]; }

    void zeroGrad() {
        std::fill(grad.begin(), grad.end(), 0.0f);
    }

    void initNormal(float stddev, std::mt19937& rng) {
        std::normal_distribution<float> dist(0.0f, stddev);
        for (float& x : data) x = dist(rng);
    }

    void initXavier(size_t fanIn, size_t fanOut, std::mt19937& rng) {
        float stddev = std::sqrt(2.0f / static_cast<float>(fanIn + fanOut));
        initNormal(stddev, rng);
    }

    void backward(bool releaseGraph = true) {
        std::vector<Tensor*> topo;
        topo.reserve(256);

        std::function<void(Tensor*)> buildTopo = [&](Tensor* node) {
            if (!node || node->visited) return;
            node->visited = true;
            for (auto& p : node->parents) {
                buildTopo(p.get());
            }
            topo.push_back(node);
        };

        buildTopo(this);

        if (size() == 1) {
            grad[0] = 1.0f;
        }

        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            if ((*it)->backwardFn) {
                (*it)->backwardFn();
            }
            (*it)->visited = false;
        }

        if (releaseGraph) {
            for (Tensor* node : topo) {
                node->backwardFn = nullptr;
                node->parents.clear();
            }
        }
    }
};

using TensorPtr = std::shared_ptr<Tensor>;

namespace Ops {

    inline TensorPtr matmul(const TensorPtr& A, const TensorPtr& B) {
        assert(A->cols == B->rows);
        const size_t M = A->rows;
        const size_t K = A->cols;
        const size_t N = B->cols;

        auto C = Tensor::create(M, N, A->requiresGrad || B->requiresGrad);

        #ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(M * N >= 4096)
        #endif
        for (int64_t i = 0; i < static_cast<int64_t>(M); ++i) {
            float* c_row = &C->data[static_cast<size_t>(i) * N];
            for (size_t p = 0; p < K; ++p) {
                const float a_ip = A->data[static_cast<size_t>(i) * K + p];
                const float* b_row = &B->data[p * N];
                size_t j = 0;

                #if defined(__AVX2__) && defined(__FMA__)
                __m256 a_vec = _mm256_set1_ps(a_ip);
                for (; j + 8 <= N; j += 8) {
                    __m256 b_vec = _mm256_loadu_ps(b_row + j);
                    __m256 c_vec = _mm256_loadu_ps(c_row + j);
                    c_vec = _mm256_fmadd_ps(a_vec, b_vec, c_vec);
                    _mm256_storeu_ps(c_row + j, c_vec);
                }
                #endif

                for (; j < N; ++j) {
                    c_row[j] += a_ip * b_row[j];
                }
            }
        }

        if (C->requiresGrad) {
            C->parents = { A, B };
            Tensor* cPtr = C.get();
            C->backwardFn = [A, B, cPtr, M, K, N]() {
                if (A->requiresGrad) {
                    #ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if(M * K >= 4096)
                    #endif
                    for (int64_t i = 0; i < static_cast<int64_t>(M); ++i) {
                        const size_t rowC = static_cast<size_t>(i) * N;
                        const size_t rowA = static_cast<size_t>(i) * K;
                        for (size_t p = 0; p < K; ++p) {
                            const float* b_row = &B->data[p * N];
                            const float* dc_row = &cPtr->grad[rowC];
                            float sum = 0.0f;
                            size_t j = 0;
                            #if defined(__AVX2__) && defined(__FMA__)
                            __m256 acc_vec = _mm256_setzero_ps();
                            for (; j + 8 <= N; j += 8) {
                                acc_vec = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(dc_row + j),
                                    _mm256_loadu_ps(b_row + j),
                                    acc_vec
                                );
                            }
                            alignas(32) float tmp[8];
                            _mm256_store_ps(tmp, acc_vec);
                            for (int t = 0; t < 8; ++t) sum += tmp[t];
                            #endif
                            for (; j < N; ++j) sum += dc_row[j] * b_row[j];
                            A->grad[rowA + p] += sum;
                        }
                    }
                }
                if (B->requiresGrad) {
                    #ifdef _OPENMP
                    #pragma omp parallel for schedule(static) if(K * N >= 4096)
                    #endif
                    for (int64_t p = 0; p < static_cast<int64_t>(K); ++p) {
                        float* db_row = &B->grad[static_cast<size_t>(p) * N];
                        for (size_t i = 0; i < M; ++i) {
                            const float a_ip = A->data[i * K + static_cast<size_t>(p)];
                            const float* dc_row = &cPtr->grad[i * N];
                            size_t j = 0;
                            #if defined(__AVX2__) && defined(__FMA__)
                            __m256 a_vec = _mm256_set1_ps(a_ip);
                            for (; j + 8 <= N; j += 8) {
                                __m256 dc_vec = _mm256_loadu_ps(dc_row + j);
                                __m256 db_vec = _mm256_loadu_ps(db_row + j);
                                db_vec = _mm256_fmadd_ps(a_vec, dc_vec, db_vec);
                                _mm256_storeu_ps(db_row + j, db_vec);
                            }
                            #endif
                            for (; j < N; ++j) db_row[j] += a_ip * dc_row[j];
                        }
                    }
                }
            };
        }
        return C;
    }

    inline TensorPtr add(const TensorPtr& A, const TensorPtr& B) {
        assert(A->size() == B->size());
        auto C = Tensor::create(A->rows, A->cols, A->requiresGrad || B->requiresGrad);
        for (size_t i = 0; i < A->size(); ++i) {
            C->data[i] = A->data[i] + B->data[i];
        }

        if (C->requiresGrad) {
            C->parents = { A, B };
            Tensor* cPtr = C.get();
            C->backwardFn = [A, B, cPtr]() {
                for (size_t i = 0; i < cPtr->size(); ++i) {
                    if (A->requiresGrad) A->grad[i] += cPtr->grad[i];
                    if (B->requiresGrad) B->grad[i] += cPtr->grad[i];
                }
            };
        }
        return C;
    }

    inline TensorPtr rmsNorm(const TensorPtr& X, const TensorPtr& gamma, float eps = 1e-5f) {
        assert(gamma->size() == X->cols);
        const size_t R = X->rows;
        const size_t C = X->cols;
        auto Y = Tensor::create(R, C, X->requiresGrad || gamma->requiresGrad);
        auto invRmsCache = std::make_shared<std::vector<float>>(R);

        for (size_t r = 0; r < R; ++r) {
            float sumSq = 0.0f;
            for (size_t c = 0; c < C; ++c) {
                float v = X->at(r, c);
                sumSq += v * v;
            }
            float invRms = 1.0f / std::sqrt(sumSq / static_cast<float>(C) + eps);
            (*invRmsCache)[r] = invRms;

            for (size_t c = 0; c < C; ++c) {
                Y->at(r, c) = X->at(r, c) * invRms * gamma->data[c];
            }
        }

        if (Y->requiresGrad) {
            Y->parents = { X, gamma };
            Tensor* yPtr = Y.get();
            Y->backwardFn = [X, gamma, yPtr, invRmsCache, R, C]() {
                for (size_t r = 0; r < R; ++r) {
                    float invRms = (*invRmsCache)[r];
                    float dot = 0.0f;
                    for (size_t c = 0; c < C; ++c) {
                        float x_norm = X->at(r, c) * invRms;
                        if (gamma->requiresGrad) {
                            gamma->grad[c] += yPtr->g(r, c) * x_norm;
                        }
                        dot += yPtr->g(r, c) * gamma->data[c] * x_norm;
                    }
                    if (X->requiresGrad) {
                        float meanDot = dot / static_cast<float>(C);
                        for (size_t c = 0; c < C; ++c) {
                            float x_norm = X->at(r, c) * invRms;
                            X->g(r, c) += invRms * (yPtr->g(r, c) * gamma->data[c] - x_norm * meanDot);
                        }
                    }
                }
            };
        }
        return Y;
    }

    inline TensorPtr gelu(const TensorPtr& X) {
        auto Y = Tensor::create(X->rows, X->cols, X->requiresGrad);
        constexpr float kBeta = 0.7978845608f;
        constexpr float kKappa = 0.044715f;

        for (size_t i = 0; i < X->size(); ++i) {
            float x = X->data[i];
            float inner = kBeta * (x + kKappa * x * x * x);
            Y->data[i] = 0.5f * x * (1.0f + std::tanh(inner));
        }

        if (Y->requiresGrad) {
            Y->parents = { X };
            Tensor* yPtr = Y.get();
            Y->backwardFn = [X, yPtr]() {
                constexpr float kBeta = 0.7978845608f;
                constexpr float kKappa = 0.044715f;
                for (size_t i = 0; i < X->size(); ++i) {
                    if (!X->requiresGrad) continue;
                    float x = X->data[i];
                    float inner = kBeta * (x + kKappa * x * x * x);
                    float th = std::tanh(inner);
                    float sech2 = 1.0f - th * th;
                    float dInner = kBeta * (1.0f + 3.0f * kKappa * x * x);
                    float dGelu = 0.5f * (1.0f + th) + 0.5f * x * sech2 * dInner;
                    X->grad[i] += yPtr->grad[i] * dGelu;
                }
            };
        }
        return Y;
    }

    inline TensorPtr crossEntropyLoss(const TensorPtr& logits, const std::vector<uint32_t>& targets,
                                      std::vector<float> weights = {}) {
        if (weights.empty()) weights.assign(targets.size(), 1.0f);
        assert(logits->rows == targets.size());
        const size_t T = logits->rows;
        const size_t V = logits->cols;
        auto loss = Tensor::create(1, 1, logits->requiresGrad);
        auto probs = std::make_shared<std::vector<float>>(T * V);

        float totalLoss = 0.0f, sumW = 0.0f;
        for (float w : weights) sumW += w;
        for (size_t t = 0; t < T; ++t) {
            const float* row = &logits->data[t * V];
            float maxVal = row[0];
            for (size_t v = 1; v < V; ++v) if (row[v] > maxVal) maxVal = row[v];

            float sumExp = 0.0f;
            for (size_t v = 0; v < V; ++v) {
                float e = std::exp(row[v] - maxVal);
                (*probs)[t * V + v] = e;
                sumExp += e;
            }
            float invSum = 1.0f / sumExp;
            for (size_t v = 0; v < V; ++v) (*probs)[t * V + v] *= invSum;

            uint32_t targetId = targets[t];
            float pTarget = std::max((*probs)[t * V + targetId], 1e-7f);
            totalLoss -= weights[t] * std::log(pTarget);
        }

        loss->data[0] = totalLoss / sumW;

        if (loss->requiresGrad) {
            loss->parents = { logits };
            Tensor* lossPtr = loss.get();
            loss->backwardFn = [logits, lossPtr, probs, targets, weights, sumW, T, V]() {
                if (!logits->requiresGrad) return;
                float base = lossPtr->grad[0] / sumW;
                for (size_t t = 0; t < T; ++t) {
                    const float scale = base * weights[t];
                    for (size_t v = 0; v < V; ++v) {
                        float gradVal = (*probs)[t * V + v];
                        if (v == targets[t]) gradVal -= 1.0f;
                        logits->grad[t * V + v] += gradVal * scale;
                    }
                }
            };
        }
        return loss;
    }
}

class AdamW {
private:
    std::vector<TensorPtr> params;
    float lr, beta1, beta2, eps, weightDecay;
    uint64_t stepCount = 0;

public:
    AdamW(std::vector<TensorPtr> parameters,
          float learningRate = 3e-3f,
          float b1 = 0.9f,
          float b2 = 0.999f,
          float epsilon = 1e-8f,
          float wd = 0.01f)
        : params(std::move(parameters)), lr(learningRate),
          beta1(b1), beta2(b2), eps(epsilon), weightDecay(wd) {
        for (auto& p : params) {
            p->m.assign(p->size(), 0.0f);
            p->v.assign(p->size(), 0.0f);
        }
    }

    void setLearningRate(float newLr) { lr = newLr; }
    uint64_t steps() const { return stepCount; }

    void scaleGrad(float s) {
        for (auto& p : params) for (float& g : p->grad) g *= s;
    }

    // Agirliklar + AdamW durumu: egitime kaldigi yerden devam icin
    void save(std::ostream& out) const {
        out.write(reinterpret_cast<const char*>(&stepCount), sizeof(stepCount));
        for (const auto& p : params)
            for (const auto* a : { &p->data, &p->m, &p->v })
                out.write(reinterpret_cast<const char*>(a->data()), a->size() * sizeof(float));
    }

    bool load(std::istream& in) {
        in.read(reinterpret_cast<char*>(&stepCount), sizeof(stepCount));
        for (auto& p : params)
            for (auto* a : { &p->data, &p->m, &p->v })
                in.read(reinterpret_cast<char*>(a->data()), a->size() * sizeof(float));
        return in.good();
    }

    void zeroGrad() {
        for (auto& p : params) p->zeroGrad();
    }

    void clipGradNorm(float maxNorm = 1.0f) {
        double sumSq = 0.0;
        for (const auto& p : params) {
            for (float g : p->grad) sumSq += static_cast<double>(g) * static_cast<double>(g);
        }
        float norm = static_cast<float>(std::sqrt(sumSq));
        if (norm > maxNorm && norm > 0.0f) {
            float scale = maxNorm / norm;
            for (auto& p : params) {
                for (float& g : p->grad) g *= scale;
            }
        }
    }

    void step() {
        ++stepCount;
        float bc1 = 1.0f - std::pow(beta1, static_cast<float>(stepCount));
        float bc2 = 1.0f - std::pow(beta2, static_cast<float>(stepCount));

        for (auto& p : params) {
            bool applyWd = (p->rows > 1 && p->cols > 1);
            for (size_t i = 0; i < p->size(); ++i) {
                float g = p->grad[i];
                if (applyWd) {
                    p->data[i] -= lr * weightDecay * p->data[i];
                }
                p->m[i] = beta1 * p->m[i] + (1.0f - beta1) * g;
                p->v[i] = beta2 * p->v[i] + (1.0f - beta2) * (g * g);
                float mHat = p->m[i] / bc1;
                float vHat = p->v[i] / bc2;
                p->data[i] -= lr * mHat / (std::sqrt(vHat) + eps);
            }
        }
    }
};

#endif
