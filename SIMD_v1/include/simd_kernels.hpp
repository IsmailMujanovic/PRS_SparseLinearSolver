#pragma once

// Numeric kernels for the sparse Cholesky phase.
//
// PRS_SIMD_MODE selects the implementation at compile time:
//   0 - scalar reference
//   1 - OpenMP SIMD pragmas (compiler-generated AVX2)
//   2 - handwritten AVX2, including the cmod gather/scatter experiment
//   3 - handwritten AVX2 for the profitable kernels, scalar cmod
//
// All variants use the same complex AoS layout (std::complex<double>), which
// is contiguous [real, imag] on the supported x86-64 targets.

#include <complex>
#include <cstddef>
#include <cstdint>

#ifndef PRS_SIMD_MODE
#define PRS_SIMD_MODE 0
#endif

#if PRS_SIMD_MODE >= 2
#include <immintrin.h>
#endif

namespace prs_simd {

using Complex = std::complex<double>;

static_assert(sizeof(Complex) == 2 * sizeof(double),
              "SIMD kernels assume the standard two-double std::complex layout");

inline const double* asDouble(const Complex* value) {
    return reinterpret_cast<const double*>(value);
}

inline double* asDouble(Complex* value) {
    return reinterpret_cast<double*>(value);
}

// ---------------------------------------------------------------------------
// Scalar reference kernels
// ---------------------------------------------------------------------------

inline double pivotNormScalar(const Complex* values, const std::size_t* positions, std::size_t count) {
    double sum = 0.0;
    for (std::size_t t = 0; t < count; ++t) {
        const Complex value = values[positions[t]];
        sum += value.real() * value.real() + value.imag() * value.imag();
    }
    return sum;
}

inline void cmodColumnScalar(Complex* w, const Complex* values, const std::size_t* rows,
                             std::size_t count, Complex multiplier) {
    const double mr = multiplier.real();
    const double mi = multiplier.imag();
    for (std::size_t i = 0; i < count; ++i) {
        const Complex value = values[i];
        w[rows[i]] -= Complex(value.real() * mr - value.imag() * mi,
                              value.real() * mi + value.imag() * mr);
    }
}

inline void cdivRangeScalar(Complex* values, Complex* w, const std::size_t* rows,
                            std::size_t count, double inverseDiagonal) {
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = w[rows[i]] * inverseDiagonal;
    }
    for (std::size_t i = 0; i < count; ++i) {
        w[rows[i]] = Complex(0.0, 0.0);
    }
}

inline void forwardSubColumnScalar(Complex* y, const Complex* values, const std::size_t* rows,
                                   std::size_t count, Complex yj) {
    for (std::size_t i = 0; i < count; ++i) {
        y[rows[i]] -= values[i] * yj;
    }
}

inline void forwardSubColumn(Complex* y, const Complex* values, const std::size_t* rows,
                             std::size_t count, Complex yj) {
    forwardSubColumnScalar(y, values, rows, count, yj);
}

inline Complex backSubDotScalar(const Complex* values, const std::size_t* rows, const Complex* y,
                                std::size_t count) {
    double real = 0.0;
    double imag = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        const Complex l = values[i];
        const Complex v = y[rows[i]];
        real += l.real() * v.real() + l.imag() * v.imag();
        imag += l.real() * v.imag() - l.imag() * v.real();
    }
    return Complex(real, imag);
}

// ---------------------------------------------------------------------------
// OpenMP SIMD pragma kernels
// ---------------------------------------------------------------------------

inline double pivotNormPragma(const Complex* values, const std::size_t* positions, std::size_t count) {
    const double* data = asDouble(values);
    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
    for (std::size_t t = 0; t < count; ++t) {
        const std::size_t pos = positions[t];
        const double re = data[2 * pos];
        const double im = data[2 * pos + 1];
        sum += re * re + im * im;
    }
    return sum;
}

inline void cdivRangePragma(Complex* values, Complex* w, const std::size_t* rows,
                            std::size_t count, double inverseDiagonal) {
    const double* wd = asDouble(w);
    double* ld = asDouble(values);
#pragma omp simd
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t r = rows[i];
        ld[2 * i] = wd[2 * r] * inverseDiagonal;
        ld[2 * i + 1] = wd[2 * r + 1] * inverseDiagonal;
    }
    for (std::size_t i = 0; i < count; ++i) {
        w[rows[i]] = Complex(0.0, 0.0);
    }
}

inline Complex backSubDotPragma(const Complex* values, const std::size_t* rows, const Complex* y,
                                std::size_t count) {
    const double* ld = asDouble(values);
    const double* yd = asDouble(y);
    double real = 0.0;
    double imag = 0.0;
#pragma omp simd reduction(+ : real, imag)
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t r = rows[i];
        const double lr = ld[2 * i];
        const double li = ld[2 * i + 1];
        const double yr = yd[2 * r];
        const double yi = yd[2 * r + 1];
        real += lr * yr + li * yi;
        imag += lr * yi - li * yr;
    }
    return Complex(real, imag);
}

// ---------------------------------------------------------------------------
// AVX2 helpers
// ---------------------------------------------------------------------------

#if PRS_SIMD_MODE >= 2

inline __m256d loadTwoComplex(const Complex* p) {
    return _mm256_loadu_pd(asDouble(p));
}

inline __m256d loadTwoComplex(const Complex* p0, const Complex* p1) {
    const __m128d lo = _mm_loadu_pd(asDouble(p0));
    const __m128d hi = _mm_loadu_pd(asDouble(p1));
    return _mm256_insertf128_pd(_mm256_castpd128_pd256(lo), hi, 1);
}

inline void storeTwoComplex(Complex* p0, Complex* p1, __m256d value) {
    _mm_storeu_pd(asDouble(p0), _mm256_castpd256_pd128(value));
    _mm_storeu_pd(asDouble(p1), _mm256_extractf128_pd(value, 1));
}

inline __m256d broadcastReal(__m256d v) {
    return _mm256_movedup_pd(v);
}

inline __m256d broadcastImag(__m256d v) {
    return _mm256_permute_pd(v, 0xF);
}

// a * (mr + i*mi), where mr/mi are the same for both complex numbers in a.
inline __m256d multiplyByComplex(__m256d a, double mr, double mi) {
    const __m256d ar = broadcastReal(a);
    const __m256d ai = broadcastImag(a);
    const __m256d mrVec = _mm256_set1_pd(mr);
    const __m256d miVec = _mm256_set1_pd(mi);
    const __m256d real = _mm256_fmsub_pd(ar, mrVec, _mm256_mul_pd(ai, miVec));
    const __m256d imag = _mm256_fmadd_pd(ar, miVec, _mm256_mul_pd(ai, mrVec));
    return _mm256_blend_pd(real, imag, 0xA);
}

// conj(a) * b for two packed complex numbers.
inline __m256d multiplyConjugateLeft(__m256d a, __m256d b) {
    const __m256d ar = broadcastReal(a);
    const __m256d ai = broadcastImag(a);
    const __m256d br = broadcastReal(b);
    const __m256d bi = broadcastImag(b);
    const __m256d real = _mm256_fmadd_pd(ar, br, _mm256_mul_pd(ai, bi));
    const __m256d imag = _mm256_fmsub_pd(ar, bi, _mm256_mul_pd(ai, br));
    return _mm256_blend_pd(real, imag, 0xA);
}

inline double horizontalSum(__m256d value) {
    const __m128d lo = _mm256_castpd256_pd128(value);
    const __m128d hi = _mm256_extractf128_pd(value, 1);
    const __m128d sum = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(sum) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum, sum));
}

inline double pivotNormAvx2(const Complex* values, const std::size_t* positions, std::size_t count) {
    __m256d acc = _mm256_setzero_pd();
    std::size_t t = 0;
    for (; t + 1 < count; t += 2) {
        const __m256d a = loadTwoComplex(values + positions[t], values + positions[t + 1]);
        const __m256d re = broadcastReal(a);
        const __m256d im = broadcastImag(a);
        const __m256d norm = _mm256_fmadd_pd(re, re, _mm256_mul_pd(im, im));
        acc = _mm256_add_pd(acc, norm);
    }

    // Every norm appears in two lanes, so the horizontal sum is twice the result.
    double sum = 0.5 * horizontalSum(acc);
    for (; t < count; ++t) {
        const Complex value = values[positions[t]];
        sum += value.real() * value.real() + value.imag() * value.imag();
    }
    return sum;
}

inline void cmodColumnAvx2(Complex* w, const Complex* values, const std::size_t* rows,
                           std::size_t count, Complex multiplier) {
    const double mr = multiplier.real();
    const double mi = multiplier.imag();
    std::size_t i = 0;
    for (; i + 1 < count; i += 2) {
        const __m256d a = loadTwoComplex(values + i);
        const __m256d b = loadTwoComplex(w + rows[i], w + rows[i + 1]);
        const __m256d product = multiplyByComplex(a, mr, mi);
        const __m256d updated = _mm256_sub_pd(b, product);
        storeTwoComplex(w + rows[i], w + rows[i + 1], updated);
    }
    for (; i < count; ++i) {
        const Complex value = values[i];
        w[rows[i]] -= Complex(value.real() * mr - value.imag() * mi,
                              value.real() * mi + value.imag() * mr);
    }
}

inline void cdivRangeAvx2(Complex* values, Complex* w, const std::size_t* rows,
                          std::size_t count, double inverseDiagonal) {
    const __m256d scale = _mm256_set1_pd(inverseDiagonal);
    std::size_t i = 0;
    for (; i + 1 < count; i += 2) {
        const __m256d gathered = loadTwoComplex(w + rows[i], w + rows[i + 1]);
        const __m256d scaled = _mm256_mul_pd(gathered, scale);
        _mm256_storeu_pd(asDouble(values + i), scaled);
    }
    for (; i < count; ++i) {
        values[i] = w[rows[i]] * inverseDiagonal;
    }
    for (i = 0; i < count; ++i) {
        w[rows[i]] = Complex(0.0, 0.0);
    }
}

inline Complex backSubDotAvx2(const Complex* values, const std::size_t* rows, const Complex* y,
                              std::size_t count) {
    __m256d accReal = _mm256_setzero_pd();
    __m256d accImag = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 1 < count; i += 2) {
        const __m256d l = loadTwoComplex(values + i);
        const __m256d v = loadTwoComplex(y + rows[i], y + rows[i + 1]);
        const __m256d ar = broadcastReal(l);
        const __m256d ai = broadcastImag(l);
        const __m256d vr = broadcastReal(v);
        const __m256d vi = broadcastImag(v);
        accReal = _mm256_add_pd(accReal, _mm256_fmadd_pd(ar, vr, _mm256_mul_pd(ai, vi)));
        accImag = _mm256_add_pd(accImag, _mm256_fmsub_pd(ar, vi, _mm256_mul_pd(ai, vr)));
    }

    double real = 0.5 * horizontalSum(accReal);
    double imag = 0.5 * horizontalSum(accImag);
    for (; i < count; ++i) {
        const Complex l = values[i];
        const Complex v = y[rows[i]];
        real += l.real() * v.real() + l.imag() * v.imag();
        imag += l.real() * v.imag() - l.imag() * v.real();
    }
    return Complex(real, imag);
}

#endif  // PRS_SIMD_MODE >= 2

// ---------------------------------------------------------------------------
// Compile-time dispatch
// ---------------------------------------------------------------------------

#if PRS_SIMD_MODE == 0
inline double pivotNorm(const Complex* values, const std::size_t* positions, std::size_t count) {
    return pivotNormScalar(values, positions, count);
}
inline void cmodColumn(Complex* w, const Complex* values, const std::size_t* rows,
                       std::size_t count, Complex multiplier) {
    cmodColumnScalar(w, values, rows, count, multiplier);
}
inline void cdivRange(Complex* values, Complex* w, const std::size_t* rows,
                      std::size_t count, double inverseDiagonal) {
    cdivRangeScalar(values, w, rows, count, inverseDiagonal);
}
inline Complex backSubDot(const Complex* values, const std::size_t* rows, const Complex* y,
                          std::size_t count) {
    return backSubDotScalar(values, rows, y, count);
}
#elif PRS_SIMD_MODE == 1
inline double pivotNorm(const Complex* values, const std::size_t* positions, std::size_t count) {
    return pivotNormPragma(values, positions, count);
}
inline void cmodColumn(Complex* w, const Complex* values, const std::size_t* rows,
                       std::size_t count, Complex multiplier) {
    cmodColumnScalar(w, values, rows, count, multiplier);
}
inline void cdivRange(Complex* values, Complex* w, const std::size_t* rows,
                      std::size_t count, double inverseDiagonal) {
    cdivRangePragma(values, w, rows, count, inverseDiagonal);
}
inline Complex backSubDot(const Complex* values, const std::size_t* rows, const Complex* y,
                          std::size_t count) {
    return backSubDotPragma(values, rows, y, count);
}
#else
inline double pivotNorm(const Complex* values, const std::size_t* positions, std::size_t count) {
    return pivotNormAvx2(values, positions, count);
}
inline void cdivRange(Complex* values, Complex* w, const std::size_t* rows,
                      std::size_t count, double inverseDiagonal) {
    cdivRangeAvx2(values, w, rows, count, inverseDiagonal);
}
inline Complex backSubDot(const Complex* values, const std::size_t* rows, const Complex* y,
                          std::size_t count) {
    return backSubDotAvx2(values, rows, y, count);
}
inline void cmodColumn(Complex* w, const Complex* values, const std::size_t* rows,
                       std::size_t count, Complex multiplier) {
#if PRS_SIMD_MODE == 2
    cmodColumnAvx2(w, values, rows, count, multiplier);
#else
    cmodColumnScalar(w, values, rows, count, multiplier);
#endif
}
#endif

}  // namespace prs_simd
